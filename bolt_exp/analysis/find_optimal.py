"""Re-derive the `_optimal_value` / `_optimizers` constants for an emulator.

Every emulator-backed problem in `bolt` carries empirically found constants that
the benchmark scripts turn into regret (`prob._optimal_value - y`). Those
constants belong to the emulator that was published at the time, so swapping in
a new emulator requires re-deriving them.

By default this searches the published Hugging Face Hub emulator for the chosen
problem. Set `BOLT_LOCAL_EMULATORS="repo_id=path/to/staged_dir"` to evaluate a
locally staged emulator (including non-MLP emulators via
`bolt_exp.emulator_functions`) instead.

Usage:
    python -m bolt_exp.analysis.find_optimal --problem hpo
    python -m bolt_exp.analysis.find_optimal --problem hpo_fd_2d
    python -m bolt_exp.analysis.find_optimal --problem hpo_fd_step --free_fidelity

Search is exhaustive over discrete/categorical dimensions, Sobol over the
continuous ones, followed by shrinking local random refinement of the best
candidates. DM problems are sampled on their two 3-simplices instead, and
refinement renormalises each group so the constraints always hold.

Multi-fidelity problems are searched at the top fidelity by default, which
gives the best value a full-fidelity run can reach. `--free_fidelity` searches
the continuous (training-token) fidelity as an ordinary variable instead, giving
the largest value the problem returns at any fidelity. The two differ slightly
for the token-fidelity problems: a query returns the running max of the emulator
over a `fidelity_step` grid plus the queried fidelity itself, so a query that
lands on an off-grid peak sees a value a top-fidelity query steps over. The
constants published for `hpo_fd_step` and `hpo_fd_2d` (0.35917) are of the
second kind, which keeps regret non-negative at every fidelity; the default
search returns 0.35915 for both.
"""

import argparse
import itertools

from botorch.utils.sampling import draw_sobol_samples
import torch

from bolt import (
    HPO,
    HPOMultiFidelityToken,
    HPOMultiFidelityModel,
    HPOMultiFidelity2D,
    DMCurriculum,
    DMCurriculumHet,
)
from bolt_exp import local_emulator

PROBLEMS = {
    "hpo": HPO,
    "hpo_fd_step": HPOMultiFidelityToken,
    "hpo_fd_model": HPOMultiFidelityModel,
    "hpo_fd_2d": HPOMultiFidelity2D,
    "dm_curriculum": DMCurriculum,
    "dm_curriculum_heteroscedastic": DMCurriculumHet,
}

# The two 3-simplex groups of the DM problems; proportions within a group sum to 1.
DM_GROUPS = [[0, 1, 2], [3, 4, 5]]


def evaluate(prob, X: torch.Tensor, chunk: int) -> torch.Tensor:
    """Noiseless evaluation of `X`, chunked to bound peak memory."""
    out = []
    for start in range(0, len(X), chunk):
        y = prob.evaluate_true(X[start : start + chunk])
        out.append(y.reshape(len(y), -1)[:, 0])
    return torch.cat(out)


def sample_dm(prob, n: int, generator: torch.Generator) -> torch.Tensor:
    """Uniform draws from each 3-simplex, via normalised exponentials (Dirichlet(1))."""
    X = torch.zeros(n, prob.dim, dtype=torch.double)
    for group in DM_GROUPS:
        e = -torch.rand(n, len(group), dtype=torch.double, generator=generator).log()
        X[:, group] = e / e.sum(dim=1, keepdim=True)
    return X


def _fidelity_inds(prob) -> list[int]:
    """Return the fidelity column indices.

    `HPOMultiFidelity2D` declares `fidelity_inds = [7, 8]`. The 1-D
    multi-fidelity problems (`HPOMultiFidelityToken`, `HPOMultiFidelityModel`)
    define `cost()` with the fidelity parameter in the last column
    (`prob.dim - 1`) without declaring `fidelity_inds`.
    """
    declared = list(getattr(prob, "fidelity_inds", []))
    if declared:
        return declared
    if hasattr(prob, "cost"):
        return [prob.dim - 1]
    return []


def _pinned_inds(prob, free_fidelity: bool = False) -> list[int]:
    """Fidelity columns held at their upper bound during the search.

    All of them by default. With `free_fidelity`, a continuous fidelity (training
    tokens) is searched like any other continuous dimension; a discrete one
    (model size) stays pinned.
    """
    fid_inds = _fidelity_inds(prob)
    if free_fidelity:
        fid_inds = [i for i in fid_inds if i not in prob.continuous_inds]
    return fid_inds


def sample_mixed(
    prob,
    n_continuous: int,
    pinned: list[int] | None = None,
) -> torch.Tensor:
    """Exhaustive discrete/categorical grid crossed with Sobol continuous draws.

    Multi-fidelity problems are searched at their target (top) fidelity only:
    the `pinned` columns (every fidelity column unless given) are set to their
    upper bounds rather than enumerated or Sobol-sampled.
    """
    bounds = prob._bounds
    fid_inds = _fidelity_inds(prob) if pinned is None else list(pinned)
    fid_set = set(fid_inds)
    grid_inds = sorted(i for i in prob.discrete_inds + prob.categorical_inds if i not in fid_set)
    cont_inds = [i for i in prob.continuous_inds if i not in fid_set]
    fidelity_inds = fid_inds + [
        i for i in range(prob.dim) if i not in grid_inds and i not in cont_inds and i not in fid_set
    ]

    levels = [range(int(bounds[i][0]), int(bounds[i][1]) + 1) for i in grid_inds]
    grid = torch.tensor(list(itertools.product(*levels)), dtype=torch.double)

    cont_bounds = torch.tensor(
        [[bounds[i][0] for i in cont_inds], [bounds[i][1] for i in cont_inds]],
        dtype=torch.double,
    )
    cont = draw_sobol_samples(bounds=cont_bounds, n=n_continuous, q=1).squeeze(1)

    X = torch.empty(len(grid) * len(cont), prob.dim, dtype=torch.double)
    X[:, grid_inds] = grid.repeat_interleave(len(cont), dim=0)
    X[:, cont_inds] = cont.repeat(len(grid), 1)
    for i in fidelity_inds:
        X[:, i] = bounds[i][1]
    return X


def refine(
    prob,
    X: torch.Tensor,
    is_dm: bool,
    rounds: int,
    n: int,
    chunk: int,
    generator: torch.Generator,
    pinned: set[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shrinking local random search around each candidate; discrete and fidelity dims stay put."""
    bounds = torch.tensor(prob._bounds, dtype=torch.double)
    best = X.clone()
    best_y = evaluate(prob, best, chunk)
    # fidelity columns stay pinned at their target (top) fidelity
    pinned_inds = set(_fidelity_inds(prob)) if pinned is None else set(pinned)

    for r in range(rounds):
        scale = 0.5**r
        for i in range(len(best)):
            cand = best[i].repeat(n, 1)
            if is_dm:
                for group in DM_GROUPS:
                    cand[:, group] += scale * 0.2 * torch.randn(n, len(group), dtype=torch.double, generator=generator)
                    props = cand[:, group].clamp_min(0.0)
                    total = props.sum(dim=1, keepdim=True)
                    # a draw can clamp a whole group to zero, which cannot be renormalised;
                    # such a row keeps the unperturbed proportions
                    cand[:, group] = torch.where(total > 0, props / total, best[i, group])
            else:
                for d in prob.continuous_inds:
                    if d in pinned_inds:
                        continue
                    lo, hi = bounds[d]
                    cand[:, d] += scale * 0.2 * (hi - lo) * torch.randn(n, dtype=torch.double, generator=generator)
                    cand[:, d] = cand[:, d].clamp(lo, hi)
            y = evaluate(prob, cand, chunk)
            j = int(y.argmax())
            if y[j] > best_y[i]:
                best[i], best_y[i] = cand[j], y[j]

    order = best_y.argsort(descending=True)
    return best[order], best_y[order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problem", choices=sorted(PROBLEMS), default="hpo")
    parser.add_argument("--samples", type=int, default=256, help="Sobol/Dirichlet draws (per discrete cell for mixed problems)")
    parser.add_argument("--top_k", type=int, default=16, help="candidates carried into local refinement")
    parser.add_argument("--refine_rounds", type=int, default=8)
    parser.add_argument("--refine_samples", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--free_fidelity",
        action="store_true",
        help="search a continuous (training-token) fidelity as an ordinary variable instead of pinning it "
        "at the top fidelity; reproduces the published hpo_fd_step / hpo_fd_2d constants",
    )
    args = parser.parse_args()

    local_emulator.enable()

    generator = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)

    prob = PROBLEMS[args.problem]()
    is_dm = args.problem.startswith("dm_")
    # multi-fidelity problems hold one path per fidelity rather than a single model_path
    paths = [str(v) for k, v in vars(prob).items() if "model_path" in k]
    print(f"problem: {args.problem}  (emulator: {', '.join(paths)})")

    pinned = _pinned_inds(prob, args.free_fidelity)
    freed = [i for i in _fidelity_inds(prob) if i not in pinned]
    if args.free_fidelity:
        print(f"fidelity columns searched as free variables: {freed or 'none (no continuous fidelity)'}")

    X = sample_dm(prob, args.samples, generator) if is_dm else sample_mixed(prob, args.samples, pinned)
    print(f"coarse search over {len(X):,} points")
    y = evaluate(prob, X, args.chunk)

    top = y.argsort(descending=True)[: args.top_k]
    print(f"coarse best: {y[top[0]].item():.6f}")

    best, best_y = refine(
        prob,
        X[top],
        is_dm,
        args.refine_rounds,
        args.refine_samples,
        args.chunk,
        generator,
        pinned=set(pinned),
    )

    value = best_y[0].item()
    optimizer = best[0]
    formatted = ", ".join(
        f"{v:.5f}" if i in prob.continuous_inds else f"{int(round(v))}"
        for i, v in enumerate(optimizer.tolist())
    )
    print("")
    print(f"    _optimal_value = {value:.5f}  # empirically found")
    print(f"    _optimizers = [({formatted})]")
    if freed:
        print("    # maximum over all fidelities, not the value at the top fidelity")
    print("")
    print("runner-up values:", [round(v, 5) for v in best_y[1:5].tolist()])


if __name__ == "__main__":
    main()
