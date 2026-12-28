"""BO and baselines for HPOMultiFidelity2D (hpo_fd_2d): a 2-D mixed fidelity.

The fidelity is (model size, training tokens): model size m in {4B, 8B} is discrete
and normalized tokens s in [0, 1] is continuous, with multiplicative cost
lambda(m) * lambda(s); the target is (8B, full tokens).

The BO loop takes its discrete dimensions from prob.discrete_inds, so m is searched
discretely and s is optimized continuously by every acquisition function, as the
single token fidelity of hpo_fd_step is.

This is a separate runner rather than a new branch in test_w_botorch_mixed.py so
that script's behaviour on the existing problems is untouched. Everything it
exposes at module level -- initial design, GP construction, the cost-scaled
acquisition classes, candidate sets, the PES optimizer sampler -- is imported from
it; only the pieces that assume a single fidelity column are redefined here:

  * build_acquisition_function gates MF behaviour on a hard-coded problem list
    and assumes the fidelity is the last column, so `build_acq_2d` below is its
    counterpart with a 2-D cost.
  * The acquisition-side cost is `1 + cost_scale * prob.cost(X)` (prob.cost is
    normalized so the target fidelity costs 1). For the 1-D problems the existing
    `1 + cost_scale * fidelity` is an affine reparametrisation of this, so the
    cost_scale grid keeps its meaning. For mfmes/mfgibbon the same expression
    is wrapped in a GenericDeterministicModel, because AffineFidelityCostModel
    cannot express a product of the two fidelity columns.
  * The BO loop is reproduced here with the same bookkeeping and the same
    result-json keys, so merge_seed_runs and plot_results read the shards unchanged.

Baselines live here too (--method random | bohb), reusing the config helpers of
test_w_baselines_hpo:

  * random: m uniform over {4B, 8B}, s uniform over [0, 1], budget-matched.
  * bohb: SMAC3 BOHB with Hyperband budgets 1/32 .. 1 at eta = 2, which gives
    exactly six rungs; rung k is mapped to the k-th cheapest point of the fixed
    ladder prob.fidelity_ladder() (both model sizes at tokens 0.112, 0.336, 1.0).
    This collapses the 2-D fidelity onto a 1-D cost ladder, which is the natural
    baseline for the question of whether a method exploits the second fidelity
    axis. The recorded budget uses prob.cost of the point actually evaluated.
    Note BOHB therefore chooses from a coarser fidelity set than the BO methods
    and random, which use the continuous s.

Usage:
  python -m bolt_exp.runners.test_w_botorch_mf2d --acq_fn ei \
      --cost_scale 0.01 --iterations 200 --initial_random_samples 10 --trials 10
  python -m bolt_exp.runners.test_w_botorch_mf2d --method bohb \
      --trials 10 --iterations 200 --initial_random_samples 10
"""

import argparse
import json
import math
import time
import warnings
from functools import partial

warnings.filterwarnings("ignore")

import numpy as np
import torch

from bolt import HPOMultiFidelity2D
from bolt_exp import REPO_ROOT, emulator_version
from bolt_exp.runners import test_w_botorch_mixed as twbm

from botorch.acquisition import PosteriorMean
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from botorch.acquisition.max_value_entropy_search import (
    qMultiFidelityLowerBoundMaxValueEntropy,
    qMultiFidelityMaxValueEntropy,
)
from botorch.acquisition.utils import project_to_target_fidelity
from botorch.exceptions.errors import OptimizationGradientError
from botorch.fit import fit_gpytorch_mll
from botorch.models.deterministic import GenericDeterministicModel
from botorch.optim import optimize_acqf_mixed_alternating
from gpytorch.kernels import MaternKernel, ScaleKernel

PROBLEM_NAME = "hpo_fd_2d"
BO_ACQ_FNS = ["ucb", "ei", "qnei", "pes", "mfmes", "mfgibbon"]
BASELINES = ["random", "bohb"]


# ── cost ─────────────────────────────────────────────────────────────────────


def make_cost_fn(prob):
    """Acquisition-side cost `1 + scale * prob.cost(X)`, same (X, scale) signature as
    test_w_botorch_mixed.cost_fn so the CostScaled* classes take it unchanged."""

    def cost_fn(X, scale):
        return prob.cost(X) * scale + 1.0

    return cost_fn


MODEL_NAMES = {0: "4B", 1: "8B"}


def ladder_labels(prob):
    """Human-readable label per row of prob.fidelity_ladder(), cheapest first."""
    return [f"{MODEL_NAMES[int(m)]}/{t:.3g}" for m, t in prob.fidelity_ladder().tolist()]


# ── acquisition ──────────────────────────────────────────────────────────────


def build_acq_2d(acq_fn_name, prob, model, train_x, train_y, beta, cost_scale, bounds, discrete_dims):
    """2-D fidelity counterpart of test_w_botorch_mixed.build_acquisition_function."""
    cost_fn = make_cost_fn(prob)
    if acq_fn_name == "ucb":
        return twbm.CostScaledUCB(model=model, beta=beta, cost_fn=cost_fn, cost_scale=cost_scale)
    if acq_fn_name == "ei":
        return twbm.CostScaledLogEI(model=model, best_f=train_y.max(), cost_fn=cost_fn, cost_scale=cost_scale)
    if acq_fn_name == "qnei":
        return twbm.CostScaledLogNEI(model=model, X_baseline=train_x, cost_fn=cost_fn, cost_scale=cost_scale)
    if acq_fn_name == "pes":
        optimal_inputs = twbm.get_optimal_inputs(model, bounds, discrete_dims or {})
        # Construction runs BoTorch's expectation propagation over the training set.
        # Its damping loop is uncapped and, with the fitted hyperparameters carrying
        # requires_grad, every pass's 64 x R x R tensors stayed in the autograd graph
        # until the object was dropped; wrapping in no_grad avoids OOM without
        # changing acquisition values.
        with torch.no_grad():
            return twbm.CostScaledPES(
                model=model, optimal_inputs=optimal_inputs, maximize=True, cost_fn=cost_fn, cost_scale=cost_scale
            )
    if acq_fn_name in ("mfmes", "mfgibbon"):
        d = train_x.shape[-1]
        m_dim, s_dim = prob.fidelity_inds
        target_fidelities = {m_dim: float(prob._bounds[m_dim][1]), s_dim: float(prob._bounds[s_dim][1])}
        cost_model = GenericDeterministicModel(
            lambda X: cost_fn(X, cost_scale).unsqueeze(-1), num_outputs=1
        )
        cost_aware_utility = InverseCostWeightedUtility(cost_model=cost_model)
        project = partial(project_to_target_fidelity, target_fidelities=target_fidelities, d=d)
        candidate_set = twbm._make_candidate_set(bounds, discrete_dims or {}, num_samples=512)
        cls = qMultiFidelityMaxValueEntropy if acq_fn_name == "mfmes" else qMultiFidelityLowerBoundMaxValueEntropy
        return cls(model=model, candidate_set=candidate_set, project=project, cost_aware_utility=cost_aware_utility)
    raise ValueError(f"Unsupported acquisition function for {PROBLEM_NAME}: {acq_fn_name}")


# ── BO loop (mirrors test_w_botorch_mixed.main) ──────────────────────────────


def run_bo(prob, args, dev, dtype, dev_info):
    verbose = args.verbose
    covar_module = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=prob.dim)) if args.matern else None
    discrete_dims = twbm.get_discrete_dims_dict(prob._bounds, prob.discrete_inds, prob.categorical_inds)
    print("discrete dims: ", discrete_dims)

    BO_iterations = args.iterations
    all_trial_results = []
    seed_base = 0 if args.seed_offset is None else args.seed_offset
    # reference points for the verbose acquisition printout only; the optimizer is
    # not restricted to them
    ladder = prob.fidelity_ladder(dtype=dtype, device=dev)
    ladder_names = ladder_labels(prob)

    for trial in range(args.trials):
        seed = trial + seed_base
        print(f"\n{'=' * 60}\nTrial {trial + 1}/{args.trials}  (seed={seed})\n{'=' * 60}")
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        print("generating initial data...")
        train_x, train_y = twbm.generate_initial_data(prob, rng, n=args.initial_random_samples, device=dev)

        best_y_all = [max(train_y).item()]
        candidates = train_x
        seen_y = train_y.flatten().tolist()

        train_x = torch.Tensor(train_x).to(device=dev, dtype=dtype)
        train_y = torch.Tensor(train_y).to(device=dev, dtype=dtype)

        _init_true_vals = prob.evaluate_true(train_x).flatten()
        _best_simple_true_running = _init_true_vals.max().item()
        simple_regret_all = [max(prob._optimal_value - _best_simple_true_running, 0.0)]
        log_simple_regret_all = [math.log(max(prob._optimal_value - _best_simple_true_running, 1e-8))]

        _init_best_i = train_y.flatten().argmax()
        _init_best_x = train_x[_init_best_i].detach()
        _init_best_true = prob.evaluate_true(_init_best_x.unsqueeze(0)).item()
        best_obs_x_all = [_init_best_x.cpu().tolist()]
        best_obs_true_all = [_init_best_true]
        best_obs_regret_all = [max(prob._optimal_value - _init_best_true, 0.0)]
        log_best_obs_regret_all = [math.log(max(prob._optimal_value - _init_best_true, 1e-8))]
        rec_x_all, rec_true_all, best_rec_true_all = [], [], []
        inference_regret_all, log_inference_regret_all = [], []
        best_inference_regret_all, log_best_inference_regret_all = [], []

        mll, model = twbm.initialize_model(prob, train_x, train_y, covar_module=covar_module)
        bounds = torch.Tensor(prob._bounds).T.to(device=train_x.device, dtype=dtype)

        def recommend():
            rec_x, _ = optimize_acqf_mixed_alternating(
                PosteriorMean(model), bounds=bounds, q=1, num_restarts=5, raw_samples=256,
                discrete_dims=discrete_dims,
            )
            rec_x = rec_x.squeeze(0).detach()
            for j in discrete_dims:
                rec_x[j] = torch.round(rec_x[j])
            return rec_x

        def record_recommendation(rec_x):
            nonlocal _best_rec_true_running
            rec_true = prob.evaluate_true(rec_x.unsqueeze(0)).item()
            rec_x_all.append(rec_x.cpu().tolist())
            rec_true_all.append(rec_true)
            inference_regret_all.append(prob._optimal_value - rec_true)
            log_inference_regret_all.append(math.log(max(prob._optimal_value - rec_true, 1e-8)))
            _best_rec_true_running = max(_best_rec_true_running, rec_true)
            best_rec_true_all.append(_best_rec_true_running)
            best_inference_regret_all.append(max(prob._optimal_value - _best_rec_true_running, 0.0))
            log_best_inference_regret_all.append(math.log(max(prob._optimal_value - _best_rec_true_running, 1e-8)))

        # Initial recommendation (index 0) before the BO loop. As in the 1-D runner the
        # posterior mean is maximised over the full space including the fidelity
        # columns; kept identical so the three MF problems are scored the same way.
        fit_gpytorch_mll(mll)
        _best_rec_true_running = -float("inf")
        record_recommendation(recommend())

        t0 = time.time()
        budget = 0.0
        budget_all = []
        itr = 0

        while budget < BO_iterations:
            fit_gpytorch_mll(mll)
            record_recommendation(recommend())

            beta = args.ucb_beta if args.ucb_beta is not None else twbm.get_beta_t(itr, prob.dim)
            acq = build_acq_2d(
                args.acq_fn, prob, model, train_x, train_y, beta, args.cost_scale, bounds, discrete_dims
            )
            if args.acq_fn == "ucb" and verbose:
                print(f"beta at iteration {itr}: ", beta)

            for _retry in range(twbm.MAX_ACQF_RETRIES):
                try:
                    candidate, acq_value = optimize_acqf_mixed_alternating(
                        acq, bounds=bounds, q=1, num_restarts=10, raw_samples=50,
                        discrete_dims=discrete_dims,
                    )
                    break
                except OptimizationGradientError as e:
                    print(f"optimize_acqf_mixed_alternating attempt {_retry + 1}/{twbm.MAX_ACQF_RETRIES} "
                          f"failed with gradient error: {e}")
                    if _retry == twbm.MAX_ACQF_RETRIES - 1:
                        raise

            new_x = candidate.detach()
            for j in discrete_dims:
                new_x[:, j] = torch.round(new_x[:, j])

            if verbose:
                # acquisition value of the chosen hyperparameters at the ladder
                # reference fidelities, next to the (m, s) the optimizer chose
                cand_ref = new_x.expand(len(ladder), -1).clone()
                cand_ref[:, prob.fidelity_inds] = ladder
                with torch.no_grad():
                    acq_ref = acq(cand_ref.unsqueeze(1)).detach().cpu().tolist()
                print("  acq at reference fidelities: "
                      + ", ".join(f"{l}={a:.4g}" for l, a in zip(ladder_names, acq_ref)))
                m_new, s_new = new_x[0, prob.fidelity_inds].tolist()
                print(f"  chosen fidelity: model={MODEL_NAMES[int(round(m_new))]}  tokens={s_new:.4f}")

            budget_cost = prob.cost(new_x).item()
            budget += budget_cost
            budget_all.append(budget)

            new_y = prob(new_x)

            _new_true = prob.evaluate_true(new_x).flatten().max().item()
            _best_simple_true_running = max(_best_simple_true_running, _new_true)
            simple_regret_all.append(max(prob._optimal_value - _best_simple_true_running, 0.0))
            log_simple_regret_all.append(math.log(max(prob._optimal_value - _best_simple_true_running, 1e-8)))

            new_x = new_x.to(train_x.device, dtype=train_x.dtype)
            new_y = torch.Tensor(new_y).to(train_y.device, dtype=train_y.dtype)
            train_x = torch.vstack((train_x, new_x))
            train_y = torch.vstack((train_y, new_y))

            best_i = torch.argmax(train_y)
            best_value = train_y[best_i].detach().cpu().item()
            best_x = train_x[best_i].detach().cpu().numpy()

            best_obs_x_t = train_x[best_i].detach()
            best_obs_true = prob.evaluate_true(best_obs_x_t.unsqueeze(0)).item()
            best_obs_x_all.append(best_obs_x_t.cpu().tolist())
            best_obs_true_all.append(best_obs_true)
            best_obs_regret_all.append(max(prob._optimal_value - best_obs_true, 0.0))
            log_best_obs_regret_all.append(math.log(max(prob._optimal_value - best_obs_true, 1e-8)))

            mll, model = twbm.initialize_model(prob, train_x, train_y, covar_module=covar_module)

            if verbose:
                print(f"  itr {itr + 1} (budget={budget:.2f}/{BO_iterations}): "
                      f"candidate={np.array2string(new_x.detach().cpu().numpy(), precision=2, suppress_small=True)}"
                      f"  acq={acq_value.detach().cpu().item():.4f}")
                print(f"    best y={best_value:.3g}  best x={np.array2string(best_x, precision=2, suppress_small=True)}")
                print("-" * 50)
            else:
                print(".", end="", flush=True)

            best_y_all.append(float(best_value))
            candidates = np.concatenate((candidates, new_x.detach().cpu().numpy()), axis=0)
            seen_y.append(float(new_y.detach().cpu().item()))
            itr += 1

        t1 = time.time()
        print(f"\nTrial {trial + 1} done in {t1 - t0:.1f}s — best standardized={best_y_all[-1]:.3g}")
        print("  Fidelity breakdown: " + fidelity_breakdown(prob, candidates[args.initial_random_samples:]))

        all_trial_results.append(
            {
                "trial": trial,
                "seed": seed,
                "time_seconds": t1 - t0,
                **dev_info,
                "best_y_all": best_y_all,
                "rec_x_all": rec_x_all,
                "rec_true_all": rec_true_all,
                "best_rec_true_all": best_rec_true_all,
                "inference_regret_all": inference_regret_all,
                "log_inference_regret_all": log_inference_regret_all,
                "best_inference_regret_all": best_inference_regret_all,
                "log_best_inference_regret_all": log_best_inference_regret_all,
                "best_obs_x_all": best_obs_x_all,
                "best_obs_true_all": best_obs_true_all,
                "best_obs_regret_all": best_obs_regret_all,
                "log_best_obs_regret_all": log_best_obs_regret_all,
                "simple_regret_all": simple_regret_all,
                "log_simple_regret_all": log_simple_regret_all,
                "candidates": candidates.tolist(),
                "seen_y": seen_y,
                "budget_all": budget_all,
            }
        )
    return all_trial_results


def fidelity_breakdown(prob, candidates) -> str:
    """Per model size: number of queries and the distribution of the token fidelity."""
    cands = np.asarray(candidates, dtype=float)
    if len(cands) == 0:
        return "(none)"
    m_dim, s_dim = prob.fidelity_inds
    parts = []
    for m, name in MODEL_NAMES.items():
        tok = cands[np.abs(cands[:, m_dim] - m) < 0.05, s_dim]
        if len(tok) == 0:
            parts.append(f"{name}: n=0")
            continue
        q25, q50, q75 = np.quantile(tok, [0.25, 0.5, 0.75])
        parts.append(
            f"{name}: n={len(tok)} tokens mean={tok.mean():.3f} "
            f"q25/50/75={q25:.3f}/{q50:.3f}/{q75:.3f} full(>=0.99)={int(np.sum(tok >= 0.99))}"
        )
    return "; ".join(parts) + f"  (total={len(cands)})"


# ── baselines ────────────────────────────────────────────────────────────────


def _baselines():
    """test_w_baselines_hpo imports optuna at module level, which not every env
    has; BO jobs never need it, so it is imported only when a baseline runs."""
    from bolt_exp.runners import test_w_baselines_hpo as m
    return m


def _x_with_fidelity(config, m, s):
    """Hyperparameter config plus (model size, normalized tokens) as a raw x row."""
    baselines = _baselines()
    return baselines._config_to_x(config) + [float(m), float(s)]


def _baseline_step(prob, x, y, state):
    """Shared per-evaluation bookkeeping for the baselines (same as run_random/run_bohb)."""
    baselines = _baselines()
    X = torch.tensor([x], dtype=baselines._DTYPE)
    state["best_value"], state["best_x"] = baselines._record_eval(
        y, x, state["candidates"], state["seen_y"], state["best_value"], state["best_x"],
        state["best_y_all"], state["best_obs_x_all"],
    )
    best_obs_true = prob.evaluate_true(torch.tensor([state["best_x"]], dtype=baselines._DTYPE)).item()
    state["best_obs_true_all"].append(best_obs_true)
    state["best_obs_regret_all"].append(max(prob._optimal_value - best_obs_true, 0.0))
    state["log_best_obs_regret_all"].append(math.log(max(prob._optimal_value - best_obs_true, 1e-8)))

    x_true = prob.evaluate_true(X).item()
    state["best_simple_true"] = max(state["best_simple_true"], x_true)
    state["simple_regret_all"].append(max(prob._optimal_value - state["best_simple_true"], 0.0))
    state["log_simple_regret_all"].append(math.log(max(prob._optimal_value - state["best_simple_true"], 1e-8)))

    state["budget"] += prob.cost(X).item()
    state["budget_all"].append(state["budget"])


def _init_state(prob, n_init, rng):
    baselines = _baselines()
    (
        best_value, best_x, best_y_all, best_obs_x_all, best_obs_true_all, best_obs_regret_all,
        log_best_obs_regret_all, seen_y, candidates, simple_regret_all, log_simple_regret_all,
        best_simple_true,
    ) = baselines._run_init_phase(prob, n_init, rng)
    return {
        "best_value": best_value, "best_x": best_x, "best_y_all": best_y_all,
        "best_obs_x_all": best_obs_x_all, "best_obs_true_all": best_obs_true_all,
        "best_obs_regret_all": best_obs_regret_all, "log_best_obs_regret_all": log_best_obs_regret_all,
        "seen_y": seen_y, "candidates": candidates, "simple_regret_all": simple_regret_all,
        "log_simple_regret_all": log_simple_regret_all, "best_simple_true": best_simple_true,
        "budget": 0.0, "budget_all": [],
    }


def _trial_result(state, trial_idx, seed, t0, t1):
    return {
        "trial": trial_idx,
        "seed": seed,
        "time_seconds": t1 - t0,
        "best_y_all": state["best_y_all"],
        "best_obs_x_all": state["best_obs_x_all"],
        "best_obs_true_all": state["best_obs_true_all"],
        "best_obs_regret_all": state["best_obs_regret_all"],
        "log_best_obs_regret_all": state["log_best_obs_regret_all"],
        "simple_regret_all": state["simple_regret_all"],
        "log_simple_regret_all": state["log_simple_regret_all"],
        "candidates": state["candidates"],
        "seen_y": state["seen_y"],
        "budget_all": state["budget_all"],
    }


def run_random_2d(prob, iterations, num_trials, verbose, initial_random_samples=0, seed_base=0):
    """Random search: model size uniform over {0, 1}, tokens uniform over [0, 1]
    (as run_random in test_w_baselines_hpo.py draws the hpo_fd_model and
    hpo_fd_step fidelities)."""
    baselines = _baselines()
    (m_lo, m_hi), (s_lo, s_hi) = (prob._bounds[i] for i in prob.fidelity_inds)
    out = []
    for trial_idx in range(num_trials):
        seed = trial_idx + seed_base
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        t0 = time.time()
        state = _init_state(prob, initial_random_samples, rng)
        while state["budget"] < iterations:
            config = baselines._sample_config_random(rng)
            m = float(rng.integers(m_lo, m_hi + 1))
            s = float(rng.uniform(s_lo, s_hi))
            x = _x_with_fidelity(config, m, s)
            y = prob(torch.tensor([x], dtype=baselines._DTYPE)).item()
            _baseline_step(prob, x, y, state)
            if verbose:
                print(f"  budget={state['budget']:.2f}/{iterations}  model={MODEL_NAMES[int(m)]} "
                      f"tokens={s:.3f}  y={y:.4f}  best={state['best_value']:.4f}")
        t1 = time.time()
        print(f"Trial {trial_idx + 1}/{num_trials} done in {t1 - t0:.1f}s — best={state['best_value']:.3g}")
        print("  Fidelity breakdown: " + fidelity_breakdown(prob, state["candidates"][initial_random_samples:]))
        out.append(_trial_result(state, trial_idx, seed, t0, t1))
    return out


BOHB_ETA = 2
BOHB_MIN_BUDGET = 1.0 / 32  # eta^-(n_rungs - 1): exactly one Hyperband rung per ladder point


def bohb_rung_budgets(n_rungs):
    """SMAC budgets of the Hyperband rungs, cheapest first."""
    assert abs(BOHB_MIN_BUDGET - BOHB_ETA ** -(n_rungs - 1)) < 1e-12, (
        f"BOHB_MIN_BUDGET must be eta^-(n_rungs - 1) for a {n_rungs}-point ladder"
    )
    return [BOHB_MIN_BUDGET * BOHB_ETA**k for k in range(n_rungs)]


def bohb_fidelity_for_budget(budget, ladder):
    """(model size, tokens) for a SMAC budget: rung k -> k-th cheapest ladder point."""
    rungs = bohb_rung_budgets(len(ladder))
    k = int(np.argmin([abs(math.log(budget) - math.log(rb)) for rb in rungs]))
    return ladder[k]


def run_bohb_2d(prob, iterations, num_trials, verbose, initial_random_samples=0, seed_base=0):
    """SMAC3 BOHB over a fixed, cost-ordered (model size, tokens) ladder.

    The token fidelity is continuous, but Hyperband needs a finite set of rungs, so
    BOHB keeps the quantized ladder prob.fidelity_ladder(): both model sizes at
    tokens 0.112, 0.336 and 1.0. Hyperband with min_budget = 1/32, max_budget = 1,
    eta = 2 produces the six rungs 1/32, 1/16, ..., 1. Rung k (cheapest first) is
    evaluated at the k-th cheapest ladder point; the SMAC budget is only a
    scheduling device and the recorded budget is prob.cost of that point.
    """
    baselines = _baselines()
    try:
        from smac import MultiFidelityFacade, Scenario
        from smac.runhistory.dataclasses import TrialValue
        from ConfigSpace import ConfigurationSpace
        from ConfigSpace import Float as CSFloat, Integer as CSInteger
    except ImportError:
        raise ImportError("SMAC3 not installed. Run: pip install smac")

    ladder = prob.fidelity_ladder().tolist()
    bohb_rung_budgets(len(ladder))  # fail early if the ladder and budgets disagree

    out = []
    for trial_idx in range(num_trials):
        seed = trial_idx + seed_base
        torch.manual_seed(seed)
        cs = ConfigurationSpace(seed=seed)
        cs.add(
            [
                CSFloat("lr", (0.0, 1.0)),
                CSInteger("batch", (2, 4)),
                CSInteger("lora_rank", (2, 5)),
                CSInteger("lora_alpha", (2, 5)),
                CSFloat("lora_dropout", (0.0, 1.0)),
                CSInteger("lora_layers", (1, 30)),
                CSInteger("lora_target", (0, 3)),
            ]
        )
        scenario = Scenario(
            configspace=cs,
            n_trials=100000,  # large; we stop by budget
            seed=seed,
            min_budget=BOHB_MIN_BUDGET,
            max_budget=1.0,
            name=f"bohb2d_trial_{seed}",
        )
        smac = MultiFidelityFacade(
            scenario=scenario,
            target_function=lambda config, seed=0, budget=1.0: 0.0,  # unused with ask/tell
            intensifier=MultiFidelityFacade.get_intensifier(scenario, eta=BOHB_ETA),
            overwrite=True,
        )

        t0 = time.time()
        state = _init_state(prob, initial_random_samples, np.random.default_rng(seed))
        while state["budget"] < iterations:
            trial_info = smac.ask()
            m, s = bohb_fidelity_for_budget(trial_info.budget, ladder)
            x = _x_with_fidelity(dict(trial_info.config), m, s)
            y = prob(torch.tensor([x], dtype=baselines._DTYPE)).item()
            smac.tell(trial_info, TrialValue(cost=-y, time=0.01))  # SMAC minimizes
            _baseline_step(prob, x, y, state)
            if verbose:
                print(f"  budget={state['budget']:.2f}/{iterations}  smac_budget={trial_info.budget:.4f} "
                      f"model={MODEL_NAMES[int(m)]} tokens={s:.3f}  y={y:.4f}  best={state['best_value']:.4f}")
        t1 = time.time()
        print(f"Trial {trial_idx + 1}/{num_trials} done in {t1 - t0:.1f}s — best={state['best_value']:.3g}")
        print("  Fidelity breakdown: " + fidelity_breakdown(prob, state["candidates"][initial_random_samples:]))
        out.append(_trial_result(state, trial_idx, seed, t0, t1))
    return out


# ── entry point ──────────────────────────────────────────────────────────────


def main(args):
    method = args.method or args.acq_fn
    is_baseline = args.method is not None
    print("hpo problem type:", PROBLEM_NAME)
    print("method:", method)
    print("number of iterations (budget):", args.iterations)
    print("initial random samples:", args.initial_random_samples)
    print("trials:", args.trials)

    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    dev_info = twbm.device_info(dev)
    print("device:", dev_info["device"], "|", dev_info["gpu_name"])
    dtype = torch.float32 if dev in ("mps", "cpu") else torch.double
    torch.set_default_dtype(dtype)

    noise_kwargs = {} if args.noise_std is None else {"noise_std": args.noise_std}
    prob = HPOMultiFidelity2D(negate=False, **noise_kwargs)
    noise_std = prob.noise_std
    print("noise std:", noise_std)
    ladder = prob.fidelity_ladder()
    fid_bounds = {name: list(map(float, prob._bounds[i]))
                  for name, i in zip(("model_size", "tokens"), prob.fidelity_inds)}
    print("fidelity: model size in {4B, 8B} (discrete), tokens in "
          f"[{fid_bounds['tokens'][0]:g}, {fid_bounds['tokens'][1]:g}] (continuous)")
    corners = torch.tensor([[m, t] for m in fid_bounds["model_size"] for t in fid_bounds["tokens"]],
                           dtype=torch.double)
    print("cost at the fidelity corners:", ", ".join(
        f"{MODEL_NAMES[int(m)]}/{t:g}={c:.4f}" for (m, t), c in zip(
            corners.tolist(),
            prob.cost(torch.cat([torch.zeros(len(corners), 7, dtype=torch.double), corners], 1)).tolist(),
        )
    ))
    if method == "bohb":
        print("bohb ladder (cheapest first):", ", ".join(
            f"{l} cost={c:.3f}" for l, c in zip(
                ladder_labels(prob),
                prob.cost(torch.cat([torch.zeros(len(ladder), 7, dtype=torch.double), ladder], 1)).tolist(),
            )
        ))

    seed_base = 0 if args.seed_offset is None else args.seed_offset
    if is_baseline:
        # baselines run on the CPU problem, as test_w_baselines_hpo.py does
        runner = {"random": run_random_2d, "bohb": run_bohb_2d}[method]
        trials = runner(prob, args.iterations, args.trials, args.verbose,
                        initial_random_samples=args.initial_random_samples, seed_base=seed_base)
    else:
        prob.to(device=dev, dtype=dtype)
        trials = run_bo(prob, args, dev, dtype, dev_info)

    results = {
        "problem": PROBLEM_NAME,
        **({"method": method} if is_baseline else {"acq_fn": method}),
        "iterations": args.iterations,
        "initial_random_samples": args.initial_random_samples,
        "noise_std": noise_std,
        "num_trials": args.trials,
        **({} if is_baseline else dev_info),
        "emulator_versions": emulator_version.emulator_versions_for(prob),
        "fidelity_type": "model_discrete_tokens_continuous",
        "fidelity_bounds": fid_bounds,
        **({"bohb_ladder": ladder.tolist()} if method == "bohb" else {}),
        "trials": trials,
    }
    cost_tag = ""
    if not is_baseline:
        results["cost_scale"] = args.cost_scale
        cost_tag = f"_cost{args.cost_scale:g}"
        if args.acq_fn == "ucb" and args.ucb_beta is not None:
            results["ucb_beta"] = args.ucb_beta
    beta_tag = f"_beta{args.ucb_beta:g}" if (not is_baseline and args.acq_fn == "ucb" and args.ucb_beta is not None) else ""
    info_tag = f"_{args.info}" if args.info else ""
    seed_tag = "" if args.seed_offset is None else f"_seed{args.seed_offset}"

    folder = args.results_folder or f"hpo{args.folder_prefix}"
    results_dir = REPO_ROOT / "results" / folder
    results_dir.mkdir(parents=True, exist_ok=True)
    output_file = results_dir / (
        f"{PROBLEM_NAME}_{method}_{args.trials}trials_{args.iterations}iterations"
        f"{cost_tag}{beta_tag}{info_tag}{seed_tag}_results.json"
    )
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {output_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="BO and baselines on the 2-D fidelity HPO problem (hpo_fd_2d)")
    parser.add_argument("--problem", choices=[PROBLEM_NAME], default=PROBLEM_NAME,
                        help="fixed; accepted so dispatchers can pass it uniformly")
    parser.add_argument("--acq_fn", default="ei", choices=BO_ACQ_FNS,
                        help="BO acquisition function (ignored when --method is given). Default: ei")
    parser.add_argument("--method", default=None, choices=BASELINES,
                        help="run a non-BO baseline instead of BO")
    parser.add_argument("--cost_scale", type=float, default=0.01,
                        help="acquisition-side cost is 1 + cost_scale * prob.cost(x); larger favours cheap fidelities")
    parser.add_argument("--iterations", type=int, default=100, help="budget in units of a full-fidelity evaluation")
    parser.add_argument("--initial_random_samples", type=int, default=10)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed_offset", type=int, default=None,
                        help="seed of the first trial; writes a _seed<N> shard (see merge_seed_runs)")
    parser.add_argument("--noise_std", type=float, default=None, help="default: the problem class's _measured_std")
    parser.add_argument("--ucb_beta", type=float, default=None)
    parser.add_argument("--matern", action="store_true")
    parser.add_argument("--folder_prefix", default="", help="results go to results/hpo<prefix>")
    parser.add_argument("--results_folder", default=None, help="results subfolder, overrides --folder_prefix")
    parser.add_argument("--info", default="", help="extra tag for the output filename")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
