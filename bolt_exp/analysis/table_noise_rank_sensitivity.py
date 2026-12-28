"""Noise sensitivity of the method rankings on the PO and PCO problems.

For each problem and each noise level sigma_N, rank the methods by their mean
final score (default: log simple regret, averaged over trials) and report the
Spearman correlation between that ranking and the ranking at the baseline
sigma_N (default 0.001). A cell is "--" where that problem was not run at that
noise level.

Result folders are resolved per (problem, sigma_N) from `FOLDERS`, first match
wins, and a folder only counts if its JSONs record that `noise_std`.

Within a problem the method set is the one present at the baseline and at every
noise level that was run, with the same trials and iterations as the baseline
file, so every cell in a row ranks the same methods. Per-seed shards
(`*_seed<k>_results.json`) are ignored; merge them first with
`bolt_exp.analysis.merge_seed_runs`. Means that agree to 9 decimals are ranked
as ties: methods with the same hit pattern have equal means, and float round-off
would otherwise order them arbitrarily.

Usage:
    python -m bolt_exp.analysis.table_noise_rank_sensitivity
    python -m bolt_exp.analysis.table_noise_rank_sensitivity --problems pco16 po128 --sigmas 0.01 0.02
    python -m bolt_exp.analysis.table_noise_rank_sensitivity --problems pco16 --exclude '_prior$' \\
        --out tables/noise_rank_sensitivity_base.md
"""

import argparse
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from bolt_exp import REPO_ROOT, load_result, result_files

RESULTS = REPO_ROOT / "results"
TABLES = REPO_ROOT / "tables"

# Folder templates per problem family, tried in order.
FOLDERS = {
    "pco": ["ablations/noise_sensitivity/{problem}_std{sigma}", "{problem}"],
    "po": ["ablations/noise_sensitivity/po_init10_std{sigma}", "po"],
}

METRIC_LABELS = {
    "log_simple_regret_all": "log simple regret",
    "simple_regret_all": "simple regret",
    "log_best_obs_regret_all": "log best-observed regret",
    "best_obs_regret_all": "best-observed regret",
    "log_best_inference_regret_all": "log best inference regret",
    "best_inference_regret_all": "best inference regret",
}


# ── loading ───────────────────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def _load(path: Path) -> dict:
    return load_result(path)


def _family(problem: str) -> str:
    family = re.match(r"[a-z]+", problem).group(0)
    if family not in FOLDERS:
        raise SystemExit(f"{problem}: no folder templates for family '{family}'; add it to FOLDERS")
    return family


def _method_files(folder: Path, problem: str) -> dict[str, Path]:
    """Merged result file per method: the one with the most trials, then iterations."""
    pattern = re.compile(
        rf"^{re.escape(problem)}_(?P<method>.+)_(?P<trials>\d+)trials_(?P<iters>\d+)iterations_results\.json(?:\.gz)?$"
    )
    best: dict[str, tuple[tuple[int, int], Path]] = {}
    for path in result_files(f"{problem}_*_results.json", folder):
        m = pattern.match(path.name)
        if m is None:  # per-seed shard
            continue
        size = (int(m["trials"]), int(m["iters"]))
        if m["method"] not in best or size > best[m["method"]][0]:
            best[m["method"]] = (size, path)
    return {method: path for method, (_, path) in best.items()}


def find_runs(problem: str, sigma: str) -> tuple[Path, dict[str, Path]] | None:
    """Folder and method files holding `problem` at noise level `sigma`, if run."""
    for template in FOLDERS[_family(problem)]:
        folder = RESULTS / template.format(problem=problem, sigma=sigma)
        if not folder.is_dir():
            continue
        files = {}
        for method, path in _method_files(folder, problem).items():
            noise = _load(path).get("noise_std")
            if noise is not None and np.isclose(noise, float(sigma)):
                files[method] = path
        if files:
            return folder, files
    return None


def final_scores(path: Path, metric: str) -> np.ndarray | None:
    """Final value of `metric` in each trial, or None if the method lacks it."""
    values = [t[metric][-1] for t in _load(path)["trials"] if t.get(metric)]
    return np.asarray(values) if values else None


def run_shape(path: Path) -> tuple[int, int]:
    data = _load(path)
    return len(data["trials"]), data["iterations"]


# ── table ─────────────────────────────────────────────────────────────────────

def problem_row(problem: str, baseline: str, sigmas: list[str], metric: str,
                exclude: re.Pattern | None) -> dict:
    base = find_runs(problem, baseline)
    if base is None:
        raise SystemExit(f"{problem}: no results at the baseline sigma_N={baseline}")
    runs = {s: find_runs(problem, s) for s in sigmas}
    available = [s for s in sigmas if runs[s] is not None]
    if not available:
        print(f"warning: {problem} was not run at any of sigma_N = {', '.join(sigmas)}")

    base_folder, base_files = base
    methods = []
    for method, path in sorted(base_files.items()):
        if exclude is not None and exclude.search(method):
            continue
        if final_scores(path, metric) is None:
            continue
        shape = run_shape(path)
        if all(method in runs[s][1] and run_shape(runs[s][1][method]) == shape
               and final_scores(runs[s][1][method], metric) is not None for s in available):
            methods.append(method)
    if available and len(methods) < 3:
        raise SystemExit(f"{problem}: only {len(methods)} methods shared across noise levels")

    def means(files: dict[str, Path]) -> np.ndarray:
        return np.round([final_scores(files[m], metric).mean() for m in methods], 9)

    base_means = means(base_files)
    cells = {}
    for s in sigmas:
        if runs[s] is None:
            cells[s] = None
            continue
        rho, p = spearmanr(base_means, means(runs[s][1]))
        cells[s] = {"rho": float(rho), "p": float(p), "folder": runs[s][0]}

    shapes = sorted({run_shape(base_files[m]) for m in methods})
    return {"problem": problem, "methods": methods, "cells": cells,
            "base_folder": base_folder, "shapes": shapes}


def _family_breaks(rows: list[dict]) -> list[bool]:
    """True for each row that starts a new problem family (after the first row)."""
    families = [_family(r["problem"]) for r in rows]
    return [i > 0 and families[i] != families[i - 1] for i in range(len(rows))]


def to_latex(rows: list[dict], sigmas: list[str], caption: str, label: str) -> str:
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{lr{'c' * len(sigmas)}}}",
        r"\toprule",
        r"\textbf{Problem} & \textbf{Methods} & "
        + " & ".join(rf"$\sigma_N = {s}$" for s in sigmas) + r" \\",
        r"\midrule",
    ]
    for row, new_family in zip(rows, _family_breaks(rows)):
        if new_family:
            lines.append(r"\midrule")
        cells = [f"${row['cells'][s]['rho']:.2f}$" if row["cells"][s] else "--" for s in sigmas]
        lines.append(f"{row['problem'].upper()} & {len(row['methods'])} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def _rel_folder(folder: Path) -> str:
    try:
        return str(folder.relative_to(REPO_ROOT))
    except ValueError:
        return str(folder)


def to_markdown(rows: list[dict], sigmas: list[str], baseline: str, metric: str,
                exclude: str | None, tex: str) -> str:
    metric_label = METRIC_LABELS.get(metric, metric)
    lines = [
        "# Noise sensitivity of method rankings",
        "",
        "Generated by `bolt_exp.analysis.table_noise_rank_sensitivity`; do not edit by hand.",
        "",
        f"Spearman rank correlation between the method ranking at each σ_N and the ranking at "
        f"σ_N = {baseline}. Methods are ranked by mean final {metric_label} (`{metric}`) over trials; "
        f"equal means are ties. `–` = not run."
        + (f" Methods matching `{exclude}` are excluded." if exclude else ""),
        "",
        "| Problem | Methods | " + " | ".join(f"σ_N = {s}" for s in sigmas) + " |",
        "|---|---|" + "---|" * len(sigmas),
    ]
    for row in rows:
        cells = [f"{row['cells'][s]['rho']:.2f}" if row["cells"][s] else "–" for s in sigmas]
        lines.append(f"| {row['problem'].upper()} | {len(row['methods'])} | " + " | ".join(cells) + " |")

    lines += ["", "## p-values", "",
              "| Problem | " + " | ".join(f"σ_N = {s}" for s in sigmas) + " |",
              "|---|" + "---|" * len(sigmas)]
    for row in rows:
        cells = [f"{row['cells'][s]['p']:.3f}" if row["cells"][s] else "–" for s in sigmas]
        lines.append(f"| {row['problem'].upper()} | " + " | ".join(cells) + " |")

    lines += ["", "## Provenance", ""]
    for row in rows:
        shapes = ", ".join(f"{t} trials × {i} iterations" for t, i in row["shapes"])
        folders = ", ".join(
            f"σ_N = {s}: `{_rel_folder(row['cells'][s]['folder'])}`"
            for s in sigmas if row["cells"][s]
        )
        lines.append(
            f"- **{row['problem'].upper()}** ({shapes}): "
            f"baseline `{_rel_folder(row['base_folder'])}`; {folders}"
        )
        lines.append(f"  - methods: {', '.join(row['methods'])}")

    lines += ["", "## LaTeX", "", "```latex", tex, "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", nargs="+",
                        default=["pco16", "pco32", "pco64", "po128", "po256"])
    parser.add_argument("--sigmas", nargs="+", default=["0.005", "0.01", "0.02"],
                        help="noise levels to compare against the baseline, as written in the folder names")
    parser.add_argument("--baseline", default="0.001", help="reference noise level")
    parser.add_argument("--metric", default="log_simple_regret_all",
                        help="per-trial trajectory key; its final value is averaged over trials")
    parser.add_argument("--exclude", default=None,
                        help="regex; methods whose name matches are dropped (e.g. '_prior$')")
    parser.add_argument("--caption", default=None, help="override the LaTeX caption")
    parser.add_argument("--label", default="tab:noise_rank_sensitivity")
    parser.add_argument("--out", type=Path, default=TABLES / "noise_rank_sensitivity.md")
    args = parser.parse_args()

    exclude = re.compile(args.exclude) if args.exclude else None
    rows = [problem_row(p, args.baseline, args.sigmas, args.metric, exclude) for p in args.problems]

    metric_label = METRIC_LABELS.get(args.metric, args.metric.replace("_", r"\_"))
    caption = args.caption or (
        rf"Spearman rank correlation between the method ranking at each $\sigma_N$ and the ranking "
        rf"at $\sigma_N = {args.baseline}$, with methods ranked by mean final {metric_label}. "
        r"``--'' marks settings that were not run."
    )
    tex = to_latex(rows, args.sigmas, caption, args.label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_markdown(rows, args.sigmas, args.baseline, args.metric, args.exclude, tex))
    print(tex)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
