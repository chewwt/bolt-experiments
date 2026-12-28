"""Does the emulator's model class change the BO method ranking? (family ablation, part 2)

Reads the emulator-family sweeps (`results/ablations/emu_families/{hpo,dm}_emu_<family>/`), the MLP
emulator's own sweep (`results/hpo`, `results/dm`; its 200-iteration runs are
truncated to the first 50, which are identical to a 50-iteration run) and the
real LLM-in-the-loop runs (`results/real/hpo_real`, `results/real/dm_real`), and reports,
per task:

  * normalised regret at the final iteration, per method and source (the
    plot_real_vs_emulated convention: 0 = best value any method found within
    the window, 1 = worst, bounds per source);
  * the per-step Spearman rho between each source's mean method ranking and
    (a) the MLP emulator's and (b) the real runs', summarised over iterations
    1..N as mean / median / fraction of steps with rho > 0, plus pairwise method
    agreement at the final step. Random orderings of 4 methods give E[rho] = 0 and
    pairwise agreement 0.5.

Agreement with the MLP uses all seeds shared by the emulated sources (10). Agreement
with real is seed-matched to the real runs' 5 seeds, as plot_real_vs_emulated does.

Per-seed shards are merged first (`bolt_exp.analysis.merge_seed_runs`) into the
canonical 10-trial file each source expects. Writes
`results/ablations/emu_families/analysis/<task>_*.{csv,md}` (plus `overview.md`), `tables/emu_families_overview.tex`, and
`plot_configs/<task>_emu_families.yaml`, which `plot_real_vs_emulated` can draw
one panel per source from:

    python -m bolt_exp.figures.plot_real_vs_emulated \
        --methods-config plot_configs/hpo_emu_families.yaml \
        --style-config plot_configs/hpo_okabe_ito.yaml \
        --out pics/emu_families/hpo_emu_families.pdf --combined

Usage:
    python -m bolt_exp.analysis.analyse_emulator_families [--tasks hpo,dm] [--no_merge] [--overview-only]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bolt_exp import REPO_ROOT
from bolt_exp.figures.plot_real_vs_emulated import (
    _load,
    mean_rank_matrix,
    rank_frame,
    rho_per_step,
)

ITERATIONS = 50
LATE_STEPS = 20  # late-window ranking agreement (steps N-19..N)

FAMILIES = {
    "hpo": ["gp_matern52", "krr_laplacian", "gbt", "scaling_law", "ridge_quad"],
    "dm": ["gp_matern52", "krr_laplacian", "gbt", "mixing_law", "ridge_quad"],
}

RES = REPO_ROOT / "results"
OUT = RES / "ablations" / "emu_families" / "analysis"
TABLES = REPO_ROOT / "tables"
PLOT_CONFIGS = REPO_ROOT / "plot_configs"

FAMILY_LABELS = {
    "gp_matern52": "GP (Matérn-5/2, ARD)",
    "krr_laplacian": "Kernel ridge (Laplacian)",
    "gbt": "Gradient boosting",
    "scaling_law": "Scaling law",
    "mixing_law": "Mixing law",
    "ridge_quad": "Ridge (quadratic)",
}

# label -> (real_file, mlp_file, emu_file_template)
METHODS = {
    "hpo": [
        ("RANDOM", "hpo_real_random_5trials_50iterations_results.json",
         "hpo_random_10trials_200iterations_results.json", "hpo_random_10trials_{it}iterations_results.json"),
        ("TS", "hpo_real_ts_5trials_50iterations_results.json",
         "hpo_ts_10trials_200iterations_results.json", "hpo_ts_10trials_{it}iterations_results.json"),
        ("LogNEI", "hpo_real_lognei_5trials_50iterations_results.json",
         "hpo_qnei_10trials_200iterations_results.json", "hpo_qnei_10trials_{it}iterations_results.json"),
        ("TPE", "hpo_real_tpe_5trials_50iterations_results.json",
         "hpo_tpe_10trials_200iterations_results.json", "hpo_tpe_10trials_{it}iterations_results.json"),
    ],
    "dm": [
        ("RANDOM", "dm_real_random_5trials_50iterations_results.json",
         "dm_curriculum_random_10trials_200iterations_results.json",
         "dm_curriculum_random_10trials_{it}iterations_results.json"),
        ("TS", "dm_real_ts_5trials_50iterations_results.json",
         "dm_curriculum_ts_10trials_200iterations_results.json",
         "dm_curriculum_ts_10trials_{it}iterations_results.json"),
        ("LogNEI", "dm_real_lognei_5trials_50iterations_results.json",
         "dm_curriculum_qnei_10trials_200iterations_results.json",
         "dm_curriculum_qnei_10trials_{it}iterations_results.json"),
        ("UCB(beta=2.0)", "dm_real_ucb2_5trials_50iterations_results.json",
         "dm_curriculum_ucb_beta2.0_10trials_200iterations_results.json",
         "dm_curriculum_ucb_beta2.0_10trials_{it}iterations_results.json"),
    ],
}
REAL_REL = {"hpo": "results/real/hpo_real", "dm": "results/real/dm_real"}
MLP_REL = {"hpo": "results/hpo", "dm": "results/dm"}


def results_dir(task: str, family: str) -> Path:
    return RES / "ablations" / "emu_families" / f"{task}_emu_{family}"


def _md(df):
    """Markdown table without the optional `tabulate` dependency."""
    df = df.reset_index()
    cells = [[str(c) for c in df.columns]] + [["" if pd.isna(v) else str(v) for v in row] for row in df.itertuples(index=False)]
    w = [max(len(r[i]) for r in cells) for i in range(len(cells[0]))]
    fmt = lambda r: "| " + " | ".join(c.ljust(w[i]) for i, c in enumerate(r)) + " |"
    return "\n".join([fmt(cells[0]), "|" + "|".join("-" * (x + 2) for x in w) + "|"] + [fmt(r) for r in cells[1:]])


def merge_shards(task, families):
    for fam in families:
        d = results_dir(task, fam)
        if not d.exists() or not any(d.glob("*_seed*_results.json")):
            continue
        subprocess.run([sys.executable, "-m", "bolt_exp.analysis.merge_seed_runs", str(d)],
                       check=True, stdout=subprocess.DEVNULL)


# Multi-line subtitles for narrow columns in the regret / mean-rank grids.
FAMILY_GRID_LABELS = {
    "real": "Real",
    "mlp": "Emulated\nMLP",
    "gp_matern52": "Emulated\nGP (Matérn-5/2,\nARD)",
    "krr_laplacian": "Emulated\nKernel ridge\n(Laplacian)",
    "gbt": "Emulated\nGradient boosting",
    "scaling_law": "Emulated\nScaling law",
    "mixing_law": "Emulated\nMixing law",
    "ridge_quad": "Emulated\nRidge (quadratic)",
}


def methods_config(task, families):
    """A plot_real_vs_emulated methods config with one source per emulator."""
    sources = {"real": REAL_REL[task], "mlp": MLP_REL[task]}
    labels = {"real": "Real", "mlp": "Emulated (MLP)"}
    for fam in families:
        sources[fam] = f"results/ablations/emu_families/{task}_emu_{fam}"
        labels[fam] = f"Emulated ({FAMILY_LABELS[fam]})"
    methods = []
    for label, real_f, mlp_f, emu_f in METHODS[task]:
        files = {"real": real_f, "mlp": mlp_f}
        files.update({fam: emu_f.format(it=ITERATIONS) for fam in families})
        methods.append({"label": label, "files": files})
    return {
        "title": f"{task.upper()}: emulator model families",
        "n_iterations": ITERATIONS,
        "source_labels": labels,
        "grid_source_labels": {s: FAMILY_GRID_LABELS[s] for s in sources},
        "sources": sources,
        "methods": methods,
    }


def _resolve_source(src: str) -> Path:
    p = Path(src)
    return p if p.is_absolute() else REPO_ROOT / p


def load_frame(cfg, seeds=None):
    """plot_real_vs_emulated.load_regret_frame without the forced restriction to
    real's seeds: ``seeds`` None keeps every seed each source has. Normalisation
    is per source, as there."""
    n_it = cfg["n_iterations"]
    rows = []
    for entry in cfg["methods"]:
        for source, filename in entry["files"].items():
            path = _resolve_source(cfg["sources"][source]) / filename
            if not path.exists() and not path.with_name(path.name + ".gz").exists():
                print(f"  missing {path}; dropping {entry['label']} ({source})")
                continue
            for r in _load(path, entry["label"], source, n_it):
                r["source"] = source
                r["method_base"] = entry["label"]
                rows.append(r)
    df = pd.DataFrame(rows)
    if seeds is not None:
        df = df[df["seed"].isin(seeds)]
    bounds = df.groupby("source")["value"].agg(y_max="max", y_min="min")
    df = df.merge(bounds, left_on="source", right_index=True)
    df["value"] = (df["y_max"] - df["value"]) / (df["y_max"] - df["y_min"])
    return df.drop(columns=["y_max", "y_min"]).reset_index(drop=True)


def agreement(ranks, sources, methods, steps, ref):
    """Per-step rho of each source's mean ranking against ``ref``'s."""
    ref_m = mean_rank_matrix(ranks, ref, steps, methods)
    out = {}
    for s in sources:
        if s == ref:
            continue
        m = mean_rank_matrix(ranks, s, steps, methods)
        rho = rho_per_step(ref_m, m)[1:]  # skip step 0: identical initial designs
        final_ref, final_s = ref_m[-1], m[-1]
        pairs = [(i, j) for i in range(len(methods)) for j in range(i + 1, len(methods))]
        agree = np.mean([np.sign(final_ref[i] - final_ref[j]) == np.sign(final_s[i] - final_s[j])
                         for i, j in pairs])
        out[s] = dict(mean_rho=np.nanmean(rho), median_rho=np.nanmedian(rho),
                      frac_pos=np.mean(rho[~np.isnan(rho)] > 0), pairwise_final=agree)
    return pd.DataFrame(out).T


def analyse(task, families, merge=True):
    families = [f for f in families if results_dir(task, f).exists()]
    if not families:
        print(f"[{task}] no emulator-family results yet")
        return
    if merge:
        merge_shards(task, families)
    cfg = methods_config(task, families)
    OUT.mkdir(parents=True, exist_ok=True)
    PLOT_CONFIGS.mkdir(parents=True, exist_ok=True)
    with open(PLOT_CONFIGS / f"{task}_emu_families.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    methods = [m["label"] for m in cfg["methods"]]
    steps = list(range(cfg["n_iterations"] + 1))

    # (a) emulators vs the MLP emulator, all shared seeds
    emu_cfg = {
        **cfg,
        "sources": {k: v for k, v in cfg["sources"].items() if k != "real"},
        "methods": [
            {"label": m["label"], "files": {k: v for k, v in m["files"].items() if k != "real"}}
            for m in cfg["methods"]
        ],
    }
    df_emu = load_frame(emu_cfg)
    emu_sources = [s for s in emu_cfg["sources"] if s in set(df_emu["source"])]
    ranks_emu = rank_frame(df_emu, emu_sources)
    vs_mlp = agreement(ranks_emu, emu_sources, methods, steps, ref="mlp")

    # (b) every source vs real, seed-matched to real's seeds
    df_all = load_frame(cfg)
    real_seeds = sorted(set(df_all.loc[df_all["source"] == "real", "seed"]))
    df_real = load_frame(cfg, seeds=real_seeds)
    all_sources = [s for s in cfg["sources"] if s in set(df_real["source"])]
    ranks_all = rank_frame(df_real, all_sources)
    vs_real = agreement(ranks_all, all_sources, methods, steps, ref="real")
    # same, over the last LATE_STEPS iterations only: the step-averaged rho is dominated by
    # the early iterations where the mean ranking is still settling (agreement() drops the
    # first step of the window, hence the extra leading step)
    late = list(range(cfg["n_iterations"] - LATE_STEPS, cfg["n_iterations"] + 1))
    vs_real_late = agreement(ranks_all, all_sources, methods, late, ref="real")
    vs_mlp_late = agreement(ranks_emu, emu_sources, methods, late, ref="mlp")

    # (c) final normalised regret per method and source (all seeds, per-source bounds)
    final = (df_all[df_all["step"] == cfg["n_iterations"]]
             .groupby(["source", "method_base"])["value"].agg(["mean"]).reset_index())
    final_tbl = final.pivot(index="method_base", columns="source", values="mean").reindex(methods)
    final_tbl = final_tbl[[s for s in cfg["sources"] if s in final_tbl.columns]]

    lab = {**cfg["source_labels"]}
    md = [
        f"# {task.upper()}: BO method ranking across emulator model families", "",
        f"{cfg['n_iterations']} iterations, 10 initial points, methods {methods}. MLP = existing "
        f"sweep truncated to {cfg['n_iterations']} iterations. Normalised regret per source "
        "(0 = best found by any method within the window). Random ordering of 4 methods: "
        "E[rho] = 0, pairwise agreement 0.5.", "",
        "## Final normalised regret (mean over seeds, lower is better)", "",
        final_tbl.rename(columns=lab).round(3).pipe(_md), "",
        "## Method-ranking agreement with the MLP emulator (all 10 seeds, steps 1..N)", "",
        vs_mlp.rename(index=lab).round(3).pipe(_md), "",
        f"## Method-ranking agreement with the real runs (seeds {real_seeds})", "",
        vs_real.rename(index=lab).round(3).pipe(_md), "",
        f"## Method-ranking agreement with the real runs, last {LATE_STEPS} steps "
        f"({late[1]}..{late[-1]}; seeds {real_seeds})", "",
        vs_real_late.rename(index=lab).round(3).pipe(_md), "",
        f"## Method-ranking agreement with the MLP emulator, last {LATE_STEPS} steps ({late[1]}..{late[-1]})", "",
        vs_mlp_late.rename(index=lab).round(3).pipe(_md), "",
    ]
    (OUT / f"{task}_summary.md").write_text("\n".join(md))
    final_tbl.to_csv(OUT / f"{task}_final_regret.csv")
    vs_mlp.to_csv(OUT / f"{task}_agreement_vs_mlp.csv")
    vs_real.to_csv(OUT / f"{task}_agreement_vs_real.csv")
    vs_real_late.to_csv(OUT / f"{task}_agreement_vs_real_last{LATE_STEPS}.csv")
    vs_mlp_late.to_csv(OUT / f"{task}_agreement_vs_mlp_last{LATE_STEPS}.csv")
    print("\n".join(md))
    print(f"wrote {OUT}/{task}_*.{{md,csv}} and {PLOT_CONFIGS}/{task}_emu_families.yaml")


def write_overview():
    """Combine saved mean rank correlations against real runs for both tasks."""
    columns = {}
    for task, label in (("hpo", "HPO–8B"), ("dm", "DMO–4B")):
        for suffix, start in (("", 1), (f"_last{LATE_STEPS}", ITERATIONS - LATE_STEPS + 1)):
            path = OUT / f"{task}_agreement_vs_real{suffix}.csv"
            if not path.exists():
                print(f"Overview skipped: missing {path}")
                return
            series = pd.read_csv(path, index_col=0)["mean_rho"]
            series = series.rename(index={"scaling_law": "scaling_mixing_law",
                                          "mixing_law": "scaling_mixing_law"})
            columns[f"{label}: iterations {start}–{ITERATIONS}"] = series
    labels = {
        "mlp": "MLP (ours)",
        "gp_matern52": "GP (Matérn-5/2, ARD)",
        "krr_laplacian": "Kernel ridge (Laplacian)",
        "gbt": "Gradient boosting trees",
        "scaling_mixing_law": "Scaling / mixing law",
        "ridge_quad": "Ridge (quadratic)",
    }
    table = pd.DataFrame(columns).reindex(labels).rename(index=labels)
    table.index.name = "Emulator"
    caption = (
        "Agreement between BBO method rankings on emulators and real evaluations. "
        "Entries are Spearman correlations averaged over the indicated iterations, "
        "using method rankings averaged over the five matched seeds. Higher is better. "
        "The scaling / mixing law row uses the scaling law for HPO and the mixing law "
        "for DMO."
    )
    formatted = table.map(lambda v: f"{v:.3f}" if pd.notna(v) else "--")
    (OUT / "overview.md").write_text(
        "# Emulator model family transferability\n\n" + caption + "\n\n" + _md(formatted) + "\n"
    )
    tex = [
        "% Generated by bolt_exp.analysis.analyse_emulator_families; requires booktabs and graphicx.",
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{" + caption + "}", r"\label{tab:emulator-family-transfer}",
        r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Emulator & \multicolumn{2}{c}{HPO--8B} & \multicolumn{2}{c}{DMO--4B} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        f" & Iter. 1--{ITERATIONS} & Iter. {ITERATIONS - LATE_STEPS + 1}--{ITERATIONS}"
        f" & Iter. 1--{ITERATIONS} & Iter. {ITERATIONS - LATE_STEPS + 1}--{ITERATIONS}" + r" \\",
        r"\midrule",
    ]
    for label, row in formatted.iterrows():
        tex_label = label.replace("Matérn", r"Mat\'ern")
        tex.append(tex_label + " & " + " & ".join(row) + r" \\")
    tex.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}", ""])
    tex_text = "\n".join(tex)
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "emu_families_overview.tex").write_text(tex_text)
    print(f"wrote {OUT}/overview.md and {TABLES}/emu_families_overview.tex")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="hpo,dm")
    ap.add_argument("--no_merge", action="store_true", help="skip merging per-seed shards")
    ap.add_argument("--overview-only", action="store_true",
                    help="write the combined Markdown/LaTeX overview from existing agreement CSVs")
    args = ap.parse_args()
    if args.overview_only:
        write_overview()
        return
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        analyse(task, FAMILIES[task], merge=not args.no_merge)
    write_overview()


if __name__ == "__main__":
    main()
