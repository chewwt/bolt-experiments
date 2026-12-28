"""Plot fidelity value distributions from multi-fidelity HPO result JSONs.

For discrete fidelity (hpo_fd_model): stacked bar of proportion per fidelity
level, split by iteration window.

For continuous fidelity (hpo_fd_step): scatter of queried fidelity values vs
query progress (%) across trials, one subplot per method.

Fidelity is assumed to be the last column of each candidate vector.

For the 2-D fidelity problem (hpo_fd_2d): the last two columns are (model size,
token fidelity) and the files get a "grid" type with their own suffixed figures;
the discrete and continuous figures are unchanged.
  * current files (token fidelity continuous in [0, 1]): `_grid_tokens_bars`
    (default), joint model/token shares in five query-progress windows;
    `_grid_tokens_scatter`, tokens vs query progress with one row of panels per
    model size; and `_grid_tokens_hist`, the distribution of tokens per method
    split by model size. Pass `--grid-view all|scatter|hist` for the other views.
  * archived files written while the token fidelity was a level index in
    {0, 1, 2} (they carry a "fidelity_cells" key): `_grid_heatmap`, a 2x3 heatmap
    of query share per fidelity cell, and `_grid_bars`, a stacked bar of the six
    cells per window.

Usage:
    python -m bolt_exp.figures.plot_fidelity_proportions hpo_fd_step_*.json --config plot_configs/hpo_step_okabe_ito.yaml --out fid_step.png
    python -m bolt_exp.figures.plot_fidelity_proportions hpo_fd_model_*.json --config plot_configs/hpo_model_okabe_ito.yaml --out fid_model.png
    python -m bolt_exp.figures.plot_fidelity_proportions hpo_fd_*.json --out fid_all.png
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from bolt_exp import REPO_ROOT, dedupe_results, load_result


# ── config helpers ────────────────────────────────────────────────────────────

def _load_config(path: Path | None) -> tuple[list[str], dict]:
    """Return (order, color_map) from a YAML plot config."""
    if path is None:
        return [], {}
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    entries = raw.get("methods", raw) if isinstance(raw, dict) else raw
    order = [e["label"] for e in entries]
    color_map = {e["label"]: e["color"] for e in entries if "color" in e}
    return order, color_map


def _sort_records(records: list[dict], cfg_order: list[str]) -> list[dict]:
    """Reorder records to match config order; unlisted labels go at the end."""
    order_map = {lab: i for i, lab in enumerate(cfg_order)}
    return sorted(records, key=lambda r: order_map.get(r["label"], len(cfg_order)))


def _color_map(records: list[dict], cfg_colors: dict) -> dict:
    """Build the per-label color map, falling back to the default palette."""
    labels = [r["label"] for r in records]
    palette = sns.color_palette("deep", max(len(labels), 1))
    return {lab: cfg_colors.get(lab, palette[i % len(palette)]) for i, lab in enumerate(labels)}


# ── data helpers ──────────────────────────────────────────────────────────────

def _method_label(d: dict) -> str:
    acq = d.get("acq_fn", d.get("method", "unknown"))
    label = acq.upper()

    if acq.lower() == "ei":
        label = "LogEI"
    elif acq.lower() == "qnei":
        label = "LogNEI"
    elif acq.lower() == "qparego":
        label = "ParEGO"
    elif acq.lower() == "qnehvi":
        label = "NEHVI"
    elif acq.lower() == "mfmes":
        label = "MF-MES"
    elif acq.lower() == "mfgibbon":
        label = "MF-GIBBON"

    # add details
    if (
        acq.lower() == "ucb"
        and d.get("ucb_beta") is not None
        and d["ucb_beta"] != "null"
    ):
        label += f"(beta={d['ucb_beta']})"
    return label


def _load_fidelities(path: Path) -> tuple[str, str, list[np.ndarray]]:
    """Return (label, problem, list-of-per-trial fidelity arrays)."""
    d = load_result(path)
    label = _method_label(d)
    problem = d.get("problem", "unknown")
    per_trial = []
    for t in d["trials"]:
        cands = t.get("candidates", [])
        if cands:
            fids = np.array([c[-1] for c in cands], dtype=float)
            per_trial.append(fids)
    return label, problem, per_trial


def _load_fidelity_cells(path: Path) -> tuple[list[np.ndarray], bool]:
    """Per-trial (n, 2) arrays of (model size, token fidelity) for hpo_fd_2d results,
    and whether the token column is continuous normalized tokens in [0, 1] (current
    files) rather than a token-level index in {0, 1, 2} (archived discrete files,
    which carry a "fidelity_cells" key)."""
    d = load_result(path)
    per_trial = []
    for t in d["trials"]:
        cands = t.get("candidates", [])
        if cands:
            per_trial.append(np.array([c[-2:] for c in cands], dtype=float))
    continuous = "fidelity_cells" not in d
    return per_trial, continuous


def _infer_type(problem: str, fids_flat: np.ndarray) -> str:
    if "2d" in problem:
        return "grid"
    if "model" in problem:
        return "discrete"
    if "step" in problem:
        return "continuous"
    return "discrete" if len(np.unique(fids_flat)) <= 5 else "continuous"


# ── plot helpers ──────────────────────────────────────────────────────────────

_SCATTER_KEYWORDS = {"bohb", "hyperband"}


def _is_scatter(label: str) -> bool:
    return any(kw in label.lower() for kw in _SCATTER_KEYWORDS)


def _subplot_grid(n: int, subplot_kw: dict | None = None) -> tuple[plt.Figure, np.ndarray]:
    ncols = min(n, 4)
    nrows = math.ceil(n / ncols)
    # Small subplots on purpose: the grid is placed at about 0.9 of the text
    # width, so at this size the default 10pt text lands near 6.5pt in the paper.
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(1.9 * ncols, 1.75 * nrows),
        sharey=True,
        squeeze=False,
        **(subplot_kw or {}),
    )
    return fig, axes.flatten()


def _label_outer(axes: np.ndarray, n: int, xlabel: str, ylabel: str) -> None:
    """Axis labels on the outer subplots only: y on the first column, x on the
    lowest subplot of each column. At this subplot size a label on every
    subplot would take most of the width."""
    ncols = min(n, 4)
    for i, ax in enumerate(axes[:n]):
        ax.set_ylabel(ylabel if i % ncols == 0 else "")
        ax.set_xlabel(xlabel if i + ncols >= n else "")


# ── plot functions ────────────────────────────────────────────────────────────

def plot_discrete(records: list[dict], out: Path, cfg_order: list[str], cfg_colors: dict) -> None:
    """One subplot per method: stacked bars (proportion per fidelity level × window).
    Scatter methods (BOHB, HyperBand) show raw fidelity values vs query index instead."""
    records = _sort_records(records, cfg_order)
    all_fids = sorted({v for r in records for v in np.unique(r["fids_flat"])})
    color_map = _color_map(records, cfg_colors)
    _OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
    _HATCHES   = ["", "///", "...", "xxx", "\\\\\\", "+++", "ooo", "***"]
    bar_colors = _OKABE_ITO[: len(all_fids)]
    bar_hatches = _HATCHES[: len(all_fids)]

    n = len(records)
    n_windows = 5
    fig, axes = _subplot_grid(n)

    for ax, r in zip(axes, records):
        label = r["label"]
        color = color_map[label]

        if _is_scatter(label):
            # raw scatter: x normalised to 0–100 so axis matches other subplots
            rng = np.random.default_rng(0)
            for trial_fids in r["per_trial"]:
                nt = len(trial_fids)
                xs = np.arange(nt) * 100 / max(nt, 1)
                jitter = rng.uniform(-0.06, 0.06, size=nt)
                ax.scatter(xs, trial_fids + jitter, color=color, alpha=0.35, s=3, linewidths=0)
            ax.set_xlim(0, 100)
            ax.set_yticks(all_fids)
            ax.set_yticklabels([str(int(f)) for f in all_fids])
        else:
            # stacked bar: proportion at each fidelity per window, averaged over trials
            rows = []
            for trial_fids in r["per_trial"]:
                nt = len(trial_fids)
                window_ids = np.arange(nt) * n_windows // max(nt, 1)
                for w, f in zip(window_ids, trial_fids):
                    rows.append({"window": w, "fidelity": f})
            df = pd.DataFrame(rows)

            bottom = np.zeros(n_windows)
            for fid, bcolor, hatch in zip(all_fids, bar_colors, bar_hatches):
                props = [
                    (df[df["window"] == w]["fidelity"] == fid).mean() if (df["window"] == w).any() else 0.0
                    for w in range(n_windows)
                ]
                ax.bar(range(n_windows), props, bottom=bottom, color=bcolor,
                       hatch=hatch, edgecolor="white", label=f"fid={int(fid)}", width=0.7)
                bottom += np.array(props)
            # No "%" on the tick labels: the axis label carries the unit, and
            # five "80%"-style labels do not fit under a subplot this narrow.
            ax.set_xticks(range(n_windows))
            ax.set_xticklabels([str(w * 100 // n_windows) for w in range(n_windows)])
            ax.set_ylim(0, 1)

        ax.set_title(label)
    _label_outer(axes, n, "Query progress (%)", "Proportion of queries")

    # shared fidelity legend from bar plots (attach to figure)
    bar_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=c, hatch=h, edgecolor="white", label=f"fid={int(f)}")
        for f, c, h in zip(all_fids, bar_colors, bar_hatches)
    ]
    fig.legend(handles=bar_handles, loc="lower center", ncol=len(all_fids),
               bbox_to_anchor=(0.5, -0.04), frameon=False)

    for ax in axes[n:]:
        ax.set_visible(False)

    sns.despine()
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


def plot_continuous(records: list[dict], out: Path, cfg_order: list[str], cfg_colors: dict) -> None:
    """One subplot per method: scatter of raw fidelity values vs query progress (%)."""
    records = _sort_records(records, cfg_order)
    color_map = _color_map(records, cfg_colors)

    n = len(records)
    fig, axes = _subplot_grid(n)

    for ax, r in zip(axes, records):
        label = r["label"]
        color = color_map[label]

        for trial_fids in r["per_trial"]:
            nt = len(trial_fids)
            xs = np.arange(nt) * 100 / max(nt, 1)
            ax.scatter(xs, trial_fids, color=color, alpha=0.3, s=3, linewidths=0)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 25))

        ax.set_title(label)
        ax.set_ylim(-0.05, 1.05)
    _label_outer(axes, n, "Query progress (%)", "Fidelity")

    for ax in axes[n:]:
        ax.set_visible(False)

    sns.despine()
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


_CELL_MODEL = {0: "4B", 1: "8B"}


def _cell_labels(n_tokens: int) -> list[tuple[tuple[int, int], str]]:
    """((m, s), label) for every cell, model-major so the heatmap rows are models."""
    return [((m, s), f"{_CELL_MODEL[m]}/s{s}") for m in (0, 1) for s in range(n_tokens)]


def plot_grid_heatmap(records: list[dict], out: Path, cfg_order: list[str]) -> None:
    """One 2x3 heatmap per method: share of queries in each (model, token level) cell,
    averaged over trials. Rows are model size, columns token level."""
    records = _sort_records(records, cfg_order)
    n_tokens = max(int(r["cells_flat"][:, 1].max()) for r in records) + 1
    n = len(records)
    fig, axes = _subplot_grid(n)
    vmax = 0.0
    shares = []
    for r in records:
        share = np.zeros((2, n_tokens))
        for trial_cells in r["per_trial_cells"]:
            h = np.zeros((2, n_tokens))
            for m, s in trial_cells:
                h[int(round(m)), int(round(s))] += 1
            share += h / max(len(trial_cells), 1)
        share /= max(len(r["per_trial_cells"]), 1)
        shares.append(share)
        vmax = max(vmax, share.max())
    for ax, r, share in zip(axes, records, shares):
        im = ax.imshow(share, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for i in range(2):
            for j in range(n_tokens):
                ax.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center",
                        color="white" if share[i, j] > 0.6 * vmax else "black", fontsize=8)
        ax.set_xticks(range(n_tokens))
        ax.set_xticklabels([f"s{j}" for j in range(n_tokens)])
        ax.set_yticks([0, 1])
        ax.set_yticklabels([_CELL_MODEL[0], _CELL_MODEL[1]])
        ax.set_xlabel("Token level")
        ax.set_ylabel("Model size")
        ax.set_title(r["label"])
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.colorbar(im, ax=axes[:n].tolist(), fraction=0.02, pad=0.02, label="Share of queries")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


def plot_grid_bars(records: list[dict], out: Path, cfg_order: list[str], cfg_colors: dict) -> None:
    """One subplot per method: stacked bars of the six fidelity cells per query-progress
    window. Scatter methods (BOHB, ...) show the cost-ordered cell index vs query index."""
    records = _sort_records(records, cfg_order)
    color_map = _color_map(records, cfg_colors)
    n_tokens = max(int(r["cells_flat"][:, 1].max()) for r in records) + 1
    cells = _cell_labels(n_tokens)
    _OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
    _HATCHES = ["", "///", "...", "xxx", "\\\\\\", "+++", "ooo", "***"]
    cell_color = {c: _OKABE_ITO[i % len(_OKABE_ITO)] for i, (c, _) in enumerate(cells)}
    cell_hatch = {c: _HATCHES[i % len(_HATCHES)] for i, (c, _) in enumerate(cells)}

    n = len(records)
    n_windows = 5
    # not sharey: scatter panels index the six cells (0..5) while bar panels are 0..1
    ncols = min(n, 4)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.2 * nrows), squeeze=False)
    axes = axes.flatten()
    for ax, r in zip(axes, records):
        label = r["label"]
        if _is_scatter(label):
            rng = np.random.default_rng(0)
            ax.set_ylim(-0.5, len(cells) - 0.5)
            for trial_cells in r["per_trial_cells"]:
                nt = len(trial_cells)
                xs = np.arange(nt) * 100 / max(nt, 1)
                idx = np.array([[c for c, _ in cells].index((int(round(m)), int(round(s)))) for m, s in trial_cells])
                ax.scatter(xs, idx + rng.uniform(-0.06, 0.06, size=nt), color=color_map[label],
                           alpha=0.35, s=8, linewidths=0)
            ax.set_xlim(0, 100)
            ax.set_yticks(range(len(cells)))
            ax.set_yticklabels([lab for _, lab in cells])
            ax.set_ylabel("Fidelity cell")
        else:
            rows = []
            for trial_cells in r["per_trial_cells"]:
                nt = len(trial_cells)
                window_ids = np.arange(nt) * n_windows // max(nt, 1)
                for w, (m, s) in zip(window_ids, trial_cells):
                    rows.append({"window": w, "cell": (int(round(m)), int(round(s)))})
            df = pd.DataFrame(rows)
            bottom = np.zeros(n_windows)
            for c, lab in cells:
                props = [
                    (df[df["window"] == w]["cell"] == c).mean() if (df["window"] == w).any() else 0.0
                    for w in range(n_windows)
                ]
                ax.bar(range(n_windows), props, bottom=bottom, color=cell_color[c], hatch=cell_hatch[c],
                       edgecolor="white", label=lab, width=0.7)
                bottom += np.array(props)
            ax.set_xticks(range(n_windows))
            ax.set_xticklabels([f"{w * 100 // n_windows}%" for w in range(n_windows)])
            ax.set_ylim(0, 1)
        ax.set_xlabel("Query progress (%)")
        if not _is_scatter(label):
            ax.set_ylabel("Proportion of queries")
        ax.set_title(label)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=cell_color[c], hatch=cell_hatch[c], edgecolor="white", label=lab)
        for c, lab in cells
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(cells), bbox_to_anchor=(0.5, -0.04), frameon=False)
    for ax in axes[n:]:
        ax.set_visible(False)
    sns.despine()
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


_MODEL_COLORS = {0: "#E69F00", 1: "#56B4E9"}  # Match the first two fid_model bar colours.


def _model_share(trial_cells: np.ndarray, m: int) -> float:
    return float(np.mean(np.round(trial_cells[:, 0]) == m)) if len(trial_cells) else 0.0


def plot_grid_tokens_bars(records: list[dict], out: Path, cfg_order: list[str]) -> None:
    """Joint model/token shares, normalized per trial and progress window.

    Includes all recorded queries, as in the existing fidelity plots. Each
    model occupies one contiguous stack; four shades encode token quartiles.
    """
    records = _sort_records(records, cfg_order)
    fig, axes = _subplot_grid(len(records))
    edges = np.linspace(0, 1, 5)
    # Anchor the highest-token bin at the original Okabe-Ito colour;
    # lower bins are progressively less saturated white blends.
    colors = {m: sns.blend_palette(["#ffffff", color], n_colors=5)[1:]
              for m, color in _MODEL_COLORS.items()}
    centers = np.arange(10, 100, 20)
    for ax, r in zip(axes, records):
        counts = np.zeros((5, 2, 4))
        contributors = np.zeros(5)
        for cells in r["per_trial_cells"]:
            windows = np.arange(len(cells)) * 5 // max(len(cells), 1)
            for w in range(5):
                selected = cells[windows == w]
                if not len(selected):
                    continue
                contributors[w] += 1
                for m in (0, 1):
                    tokens = selected[np.round(selected[:, 0]) == m, 1]
                    counts[w, m] += np.histogram(np.clip(tokens, 0, 1), edges)[0] / len(selected)
        shares = counts / np.maximum(contributors[:, None, None], 1)
        bottom = np.zeros(5)
        for m in (0, 1):
            for b in range(4):
                height = shares[:, m, b]
                ax.bar(centers, height, width=15, bottom=bottom,
                       color=colors[m][b], edgecolor="white", linewidth=0.4)
                bottom += height
        ax.set_title(r["label"])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        ax.set_xticks(centers, [str(i) for i in range(0, 100, 20)])
        ax.set_yticks(np.linspace(0, 1, 5), ["0%", "25%", "50%", "75%", "100%"])
    _label_outer(axes, len(records), "Query progress (%)", "Proportion of queries")
    for ax in axes[len(records):]:
        ax.set_visible(False)
    # Matplotlib fills multi-column legends column-first: interleave models.
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[m][b],
                            label=f"{_CELL_MODEL[m]} · {edges[b]:g}–{edges[b + 1]:g}")
               for b in range(4) for m in (0, 1)]
    fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(.5, 0),
               frameon=False)
    sns.despine()
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_grid_tokens_scatter(records: list[dict], out: Path, cfg_order: list[str], cfg_colors: dict) -> None:
    """Continuous token fidelity per model size: one column per method, one row per
    model size, each panel the queried tokens vs query progress over all trials.
    The panel title gives the share of that method's queries at that model size
    (mean over trials)."""
    records = _sort_records(records, cfg_order)
    color_map = _color_map(records, cfg_colors)
    n = len(records)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.0), sharex=True, sharey=True, squeeze=False)
    for j, r in enumerate(records):
        label = r["label"]
        for i, m in enumerate((0, 1)):
            ax = axes[i, j]
            for trial_cells in r["per_trial_cells"]:
                nt = len(trial_cells)
                xs = np.arange(nt) * 100 / max(nt, 1)
                mask = np.round(trial_cells[:, 0]) == m
                ax.scatter(xs[mask], trial_cells[mask, 1], color=color_map[label], alpha=0.3, s=6, linewidths=0)
            share = np.mean([_model_share(tc, m) for tc in r["per_trial_cells"]])
            ax.set_title(f"{label}\n{_CELL_MODEL[m]}: {share:.0%} of queries" if i == 0
                         else f"{_CELL_MODEL[m]}: {share:.0%} of queries", fontsize=9)
            ax.set_xlim(0, 100)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xticks(range(0, 101, 25))
            ax.set_xticklabels([f"{x}%" for x in range(0, 101, 25)], fontsize=8)
            if i == 1:
                ax.set_xlabel("Query progress (%)")
            if j == 0:
                ax.set_ylabel(f"{_CELL_MODEL[m]}\nTraining tokens (normalized)")
    sns.despine()
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


def plot_grid_tokens_hist(records: list[dict], out: Path, cfg_order: list[str], n_bins: int = 20) -> None:
    """Continuous token fidelity per model size: one panel per method, histogram of
    the queried tokens stacked by model size. Bar heights are shares of the
    method's queries, averaged over trials, so each panel sums to 1."""
    records = _sort_records(records, cfg_order)
    n = len(records)
    fig, axes = _subplot_grid(n)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers, width = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
    for ax, r in zip(axes, records):
        shares = {m: np.zeros(n_bins) for m in (0, 1)}
        for trial_cells in r["per_trial_cells"]:
            for m in (0, 1):
                tok = trial_cells[np.round(trial_cells[:, 0]) == m, 1]
                shares[m] += np.histogram(np.clip(tok, 0.0, 1.0), bins=edges)[0] / max(len(trial_cells), 1)
        n_trials = max(len(r["per_trial_cells"]), 1)
        bottom = np.zeros(n_bins)
        for m in (0, 1):
            h = shares[m] / n_trials
            ax.bar(centers, h, width=width * 0.92, bottom=bottom, color=_MODEL_COLORS[m],
                   edgecolor="white", linewidth=0.3)
            bottom += h
        frac_4b = shares[0].sum() / n_trials
        ax.set_title(f"{r['label']}  (4B {frac_4b:.0%} / 8B {1 - frac_4b:.0%})", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Training tokens (normalized)")
    for ax in axes[::min(n, 4)]:
        ax.set_ylabel("Share of queries")
    for ax in axes[n:]:
        ax.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=_MODEL_COLORS[m], edgecolor="white", label=_CELL_MODEL[m])
               for m in (0, 1)]
    fig.legend(handles=handles, title="Model size", loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.12), frameon=False)
    sns.despine()
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "fidelity_proportions.png")
    parser.add_argument("--config", type=Path, default=None,
                        help="YAML plot config (colors, linestyles) — same format as plot_results.py")
    parser.add_argument(
        "--type",
        choices=["discrete", "continuous", "grid", "auto"],
        default="auto",
        help="Fidelity type (default: auto-detect from problem name / values); "
             "grid = 2-D fidelity (hpo_fd_2d), last two candidate columns",
    )
    parser.add_argument("--grid-view", choices=["all", "scatter", "hist", "bars"], default="bars",
                        help="Figure to generate for continuous-token 2-D fidelity runs "
                             "(default: bars; use all|scatter|hist for other views)")
    args = parser.parse_args()

    cfg_order, cfg_colors = _load_config(args.config)

    records = []
    for path in dedupe_results(args.files):
        label, problem, per_trial = _load_fidelities(path)
        if not per_trial:
            print(f"  Skipping {path.name}: no candidates found")
            continue
        fids_flat = np.concatenate(per_trial)
        ftype = args.type if args.type != "auto" else _infer_type(problem, fids_flat)
        rec = {"label": label, "problem": problem, "per_trial": per_trial, "fids_flat": fids_flat, "type": ftype}
        if ftype == "grid":
            rec["per_trial_cells"], rec["tokens_continuous"] = _load_fidelity_cells(path)
            rec["cells_flat"] = np.concatenate(rec["per_trial_cells"])
        records.append(rec)
        print(f"  {path.name}: label={label}, problem={problem}, type={ftype}, "
              f"n_queries={len(fids_flat)}, n_queries_hf={sum(f == 1 for f in fids_flat)}")

    if not records:
        print("No valid result files found.")
        return

    disc = [r for r in records if r["type"] == "discrete"]
    cont = [r for r in records if r["type"] == "continuous"]
    grid = [r for r in records if r["type"] == "grid"]

    # 2-D fidelity files always get their own figures (suffixed), so passing them
    # alongside discrete/continuous files leaves those outputs exactly as before
    if grid:
        stem, suffix, parent = args.out.stem, args.out.suffix, args.out.parent
        # current files have a continuous token fidelity; archived ones a level index
        grid_cont = [r for r in grid if r["tokens_continuous"]]
        grid_disc = [r for r in grid if not r["tokens_continuous"]]
        if grid_cont and grid_disc:
            print("  note: mixing continuous-token and archived discrete-level hpo_fd_2d files; "
                  "they are plotted in separate figures")
        if grid_cont:
            if args.grid_view in ("all", "scatter"):
                plot_grid_tokens_scatter(grid_cont, parent / f"{stem}_grid_tokens_scatter{suffix}",
                                         cfg_order, cfg_colors)
            if args.grid_view in ("all", "hist"):
                plot_grid_tokens_hist(grid_cont, parent / f"{stem}_grid_tokens_hist{suffix}", cfg_order)
            if args.grid_view in ("all", "bars"):
                plot_grid_tokens_bars(grid_cont, parent / f"{stem}_grid_tokens_bars{suffix}", cfg_order)
        if grid_disc:
            plot_grid_heatmap(grid_disc, parent / f"{stem}_grid_heatmap{suffix}", cfg_order)
            plot_grid_bars(grid_disc, parent / f"{stem}_grid_bars{suffix}", cfg_order, cfg_colors)
    if not disc and not cont:
        return

    if disc and cont:
        stem, suffix, parent = args.out.stem, args.out.suffix, args.out.parent
        plot_discrete(disc, parent / f"{stem}_discrete{suffix}", cfg_order, cfg_colors)
        plot_continuous(cont, parent / f"{stem}_continuous{suffix}", cfg_order, cfg_colors)
    elif disc:
        plot_discrete(disc, args.out, cfg_order, cfg_colors)
    else:
        plot_continuous(cont, args.out, cfg_order, cfg_colors)


if __name__ == "__main__":
    main()
