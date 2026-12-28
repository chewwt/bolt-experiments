"""Plot cost-scale comparison as a 1×N grid: one subplot per method.

Each subplot shows all cost_scale variants (solid/dashed/dotted) for that method.

Optional config keys (besides `methods`, `ymin`, `ymax`):
  font_scale   seaborn font scale for titles, axis labels, ticks and legend
               (default 1.5). The grid is wide, so it is shrunk a lot on the
               page; raise this to keep the text readable.
  save_legend  true to drop the per-panel legends and save one shared legend as
               {stem}_legend{suffix}: colour already identifies the method (the
               panel title), so the legend only has to map linestyle to cost
               scale. Needs every method to use the same linestyle per cost
               scale; otherwise the per-panel legends are kept.

Usage:
    python -m bolt_exp.figures.plot_cost_scale_grid \
        $(ls results/ablations/cost_sensitivity/hpo_fd_step_costsens/hpo_fd_step_*_50iterations*cost*.json*) \
        --config plot_configs/hpo_step_cost_scale_okabe_ito.yaml \
        --out hpo_step_cost_simple_grid.png \
        --metric log_simple_regret_all --budget --cost-scale-label
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
import seaborn as sns
import yaml

from bolt_exp import dedupe_results
from bolt_exp.plot_results import (
    load_results,
    normalize_regret,
    NORMALIZED_METRIC,
    YLABEL_MAP,
)


def _parse_args():
    p = argparse.ArgumentParser(description="1×N cost-scale grid plot")
    p.add_argument("files", nargs="+", help="Result JSON files")
    p.add_argument("--config", required=True, metavar="YAML")
    p.add_argument("--out", default=None, help="Output image path")
    p.add_argument("--metric", default=None)
    p.add_argument("--budget", action="store_true", default=False)
    p.add_argument("--wall-clock", action="store_true", default=False)
    p.add_argument("--bo-iter", action="store_true", default=False)
    p.add_argument("--cost-scale-label", action="store_true", default=False)
    p.add_argument("--xmax", type=float, default=None)
    p.add_argument("--ymin", type=float, default=None)
    p.add_argument("--ymax", type=float, default=None)
    p.add_argument(
        "--sharey", action=argparse.BooleanOptionalAction, default=True,
        help="Share the y-axis across subplots (default: on)",
    )
    p.add_argument("--subplot-width", type=float, default=4.0)
    p.add_argument("--height", type=float, default=4.0)
    return p.parse_args()


def _strip_cost_scale(label: str) -> str:
    return re.sub(r"\(cost_scale=[^)]+\)", "", label).strip()


def _cost_scale(label: str) -> str | None:
    m = re.search(r"\(cost_scale=([^)]+)\)", label)
    return m.group(1) if m else None


def _shared_linestyles(order: list[str], linestyles: dict) -> dict | None:
    """cost scale -> linestyle, if it is the same for every method; else None."""
    shared: dict = {}
    for label in order:
        scale = _cost_scale(label)
        if scale is None:
            return None
        style = linestyles.get(label, "solid")
        style = tuple(style) if isinstance(style, list) else style
        if shared.setdefault(scale, style) != style:
            return None
    return shared


def _save_shared_legend(shared: dict, out: Path) -> None:
    """One-row legend mapping linestyle to cost scale, in a neutral colour."""
    handles = [
        Line2D([0], [0], color="#333333", linewidth=2,
               linestyle=(0, style) if isinstance(style, tuple) else style)
        for style in shared.values()
    ]
    labels = [f"cost scale = {scale}" for scale in shared]
    fig = plt.figure(figsize=(2.6 * len(labels), 0.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.legend(handles, labels, loc="center", ncol=len(labels), frameon=True,
              handlelength=2.2, columnspacing=1.4, handletextpad=0.5,
              edgecolor="0.7", framealpha=0.9)
    legend_out = out.with_name(out.stem + "_legend" + out.suffix)
    fig.savefig(legend_out, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved legend to {legend_out}")


def main():
    args = _parse_args()

    with open(args.config) as f:
        cfg_raw = yaml.safe_load(f) or {}
    cfg_entries = cfg_raw.get("methods", []) if isinstance(cfg_raw, dict) else cfg_raw
    cfg_ymin = cfg_raw.get("ymin") if isinstance(cfg_raw, dict) else None
    cfg_ymax = cfg_raw.get("ymax") if isinstance(cfg_raw, dict) else None
    font_scale = cfg_raw.get("font_scale", 1.5) if isinstance(cfg_raw, dict) else 1.5
    save_legend = cfg_raw.get("save_legend", False) if isinstance(cfg_raw, dict) else False

    cfg_colors = {e["label"]: e["color"] for e in cfg_entries if "color" in e}
    cfg_linestyles = {e["label"]: e.get("linestyle", "solid") for e in cfg_entries}
    cfg_order = [e["label"] for e in cfg_entries]

    dfs, metrics = [], []
    bounds: list[tuple[float, float]] = []
    for f in dedupe_results(args.files):
        path = Path(f)
        if not path.exists() and not path.with_name(path.name + ".gz").exists():
            print(f"Warning: {f} not found, skipping")
            continue
        try:
            df, metric = load_results(
                path,
                metric=args.metric,
                by_iter=args.bo_iter,
                use_budget=args.budget,
                use_wall_clock=args.wall_clock,
                show_cost_scale=args.cost_scale_label,
                bounds_out=bounds,
            )
        except KeyError as e:
            print(f"Warning: skipping {f} — {e}")
            continue
        dfs.append(df)
        metrics.append(metric)

    if not dfs:
        print("No data loaded.")
        return

    metric = max(set(metrics), key=metrics.count)
    df_all = pd.concat(dfs, ignore_index=True)
    if metric == NORMALIZED_METRIC:
        # pooled over every loaded file: all methods, cost scales and seeds
        df_all = normalize_regret(df_all, bounds)
    df_all = df_all[df_all["method"].isin(cfg_order)]

    # unique base methods in config order
    seen: set[str] = set()
    base_methods: list[str] = []
    for label in cfg_order:
        base = _strip_cost_scale(label)
        if base not in seen:
            seen.add(base)
            base_methods.append(base)

    n_methods = len(base_methods)
    sns.set_theme(style="white", context="paper", font_scale=font_scale)

    # One legend for the whole grid when linestyle means the same in every panel.
    shared = _shared_linestyles(cfg_order, cfg_linestyles) if save_legend and args.out else None
    if save_legend and args.out and shared is None:
        print("Warning: linestyle per cost scale differs across methods; keeping per-panel legends")

    fig, axes = plt.subplots(
        1, n_methods,
        figsize=(args.subplot_width * n_methods, args.height),
        sharey=args.sharey,
    )
    if n_methods == 1:
        axes = [axes]

    ylabel = YLABEL_MAP.get(metric, metric)
    ymin = args.ymin if args.ymin is not None else cfg_ymin
    ymax = args.ymax if args.ymax is not None else cfg_ymax

    for i, (ax, base) in enumerate(zip(axes, base_methods)):
        sub_labels = [lbl for lbl in cfg_order if _strip_cost_scale(lbl) == base]
        sub_df = df_all[df_all["method"].isin(sub_labels)]

        if sub_df.empty:
            ax.set_visible(False)
            continue

        for lbl in sub_labels:
            lbl_df = sub_df[sub_df["method"] == lbl]
            if lbl_df.empty:
                continue
            short = re.sub(r"^[^(]+", "", lbl)  # "(cost_scale=X)"
            color = cfg_colors.get(lbl, "#333333")
            linestyle = cfg_linestyles.get(lbl, "solid")
            sns.lineplot(
                data=lbl_df,
                x="step",
                y="value",
                color=color,
                linestyle=linestyle,
                errorbar="ci",
                err_kws={"alpha": 0.15},
                linewidth=2,
                label=None if shared else short,
                legend=False if shared else "auto",
                ax=ax,
            )

        xmin_val = sub_df["step"].min()
        xmax_val = args.xmax if args.xmax is not None else sub_df["step"].max()
        ax.set_xlim(left=xmin_val, right=xmax_val)
        if ymin is not None or ymax is not None:
            ax.set_ylim(bottom=ymin, top=ymax)

        ax.set_title(base)
        if args.wall_clock:
            xlabel = "Wall clock time (s)"
        elif args.budget:
            xlabel = "Cumulative budget"
        elif args.bo_iter:
            xlabel = "BO Iteration"
        else:
            xlabel = "Number of observations"
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel if (i == 0 or not args.sharey) else "")

        if not shared:
            sns.move_legend(ax, "best", title="cost_scale", framealpha=0.9, edgecolor="0.7")

    plt.tight_layout(pad=0.5)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=150, bbox_inches="tight", pad_inches=0.08)
        print(f"Saved to {args.out}")
        if shared:
            _save_shared_legend(shared, Path(args.out))
    else:
        plt.show()


if __name__ == "__main__":
    main()
