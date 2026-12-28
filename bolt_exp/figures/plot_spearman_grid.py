"""A grid of real-vs-emulated Spearman curves across problem families.

plot_real_vs_emulated.py draws a Spearman panel per problem family, each in
its own file. This script draws the same curves in a single figure, stacked
by default or arranged left to right with --ncols 2,
so the document embeds one graphic with one caption.

Everything but the layout is shared with plot_real_vs_emulated.py: the panels
are built from that module's loading, normalisation and ranking helpers, so a
row here is the same curve as that family's standalone `_spearman` figure.

Usage:
    python -m bolt_exp.figures.plot_spearman_grid \
        --panel plot_configs/hpo_real_vs_emulated.yaml:plot_configs/hpo_okabe_ito.yaml:HPO \
        --panel plot_configs/dm_real_vs_emulated.yaml:plot_configs/dm_okabe_ito.yaml:DMO \
        --out pics/emulator/real_vs_emulated_normalized_regret_rank.pdf

The figure is saved as `<out stem>_spearman_grid<suffix>`.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import seaborn as sns
import yaml

from bolt_exp.figures.plot_real_vs_emulated import (
    load_regret_frame,
    mean_rank_matrix,
    rank_frame,
    rho_per_step,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", action="append", required=True, metavar="SPEC",
                        help="One panel of the grid, as "
                             "METHODS_CONFIG:STYLE_CONFIG[:PANEL_TITLE]. Repeat "
                             "for each panel in row-major order. PANEL_TITLE defaults "
                             "to the methods config's `title` up to its first "
                             "colon (so \"HPO: real vs emulated\" -> \"HPO\").")
    parser.add_argument("--out", type=Path, required=True,
                        help="Output path; \"_spearman_grid\" is appended to the stem.")
    parser.add_argument("--shared-scale", action="store_true",
                        help="Pass through to the per-family normalisation (see "
                             "plot_real_vs_emulated.py --shared-scale). Ranks are "
                             "invariant to it, so this only affects the printed bounds.")
    parser.add_argument("--row-height", type=float, default=0.42, metavar="FRAC",
                        help="Height of each subplot as a fraction of the style "
                             "config's figsize height (default: 0.42). "
                             "Ignored with --figsize.")
    parser.add_argument("--figsize", type=float, nargs=2, default=None, metavar=("W", "H"),
                        help="Size of the whole figure in inches. Overrides the size "
                             "derived from the first panel's style config and --row-height.")
    parser.add_argument("--ncols", type=int, default=1,
                        help="Number of panel columns (default: 1; use 2 for side by side).")
    parser.add_argument("--shared-legend", action="store_true",
                        help="Draw one legend above the panels for the whole figure, "
                             "instead of one inside each panel. Curves are then "
                             "coloured by label across panels, so a label keeps one "
                             "colour everywhere.")
    parser.add_argument("--legend-ncol", type=int, default=4,
                        help="Number of columns in the --shared-legend legend (default: 4).")
    parser.add_argument("--title", default=None,
                        help="Figure-level title. Default: no suptitle.")
    args = parser.parse_args()
    if args.ncols < 1:
        parser.error("--ncols must be at least 1")
    return args


def _parse_panel(spec: str) -> tuple[Path, Path, str | None]:
    parts = spec.split(":")
    if len(parts) == 2:
        methods, style, panel_title = *parts, None
    elif len(parts) == 3:
        methods, style, panel_title = parts
    else:
        raise ValueError(
            f"--panel {spec!r} should be METHODS_CONFIG:STYLE_CONFIG[:PANEL_TITLE]"
        )
    return Path(methods), Path(style), panel_title


def _short(source_label: str) -> str:
    """Panel-legend form of a source label: "Emulated (DMO-Het)" -> "DMO-Het".

    The full labels are sized for a standalone figure. Here the panel is one
    column of a grid and its title already says the comparison is against the
    emulator, so the wrapper is redundant — and at this width it is what makes
    the legend wide enough to overlap the curves.
    """
    stripped = source_label.removeprefix("Emulated").strip()
    if stripped.startswith("(") and stripped.endswith(")"):
        stripped = stripped[1:-1].strip()
    return stripped or source_label


def _merged_labels(per_panel: list[list[str]]) -> list[str]:
    """Union of the panels' legend labels, keeping each panel's own order.

    A label new to the union goes just before the next label of its panel that
    is already there, so entries that take the same slot in different panels
    (HPO's scaling law, DMO's mixing law) end up adjacent.
    """
    merged: list[str] = []
    for labels in per_panel:
        for i, label in enumerate(labels):
            if label in merged:
                continue
            following = next((later for later in labels[i + 1:] if later in merged), None)
            merged.insert(merged.index(following) if following else len(merged), label)
    return merged


def _panel_curves(methods_path: Path, shared_scale: bool):
    """Per-emulator (label, steps, rho) curves for one problem family."""
    with methods_path.open() as f:
        methods_config = yaml.safe_load(f)

    sources = tuple(methods_config["sources"].keys())
    source_labels = methods_config.get(
        "source_labels", {name: name.title() for name in sources}
    )
    methods = [entry["label"] for entry in methods_config["methods"]]

    df = load_regret_frame(methods_config, shared_scale)
    rank_df = rank_frame(df, sources)

    steps = np.sort(rank_df["step"].unique())
    real_mean = mean_rank_matrix(rank_df, "real", steps, methods)

    curves = []
    for source in (s for s in sources if s != "real"):
        rho = rho_per_step(real_mean, mean_rank_matrix(rank_df, source, steps, methods))
        curves.append((source_labels[source], steps, rho))
        print(f"Spearman rho ({source_labels[source]} vs real) at iteration "
              f"{steps[-1]}: {rho[-1]:.3f}")
    if not curves:
        raise ValueError(f"{methods_path} has no non-real source to compare against.")

    default_title = str(methods_config.get("title", methods_path.stem)).split(":")[0].strip()
    return curves, methods_config["n_iterations"], default_title


def main() -> None:
    args = parse_args()
    panels = [_parse_panel(spec) for spec in args.panel]

    sns.set_theme(style="white", context="paper", font_scale=1.8)

    # Unless --figsize is given, the panel size comes from the first panel's
    # style config, with plot_real_vs_emulated.py's plot_grid width formula at
    # one column. Rows are shorter than a results panel: a rho curve spans a
    # fixed [-1, 1] and needs less height than the regret panels, and stacking
    # full-height rows would make the figure very tall. Only the first panel's
    # style config is read; the others' style paths are ignored.
    with panels[0][1].open() as f:
        style_config = yaml.safe_load(f)
    panel_w, panel_h = style_config["figsize"]
    label_fontsize = style_config.get("label_fontsize", plt.rcParams["axes.labelsize"])
    # Optional figure-wide colors keyed by the shortened legend labels.
    color_overrides = style_config.get("spearman_colors", {})
    label_overrides = style_config.get("spearman_labels", {})

    def legend_label(label):
        short = _short(label)
        return label_overrides.get(short, short)

    n_cols = min(args.ncols, len(panels))
    n_rows = (len(panels) + n_cols - 1) // n_cols
    if args.figsize:
        figsize = tuple(args.figsize)
    else:
        figsize = ((panel_w * 0.45 + 0.5) * n_cols, panel_h * args.row_height * n_rows)
    # constrained_layout (rather than tight_layout) because it measures the
    # supylabel's own bbox when placing it, so it sits right against the tick
    # labels instead of leaving a gap sized by a guessed rect margin.
    fig, axes = plt.subplots(
        n_rows, n_cols, squeeze=False,
        figsize=figsize,
        layout="constrained",
    )

    panel_data = [_panel_curves(methods_path, args.shared_scale) for methods_path, _, _ in panels]

    # With one legend for the whole figure, a label must mean the same colour in
    # every panel, so colours go by label over the union of the panels' labels
    # rather than by position within each panel.
    shared_colors = None
    if args.shared_legend:
        labels = _merged_labels(
            [[legend_label(label) for label, _, _ in curves] for curves, _, _ in panel_data]
        )
        shared_colors = dict(zip(labels, sns.color_palette(n_colors=len(labels))))
        shared_colors.update({label: color_overrides[label] for label in labels
                              if label in color_overrides})

    for i, ((_methods_path, _style_path, panel_title), (curves, n_iterations, default_title)) in enumerate(
        zip(panels, panel_data)
    ):
        r, c = divmod(i, n_cols)
        ax = axes[r][c]
        palette = sns.color_palette(n_colors=len(curves))
        for color, (label, steps, rho) in zip(palette, curves):
            short = legend_label(label)
            ax.plot(steps, rho, color=shared_colors[short] if shared_colors else color_overrides.get(short, color),
                    linewidth=2, label=short)
        # Each family compares against a different set of emulators, so by
        # default the legend belongs to the panel rather than the figure. A
        # panel with a single emulator needs none at all: its title already
        # names the only comparison drawn, and at this panel width a legend box
        # would sit on top of the curve.
        if len(curves) > 1 and not args.shared_legend:
            ax.legend(frameon=False, fontsize="x-small", loc="lower right",
                      handlelength=1.4, borderaxespad=0.2, labelspacing=0.2)
        ax.set_xlim(0, n_iterations)
        # Titles and axis labels use the same size as plot_grid's, since the
        # two figures sit side by side in the paper.
        ax.set_title(panel_title or default_title, fontsize=label_fontsize)
        ax.set_xlabel("BO Iteration" if i + n_cols >= len(panels) else "", fontsize=label_fontsize)
        # Smaller ticks than the axis labels, matching plot_grid: stacked
        # panels sit close together and full-size tick text would collide
        # across the seam between rows.
        ax.tick_params(labelsize="x-small")

    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    if shared_colors:
        handles = [Line2D([0], [0], color=color, linewidth=2) for color in shared_colors.values()]
        # "outside" makes constrained layout reserve a strip above the panels.
        fig.legend(handles, list(shared_colors), loc="outside upper center",
                   ncol=args.legend_ncol, frameon=False,
                   fontsize=style_config.get("legend_fontsize", "small"),
                   handlelength=1.4, columnspacing=1.2,
                   borderpad=style_config.get("legend_borderpad", plt.rcParams["legend.borderpad"]))

    # One shared y-label instead of one per panel: every row plots the same
    # quantity, and repeating "Spearman's rho" on each row wastes the width
    # this figure doesn't have at panel-grid scale.
    y_label = fig.supylabel("Spearman's rho", fontsize=label_fontsize)

    # Small, tight pads: stacked panels should sit close together.
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03)
    if args.title:
        fig.suptitle(args.title, y=1.06)

    if style_config.get("center_ylabel_on_axes", False):
        # Center on the plotting area rather than the figure, which also
        # includes the shared legend and x-axis labels. Freeze the measured
        # layout so saving cannot move the axes away from this midpoint.
        fig.canvas.draw()
        boxes = [ax.get_position() for ax in axes.flat if ax.get_visible()]
        y_label.set_y((min(box.y0 for box in boxes) + max(box.y1 for box in boxes)) / 2)
        fig.set_layout_engine(None)

    out_path = args.out.with_name(args.out.stem + "_spearman_grid" + args.out.suffix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
