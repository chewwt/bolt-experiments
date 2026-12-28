#!/bin/bash
set -e

cd "$(dirname "$0")/.."

# usage: bash scripts/plot_figs.sh [--rank] [targets] [folder_prefix]
#   --rank         also generate companion *_rank.pdf mean-rank figures (off by default)
#   targets        comma-separated functions below to run (default: every family),
#                  either a whole family (hpo, hpo_mf, dm, po, pco, emulator,
#                  mlhgp) or one subset (e.g. hpo_flops, dm_inf_inst, pco_tracks)
#                  e.g. bash scripts/plot_figs.sh emulator    bash scripts/plot_figs.sh dm,pco_inf_inst
#                  hpo_mf_2d: joint model-size and token-fidelity HPO results
#                  emu_families: emulator-family regret, ranks, and agreement with real runs
#                  noise_sensitivity: PCO and selected PO noise-level comparisons
#   folder_prefix  defaults to "pics"; output goes under ${PICS}/<figure family>/
#   PO_DIMS        env var, PO prompt dimensions to render (default "128 256 512 768")
PLOT_RANK=false
POS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --rank)
            PLOT_RANK=true
            ;;
        *)
            POS+=("$1")
            ;;
    esac
    shift
done

TARGETS="${POS[0]:-hpo,hpo_mf,dm,po,pco,emulator,mlhgp}"
PICS="${POS[1]:-pics}"

RANK_ARGS=()
RANK_BATCH_ARGS=()
if [[ "$PLOT_RANK" == true ]]; then
    RANK_ARGS=(--mean-rank)
    RANK_BATCH_ARGS=(--mean-rank --rank-within-q)
fi

# One directory per figure family; filenames are unchanged, so a figure keeps a
# unique name if the tree is ever flattened again.
HPO_DIR="$PICS/hpo"                   # single-fidelity HPO
HPO_MF_DIR="$PICS/hpo_mf"             # multi-fidelity HPO (step / model fidelity)
HPO_MF_2D_DIR="$PICS/hpo_mf_2d"       # joint model-size and token fidelity
DM_DIR="$PICS/dm"                     # data mixture
PO_DIR="$PICS/po"                     # prompt optimization
PCO_DIR="$PICS/pco"                   # parallelism configuration
PCO_TRACKS_DIR="$PICS/pco_tracks"     # comparisons within information-access tracks
EMU_DIR="$PICS/emulator"              # emulator validation (real vs emulated)
EMU_FAMILIES_DIR="$PICS/emu_families" # emulator-family ranking agreement
LAND_DIR="$PICS/landscape"            # emulator landscape slices
MLHGP_DIR="$PICS/mlhgp"               # MLHGP noise model learning
NOISE_DIR="$PICS/noise_sensitivity"   # PCO and selected PO noise sensitivity

# metrics
# log_simple_regret_all          base metric
# log_best_inference_regret_all  based on posterior
# log_best_obs_regret_all        best obs with no oracle
# log_inference_regret_all       best posterior with no oracle
SIMPLE=log_simple_regret_all
SIMPLE_MO=log_best_hv_diff_true_all
INF_INST=log_inference_regret_all
SIMPLE_INST=log_best_obs_regret_all

# ------------------------------------------------------------------
# result file sets (globs match both .json and .json.gz)
# ------------------------------------------------------------------

hpo_files() { ls results/hpo/hpo_*_10trials_200iterations*.json* | grep -v _fd_ | grep -v _beta0.5_ | grep -v _beta1_ | grep -v _beta5_ | grep -v _beta10_ | grep -v _beta30_; }
hpo_step_files() { ls results/hpo/hpo_fd_step_*_10trials_200iterations*.json* | grep -v beta; }
hpo_model_files() { ls results/hpo/hpo_fd_model_*_10trials_200iterations*.json* | grep -v beta; }
hpo_mf_2d_files() { ls results/hpo_fd_2d/hpo_fd_2d_*_10trials_200iterations*.json*; }
dm_files() { ls results/dm/*_10trials_200iterations*.json* | grep -v _mo_ | grep -v 'ucb_beta[015]\.[0-9]' | grep -v 'ucb_beta[13]0.0' | grep -v hetero | grep -v '_q[0-9]*_'; }
dm_mo_files() { ls results/dm/*_mo_*_10trials_200iterations*.json* | grep -v hetero | grep -v '_q[0-9]*_'; }
dm_het_files() { ls results/dm/dm_curriculum_hetero*_10trials_200iterations*.json* | grep -v "_em[123]"; }
po_files() { ls results/po/$1_*_200iterations*.json* | grep -v '_seed[0-9]'; }

# ------------------------------------------------------------------
# hpo
# ------------------------------------------------------------------

hpo_simple() {
    python -m bolt_exp.plot_results $(hpo_files) --out ${HPO_DIR}/hpo_simple.pdf --metric $SIMPLE --config plot_configs/hpo_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

# hpo on a training-FLOPs x axis (same curves, compute instead of query count).
# --xmax (from compute_hpo_flops) is the largest budget every trial reaches, so no curve is drawn
# past the point where it is backed by all the trials.
hpo_flops() {
    python -m bolt_exp.plot_results $(hpo_files) --out ${HPO_DIR}/hpo_simple_flops.pdf --metric $SIMPLE --flops --xmax $(python -m bolt_exp.analysis.compute_hpo_flops $(hpo_files)) --config plot_configs/hpo_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_inf_inst() {
    python -m bolt_exp.plot_results $(hpo_files) --out ${HPO_DIR}/hpo_inf_inst.pdf --legend-ncol 2 --metric $INF_INST --config plot_configs/hpo_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_simple_inst() {
    python -m bolt_exp.plot_results $(hpo_files) --out ${HPO_DIR}/hpo_simple_inst.pdf --legend-ncol 2 --metric $SIMPLE_INST --config plot_configs/hpo_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_legend() {
    python -m bolt_exp.plot_results $(ls results/hpo/hpo_*_10trials_200iterations*.json* | grep -v _fd_ | grep -v '_beta[0153]') --out ${HPO_DIR}/hpo_long.pdf --metric $SIMPLE --config plot_configs/hpo_legend_okabe_ito.yaml --no-title
    rm ${HPO_DIR}/hpo_long.pdf
}

hpo_ucb() {
    python -m bolt_exp.plot_results \
        $(ls results/hpo/hpo_ucb_10trials_200iterations*.json* | grep -v _fd_) \
        --out ${HPO_DIR}/hpo_ucb_simple.pdf  \
        --metric $SIMPLE  \
        --config plot_configs/hpo_ucb_okabe_ito.yaml \
        --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo() { hpo_simple; hpo_flops; hpo_inf_inst; hpo_simple_inst; hpo_legend; hpo_ucb; }

# ------------------------------------------------------------------
# hpo multi-fidelity
# ------------------------------------------------------------------

hpo_mf_simple() {
    python -m bolt_exp.plot_results $(hpo_step_files) --out ${HPO_MF_DIR}/hpo_step_simple.pdf --metric $SIMPLE --budget --config plot_configs/hpo_step_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results $(hpo_model_files) --out ${HPO_MF_DIR}/hpo_model_simple.pdf --metric $SIMPLE --budget --config plot_configs/hpo_model_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_mf_flops() {
    python -m bolt_exp.plot_results $(hpo_step_files) --out ${HPO_MF_DIR}/hpo_step_simple_flops.pdf --metric $SIMPLE --flops --xmax $(python -m bolt_exp.analysis.compute_hpo_flops $(hpo_step_files)) --config plot_configs/hpo_step_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results $(hpo_model_files) --out ${HPO_MF_DIR}/hpo_model_simple_flops.pdf --metric $SIMPLE --flops --xmax $(python -m bolt_exp.analysis.compute_hpo_flops $(hpo_model_files)) --config plot_configs/hpo_model_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_mf_inf_inst() {
    python -m bolt_exp.plot_results $(hpo_step_files) --out ${HPO_MF_DIR}/hpo_step_inf_inst.pdf --legend-ncol 2 --metric $INF_INST --budget --config plot_configs/hpo_step_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results $(hpo_model_files) --out ${HPO_MF_DIR}/hpo_model_inf_inst.pdf --legend-ncol 2 --metric $INF_INST --budget --config plot_configs/hpo_model_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_mf_simple_inst() {
    python -m bolt_exp.plot_results $(hpo_step_files) --out ${HPO_MF_DIR}/hpo_step_simple_inst.pdf --legend-ncol 2 --metric $SIMPLE_INST --budget --config plot_configs/hpo_step_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results $(hpo_model_files) --out ${HPO_MF_DIR}/hpo_model_simple_inst.pdf --legend-ncol 2 --metric $SIMPLE_INST --budget --config plot_configs/hpo_model_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_mf_legend() {
    python -m bolt_exp.plot_results $(hpo_step_files) --out ${HPO_MF_DIR}/hpo_step_long.pdf --metric $SIMPLE --budget --config plot_configs/hpo_step_legend_okabe_ito.yaml --no-title
    rm ${HPO_MF_DIR}/hpo_step_long.pdf

    python -m bolt_exp.plot_results $(hpo_model_files) --out ${HPO_MF_DIR}/hpo_model_long.pdf --metric $SIMPLE --budget --config plot_configs/hpo_model_legend_okabe_ito.yaml --no-title
    rm ${HPO_MF_DIR}/hpo_model_long.pdf
}

hpo_mf_cost_scale() {
    python -m bolt_exp.figures.plot_cost_scale_grid \
        $(ls results/ablations/cost_sensitivity/hpo_fd_step_costsens/hpo_fd_step_*_10trials_50iterations*cost*.json*) \
        --config plot_configs/hpo_step_cost_scale_okabe_ito.yaml \
        --out ${HPO_MF_DIR}/hpo_step_cost_simple_grid.pdf \
        --metric $SIMPLE --budget --cost-scale-label

    python -m bolt_exp.figures.plot_cost_scale_grid \
        $(ls results/ablations/cost_sensitivity/hpo_fd_model_costsens/hpo_fd_model_*_10trials_50iterations*cost*.json*) \
        --config plot_configs/hpo_step_cost_scale_okabe_ito.yaml \
        --out ${HPO_MF_DIR}/hpo_model_cost_simple_grid.pdf \
        --metric $SIMPLE --budget --cost-scale-label
}

hpo_mf_fidelity() {
    python -m bolt_exp.figures.plot_fidelity_proportions $(hpo_step_files) --config plot_configs/hpo_step_okabe_ito.yaml --out ${HPO_MF_DIR}/fid_step.pdf

    python -m bolt_exp.figures.plot_fidelity_proportions $(hpo_model_files) --config plot_configs/hpo_model_okabe_ito.yaml --out ${HPO_MF_DIR}/fid_model.pdf
}

hpo_mf() { hpo_mf_simple; hpo_mf_flops; hpo_mf_inf_inst; hpo_mf_simple_inst; hpo_mf_legend; hpo_mf_cost_scale; hpo_mf_fidelity; }

# ------------------------------------------------------------------
# hpo multi-fidelity 2D (joint discrete model size + continuous tokens)
# ------------------------------------------------------------------

hpo_mf_2d_simple() {
    python -m bolt_exp.plot_results $(hpo_mf_2d_files) \
        --out ${HPO_MF_2D_DIR}/hpo_fd_2d_simple.pdf --metric $SIMPLE --budget \
        --config plot_configs/hpo_mf_2d_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_mf_2d_flops() {
    local flops_xmax
    flops_xmax=$(python -m bolt_exp.analysis.compute_hpo_flops $(hpo_mf_2d_files)) || return 1
    python -m bolt_exp.plot_results $(hpo_mf_2d_files) \
        --out ${HPO_MF_2D_DIR}/hpo_fd_2d_simple_flops.pdf --metric $SIMPLE --flops \
        --xmax "$flops_xmax" \
        --config plot_configs/hpo_mf_2d_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_mf_2d_inf_inst() {
    python -m bolt_exp.plot_results $(hpo_mf_2d_files) \
        --out ${HPO_MF_2D_DIR}/hpo_fd_2d_inf_inst.pdf --legend-ncol 2 --metric $INF_INST --budget \
        --config plot_configs/hpo_mf_2d_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_mf_2d_simple_inst() {
    python -m bolt_exp.plot_results $(hpo_mf_2d_files) \
        --out ${HPO_MF_2D_DIR}/hpo_fd_2d_simple_inst.pdf --legend-ncol 2 --metric $SIMPLE_INST --budget \
        --config plot_configs/hpo_mf_2d_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

hpo_mf_2d_legend() {
    python -m bolt_exp.plot_results $(hpo_mf_2d_files) --out ${HPO_MF_2D_DIR}/hpo_fd_2d_long.pdf --metric $SIMPLE --budget --config plot_configs/hpo_mf_2d_legend_okabe_ito.yaml --no-title
    rm ${HPO_MF_2D_DIR}/hpo_fd_2d_long.pdf
}

hpo_mf_2d_evaluations() {
    python -m bolt_exp.plot_results $(hpo_mf_2d_files) \
        --out ${HPO_MF_2D_DIR}/hpo_fd_2d_simple_evaluations.pdf --metric $SIMPLE \
        --config plot_configs/hpo_mf_2d_okabe_ito.yaml --no-title
}

hpo_mf_2d_fidelity() {
    python -m bolt_exp.figures.plot_fidelity_proportions $(hpo_mf_2d_files) \
        --config plot_configs/hpo_mf_2d_okabe_ito.yaml \
        --out ${HPO_MF_2D_DIR}/fid_2d.pdf --grid-view bars
}

hpo_mf_2d_cost_scale() {
    python -m bolt_exp.figures.plot_cost_scale_grid \
        $(ls results/ablations/cost_sensitivity/hpo_fd_2d_costsens/hpo_fd_2d_*_10trials_50iterations*cost*.json*) \
        --config plot_configs/hpo_mf_2d_cost_scale_okabe_ito.yaml \
        --out ${HPO_MF_2D_DIR}/hpo_fd_2d_cost_simple_grid.pdf \
        --metric $SIMPLE --budget --cost-scale-label
}

hpo_mf_2d() {
    hpo_mf_2d_simple || return 1
    hpo_mf_2d_flops || return 1
    hpo_mf_2d_inf_inst || return 1
    hpo_mf_2d_simple_inst || return 1
    hpo_mf_2d_legend || return 1
    hpo_mf_2d_fidelity || return 1
    hpo_mf_2d_cost_scale || return 1
}

# ------------------------------------------------------------------
# dm
# ------------------------------------------------------------------

dm_simple() {
    python -m bolt_exp.plot_results $(dm_files) --out ${DM_DIR}/dm_simple.pdf --metric $SIMPLE --no-title --bo-iter --ymin -8 --config plot_configs/dm_okabe_ito.yaml ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results $(dm_mo_files) --out ${DM_DIR}/dm_mo_simple.pdf --metric $SIMPLE_MO --no-title --bo-iter --config plot_configs/dm_mo_okabe_ito.yaml ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results $(dm_het_files) --out ${DM_DIR}/dm_het_simple.pdf --metric $SIMPLE --no-title --bo-iter --config plot_configs/dm_het_okabe_ito.yaml ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

dm_inf_inst() {
    python -m bolt_exp.plot_results $(dm_files) --out ${DM_DIR}/dm_inf_inst.pdf --metric $INF_INST --no-title --bo-iter --config plot_configs/dm_okabe_ito.yaml ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results $(dm_het_files) --out ${DM_DIR}/dm_het_inf_inst.pdf --metric $INF_INST --no-title --bo-iter --config plot_configs/dm_het_okabe_ito.yaml ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

dm_simple_inst() {
    python -m bolt_exp.plot_results $(dm_files) --out ${DM_DIR}/dm_simple_inst.pdf --metric $SIMPLE_INST --no-title --bo-iter --config plot_configs/dm_okabe_ito.yaml ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results $(dm_het_files) --out ${DM_DIR}/dm_het_simple_inst.pdf --metric $SIMPLE_INST --no-title --bo-iter --config plot_configs/dm_het_okabe_ito.yaml ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

# batch size grids. The SO y-limits are the mean +/- 95% CI spans over the 12
# files (data [-7.77, -4.47]), measured over the VISIBLE region only: x is step*q
# (plot_results.load_results), so --xmax 200 cuts the q=5 curves at step 40 and
# the q=10 curves at step 20, and the tails beyond that are never drawn.
dm_batch() {
    # dm batch size (q=1 vs q=5 vs q=10)
    python -m bolt_exp.plot_results \
        $(ls results/dm/dm_curriculum_{random,qnei,mes,gibbon}_10trials_200iterations_results.json*) \
        $(ls results/dm/dm_curriculum_{random,qnei,mes,gibbon}_q5_10trials_200iterations_results.json*) \
        $(ls results/dm/dm_curriculum_{random,qnei,mes,gibbon}_q10_10trials_200iterations_results.json*) \
        --out ${DM_DIR}/dm_batch_simple.pdf --metric $SIMPLE --no-title --xmax 200 --config plot_configs/dm_batch_okabe_ito.yaml --facet-by-base ${RANK_BATCH_ARGS[@]+"${RANK_BATCH_ARGS[@]}"} --ymin -7.9 --ymax -4.3

    # dm mo batch size (q=1 vs q=5)
    python -m bolt_exp.plot_results \
        $(ls results/dm/dm_curriculum_mo_{random,qparego,qnehvi,mes_mo}_10trials_200iterations_results.json*) \
        $(ls results/dm/dm_curriculum_mo_{random,qparego,qnehvi,mes_mo}_q5_10trials_200iterations_results.json*) \
        --out ${DM_DIR}/dm_mo_batch_simple.pdf --metric $SIMPLE_MO --no-title --xmax 200 --config plot_configs/dm_mo_batch_okabe_ito.yaml --facet-by-base ${RANK_BATCH_ARGS[@]+"${RANK_BATCH_ARGS[@]}"}
}

dm_legend() {
    python -m bolt_exp.plot_results $(dm_files) --out ${DM_DIR}/dm_long.pdf --metric $SIMPLE --no-title --bo-iter --config plot_configs/dm_legend_okabe_ito.yaml
    rm ${DM_DIR}/dm_long.pdf

    python -m bolt_exp.plot_results $(dm_het_files) --out ${DM_DIR}/dm_het_long.pdf --metric $SIMPLE --no-title --bo-iter --config plot_configs/dm_het_legend_okabe_ito.yaml
    rm ${DM_DIR}/dm_het_long.pdf
}

dm_ucb() {
    python -m bolt_exp.plot_results \
        $(ls results/dm/*_ucb*_10trials_200iterations*.json* | grep -v _mo_ | grep -v _heteroscedastic_) \
        --out ${DM_DIR}/dm_ucb_simple.pdf  \
        --metric $SIMPLE  \
        --config plot_configs/dm_ucb_okabe_ito.yaml \
        --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

# Compare learned noise with the oracle reference separately from the main track.
dm_het_noise() {
    python -m bolt_exp.plot_results results/dm/dm_curriculum_heteroscedastic_qnei*_10trials_200iterations*.json* \
        --out "${DM_DIR}/dm_het_noise_simple.pdf" \
        --metric "$SIMPLE" --no-title --bo-iter \
        --config plot_configs/dm_het_noise_okabe_ito.yaml

    # Render the standalone legend with its own YAML, preserving the main plot.
    python -m bolt_exp.plot_results results/dm/dm_curriculum_heteroscedastic_qnei*_10trials_200iterations*.json* \
        --out "${DM_DIR}/dm_het_noise_short.pdf" \
        --metric "$SIMPLE" --no-title --bo-iter \
        --config plot_configs/dm_het_noise_legend_okabe_ito.yaml || return 1
    rm "${DM_DIR}/dm_het_noise_short.pdf"
}

dm() { dm_simple; dm_inf_inst; dm_simple_inst; dm_batch; dm_legend; dm_ucb; dm_het_noise; }

# ------------------------------------------------------------------
# po -- every instance shares po128_legend's legend, so the per-plot legends
# are removed
# ------------------------------------------------------------------

# Prompt dimensions to render; override to redo a subset, e.g.
#   PO_DIMS=768 bash scripts/plot_figs.sh po_simple
PO_DIMS="${PO_DIMS:-128 256 512 768}"

po_simple() {
    for n in $PO_DIMS; do
        python -m bolt_exp.plot_results $(po_files po$n) --out ${PO_DIR}/po${n}_simple.pdf --metric $SIMPLE --config plot_configs/po128_okabe_ito.yaml --no-title --bo-iter ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
    done
    rm ${PO_DIR}/po*_simple_legend.pdf
}

po_inf_inst() {
    for n in $PO_DIMS; do
        python -m bolt_exp.plot_results $(po_files po$n) --out ${PO_DIR}/po${n}_inf_inst.pdf --figsize 3.75 4 --metric $INF_INST --config plot_configs/po128_okabe_ito.yaml --no-title --bo-iter ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
    done
    rm ${PO_DIR}/po*_inf_inst_legend.pdf
}

po_simple_inst() {
    for n in $PO_DIMS; do
        python -m bolt_exp.plot_results $(po_files po$n) --out ${PO_DIR}/po${n}_simple_inst.pdf --figsize 3.75 4 --metric $SIMPLE_INST --config plot_configs/po128_okabe_ito.yaml --no-title --bo-iter ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
    done
    rm ${PO_DIR}/po*_simple_inst_legend.pdf
}

po_legend() {
    python -m bolt_exp.plot_results $(po_files po128) --out ${PO_DIR}/po128_long.pdf --metric $SIMPLE --bo-iter --config plot_configs/po128_legend_okabe_ito.yaml
    rm ${PO_DIR}/po128_long.pdf
}

po_pca() {
    python -m bolt_exp.analysis.analyse_po_pca --save --no_show --standalone_only --out_dir "$PO_DIR"
}

po() { po_simple; po_inf_inst; po_simple_inst; po_legend; po_pca; }

# ------------------------------------------------------------------
# pco -- constrained, one observation per iteration, so the x axis is
# observations as for hpo rather than BO iterations. The instances carry
# different budgets (100 iterations on pco16 and pco64, 50 on pco32), so they are
# plotted separately rather than faceted.
# ------------------------------------------------------------------

pco_simple() {
    python -m bolt_exp.plot_results results/pco16/pco16_*_10trials_100iterations*.json* --out ${PCO_DIR}/pco16_simple.pdf --metric $SIMPLE --config plot_configs/pco16_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results results/pco32/pco32_*_10trials_50iterations*.json* --out ${PCO_DIR}/pco32_simple.pdf --metric $SIMPLE --config plot_configs/pco32_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results results/pco64/pco64_*_10trials_100iterations*.json* --out ${PCO_DIR}/pco64_simple.pdf --metric $SIMPLE --config plot_configs/pco64_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

pco_inf_inst() {
    python -m bolt_exp.plot_results results/pco16/pco16_*_10trials_100iterations*.json* --out ${PCO_DIR}/pco16_inf_inst.pdf --metric $INF_INST --config plot_configs/pco16_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results results/pco32/pco32_*_10trials_50iterations*.json* --out ${PCO_DIR}/pco32_inf_inst.pdf --metric $INF_INST --config plot_configs/pco32_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results results/pco64/pco64_*_10trials_100iterations*.json* --out ${PCO_DIR}/pco64_inf_inst.pdf --metric $INF_INST --config plot_configs/pco64_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

pco_simple_inst() {
    python -m bolt_exp.plot_results results/pco16/pco16_*_10trials_100iterations*.json* --out ${PCO_DIR}/pco16_simple_inst.pdf --metric $SIMPLE_INST --config plot_configs/pco16_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results results/pco32/pco32_*_10trials_50iterations*.json* --out ${PCO_DIR}/pco32_simple_inst.pdf --metric $SIMPLE_INST --config plot_configs/pco32_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}

    python -m bolt_exp.plot_results results/pco64/pco64_*_10trials_100iterations*.json* --out ${PCO_DIR}/pco64_simple_inst.pdf --metric $SIMPLE_INST --config plot_configs/pco64_okabe_ito.yaml --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"}
}

# pco legend -- all methods in one five-column strip; the config is pco32's
# with its own figure width, which is what sets the legend's column count.
pco_legend() {
    python -m bolt_exp.plot_results results/pco32/pco32_*_10trials_50iterations*.json* --out ${PCO_DIR}/pco_long.pdf --metric $SIMPLE --config plot_configs/pco_legend_okabe_ito.yaml --no-title
    rm ${PCO_DIR}/pco_long.pdf
}

# pco plateau -- reads the candidate tables through the bolt PCO problems (Hub download, cached)
pco_plateau() {
    python -m bolt_exp.figures.plot_pco_plateau --out "$PCO_DIR"/pco_plateau.pdf
}

# pco outcomes -- final-outcome bars and legend (pass --all-views to plot_pco_outcomes
# for success curves and success/rank heatmaps); ranks come from the same candidate tables.
pco_outcomes() {
    python -m bolt_exp.figures.plot_pco_outcomes results/pco16/pco16_*_10trials_100iterations*.json* --config plot_configs/pco16_okabe_ito.yaml --out "$PCO_DIR"/pco16
    python -m bolt_exp.figures.plot_pco_outcomes results/pco32/pco32_*_10trials_50iterations*.json* --config plot_configs/pco32_okabe_ito.yaml --out "$PCO_DIR"/pco32
    python -m bolt_exp.figures.plot_pco_outcomes results/pco64/pco64_*_10trials_100iterations*.json* --config plot_configs/pco64_okabe_ito.yaml --out "$PCO_DIR"/pco64
}

# Appendix regret comparisons separated by domain knowledge, across all PCO instances.
pco_tracks() {
    local size iterations track config prefix
    local -a files
    for size in 16 32 64; do
        iterations=100
        if [[ "$size" == 32 ]]; then
            iterations=50
        fi
        files=(results/pco${size}/pco${size}_*_10trials_${iterations}iterations*.json*)
        for track in knowledge_free knowledge_informed; do
            config="plot_configs/pco_${track}_okabe_ito.yaml"
            prefix="${PCO_TRACKS_DIR}/pco${size}_${track}"
            # Two-line x-label: the panels are narrow in the paper, and on one
            # line the label is wider than the panel and gets cut off.
            python -m bolt_exp.plot_results "${files[@]}" \
                --out "${prefix}_simple.pdf" --metric "$SIMPLE" \
                --xlabel $'Number of\nobservations' \
                --config "$config" --no-title ${RANK_ARGS[@]+"${RANK_ARGS[@]}"} || return 1
        done
    done
}

pco() { pco_simple; pco_inf_inst; pco_simple_inst; pco_legend; pco_plateau; pco_outcomes; pco_tracks; }

# ------------------------------------------------------------------
# Noise sensitivity: the completed settings in table_noise_rank_sensitivity.
# Use merged runs only, and retain baseline styles/methods and matching axes.
# These optional targets are independent of the default family regeneration.
# ------------------------------------------------------------------

pco_noise_sensitivity() {
    local size iterations sigma folder
    for size in 16 32 64; do
        iterations=100
        if [[ "$size" == 32 ]]; then iterations=50; fi
        for sigma in 0.001 0.005 0.01 0.02; do
            folder="results/ablations/noise_sensitivity/pco${size}_std${sigma}"
            if [[ "$sigma" == 0.001 ]]; then folder="results/pco${size}"; fi
            python -m bolt_exp.plot_results "$folder"/pco${size}_*_10trials_${iterations}iterations_results.json* \
                --out "${NOISE_DIR}/pco${size}_std${sigma}_simple.pdf" \
                --metric "$SIMPLE" --no-title --ymin -20 --ymax 0 \
                --config "plot_configs/pco${size}_okabe_ito.yaml" || return 1
        done
    done
}

# Match po_simple: both PO instances use the shared 11-method PO-128 config.
# --figsize is smaller than that config's: these panels are narrower in the paper
# than the PCO noise panels, and this brings their text to the same size.
po_noise_sensitivity() {
    local size sigma folder
    for size in 128 256; do
        for sigma in 0.001 0.01 0.02; do
            # PO-256 was not evaluated at sigma_N=0.02.
            if [[ "$size" == 256 && "$sigma" == 0.02 ]]; then continue; fi
            folder="results/ablations/noise_sensitivity/po_init10_std${sigma}"
            if [[ "$sigma" == 0.001 ]]; then folder="results/po"; fi
            python -m bolt_exp.plot_results "$folder"/po${size}_*_5trials_200iterations_results.json* \
                --out "${NOISE_DIR}/po${size}_std${sigma}_simple.pdf" \
                --metric "$SIMPLE" --no-title --bo-iter --ymin -20 --ymax 0 \
                --figsize 3.2 2.65 \
                --config plot_configs/po128_okabe_ito.yaml || return 1
        done
    done
}

noise_sensitivity() {
    pco_noise_sensitivity || return 1
    po_noise_sensitivity || return 1
}

# ------------------------------------------------------------------
# emulator
# ------------------------------------------------------------------

# real vs emulated comparison
# --combined writes only <out>_grid.pdf (regret + rank panels in one figure),
# which is the version the paper includes
emulator_real_vs_emulated() {
    python -m bolt_exp.figures.plot_real_vs_emulated \
        --methods-config plot_configs/dm_real_vs_emulated.yaml \
        --style-config plot_configs/dm_okabe_ito.yaml \
        --out ${EMU_DIR}/dm_real_vs_emulated_normalized_regret.pdf \
        --shared-axis --no-title --combined

    python -m bolt_exp.figures.plot_real_vs_emulated \
        --methods-config plot_configs/hpo_real_vs_emulated.yaml \
        --style-config plot_configs/hpo_okabe_ito.yaml \
        --out ${EMU_DIR}/hpo_real_vs_emulated_normalized_regret.pdf \
        --shared-axis --no-title --combined
}

# emulator R^2 / spearman on the points the real runs visited (md + LaTeX).
# needs bolt with the v0.2.0 hf_revision pins installed; writes tables/real_vs_emulated_fit.md
emulator_fit_table() {
    python -m bolt_exp.analysis.table_real_vs_emulated_fit
}

# both families' spearman curves stacked in one figure (HPO on top, DMO below)
# --figsize pins the size: 2.75 wide matches one column of the real-vs-emulated
# grids beside it in the paper, whatever hpo_okabe_ito.yaml's figsize is.
emulator_spearman() {
    python -m bolt_exp.figures.plot_spearman_grid \
        --panel plot_configs/hpo_real_vs_emulated.yaml:plot_configs/hpo_okabe_ito.yaml:HPO \
        --panel plot_configs/dm_real_vs_emulated.yaml:plot_configs/dm_okabe_ito.yaml:DMO \
        --figsize 2.75 3.36 \
        --out ${EMU_DIR}/real_vs_emulated_normalized_regret_rank.pdf
}

# Emulator-family Spearman ranking agreement against real runs (side by side).
emu_families_spearman() {
    mkdir -p "$EMU_FAMILIES_DIR" || return 1
    python -m bolt_exp.figures.plot_spearman_grid \
        --panel plot_configs/hpo_emu_families.yaml:plot_configs/emu_families_spearman.yaml:HPO-8B \
        --panel plot_configs/dm_emu_families.yaml:plot_configs/emu_families_spearman.yaml:DMO-4B \
        --row-height 0.85 --ncols 2 --shared-legend \
        --out "${EMU_FAMILIES_DIR}/real_vs_emulated_normalized_regret_rank.pdf"
}

# Normalised-regret and mean-rank grids: columns are real / emulator sources.
emu_families() {
    emu_families_spearman || return 1
    mkdir -p "$EMU_FAMILIES_DIR" || return 1
    local task
    for task in hpo dm; do
        python -m bolt_exp.figures.plot_real_vs_emulated \
            --methods-config "plot_configs/${task}_emu_families.yaml" \
            --style-config "plot_configs/${task}_okabe_ito.yaml" \
            --out "${EMU_FAMILIES_DIR}/${task}_real_vs_emulated_normalized_regret.pdf" \
            --shared-axis --no-title --combined || return 1
    done
}

# emulator landscape slices + validation figures
# --paper_landscape_only keeps the landscape slices to the four panels the paper
# includes (mixtures pinned in the script rather than re-picked from the val
# set). Those and the emulator's DM Pareto front go to LAND_DIR; the rank-rank
# scatter against the held-out val points, the multi-fidelity step error /
# 4B-vs-8B histogram and the noise model diagnostics go to EMU_DIR.
#
# The Pareto front panel reads data/data_mixture/out_qwen4b/pareto_front.csv,
# the DM emulator's front precomputed on a dense grid of mixtures.
emulator_landscape() {
    python -m bolt_exp.figures.plot_emulators --paper_landscape_only --out_dir ${LAND_DIR} --validation_dir ${EMU_DIR}
}

emulator() { emulator_real_vs_emulated; emulator_fit_table; emulator_spearman; emulator_landscape; }

# ------------------------------------------------------------------
# mlhgp noise model learning over the course of BO
# ------------------------------------------------------------------

mlhgp() {
    python -m bolt_exp.figures.plot_mlhgp_noise_learning \
        --curve data/mlhgp/mlhgp_noise_vs_bo_iter.json \
        --cache data/mlhgp/mlhgp_noise_learning_cache.npz \
        --out ${MLHGP_DIR}/mlhgp_noise_learning.png
}

# ------------------------------------------------------------------
# run
# ------------------------------------------------------------------

for t in ${TARGETS//,/ }; do
    if ! declare -F "$t" > /dev/null; then
        echo "unknown target '$t'" >&2
        exit 1
    fi
done

mkdir -p "$HPO_DIR" "$HPO_MF_DIR" "$HPO_MF_2D_DIR" "$DM_DIR" "$PO_DIR" "$PCO_DIR" "$PCO_TRACKS_DIR" "$EMU_DIR" "$EMU_FAMILIES_DIR" "$LAND_DIR" "$MLHGP_DIR" "$NOISE_DIR"

for t in ${TARGETS//,/ }; do
    "$t"
done
