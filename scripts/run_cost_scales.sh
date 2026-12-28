#!/usr/bin/env bash
# Fidelity-cost sensitivity sweep for the multi-fidelity HPO problems: every
# acquisition at each cost scale, on a 50-iteration budget. Its final regrets
# pick the per-acquisition cost scale run_botorch_mixed.sh uses, and it is the
# data behind the cost-scale grid figures (plot_figs.sh hpo_mf_cost_scale,
# plot_figs.sh hpo_mf_2d_cost_scale).
#
# Usage:
#   bash scripts/run_cost_scales.sh                          # all three MF problems
#   bash scripts/run_cost_scales.sh --problem hpo_fd_step
#   bash scripts/run_cost_scales.sh --problem hpo_fd_2d
#   bash scripts/run_cost_scales.sh --iterations 20 --trials 3
#
# Writes to results/ablations/cost_sensitivity/<problem>_costsens/.
#
# hpo_fd_2d runs on seeds 10..(10 + trials - 1), not 0..(trials - 1): its cost
# scale is then selected on seeds disjoint from the 0-9 that the final
# hpo_fd_2d runs (run_botorch_mixed.sh) are reported on. Each seed is its own
# --seed_offset shard, merged into one <trials>trials file at the end.

set -euo pipefail

cd "$(dirname "$0")/.."

SCRIPT="bolt_exp.runners.test_w_botorch_mixed"
SCRIPT_MF2D="bolt_exp.runners.test_w_botorch_mf2d"

ITERATIONS=50
TRIALS=10
INIT_SAMPLES=10
MF2D_SEED_START=10
PROBLEM="all"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --problem)    PROBLEM="$2";    shift 2 ;;
        --iterations) ITERATIONS="$2"; shift 2 ;;
        --trials)     TRIALS="$2";     shift 2 ;;
        --initial_random_samples) INIT_SAMPLES="$2"; shift 2 ;;
        *)            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

ACQFNS=(ei ucb pes qnei mfmes mfgibbon)
COST_SCALES=(0.005 0.01 0.05)

run() {
    echo ""
    echo ">>> python -m $*"
    python -m "$@"
}

run_problem() {
    local prob="$1"
    local runner="$SCRIPT"
    if [[ "$prob" == "hpo_fd_2d" ]]; then
        runner="$SCRIPT_MF2D"
    fi
    for acq in "${ACQFNS[@]}"; do
        for cost in "${COST_SCALES[@]}"; do
            if [[ "$prob" == "hpo_fd_2d" ]]; then
                for ((seed = MF2D_SEED_START; seed < MF2D_SEED_START + TRIALS; seed++)); do
                    run "$runner" --problem "$prob" --acq_fn "$acq" --cost_scale "$cost" \
                        --iterations "$ITERATIONS" --trials 1 --seed_offset "$seed" \
                        --initial_random_samples "$INIT_SAMPLES" \
                        --results_folder "ablations/cost_sensitivity/${prob}_costsens" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
                done
            else
                run "$runner" --problem "$prob" --acq_fn "$acq" --cost_scale "$cost" \
                    --iterations "$ITERATIONS" --trials "$TRIALS" \
                    --initial_random_samples "$INIT_SAMPLES" \
                    --results_folder "ablations/cost_sensitivity/${prob}_costsens" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
            fi
        done
    done
    if [[ "$prob" == "hpo_fd_2d" ]]; then
        # Join the per-seed shards into the <trials>trials files the figures read.
        run bolt_exp.analysis.merge_seed_runs "results/ablations/cost_sensitivity/${prob}_costsens" --clean
    fi
}

case "$PROBLEM" in
    hpo_fd_step)  run_problem hpo_fd_step ;;
    hpo_fd_model) run_problem hpo_fd_model ;;
    hpo_fd_2d)    run_problem hpo_fd_2d ;;
    all)          run_problem hpo_fd_step; run_problem hpo_fd_model; run_problem hpo_fd_2d ;;
    *)
        echo "Unknown --problem '$PROBLEM'. Use: hpo_fd_step, hpo_fd_model, hpo_fd_2d, all" >&2
        exit 1
        ;;
esac

echo ""
echo "All cost-scale runs complete."
