#!/usr/bin/env bash
# Noise-sensitivity sweep for the PCO problems: re-run the full acquisition
# set (11 baselines + the 4 prior-mean variants) at each --noise_std level,
# writing to results/ablations/noise_sensitivity/<problem>_std<std>/ so the main pco16/32/64 results
# (std 0.001) stay untouched.
#
# Usage:
#   bash scripts/sweep_pco_noise.sh
#   bash scripts/sweep_pco_noise.sh --problems pco16,pco32 --stds 0.005,0.01,0.02
#   bash scripts/sweep_pco_noise.sh --problems pco16 --stds 0.01 --trials 5

set -euo pipefail

PROBLEMS="pco16,pco32,pco64"
STDS="0.005,0.01,0.02"
TRIALS=10
INIT_SAMPLES=10
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --problems)               PROBLEMS="$2";     shift 2 ;;
        --stds)                   STDS="$2";         shift 2 ;;
        --trials)                 TRIALS="$2";       shift 2 ;;
        --initial_random_samples) INIT_SAMPLES="$2"; shift 2 ;;
        *)                        EXTRA_ARGS+=("$1"); shift ;;
    esac
done

cd "$(dirname "$0")/.."

IFS=',' read -r -a PROB_LIST <<< "$PROBLEMS"
IFS=',' read -r -a STD_LIST <<< "$STDS"

for std in "${STD_LIST[@]}"; do
    echo "=== noise_std $std : problems $PROBLEMS : $(date) ==="
    for prob in "${PROB_LIST[@]}"; do
        bash scripts/run_botorch_pco.sh \
            --problem "$prob" \
            --trials "$TRIALS" \
            --initial_random_samples "$INIT_SAMPLES" \
            --noise_std "$std" \
            --results_folder "ablations/noise_sensitivity/${prob}_std${std}" \
            ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    done
done
echo "=== sweep done: $(date) ==="
