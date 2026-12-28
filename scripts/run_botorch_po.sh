#!/usr/bin/env bash
# Run the PO (prompt optimization) paper configurations across prompt dimensions:
# plain acquisitions plus the main TuRBO, BAxUS, and batch (q=5) variants.
#
# Usage:
#   bash scripts/run_botorch_po.sh                          # all problems
#   bash scripts/run_botorch_po.sh --problem po128          # po128 only
#   bash scripts/run_botorch_po.sh --problem po256          # po256 only
#   bash scripts/run_botorch_po.sh --problem po512          # po512 only
#   bash scripts/run_botorch_po.sh --problem po768          # po768 only
#   bash scripts/run_botorch_po.sh --iterations 50 --trials 3
#
# The noise-sensitivity sweep is in scripts/sweep_po_noise.sh.

set -euo pipefail

cd "$(dirname "$0")/.."

SCRIPT="bolt_exp.runners.test_w_botorch_po"

ITERATIONS=200
TRIALS=5
NOISE_STD=0.001
PROBLEM="all"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --problem)    PROBLEM="$2";    shift 2 ;;
        --iterations) ITERATIONS="$2"; shift 2 ;;
        --trials)     TRIALS="$2";     shift 2 ;;
        --noise_std)  NOISE_STD="$2";  shift 2 ;;
        *)            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

ACQFNS=(ei qnei ucb gibbon ts random)

run() {
    echo ""
    echo ">>> python -m $*"
    python -m "$@"
}

run_po() {
    run "$SCRIPT" "$@" --iterations "$ITERATIONS" --trials "$TRIALS" \
        --noise_std "$NOISE_STD" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
}

run_problem() {
    local prob="$1"
    for acq in "${ACQFNS[@]}"; do
        run_po --problem "$prob" --acq_fn "$acq"
    done
    # Main paper high-D / batch variants (dTuRBO, dBAxUS, q=5)
    run_po --problem "$prob" --acq_fn qnei --batch_size 5
    run_po --problem "$prob" --acq_fn qnei --turbo
    run_po --problem "$prob" --acq_fn qnei --turbo --batch_size 5
    run_po --problem "$prob" --acq_fn qnei --baxus
    run_po --problem "$prob" --acq_fn qnei --baxus --batch_size 5
}

case "$PROBLEM" in
    po128)  run_problem po128 ;;
    po256)  run_problem po256 ;;
    po512)  run_problem po512 ;;
    po768)  run_problem po768 ;;
    all)
        run_problem po128
        run_problem po256
        run_problem po512
        run_problem po768
        ;;
    *)
        echo "Unknown --problem '$PROBLEM'. Use: po128, po256, po512, po768, all" >&2
        exit 1
        ;;
esac

echo ""
echo "All runs complete."
