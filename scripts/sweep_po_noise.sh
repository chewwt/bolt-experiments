#!/usr/bin/env bash
# PO noise-sensitivity sweep: run the PO methods at a given --problem and --std (the noise std),
# writing per-seed shards to results/ablations/noise_sensitivity/po_init10_std<std>/ (combine afterwards
# with `python -m bolt_exp.analysis.merge_seed_runs results/ablations/noise_sensitivity/po_init10_std<std>`).
#
# When --gpus is provided (requires bash >= 5.1 for `wait -n -p`), jobs are
# scheduled across the specified GPUs, one job per GPU at a time. Without
# --gpus, jobs run sequentially.
#
# Usage (from the repo root):
#   bash scripts/sweep_po_noise.sh --std 0.02 --gpus 0,1,2,3
#   bash scripts/sweep_po_noise.sh --problem po256 --std 0.01 --gpus 0,1,2,3
#   bash scripts/sweep_po_noise.sh --std 0.02 --dry_run
#   bash scripts/sweep_po_noise.sh --std 0.01 --methods qnei_turbo,qnei,random --seeds 5

set -euo pipefail

PROBLEM="po128"
STD=0.02
GPUS=""
SEEDS=5
ITERS=200
INIT=10
THREADS=8
DRY_RUN=0
MODULE="bolt_exp.runners.test_w_botorch_po"
METHOD_NAMES="qnei_turbo_q5,qnei_q5,qnei_baxus_q5,qnei,qnei_turbo,qnei_baxus,ei,gibbon,ts,ucb,random"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --problem) PROBLEM="$2";      shift 2 ;;
        --std)     STD="$2";          shift 2 ;;
        --gpus)    GPUS="$2";         shift 2 ;;
        --seeds)   SEEDS="$2";        shift 2 ;;
        --iters)   ITERS="$2";        shift 2 ;;
        --methods) METHOD_NAMES="$2"; shift 2 ;;
        --threads) THREADS="$2";      shift 2 ;;
        --dry_run) DRY_RUN=1;         shift ;;
        *) echo "unknown flag $1" >&2; exit 1 ;;
    esac
done

cd "$(dirname "$0")/.."

flags_for() {
    case "$1" in
        qnei_turbo_q5) echo "--acq_fn qnei --turbo --batch_size 5" ;;
        qnei_q5)       echo "--acq_fn qnei --batch_size 5" ;;
        qnei_baxus_q5) echo "--acq_fn qnei --baxus --batch_size 5" ;;
        qnei)          echo "--acq_fn qnei" ;;
        qnei_turbo)    echo "--acq_fn qnei --turbo" ;;
        qnei_baxus)    echo "--acq_fn qnei --baxus" ;;
        ei)            echo "--acq_fn ei" ;;
        gibbon)        echo "--acq_fn gibbon" ;;
        ts)            echo "--acq_fn ts" ;;
        ucb)           echo "--acq_fn ucb" ;;
        random)        echo "--acq_fn random" ;;
        *)
            echo "unknown method '$1'" >&2
            return 1
            ;;
    esac
}

METHODS=()
IFS=',' read -r -a NAME_LIST <<< "$METHOD_NAMES"
for n in "${NAME_LIST[@]}"; do
    f="$(flags_for "$n")"
    METHODS+=("$n|$f")
done

COMMON=(--problem "$PROBLEM" --iterations "$ITERS" --initial_random_samples "$INIT"
        --noise_std "$STD" --results_folder "ablations/noise_sensitivity/po_init10_std${STD}" --trials 1)

JOBS=()
for entry in "${METHODS[@]}"; do
    for (( s = 0; s < SEEDS; s++ )); do JOBS+=("$entry|$s"); done
done

echo "std:    $STD"
echo "jobs:   ${#JOBS[@]} = ${#METHODS[@]} methods x $SEEDS seeds"
echo "common: ${COMMON[*]}"
echo ""

if [[ -z "$GPUS" || $DRY_RUN -eq 1 ]]; then
    for job in "${JOBS[@]}"; do
        name="${job%%|*}"; rest="${job#*|}"; flags="${rest%|*}"; seed="${rest##*|}"
        # shellcheck disable=SC2206
        flag_arr=($flags)
        if [[ $DRY_RUN -eq 1 ]]; then
            echo "  python -m $MODULE --seed_offset $seed ${flag_arr[*]} ${COMMON[*]}"
        else
            echo ">>> $name seed $seed  $(date +%H:%M)"
            OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" \
                python -m "$MODULE" --seed_offset "$seed" "${flag_arr[@]}" "${COMMON[@]}"
        fi
    done
else
    IFS=',' read -r -a GPU_LIST <<< "$GPUS"
    LOG_DIR="logs/po_noise_std${STD}_$(date +%m%d_%H%M)"
    mkdir -p "$LOG_DIR"
    echo "gpus:   ${GPU_LIST[*]}  (1 job each)"
    echo "logs:   $LOG_DIR"
    echo ""

    run_job() {
        local name="$1" flags="$2" seed="$3" gpu="$4"
        local log="$LOG_DIR/${name}_seed${seed}.log"
        # shellcheck disable=SC2206
        local flag_arr=($flags)
        CUDA_VISIBLE_DEVICES="$gpu" \
        OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" \
            python -m "$MODULE" --seed_offset "$seed" "${flag_arr[@]}" "${COMMON[@]}" > "$log" 2>&1
    }

    declare -A PID_GPU=() PID_JOB=()
    FREE_GPUS=("${GPU_LIST[@]}")
    fail=0; done_n=0; total=${#JOBS[@]}

    reap_one() {
        local pid rc=0
        wait -n -p pid || rc=$?
        [[ -n "${pid:-}" && -n "${PID_GPU[$pid]:-}" ]] || return 0
        done_n=$(( done_n + 1 ))
        if [[ $rc -eq 0 ]]; then
            echo "[$done_n/$total] ok    ${PID_JOB[$pid]}  (gpu ${PID_GPU[$pid]})  $(date +%H:%M)"
        else
            fail=$(( fail + 1 ))
            echo "[$done_n/$total] FAIL  ${PID_JOB[$pid]} (exit $rc) -- see $LOG_DIR/${PID_JOB[$pid]/ /_seed}.log" >&2
        fi
        FREE_GPUS+=("${PID_GPU[$pid]}")
        unset 'PID_GPU[$pid]' 'PID_JOB[$pid]'
    }

    for job in "${JOBS[@]}"; do
        name="${job%%|*}"; rest="${job#*|}"; flags="${rest%|*}"; seed="${rest##*|}"
        while [[ ${#FREE_GPUS[@]} -eq 0 ]]; do reap_one; done
        gpu="${FREE_GPUS[0]}"; FREE_GPUS=("${FREE_GPUS[@]:1}")
        echo ">>> $name seed $seed -> gpu $gpu  $(date +%H:%M)"
        run_job "$name" "$flags" "$seed" "$gpu" &
        PID_GPU[$!]="$gpu"; PID_JOB[$!]="$name $seed"
    done
    while [[ ${#PID_GPU[@]} -gt 0 ]]; do reap_one; done

    if [[ $fail -gt 0 ]]; then echo "$fail of $total jobs failed. Logs in $LOG_DIR" >&2; exit 1; fi
fi

echo ""
echo "All ${#JOBS[@]} jobs complete: $(date). Merge with:"
echo "  python -m bolt_exp.analysis.merge_seed_runs results/ablations/noise_sensitivity/po_init10_std${STD}"
