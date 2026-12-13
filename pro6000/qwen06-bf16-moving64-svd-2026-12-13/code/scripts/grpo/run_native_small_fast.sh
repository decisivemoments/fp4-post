#!/usr/bin/env bash
set -euo pipefail

root=${1:?Usage: run_native_small_fast.sh OUTPUT_ROOT MODEL MODE MICROBATCHES}
model=${2:?Supply a local model path}
mode=${3:?Supply a Native mode}
batches=${4:-64,32,16}
dataset=outputs/grpo/native-fixed-mean16-2026-12-06/initial/train

export PATH="$PWD/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/src:$PWD/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 GRPO_NUM_GENERATIONS=8
export GRPO_GENERATION_CUDA_GRAPH="${GRPO_GENERATION_CUDA_GRAPH:-true}"
export GRPO_GLOBAL_BATCH_SIZE=256 GRPO_MAX_COMPLETION_LENGTH=1024
export GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-20}"
export GRPO_TIM_STEPS="${GRPO_TIM_STEPS-0,19}" GRPO_SEED=42

IFS=, read -ra gpu_ids <<< "${CUDA_VISIBLE_DEVICES:?Select GPUs}"
IFS=, read -ra sizes <<< "$batches"
mkdir -p "$root"
for size in "${sizes[@]}"; do
    micro=${size%%:*}
    rank_batch=$(("${#gpu_ids[@]}" * micro))
    (( 256 % rank_batch == 0 ))
    rollout_steps=$((256 / rank_batch))
    if [[ "$size" == *:* ]]; then
        rollout=${size#*:}
        (( rollout % micro == 0 && 256 % (rollout * ${#gpu_ids[@]}) == 0 ))
        rollout_steps=$((rollout / micro))
        attempt="$root/batch-$micro-rollout-$rollout"
    else
        attempt="$root/batch-$micro"
    fi
    mkdir -p "$attempt"
    log="$attempt/train.log"
    if [[ "${GRPO_RESUME:-false}" == true ]]; then
        log="$attempt/train-resume-to-$GRPO_MAX_STEPS.log"
    fi
    printf '%s start %s %s microbatch=%s rollout_per_rank=%s gpus=%s\n' \
        "$(date -Is)" "$model" "$mode" "$micro" "$((micro * rollout_steps))" "$CUDA_VISIBLE_DEVICES"
    if GRPO_BATCH_SIZE="$micro" GRPO_STEPS_PER_GENERATION="$rollout_steps" \
        bash scripts/grpo/run_native_fixed_study.sh "$model" "$dataset" "$mode" - "$attempt/train" \
        > "$log" 2>&1; then
        printf '%s complete microbatch=%s\n' "$(date -Is)" "$micro"
        printf '%s\n' "$size" > "$root/working-size"
        exit 0
    else
        status=$?
    fi
    printf '%s failed microbatch=%s status=%s\n' "$(date -Is)" "$micro" "$status"
    if find "$attempt/train" -maxdepth 1 -name 'checkpoint-*' -print -quit 2>/dev/null | grep -q .; then
        exit "$status"
    fi
    if ! grep -Eqi 'OutOfMemoryError|CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED' "$log"; then
        exit "$status"
    fi
done
exit 1
