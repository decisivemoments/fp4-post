#!/usr/bin/env bash
set -euo pipefail
trap 'exit 130' INT
trap 'exit 143' TERM

if (( $# != 1 )); then
    printf 'Usage: %s OUTPUT_ROOT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out=$1
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Select four GPUs}"
(( ${#devices[@]} == 4 )) || { printf 'Select four GPUs for the queue.\n' >&2; exit 2; }
model_root=${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}
dataset=${DYNAMIC_TRAIN_DATASET:-outputs/grpo/native-fixed-mean16-2026-12-06/initial/train}
mode=${NATIVE_GRPO_MODE:-dynamic_local_mean_16}
case "$mode" in
    direct|dynamic_local_mean_16) ;;
    *) printf 'Unsupported four-GPU study mode: %s\n' "$mode" >&2; exit 2 ;;
esac
export GRPO_GENERATION_CUDA_GRAPH=true GRPO_SEED=42 GRPO_GLOBAL_BATCH_SIZE=256
export GRPO_NUM_GENERATIONS="${GRPO_NUM_GENERATIONS:-8}"
export GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-20}" GRPO_MAX_COMPLETION_LENGTH="${GRPO_MAX_COMPLETION_LENGTH:-1024}"
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9

note() {
    printf '[%(%F %T %z)T] %s\n' -1 "$*" | tee -a "$out/queue-state.log"
}

run_one() {
    local root=$1 tag=$2 model=$3 micro=$4 status=0
    mkdir -p "$root/$tag"
    note "$tag ($mode) starts on GPUs $CUDA_VISIBLE_DEVICES (microbatch $micro)"
    GRPO_BATCH_SIZE="$micro" GRPO_STEPS_PER_GENERATION="$((32 / micro))" \
        bash scripts/grpo/run_native_fixed_study.sh "$model" "$dataset" "$mode" - "$root/$tag/$mode" \
        2>&1 | tee "$root/$tag-$mode.log" || status=$?
    printf '%s\n' "$status" > "$root/$tag-$mode.exit"
    python tools/summarize_native_fixed_grpo.py "$root"
    note "$tag exited with status $status"
    if (( status == 130 || status == 143 )); then exit "$status"; fi
    return "$status"
}

tags=(qwen3-4b qwen2.5-math-7b qwen2.5-math-1p5 qwen3-1p7 qwen3-0p6 qwen2.5-0p5)
models=("$model_root/Qwen3-4B" "$model_root/Qwen2.5-Math-7B" "$model_root/Qwen2.5-Math-1.5B"
        "$model_root/Qwen3-1.7B-Base" "$model_root/Qwen3-0.6B-Base" outputs/assets/Qwen2.5-0.5B-Instruct)
microbatches=(2 2 4 4 8 8)
for model in "${models[@]}"; do test -r "$model/config.json"; done
test -d "$dataset"

failure=0
for i in "${!models[@]}"; do
    tag=${tags[i]}
    if run_one "$out" "$tag" "${models[i]}" "${microbatches[i]}"; then
        continue
    fi
    if rg -qi 'out of memory|out_of_memory|cudaErrorMemoryAllocation|CUBLAS_STATUS_ALLOC_FAILED' "$out/$tag-$mode.log"; then
        note "$tag will retry with microbatch 1 in retry-microbatch1"
        if run_one "$out/retry-microbatch1" "$tag" "${models[i]}" 1; then
            continue
        fi
    fi
    failure=1
done
note "Queue finished with status $failure"
exit "$failure"
