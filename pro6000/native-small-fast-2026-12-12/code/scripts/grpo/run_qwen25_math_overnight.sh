#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf 'Usage: %s QWEN3_RUN_ROOT MATH_RUN_ROOT\n' "$0" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
previous=$1
out=$2
source="$previous/graph"
dataset="$previous/initial/train"
model_root=${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}
model15="$model_root/Qwen2.5-Math-1.5B"
model7="$model_root/Qwen2.5-Math-7B"
profile15=outputs/grpo/scale-mean-study-2026-12-05.14RFE5/bypass/Qwen2.5-Math-1.5B/replay-inputs.pt
profile7="$out/calibration-7b/replay-inputs.pt"
modes=(direct fixed fixed_mean_bias16)
pairs=(3,7 4,6 1,2)
memory_error='out of memory|out_of_memory|cudaErrorMemoryAllocation|CUBLAS_STATUS_ALLOC_FAILED'
export GRPO_GENERATION_CUDA_GRAPH=true GRPO_MAX_STEPS=20 GRPO_SEED=42 GRPO_NUM_GENERATIONS=4
export GRPO_MAX_COMPLETION_LENGTH=1024 GRPO_GLOBAL_BATCH_SIZE=256

mkdir -p "$out/diagnostics"
exec 9>"$out/queue.lock"
flock -n 9
test -d "$dataset" && test -r "$profile15" && test -r "$profile7"

note() {
    printf '[%(%F %T %z)T] %s\n' -1 "$*" | tee -a "$out/queue-state.log"
}

previous_active() {
    local file pid command
    for file in "$source"/lane-*.pid "$source"/recovery-*.pid; do
        [[ -f "$file" ]] || continue
        pid=$(cat "$file")
        command=$(ps -p "$pid" -o args= 2>/dev/null || true)
        if [[ $command == *run_qwen3_graph_study.sh* && $command == *"${previous##*/}"* ]]; then
            return 0
        fi
    done
    return 1
}

wait_for_gpus() {
    local devices=$1
    until nvidia-smi --id="$devices" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits \
        | awk -F, '$1 >= 2048 || $2 >= 10 { busy=1 } END { exit (busy || NR == 0) }'; do
        sleep 30
    done
}

run_one() {
    local target="$1" tag="$2" model="$3" profile="$4" mode="$5" devices="$6" micro="$7" rollout="$8"
    local status=0
    note "$tag/$mode on GPUs $devices"
    CUDA_VISIBLE_DEVICES="$devices" GRPO_BATCH_SIZE="$micro" GRPO_STEPS_PER_GENERATION="$rollout" \
        bash scripts/grpo/run_native_fixed_study.sh "$model" "$dataset" "$mode" "$profile" "$target/$tag/$mode" \
        2>&1 | tee "$target/$tag-$mode.log" || status=$?
    printf '%s\n' "$status" > "$target/$tag-$mode.exit"
    flock "$target/summary.lock" python tools/summarize_native_fixed_grpo.py "$target"
    return "$status"
}

run_parallel() {
    local tag="$1" model="$2" profile="$3" micro="$4" rollout="$5" i pid status=0
    local pids=()
    for i in "${!modes[@]}"; do
        run_one "$out" "$tag" "$model" "$profile" "${modes[i]}" "${pairs[i]}" "$micro" "$rollout" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    return "$status"
}

smoke7() {
    local devices="$1" tag="$2"
    CUDA_VISIBLE_DEVICES="$devices" GRPO_BATCH_SIZE=2 GRPO_STEPS_PER_GENERATION=16 \
        GRPO_MAX_STEPS=1 GRPO_PROFILE_PHASES=true \
        bash scripts/grpo/run_native_fixed_study.sh "$model7" "$dataset" fixed_mean_bias16 "$profile7" \
        "$out/diagnostics/$tag" 2>&1 | tee "$out/diagnostics/$tag.log"
}

note 'Waiting for the three existing Qwen3 training and evaluation lanes.'
while previous_active; do sleep 30; done
wait_for_gpus 1,2,3,4,6,7
note 'Starting the three parallel Qwen2.5-Math-1.5B runs.'
run_parallel qwen2.5-math-1p5 "$model15" "$profile15" 4 8 || note 'A 1.5B run failed. See the individual exit files.'

wait_for_gpus 1,2,3,4,6,7
note 'Checking one full 7B mean16 update on two GPUs.'
if smoke7 3,7 math-7b-smoke-2gpu; then
    note 'Two-GPU 7B smoke passed. Starting the three parallel 20-step runs.'
    if run_parallel qwen2.5-math-7b "$model7" "$profile7" 2 16; then
        note 'Math queues complete.'
        exit 0
    fi
    for mode in "${modes[@]}"; do
        if [[ $(cat "$out/qwen2.5-math-7b-$mode.exit") != 0 ]] && \
            ! rg -qi "$memory_error" "$out/qwen2.5-math-7b-$mode.log"; then
            note "7B/$mode failed outside the memory fallback. See its log."
            exit 1
        fi
    done
elif ! rg -qi "$memory_error" "$out/diagnostics/math-7b-smoke-2gpu.log"; then
    note '7B smoke failed outside the memory fallback. See the smoke log.'
    exit 1
fi

note 'The two-GPU 7B route ran out of memory. Trying four GPUs with the same global optimizer batch.'
wait_for_gpus 1,2,4,6
smoke7 1,2,4,6 math-7b-smoke-4gpu
fallback="$out/fallback-4gpu"
mkdir -p "$fallback"
for mode in "${modes[@]}"; do
    run_one "$fallback" qwen2.5-math-7b "$model7" "$profile7" "$mode" 1,2,4,6 2 16
done
note 'Math queues complete.'
