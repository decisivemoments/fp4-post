#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf 'Usage: %s RUN_ROOT MODE\n' "$0" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
run=$1
mode=$2
case "$mode" in
    direct|fixed|fixed_mean_bias16) ;;
    *) printf 'Unknown Native FP4 mode: %s\n' "$mode" >&2; exit 2 ;;
esac

model_root=${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}
initial="$run/initial"
graph="$run/graph"
replay=outputs/grpo/scale-mean-study-2026-12-05.14RFE5/validation
dataset="$initial/train"
export GRPO_GENERATION_CUDA_GRAPH=true GRPO_SEED=42 GRPO_MAX_STEPS=20
export GRPO_NUM_GENERATIONS=4 GRPO_MAX_COMPLETION_LENGTH=1024 GRPO_GLOBAL_BATCH_SIZE=256
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$graph"

run_model() {
    local tag="$1" model="$2" profile="$3" microbatch="$4" rollout_steps="$5" status=0
    GRPO_BATCH_SIZE="$microbatch" GRPO_STEPS_PER_GENERATION="$rollout_steps" \
        bash scripts/grpo/run_native_fixed_study.sh "$model" "$dataset" "$mode" "$profile" "$graph/$tag/$mode" \
        2>&1 | tee "$graph/$tag-$mode.log" || status=$?
    printf '%s\n' "$status" > "$graph/$tag-$mode.exit"
    return "$status"
}

qwen06="$model_root/Qwen3-0.6B-Base"
qwen17="$model_root/Qwen3-1.7B-Base"
cal06="$replay/Qwen3-0.6B-Base/replay-inputs.pt"
cal17="$initial/qwen3-1p7-replay/replay-inputs.pt"

case "${QWEN3_START_AT:-qwen3-0p6}" in
    qwen3-0p6)
        run_model qwen3-0p6 "$qwen06" "$cal06" 8 4
        run_model qwen3-1p7 "$qwen17" "$cal17" 4 8
        ;;
    qwen3-1p7) run_model qwen3-1p7 "$qwen17" "$cal17" 4 8 ;;
    heldout) ;;
    *) printf 'Unknown Qwen3 start phase: %s\n' "$QWEN3_START_AT" >&2; exit 2 ;;
esac

evaluate() {
    local tag="$1" model="$2" profile="$3" training_root="$4" checkpoint=()
    for step in 0 20; do
        if (( step )); then checkpoint=(--checkpoint "$training_root/$tag/$mode/checkpoint-$step"); fi
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}" python tools/eval_native_fixed_grpo.py \
            --model "$model" --calibration "$profile" --mode "$mode" --cuda-graph \
            --shard outputs/assets/deepmath-grpo/train-00003-of-00010.parquet \
            --output "$graph/heldout/$tag/$mode/step-$step.jsonl" "${checkpoint[@]}" \
            2>&1 | tee "$graph/heldout-$tag-$mode-$step.log"
    done
}

evaluate qwen2.5-0p5 outputs/assets/Qwen2.5-0.5B-Instruct "$replay/Qwen2.5-0.5B-Instruct/replay-inputs.pt" "$initial"
evaluate qwen3-0p6 "$qwen06" "$cal06" "$graph"
evaluate qwen3-1p7 "$qwen17" "$cal17" "$graph"
