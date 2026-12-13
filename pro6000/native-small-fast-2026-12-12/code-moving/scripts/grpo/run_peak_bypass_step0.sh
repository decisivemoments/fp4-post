#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf 'Usage: %s qwen2.5-0p5|qwen2.5-math-1p5 OUTPUT_ROOT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
tag=$1
out=$2
: "${CUDA_VISIBLE_DEVICES:?Select one GPU for the step-0 rollout panel}"
archive=outputs/grpo/scale-mean-study-2026-12-05.14RFE5
case "$tag" in
    qwen2.5-0p5)
        model=outputs/assets/Qwen2.5-0.5B-Instruct
        calibration="$archive/validation/Qwen2.5-0.5B-Instruct/replay-inputs.pt"
        ;;
    qwen2.5-math-1p5)
        model="${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}/Qwen2.5-Math-1.5B"
        calibration="$archive/bypass/Qwen2.5-Math-1.5B/replay-inputs.pt"
        ;;
    *) printf 'Unknown model tag: %s\n' "$tag" >&2; exit 2 ;;
esac
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
count=${STEP0_COUNT:-64}
generations=${STEP0_GENERATIONS:-4}
limit=${STEP0_MAX_COMPLETION_LENGTH:-1024}
IFS=, read -ra modes <<< "${STEP0_MODES:-direct,fixed,fixed_mean_bias16,fixed_peak_bypass16}"
mkdir -p "$out/$tag"
exec 9>"$out/$tag/queue.lock"
flock -n 9
for mode in "${modes[@]}"; do
    target="$out/$tag/$mode"
    mkdir "$target"
    printf '%s %s on GPU %s (%s questions × %s completions)\n' "$tag" "$mode" "$CUDA_VISIBLE_DEVICES" "$count" "$generations"
    status=0
    python -u tools/eval_native_fixed_grpo.py --model "$model" --calibration "$calibration" --mode "$mode" \
        --shard outputs/assets/deepmath-grpo/train-00003-of-00010.parquet --output "$target/step-0.jsonl" \
        --count "$count" --batch "${STEP0_BATCH:-8}" --generations "$generations" --max-new-tokens "$limit" \
        --seed "${STEP0_SEED:-42}" --cuda-graph --capture-tim 2>&1 | tee "$target/run.log" || status=$?
    printf '%s\n' "$status" > "$target/run.exit"
    (( status == 0 )) || exit "$status"
done
