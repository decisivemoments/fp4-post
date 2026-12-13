#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    printf 'Usage: %s OUTPUT_ROOT MODEL_TAG [MODEL_TAG ...]\n' "$0" >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out=$1
shift
: "${CUDA_VISIBLE_DEVICES:?Select one GPU for this lane}"
models="${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}"
data=outputs/assets/deepmath-grpo
metadata=outputs/assets/deepmath-103K/data/train-00000-of-00010.parquet
mkdir -p "$out/calibration" "$out/step0" "$out/triton"
export TRITON_CACHE_DIR="$PWD/$out/triton"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
IFS=, read -ra modes <<< "${STEP0_MODES:-fixed,fixed_peak_bypass16,fixed_variance_bypass16,fixed_error_bypass16,fixed_advantage_bypass16,dynamic_peak_bypass16}"

for tag in "$@"; do
    case "$tag" in
        qwen2.5-0p5) model=outputs/assets/Qwen2.5-0.5B-Instruct ;;
        qwen2.5-math-1p5) model="$models/Qwen2.5-Math-1.5B" ;;
        qwen2.5-math-7b) model="$models/Qwen2.5-Math-7B" ;;
        qwen3-0p6) model="$models/Qwen3-0.6B-Base" ;;
        qwen3-1p7) model="$models/Qwen3-1.7B-Base" ;;
        qwen3-4b) model="$models/Qwen3-4B" ;;
        *) printf 'Unknown model tag: %s\n' "$tag" >&2; exit 2 ;;
    esac
    calibration="$out/calibration/$tag"
    mkdir "$calibration"
    printf '%s calibrating on GPU %s\n' "$tag" "$CUDA_VISIBLE_DEVICES"
    status=0
    python -u tools/calibrate_advantage_bypass.py --model "$model" \
        --shard "$data/train-00000-of-00010.parquet" --metadata "$metadata" --output "$calibration" \
        --count "${CAL_COUNT:-48}" --batch "${CAL_BATCH:-8}" --generations "${CAL_GENERATIONS:-8}" \
        --score-groups "${CAL_SCORE_GROUPS:-8}" --score-batch "${CAL_SCORE_BATCH:-2}" \
        --max-new-tokens "${CAL_MAX_COMPLETION_LENGTH:-1024}" 2>&1 | tee "$calibration/run.log" || status=$?
    printf '%s\n' "$status" > "$calibration/run.exit"
    (( status == 0 )) || exit "$status"

    mkdir -p "$out/step0/$tag"
    for mode in "${modes[@]}"; do
        target="$out/step0/$tag/$mode"
        mkdir "$target"
        printf '%s %s evaluating on GPU %s\n' "$tag" "$mode" "$CUDA_VISIBLE_DEVICES"
        status=0
        python -u tools/eval_native_fixed_grpo.py --model "$model" --mode "$mode" \
            --calibration "$calibration/profiles.pt" --shard "$data/train-00003-of-00010.parquet" \
            --output "$target/step-0.jsonl" --count "${STEP0_COUNT:-32}" --batch "${STEP0_BATCH:-16}" \
            --generations "${STEP0_GENERATIONS:-4}" --max-new-tokens "${STEP0_MAX_COMPLETION_LENGTH:-1024}" \
            --seed "${STEP0_SEED:-42}" --cuda-graph --capture-tim --fused-rowwise \
            2>&1 | tee "$target/run.log" || status=$?
        printf '%s\n' "$status" > "$target/run.exit"
        (( status == 0 )) || exit "$status"
    done
done
