#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

out=${1:?Specify an experiment directory under outputs/grpo}
tag=${2:?Specify a model tag}
source=outputs/grpo/native-advantage-bypass-2026-12-07.NXGVVk/calibration/$tag
: "${CUDA_VISIBLE_DEVICES:?Select one GPU}"
models=${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}
limit=1024
case "$tag" in
    qwen2.5-0p5) model=outputs/assets/Qwen2.5-0.5B-Instruct ;;
    qwen2.5-math-1p5) model="$models/Qwen2.5-Math-1.5B" ;;
    qwen2.5-math-7b) model="$models/Qwen2.5-Math-7B" ;;
    qwen3-0p6) model="$models/Qwen3-0.6B-Base" ;;
    qwen3-1p7) model="$models/Qwen3-1.7B-Base" ;;
    qwen3-4b) model="$models/Qwen3-4B"; limit=2048 ;;
    *) printf 'Unknown model tag: %s\n' "$tag" >&2; exit 2 ;;
esac
export PATH="$PWD/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/src:$PWD/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages:${PYTHONPATH:-}"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TRITON_CACHE_DIR="$PWD/$out/triton"
count=${BYPASS_COUNT:-128}
batch=${BYPASS_BATCH:-16}
limit=${BYPASS_MAX_NEW_TOKENS:-$limit}
read -r -a seeds <<< "${BYPASS_SEEDS:-42 43 44}"
modes=(fixed fixed_variance_bypass16 fixed_residual_l2_bypass16 fixed_error_bypass16)
shard=outputs/assets/deepmath-grpo/train-00003-of-00010.parquet
calibration="$out/calibration/$tag"
mkdir -p "$out/calibration" "$out/triton" "$out/rollout/$tag"
exec 9>"$out/rollout/$tag/lane.lock"
flock -n 9
if [[ ! -f "$calibration/complete" ]]; then
    mkdir -p "$calibration"
    python -u tools/calibrate_bypass_residual_l2.py --model "$model" --source "$source" \
        --output "$calibration" 2>&1 | tee "$calibration/run.log"
    touch "$calibration/complete"
fi
for index in "${!seeds[@]}"; do
    seed=${seeds[index]}
    for offset in "${!modes[@]}"; do
        mode=${modes[(index + offset) % ${#modes[@]}]}
        target="$out/rollout/$tag/seed-$seed/$mode"
        if [[ -f "$target/run.exit" && $(<"$target/run.exit") == 0 ]]; then
            continue
        fi
        mkdir -p "${target%/*}"
        if [[ -e "$target" ]]; then
            mv "$target" "$(mktemp -d "${target}.failed.XXXXXX")/attempt"
        fi
        mkdir "$target"
        printf '%s %s seed=%s GPU=%s\n' "$tag" "$mode" "$seed" "$CUDA_VISIBLE_DEVICES"
        status=0
        python -u tools/eval_native_fixed_grpo.py --model "$model" --mode "$mode" \
            --calibration "$calibration/profiles.pt" --shard "$shard" \
            --prompt-manifest "$out/prompts.json" --output "$target/step-0.jsonl" \
            --count "$count" --batch "$batch" --generations 4 --max-new-tokens "$limit" \
            --seed "$seed" --cuda-graph --capture-timing --fused-rowwise \
            2>&1 | tee "$target/run.log" || status=$?
        printf '%s\n' "$status" > "$target/run.exit"
        (( status == 0 )) || exit "$status"
    done
done
