#!/usr/bin/env bash
set -euo pipefail
dest=$(realpath "$1")
recipe=$2
export CUDA_VISIBLE_DEVICES=$3 FIXED_SVD_RECIPE="$recipe"
root=outputs/grpo/qwen06-fixed-svd-200-450-2026-12-14
code=$(realpath "$root/code")
ck="$root/$recipe/batch-32-rollout-128/train/checkpoint-400"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$dest/tools:$code:$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
mkdir -p "$dest/$recipe"
date -Is
sha256sum "$ck/model.safetensors" "$root/profile.pt" > "$dest/$recipe/input.sha256"
"$code/.conda-fp4/bin/python" -u "$dest/scripts/grpo/fixed_svd/downstream.py" \
    --model /cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B --checkpoint "$ck" \
    --mode "fixed_svd_$recipe" --calibration "$root/profile.pt" --datasets math_500 amc \
    --dataset-manifest outputs/assets/thesis-downstream-evalscope-1.15.1/manifest.json \
    --batch 128 --output "$dest/$recipe"
date -Is
