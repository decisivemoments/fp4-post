#!/bin/bash
set -euo pipefail
r=$(realpath "$1")
cd /home/zhangjunyi/pro/fp4-post
code=$r
export PATH="$code/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True
base=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B
gpu=${2:?device}
used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
((used<100))
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
echo "$(date -Is) gpu=$gpu"
CUDA_VISIBLE_DEVICES=$gpu python -u "$r/scripts/grpo/fixed_svd/${PROBE:-forward_probe}.py" "$r" "$base" "${3:-D}" "${4:-1000}"
