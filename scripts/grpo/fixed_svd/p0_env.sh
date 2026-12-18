#!/bin/bash
set -euo pipefail
[[ -n "$TMUX" ]]
r=$(pwd -P)
cd "$r"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$r/src:$r/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export METIS_NATIVE_FP4_QUANTIZER=te PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
base=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B
