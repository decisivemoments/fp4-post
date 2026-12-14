#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$1" && pwd -P)
export CUDA_VISIBLE_DEVICES=$2
shift 2
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$root/code/src:$root/code/src/grpo:$root/code/tools:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
for model in "$@"; do
    if [[ ! -f "$root/$model/done.json" ]]; then
        .conda-fp4/bin/python -u "$root/code/tools/replay_fixed_width.py" "$root" "$model"
    fi
done
