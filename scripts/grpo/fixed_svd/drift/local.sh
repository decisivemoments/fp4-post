#!/usr/bin/env bash
set -euo pipefail
d=$(realpath "$1")
p="$d/local/scripts/grpo/fixed_svd/drift"
code=$d/code
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$d:$code:$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TZ=Asia/Shanghai PYTORCH_ALLOC_CONF=expandable_segments:True
jobs=(base-0 amax-200 amax-300 amax-400 amax-450 mean64-300 mean64-400 mean64-450)
pids=()
for gpu in "${!jobs[@]}"; do
    job=${jobs[gpu]}
    CUDA_VISIBLE_DEVICES=$gpu "$code/.conda-fp4/bin/python" -u "$p/drift.py" "$d" "$job" local >"$d/$job.local.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
