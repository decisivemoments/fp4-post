#!/bin/bash
set -euo pipefail
r=$(realpath "$1")
cd /home/zhangjunyi/pro/fp4-post
code=$r/code
export PATH="$code/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True
base=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B
jobs=()
for spec in 6:D:1000:native 7:D:1000:qdq 1:D:450:native 2:D:450:qdq 3:B:1000:native 4:B:1000:qdq; do
    IFS=: read -r gpu arm step mode <<< "$spec"
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if ((used>100)); then echo "busy $gpu"; continue; fi
    echo "$(date -Is) $spec"
    CUDA_VISIBLE_DEVICES=$gpu python -u "$r/scripts/grpo/fixed_svd/native_pair.py" "$r" "$base" "$arm" "$step" "$mode" >"$r/$step-$arm-$mode.log" 2>&1 &
    jobs+=($!)
done
rc=0
for pid in "${jobs[@]}";do wait "$pid" || rc=1;done
echo "$(date -Is) exit $rc"
exit "$rc"
