#!/bin/bash
set -euo pipefail
[[ -n "$TMUX" ]]
r=$(pwd -P)
cd "$r"
echo "$(date -Is) waiting for Pro evaluations"
while tmux has-session -t =pro-thinking-1218 2>/dev/null || tmux has-session -t =pro-four-1218 2>/dev/null || tmux has-session -t =pro-recheck-1218 2>/dev/null; do sleep 15; done
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$r/src:$r/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export METIS_NATIVE_FP4_QUANTIZER=te PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
base=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B
worker() {
    local gpu=$1 arm=$2 step
    shift 2
    export CUDA_VISIBLE_DEVICES=$gpu TRITON_CACHE_DIR="$r/cache-$gpu"
    for step in "$@"; do
        while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) > 100 )); do sleep 20; done
        echo "$(date -Is) GPU $gpu $arm $step"
        .conda-fp4/bin/python -u scripts/grpo/fixed_svd/mean_replay.py "$base" "$arm" "$step" >"$arm$step.log" 2>&1
    done
}
worker 1 B 600 500 450 & jobs+=($!)
worker 2 D 600 500 450 & jobs+=($!)
worker 3 B 700 1000 & jobs+=($!)
worker 4 D 700 1000 & jobs+=($!)
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
if ((rc)); then echo "$(date -Is) replay failed"; exit 1; fi
python3 scripts/grpo/fixed_svd/mean_compare.py >replay.tmp
mv replay.tmp replay.csv
echo "$(date -Is) replay exit 0"
