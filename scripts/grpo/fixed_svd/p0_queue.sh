#!/bin/bash
set -euo pipefail
source scripts/grpo/fixed_svd/p0_env.sh
p=scripts/grpo/fixed_svd
echo "$(date -Is) preparing panel"
CUDA_VISIBLE_DEVICES="" .conda-fp4/bin/python -u "$p/p0_panel.py"
echo "$(date -Is) waiting for long replay"
while tmux has-session -t =q06-long-1218 2>/dev/null; do sleep 10; done
worker() {
    local gpu=$1 i used
    export CUDA_VISIBLE_DEVICES=$gpu TRITON_CACHE_DIR="$r/cache-$gpu"
    for ((i=gpu-1;i<26;i+=4)); do
        used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        ((used<100)) || { echo "busy $gpu"; return 1; }
        echo "$(date -Is) GPU $gpu job $i/26"
        .conda-fp4/bin/python -u "$p/p0_eval.py" "$base" "$i" >>"job-$i.log" 2>&1
    done
}
for gpu in 1 2 3 4; do worker "$gpu" & jobs+=($!); done
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
if ((rc)); then echo "$(date -Is) failed"; exit 1; fi
python3 "$p/p0_eval.py" summary
echo "$(date -Is) exit 0"
