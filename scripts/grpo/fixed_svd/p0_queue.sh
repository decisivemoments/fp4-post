#!/bin/bash
set -euo pipefail
source scripts/grpo/fixed_svd/p0_env.sh
p=scripts/grpo/fixed_svd
echo "$(date -Is) preparing panel"
CUDA_VISIBLE_DEVICES="" .conda-fp4/bin/python -u "$p/p0_panel.py"
mkdir claims
worker() {
    local gpu=$1 i free
    export CUDA_VISIBLE_DEVICES=$gpu TRITON_CACHE_DIR="$r/cache-$gpu"
    if ((gpu>=1 && gpu<=4)); then
        while tmux has-session -t =q06-long-1218 2>/dev/null; do sleep 5; done
    fi
    for ((i=0;i<52;i++)); do
        if ! mkdir "claims/$i" 2>/dev/null; then continue; fi
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        ((free>48000)) || { echo "busy $gpu"; return 1; }
        echo "$(date -Is) GPU $gpu job $i of 0-51"
        .conda-fp4/bin/python -u "$p/p0_eval.py" "$base" "$i" >>"job-$i.log" 2>&1
        touch "claims/$i/done"
    done
}
for gpu in 0 5 6 7 1 2 3 4; do worker "$gpu" & jobs+=($!); done
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
if ((rc)); then echo "$(date -Is) failed"; exit 1; fi
python3 "$p/p0_eval.py" summary
echo "$(date -Is) exit 0"
