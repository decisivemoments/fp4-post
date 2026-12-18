#!/bin/bash
set -euo pipefail
source scripts/grpo/fixed_svd/p0_env.sh
worker() {
    local gpu=$1 arm=$2 t=$3 step
    export CUDA_VISIBLE_DEVICES=$gpu TRITON_CACHE_DIR="$r/cache-$gpu"
    for step in 600 700 500 1000 450; do
        used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        ((used<100)) || { echo "busy $gpu"; return 1; }
        echo "$(date -Is) GPU $gpu $arm $step $t"
        .conda-fp4/bin/python -u scripts/grpo/fixed_svd/mean_replay.py "$base" "$arm" "$step" "$t" >"$t-$arm$step.log" 2>&1
    done
}
worker 1 B thinking & jobs+=($!)
worker 2 D thinking & jobs+=($!)
worker 3 B nonthinking & jobs+=($!)
worker 4 D nonthinking & jobs+=($!)
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
if ((rc)); then echo "$(date -Is) replay failed"; exit 1; fi
python3 scripts/grpo/fixed_svd/long_summary.py >long.tmp
mv long.tmp long.csv
echo "$(date -Is) replay exit 0"
