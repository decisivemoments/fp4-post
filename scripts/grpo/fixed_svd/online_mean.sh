#!/bin/bash
set -euo pipefail
[[ -n "$TMUX" ]]
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for arm in B D; do
    .conda-fp4/bin/python -u scripts/grpo/fixed_svd/online_mean.py "$arm" >"$arm.log" 2>&1 &
    jobs+=($!)
done
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
echo "$(date -Is) CPU exit $rc"
exit "$rc"
