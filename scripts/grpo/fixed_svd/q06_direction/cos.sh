#!/bin/bash
source scripts/grpo/fixed_svd/q06_direction/env.sh "$@"
export ARM=post3
[[ $(hostname) == kvcache5--* && $(cat arm) == post3 ]]
trap 'echo "$(date -Is) exit $?"' EXIT
hostname
sha256sum -c inputs.sha256
sha256sum -c panel.sha256
idle
ppu-smi > devices.log
jobs=()
for i in 0 2 3 4 5 6 7; do
    rank=${#jobs[@]}
    CUDA_VISIBLE_DEVICES=$i "$python" -u "$p/cosine.py" "$rank" > "cos-$rank.log" 2>&1 &
    jobs+=($!)
done
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
