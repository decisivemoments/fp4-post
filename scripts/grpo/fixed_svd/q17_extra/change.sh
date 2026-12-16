#!/bin/bash
set -eo pipefail
[[ -n "$TMUX" && $(hostname) == kvcache3--* ]]
w=$1
root=$(realpath "$2")
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$root"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export PYTHONPATH="$root/code/src:${PYTHONPATH:-}"
for step in 200 300; do
    until [[ -s ../q17-nothink-fixed-post2-1215/batch-16/train/checkpoint-$step/resume-ready.json ]]; do sleep 30; done
    echo "$(date -Is) start $step"
    nice -n 15 "$w/runtime/envs/fp4-ppu/bin/python" -u scripts/grpo/fixed_svd/q17_extra/qchange.py "$root" "$step"
    echo "$(date -Is) done $step"
done
