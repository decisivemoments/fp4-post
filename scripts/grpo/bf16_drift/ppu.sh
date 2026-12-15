#!/bin/bash
set -eo pipefail
w=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
source "$w/runtime/activate-fp4-ppu.sh"
cd "$(dirname "$0")"
hostname
base=../ppu-32way-direct-and-grpo-2026-12-13
trn=$base/bf16-high-batch/batch-64/train
for name in Qwen3-0.6B Qwen2.5-Math-7B; do
    python profile_mean.py panel "$base/qad-1p7-and-heldout/eval/$name/full_kl/teacher-cache" "$w/$name" "$name.pt" &
done
wait
test -s Qwen3-0.6B.pt
for i in {0..6}; do
    jobs=()
    for step in $((100*i)) $((100*(i+7))); do
        path=$trn/checkpoint-$step
        if ((step==0)); then path=$w/Qwen3-0.6B; fi
        jobs+=("q3-$step=$path")
    done
    CUDA_VISIBLE_DEVICES=$i python profile_mean.py run Qwen3-0.6B.pt 8 "${jobs[@]}" >"gpu$i.log" 2>&1 &
done
wait
ls q3-*.pt | wc -l
