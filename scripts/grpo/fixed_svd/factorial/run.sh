#!/usr/bin/env bash
set -euo pipefail
d=$(realpath "$1")
src=outputs/grpo/qwen06-fixed-svd-200-450-2026-12-14
width=outputs/grpo/qwen06-direct200-width-2026-12-14
p=$d/scripts/grpo/fixed_svd
if [[ $2 == prepare ]]; then
    test ! -e "$d/code"
    cp -a "$src/code" "$d/code"
    cp "$width"/{k0.pt,kall.pt,manifest.json} "$d/"
    cp "$src/checkpoint-guard.py" "$d/"
    cp "$p"/{fixed_svd.py,factorial/observe.py} "$d/code/src/grpo/"
    (cd "$d/code"; .conda-fp4/bin/python "$p/factorial/prepare.py"; .conda-fp4/bin/python -m py_compile src/grpo/{observe,grpo,fixed_svd}.py)
    (cd "$d"; sha256sum *.pt *.py manifest.json code/src/grpo/{observe,grpo,fixed_svd}.py code/scripts/grpo/run_native_{small_fast,fixed_study}.sh > inputs.sha256)
    exit 0
fi
export ABLATION_ARM=$2
case "$2" in
    A) export CUDA_VISIBLE_DEVICES=0,5 ;;
    B) export CUDA_VISIBLE_DEVICES=1,2 ;;
    C) export CUDA_VISIBLE_DEVICES=3,4 ;;
    D) export CUDA_VISIBLE_DEVICES=6,7 ;;
    *) exit 2 ;;
esac
mode=direct
if [[ $2 == C || $2 == D ]]; then mode=moving_mean_64_w_svd; fi
export ALL_PROFILE="$d/kall.pt" ACTIVE_PROFILE="$d/k0.pt"
if [[ $2 == B || $2 == D ]]; then export ACTIVE_PROFILE="$ALL_PROFILE"; fi
export TZ=Asia/Shanghai PYTORCH_ALLOC_CONF=expandable_segments:True
export GRPO_MAX_STEPS=450 GRPO_SAVE_STEPS=10 GRPO_SAVE_ONLY_MODEL=false GRPO_RESUME=false GRPO_LR_SCHEDULER=constant
run="$d/$2"
mkdir "$run"
cd "$d/code"
echo "$(date -Is) arm=$2 gpus=$CUDA_VISIBLE_DEVICES mode=$mode profile=$ACTIVE_PROFILE"
bash scripts/grpo/run_native_small_fast.sh "$run" /cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B "$mode" 16:128
