#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?Supply the evaluation directory}" && pwd -P)
repo=/home/zhangjunyi/pro/fp4-post
cd "$repo"
panel=outputs/grpo/native-moving-panel-2026-12-12
code="$repo/$panel/code-panel"
checkpoint_dir="$panel/qwen3-06/moving_mean_64_w_svd/resume-200-to-2253-save10/batch-32-rollout-128/train"
model=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B

export PATH="$code/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TZ=Asia/Shanghai OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${2:?GPU index}"
exec >>"$root/controls.log" 2>&1
start=$SECONDS
done_count=0
for step in 300 400 200; do
    for mode in baseline mean_amax mean amax; do
        if [[ -s "$root/control-checkpoint-$step-$mode.npz" ]]; then continue; fi
        echo "$(date -Is) step=$step mode=$mode start"
        python -u "$root/code/probe_ratio_controls.py" "$root" "$checkpoint_dir/checkpoint-$step" "$model" "$mode"
        done_count=$((done_count+1))
        echo "$(date -Is) finished=$done_count/12 elapsed=$((SECONDS-start))s eta=$(((SECONDS-start)*(12-done_count)/done_count))s"
    done
done
