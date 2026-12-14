#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?Supply the evaluation directory}" && pwd -P)
shift
gpus=("$@")
steps=(200 300 400)
(( ${#gpus[@]} == ${#steps[@]} ))
repo=/home/zhangjunyi/pro/fp4-post
cd "$repo"
panel=outputs/grpo/native-moving-panel-2026-12-12
code="$repo/$panel/code-panel"
checkpoint_dir="$panel/qwen3-06/moving_mean_64_w_svd/resume-200-to-2253-save10/batch-32-rollout-128/train"
shard=outputs/assets/deepmath-grpo/train-00003-of-00010.parquet
model=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B

export PATH="$code/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TZ=Asia/Shanghai OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
exec >>"$root/queue.log" 2>&1
extra=()
if [[ -n "${CALIBRATION_ROOT:-}" ]]; then extra+=("$CALIBRATION_ROOT"); fi
pids=()
for i in "${!steps[@]}"; do
    step=${steps[i]}
    echo "$(date -Is) step=$step gpu=${gpus[i]}"
    CUDA_VISIBLE_DEVICES="${gpus[i]}" python -u "$root/code/probe_native_grpo_ratio.py" "$root" \
        "$checkpoint_dir/checkpoint-$step" "$model" "$shard" "${extra[@]}" >"$root/$step.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
echo "$(date -Is) failed=$failed"
exit "$failed"
