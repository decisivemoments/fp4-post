#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?Supply the probe directory}" && pwd -P)
shift
gpus=("$@")
steps=(200 300 400)
(( ${#gpus[@]} == ${#steps[@]} ))
repo=/home/zhangjunyi/pro/fp4-post
cd "$repo"
panel=outputs/grpo/native-moving-panel-2026-12-12
code="$repo/$panel/code-panel"
experiment="$panel/qwen3-06/moving_mean_64_w_svd"
checkpoint_dir="$experiment/resume-200-to-2253-save10/batch-32-rollout-128/train"
heldout="$experiment/heldout-200-300-400-2026-12-14.42XvuW"
records="$(cat "$heldout/step-300/complete")/records.jsonl"

export PATH="$code/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TZ=Asia/Shanghai OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
exec >>"$root/queue.log" 2>&1
sha256sum "$records"
pids=()
for i in "${!steps[@]}"; do
    step=${steps[i]}
    checkpoint="$checkpoint_dir/checkpoint-$step"
    out="$root/step-$step"
    mkdir "$out"
    cmd=(python "$root/code/compare_native_grpo_backward.py"
        --model /cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B
        --checkpoint "$checkpoint" --records "$records"
        --shard outputs/assets/deepmath-grpo/train-00003-of-00010.parquet
        --batches 3 --output "$out/gradients.jsonl")
    printf '%q ' env "CUDA_VISIBLE_DEVICES=${gpus[i]}" "${cmd[@]}" > "$out/command.txt"
    printf '\n' >> "$out/command.txt"
    printf '%s step=%s gpu=%s start\n' "$(date -Is)" "$step" "${gpus[i]}"
    (
        CUDA_VISIBLE_DEVICES="${gpus[i]}" "${cmd[@]}" > "$out/run.log" 2>&1
        printf '%s step=%s complete\n' "$(date -Is)" "$step"
    ) &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
(( failed == 0 ))
printf '%s backward probe complete\n' "$(date -Is)"
