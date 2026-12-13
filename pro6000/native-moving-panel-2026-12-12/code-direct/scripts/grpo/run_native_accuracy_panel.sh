#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export PATH="$PWD/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/src:$PWD/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages:${PYTHONPATH:-}"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4

g8=outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb
fixed=outputs/grpo/native-fixed-mean16-2026-12-06
math=outputs/grpo/qwen2.5-math-native-graph-2026-12-06
model_root=${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}
shard=outputs/assets/deepmath-grpo/train-00003-of-00010.parquet

tag=$1
suite=${FP4_ACCURACY_SUITE:-heldout}
case "$suite" in heldout|downstream|downstream-bf16) ;; *) exit 2 ;; esac
if [[ "$tag" == queue ]]; then
    gpu_list=${2:-0,1,2,3,4,6}
    IFS=, read -r -a gpus <<< "$gpu_list"
    tags=(qwen3-4b qwen2.5-math-7b qwen2.5-math-1p5 qwen3-1p7 qwen3-0p6 qwen2.5-0p5)
    if [[ -n "${FP4_ACCURACY_MODELS:-}" ]]; then
        read -r -a tags <<< "$FP4_ACCURACY_MODELS"
    fi
    [[ "${#gpus[@]}" == "${#tags[@]}" ]]
    pids=()
    for i in "${!tags[@]}"; do
        (
            export CUDA_VISIBLE_DEVICES="${gpus[i]}"
            tag="${tags[i]}"
            status=0
            jobs=(direct:0 direct:20 dynamic_local_mean_16:20)
            if [[ "$suite" != downstream-bf16 ]]; then
                jobs+=(fixed_mean_bias16:0 fixed_mean_bias16:20)
            fi
            for job in "${jobs[@]}"; do
                if [[ "$tag:$job" == qwen3-4b:fixed_mean_bias16:20 ]]; then
                    continue
                fi
                printf '%s %s GPU=%s\n' "$tag" "$job" "$CUDA_VISIBLE_DEVICES"
                bash "$0" "$tag" "${job%:*}" "${job#*:}" || status=1
            done
            exit "$status"
        ) >> "$g8/accuracy-$suite-${tags[i]}.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
    exit "$status"
fi
mode=$2
step=$3
case "$tag" in
    qwen2.5-0p5) model=outputs/assets/Qwen2.5-0.5B-Instruct ;;
    qwen3-0p6) model="$model_root/Qwen3-0.6B-Base" ;;
    qwen3-1p7) model="$model_root/Qwen3-1.7B-Base" ;;
    qwen3-4b) model="$model_root/Qwen3-4B" ;;
    qwen2.5-math-1p5) model="$model_root/Qwen2.5-Math-1.5B" ;;
    qwen2.5-math-7b) model="$model_root/Qwen2.5-Math-7B" ;;
    *) exit 2 ;;
esac
calibration=()
case "$mode" in
    direct) results="$g8/direct-g8"; training="$results" ;;
    dynamic_local_mean_16) results="$g8/dynamic-local-mean16-g8"; training="$results" ;;
    fixed_mean_bias16)
        results="$fixed/graph"
        training="$results"
        profile="outputs/grpo/scale-mean-study-2026-12-05.14RFE5/validation/${model##*/}/replay-inputs.pt"
        case "$tag" in
            qwen2.5-0p5) training="$fixed/initial" ;;
            qwen3-1p7) profile="$fixed/initial/qwen3-1p7-replay/replay-inputs.pt" ;;
            qwen3-4b)
                [[ "$step" == 0 ]] || exit 2
                results="$g8"
                profile="outputs/grpo/scale-mean-study-2026-12-07-qwen3-4b.tPRabd/validation/Qwen3-4B/replay-inputs.pt"
                ;;
            qwen2.5-math-1p5)
                results="$math"; training="$math"
                profile=outputs/grpo/scale-mean-study-2026-12-05.14RFE5/bypass/Qwen2.5-Math-1.5B/replay-inputs.pt
                ;;
            qwen2.5-math-7b)
                results="$math"; training="$math/fallback-4gpu"
                profile="$math/calibration-7b/replay-inputs.pt"
                ;;
        esac
        calibration=(--calibration "$profile")
        ;;
    *) exit 2 ;;
esac

checkpoint=()
if [[ "$step" == 20 ]]; then
    checkpoint=(--checkpoint "$training/$tag/$mode/checkpoint-20")
elif [[ "$step" != 0 ]]; then
    exit 2
fi

if [[ "$suite" == downstream || "$suite" == downstream-bf16 ]]; then
    out="$results/$suite/$tag/$mode/step-$step"
    mkdir -p "$out"
    exec {eval_lock}> "$out/.eval.lock"
    flock "$eval_lock"
    if [[ -f "$out/complete" ]]; then
        printf 'Reusing %s\n' "$out"
        exit 0
    fi
    attempt=$(mktemp -d "$out/attempt.XXXXXX")
    export PYTHONPATH="$PWD/tools:$PYTHONPATH"
    export FP4_EVALSCOPE_RUNTIME=${FP4_EVALSCOPE_RUNTIME:-/tmp/fp4-evalscope-1.15.1}
    inference=(--mode "$mode" "${calibration[@]}")
    if [[ "$suite" == downstream-bf16 ]]; then
        tuning="$g8/downstream-bf16-batches/$tag.json"
        mkdir -p "$(dirname "$tuning")"
        if [[ ! -f "$tuning" ]]; then
            python tools/bench_bf16_downstream_batch.py --model "$model" \
                --checkpoint "$g8/direct-g8/$tag/direct/checkpoint-20" --output "$tuning"
        fi
        batch=$(python - "$tuning" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    batch = json.load(handle)["selected_batch"]
if not isinstance(batch, int) or batch < 1:
    raise ValueError("No validated BF16 batch")
print(batch)
PY
        )
        inference=(--mode bf16 --batch "$batch"
                   --dataset-cache "$g8/downstream-bf16-dataset-cache")
    fi
    python -c 'import os, runpy, sys; sys.path.append(os.environ["FP4_EVALSCOPE_RUNTIME"]); runpy.run_module("eval_native_downstream", run_name="__main__")' \
        --model "$model" "${inference[@]}" "${checkpoint[@]}" \
        --dataset-manifest outputs/assets/thesis-downstream-evalscope-1.15.1/manifest.json \
        --output "$attempt" 2>&1 | tee "$attempt/run.log"
    printf '%s\n' "$attempt" > "$out/complete"
    exit 0
fi

out="$results/heldout/$tag/$mode/step-$step"
if [[ -f "$out.jsonl" ]] && python - "$out.jsonl" <<'PY'
import json
import sys
from collections import Counter

with open(sys.argv[1]) as handle:
    keys = Counter((row["prompt_id"], row["generation"]) for row in map(json.loads, handle))
prompts = {prompt for prompt, _ in keys}
sys.exit(keys != Counter((prompt, generation) for prompt in prompts for generation in range(4))
         or len(prompts) != 256)
PY
then
    printf 'Reusing %s\n' "$out.jsonl"
    exit 0
fi
mkdir -p "$(dirname "$out")"
attempt=$(mktemp -d "$out.attempt.XXXXXX")
python tools/eval_native_fixed_grpo.py --model "$model" --mode "$mode" "${calibration[@]}" \
    "${checkpoint[@]}" --shard "$shard" --cuda-graph --output "$attempt/records.jsonl" \
    2>&1 | tee "$attempt/run.log"
mv "$attempt/records.jsonl" "$out.jsonl"
