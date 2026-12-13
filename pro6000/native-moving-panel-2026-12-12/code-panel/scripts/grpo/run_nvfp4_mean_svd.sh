#!/usr/bin/env bash
set -euo pipefail

root=${1:?Usage: run_nvfp4_mean_svd.sh OUTPUT_ROOT [smoke|sweep]}
action=${2:-sweep}
code="$root/code/study_nvfp4_mean_svd.py"
if [[ ! -f "$code" ]]; then
    code=tools/study_nvfp4_mean_svd.py
fi
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${NVFP4_TE_RUNTIME:-/tmp/fp4-te-runtime}:src:src/grpo:tools${PYTHONPATH:+:$PYTHONPATH}"
export NVFP4_EXTRA_SITE="${NVFP4_EXTRA_SITE:-$PWD/.conda-fp4/lib/python3.12/site-packages}"
python_bin=${NVFP4_PYTHON:-/usr/bin/python3}

base=outputs/grpo/scale-mean-study-2026-12-05.14RFE5/validation
extended=outputs/grpo/nvfp4-prefill-fixed-2026-12-07.WrNwnX/trajectories
four_b=outputs/grpo/nvfp4-prefill-fixed-2026-12-07-qwen3-4b.X9fPoR/trajectories
models=(Qwen2.5-0.5B-Instruct Qwen3-0.6B-Base Qwen2.5-Math-1.5B Qwen3-1.7B-Base Qwen3-4B Qwen2.5-Math-7B)
inputs=("$base" "$base" "$extended" "$extended" "$four_b" "$extended")
IFS=, read -ra gpus <<< "${NVFP4_SWEEP_GPUS:-1,2,3,4,6,7}"

run_case() {
    local index=$1
    local output=$2
    shift 2
    CUDA_VISIBLE_DEVICES="${gpus[$index]}" "$python_bin" -u -c '
import os, runpy, sys
sys.path.append(os.environ["NVFP4_EXTRA_SITE"])
path = sys.argv.pop(1)
runpy.run_path(path, run_name="__main__")
' "$code" --input "${inputs[$index]}/${models[$index]}/replay-inputs.pt" \
        --output "$output" --rank 64 "$@"
}

mkdir -p "$root"
if [[ "$action" == smoke ]]; then
    run_case 1 "$root/smoke" --smoke > "$root/smoke.log" 2>&1
    exit
fi
[[ "$action" == sweep && "${#gpus[@]}" -eq "${#models[@]}" ]]
for index in "${!models[@]}"; do
    test -r "${inputs[$index]}/${models[$index]}/replay-inputs.pt"
done

pids=()
for index in "${!models[@]}"; do
    model=${models[$index]}
    printf '%s start %s gpu=%s\n' "$(date -Is)" "$model" "${gpus[$index]}"
    run_case "$index" "$root/$model" > "$root/$model.log" 2>&1 &
    pids+=("$!")
done

failed=0
for index in "${!pids[@]}"; do
    if wait "${pids[$index]}"; then
        printf '%s complete %s\n' "$(date -Is)" "${models[$index]}"
    else
        printf '%s failed %s status=%s\n' "$(date -Is)" "${models[$index]}" "$?"
        failed=1
    fi
done
exit "$failed"
