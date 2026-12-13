#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

run_root=${1:?Usage: run_native_response_repair.sh outputs/grpo/native-direct-g8-response-repair/RUN GPU...}
shift
panel_args=()
if [[ ${1:-} == --panel ]]; then
    [[ $# == 5 ]] || { printf '%s\n' 'Usage: ROOT --panel initial|retry MODEL_INDEX SEED GPU' >&2; exit 2; }
    panel_args=("$@")
    gpus=("${panel_args[4]}")
else
    gpus=("$@")
fi
(( ${#gpus[@]} > 0 )) || exit 2
export PATH="$PWD/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/src:$PWD/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages:${PYTHONPATH:-}"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TZ=Asia/Shanghai
capture_args=()
verify_args=()
if [[ ${FP4_CAPTURE_TOKEN_DISTRIBUTIONS:-false} == true ]]; then
    capture_args=(--capture-token-distributions)
    verify_args=(--token-distributions)
fi
shard=outputs/assets/deepmath-grpo/train-00003-of-00010.parquet
models=("${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}/Qwen2.5-Math-1.5B" outputs/assets/Qwen2.5-0.5B-Instruct)
tags=(qwen2.5-math-1p5 qwen2.5-0p5)
mkdir -p "$run_root"
command_log="$run_root/command.txt"
if (( ${#panel_args[@]} )); then
    command_log="$run_root/panel-${panel_args[1]}-${panel_args[2]}-${panel_args[3]}.command.txt"
fi
printf '%q ' bash scripts/grpo/run_native_response_repair.sh "$run_root" "$@" > "$command_log"
printf '\n' >> "$command_log"

python - "$run_root" "$shard" <<'PY'
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

out, shard = map(Path, sys.argv[1:])
heldout = pq.read_table(shard, columns=["prompt"])["prompt"].to_pylist()
calibration = pq.read_table(shard.with_name("train-00000-of-00010.parquet"),
                            columns=["prompt"])["prompt"].to_pylist()
old = Path("outputs/grpo/native-bypass-ranking-2026-12-08.OSmoZS/prompts.json")
cal = Path("outputs/grpo/native-advantage-bypass-2026-12-07.NXGVVk/calibration")

def question(prompt):
    return " ".join(" ".join(m["content"] for m in prompt if m["role"] == "user").split())

blocked = set(json.loads(old.read_text()))
blocked.update(random.Random(123).sample(range(len(heldout)), 256))
seen = {question(heldout[i]) for i in blocked}
for meta in sorted(cal.glob("qwen*/calibration.json")):
    seen.update(question(calibration[i]) for i in json.loads(meta.read_text())["calibration_prompt_ids"])
eligible = []
for i, prompt in enumerate(heldout):
    value = question(prompt)
    if value and value not in seen:
        eligible.append(i)
        seen.add(value)
ids = random.Random(20261209).sample(eligible, 256)
development = sorted(random.Random(310).sample(ids, 128))
for name, values in [("prompts", ids), ("smoke-prompts", ids[:8]), ("development", development)]:
    path = out / f"{name}.json"
    if path.exists():
        assert json.loads(path.read_text()) == values, path
    else:
        path.write_text(json.dumps(values, indent=2) + "\n")
PY

run_panel() {
    local gpu=$1 model=$2 seed=$3 panel=$4 manifest=$5 count=$6 generations=$7
    local target="$run_root/$panel/${tags[model]}/seed-$seed" status=0
    if [[ -f "$target/run.exit" && $(< "$target/run.exit") == 0 ]]; then
        return
    fi
    if [[ -e "$target" ]]; then
        mv "$target" "$(mktemp -d "${target}.retry-previous.XXXXXX")/attempt"
    fi
    mkdir -p "$target"
    printf '%s start panel=%s model=%s seed=%s GPU=%s\n' "$(date -Iseconds)" "$panel" "${tags[model]}" "$seed" "$gpu"
    CUDA_VISIBLE_DEVICES="$gpu" TRITON_CACHE_DIR="$PWD/$run_root/triton/gpu-$gpu" \
        python -u tools/eval_native_fixed_grpo.py --model "${models[model]}" --mode direct \
        --shard "$shard" --prompt-manifest "$manifest" --output "$target/step-0.jsonl" \
        --count "$count" --batch 8 --generations "$generations" --max-new-tokens 1024 \
        --seed "$seed" --cuda-graph --capture-timing --save-token-ids "${capture_args[@]}" > "$target/run.log" 2>&1 || status=$?
    if (( status == 0 )); then
        python tools/verify_native_response_panel.py "$target" "$manifest" "$generations" "${verify_args[@]}" || status=$?
    fi
    printf '%s\n' "$status" > "$target/run.exit"
    printf '%s finish panel=%s model=%s seed=%s status=%s\n' "$(date -Iseconds)" "$panel" "${tags[model]}" "$seed" "$status"
    return "$status"
}

if (( ${#panel_args[@]} )); then
    case ${panel_args[1]} in
        initial) generations=8 ;;
        retry) generations=4 ;;
        *) exit 2 ;;
    esac
    [[ ${panel_args[2]} =~ ^[01]$ && ${panel_args[3]} =~ ^[0-9]+$ ]] || exit 2
    run_panel "${gpus[0]}" "${panel_args[2]}" "${panel_args[3]}" "${panel_args[1]}" "$run_root/prompts.json" 256 "$generations"
    exit 0
fi

if (( ${#gpus[@]} == 1 )); then
    run_panel "${gpus[0]}" 0 41 smoke "$run_root/smoke-prompts.json" 8 8
    run_panel "${gpus[0]}" 1 41 smoke "$run_root/smoke-prompts.json" 8 8
else
    run_panel "${gpus[0]}" 0 41 smoke "$run_root/smoke-prompts.json" 8 8 &
    smoke_math=$!
    run_panel "${gpus[1]}" 1 41 smoke "$run_root/smoke-prompts.json" 8 8 &
    smoke_instruct=$!
    wait "$smoke_math"
    wait "$smoke_instruct"
fi

pids=()
for worker in "${!gpus[@]}"; do
    (
        for (( job=worker; job<12; job+=${#gpus[@]} )); do
            model=$((job % 2))
            seed=$((42 + job / 2 % 3))
            if (( job < 6 )); then
                run_panel "${gpus[worker]}" "$model" "$seed" initial "$run_root/prompts.json" 256 8
            else
                run_panel "${gpus[worker]}" "$model" "$((seed + 1000))" retry "$run_root/prompts.json" 256 4
            fi
        done
    ) &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=$?
done
printf '%s\n' "$status" > "$run_root/sampling.exit"
if (( status == 0 )) && [[ ${FP4_CAPTURE_TOKEN_DISTRIBUTIONS:-false} != true ]]; then
    python tools/analyze_native_response_repair.py "$run_root" "$run_root/analysis"
fi
exit "$status"
