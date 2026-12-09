#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

root=${1:?Usage: run_native_repair_grpo.sh OUTPUT_ROOT baseline|repair GPU_CSV}
arm=${2:?Select baseline or repair}
export CUDA_VISIBLE_DEVICES=${3:?Select four GPUs}
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
(( ${#devices[@]} == 4 )) || exit 2
case "$arm" in
    baseline) export GRPO_REPAIR_ROLLOUTS=false ;;
    repair) export GRPO_REPAIR_ROLLOUTS=true ;;
    *) exit 2 ;;
esac
export PATH="$PWD/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/src:$PWD/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 TZ=Asia/Shanghai
export GRPO_GENERATION_CUDA_GRAPH=true GRPO_SEED=42 GRPO_GLOBAL_BATCH_SIZE=256 GRPO_NUM_GENERATIONS=8
export GRPO_MAX_STEPS=20 GRPO_MAX_COMPLETION_LENGTH=1024 GRPO_TIM_STEPS=0,4,9,19
export GRPO_SAVE_STEPS=5 GRPO_SAVE_ONLY_MODEL=true GRPO_RESUME=false

lane="$root/$arm"
mkdir -p "$lane"
exec 9>"$lane/queue.lock"
flock -n 9
printf '%q ' bash scripts/grpo/run_native_repair_grpo.sh "$root" "$arm" "$CUDA_VISIBLE_DEVICES" > "$lane/command.txt"
printf '\n' >> "$lane/command.txt"
model_root=${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}
dataset=outputs/grpo/native-fixed-mean16-2026-12-06/initial/train
tags=(qwen2.5-0p5 qwen2.5-math-1p5 qwen3-1p7)
models=(outputs/assets/Qwen2.5-0.5B-Instruct "$model_root/Qwen2.5-Math-1.5B" "$model_root/Qwen3-1.7B-Base")
micros=(8 4 4)
log() { printf '[%(%F %T %z)T] %s\n' -1 "$*" | tee -a "$lane/queue-state.log"; }

complete_step() {
    python - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path

root, steps = Path(sys.argv[1]), int(sys.argv[2])
path = root / f"checkpoint-{steps}"
assert json.loads((path / "trainer_state.json").read_text())["global_step"] == steps, path
assert (path / "model.safetensors").is_file() or (path / "model.safetensors.index.json").is_file(), path
PY
}

if [[ $arm == repair && ! -f "$lane/smoke.ok" ]]; then
    log "Smoke: one real GRPO step on GPUs $CUDA_VISIBLE_DEVICES"
    smoke=$(mktemp -d "$lane/smoke.XXXXXX")
    GRPO_MAX_STEPS=1 GRPO_SAVE_STEPS=1 GRPO_BATCH_SIZE=8 GRPO_STEPS_PER_GENERATION=4 \
        bash scripts/grpo/run_native_fixed_study.sh "${models[0]}" "$dataset" direct - "$smoke" > "$smoke/run.log" 2>&1
    complete_step "$smoke" 1
    python - "$smoke" <<'PY'
import json
import sys
from pathlib import Path

paths = sorted(Path(sys.argv[1]).glob("rollout-repair-rank*.jsonl"))
assert len(paths) == 4, paths
rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
groups = [group for row in rows for group in row["groups"]]
assert len(groups) == 32 and sum(group["replaced"] for group in groups) > 0, groups
assert all(0 <= group["replaced"] <= group["targeted"] <= 8 for group in groups), groups
assert all(row["retry_tokens"] == sum(group["attempted_tokens"] for group in row["groups"]) for row in rows)
print(f"Smoke verified {len(groups)} groups and {sum(group['replaced'] for group in groups)} replacements")
PY
    printf '%s\n' "$smoke" > "$lane/smoke.ok"
    log "Smoke passed at $smoke"
fi

failure=0
for i in "${!models[@]}"; do
    tag=${tags[i]} model=${models[i]} micro=${micros[i]}
    target="$lane/$tag" status=0
    if [[ -f "$target/train.ok" ]]; then continue; fi
    mkdir -p "$target"
    log "$tag starts on GPUs $CUDA_VISIBLE_DEVICES, microbatch=$micro, steps=20"
    GRPO_BATCH_SIZE="$micro" GRPO_STEPS_PER_GENERATION="$((32 / micro))" \
        bash scripts/grpo/run_native_fixed_study.sh "$model" "$dataset" direct - "$target" 2>&1 | tee "$target/train.log" || status=$?
    if (( status == 0 )); then complete_step "$target" 20 || status=$?; fi
    printf '%s\n' "$status" > "$target/train.exit"
    log "$tag training exit=$status"
    if (( status == 0 )); then touch "$target/train.ok"; else failure=1; fi
done

eval_one() {
    local index=$1 gpu=$2 tag target status=0
    tag=${tags[index]}
    target="$lane/$tag"
    [[ -f "$target/train.ok" ]] || return 1
    if [[ -f "$target/heldout.ok" ]]; then return 0; fi
    mkdir -p "$target/heldout"
    log "$tag training complete, fixed G4 held-out evaluation on GPU $gpu"
    local cmd=(python -u tools/eval_native_fixed_grpo.py --model "${models[index]}" --mode direct
        --checkpoint "$target/checkpoint-20" --shard outputs/assets/deepmath-grpo/train-00003-of-00010.parquet
        --count 256 --batch 8 --generations 4 --max-new-tokens 1024 --seed 42 --cuda-graph --capture-timing
        --save-token-ids --output "$target/heldout/step-20.jsonl")
    printf '%q ' "${cmd[@]}" > "$target/heldout/command.txt"
    printf '\n' >> "$target/heldout/command.txt"
    CUDA_VISIBLE_DEVICES="$gpu" METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 \
        "${cmd[@]}" > "$target/heldout/run.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$target/heldout/run.exit"
    if (( status == 0 )); then touch "$target/heldout.ok"; fi
    return "$status"
}

pids=()
for i in "${!models[@]}"; do
    eval_one "$i" "${devices[i]}" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || failure=1; done
printf '%s\n' "$failure" > "$lane/queue.exit"
log "Queue finished, exit=$failure"
exit "$failure"
