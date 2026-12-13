#!/usr/bin/env bash
set -euo pipefail

action=${1:?Supply prepare, train, or guard}
step=${2:?Supply the completed hundred-step checkpoint number}
[[ $step =~ ^[1-9][0-9]*00$ ]] || exit 2
repo=/home/zhangjunyi/pro/fp4-post
panel="$repo/outputs/grpo/native-moving-panel-2026-12-12"
experiment="$panel/qwen3-06/moving_mean_64_w_svd"
old="$experiment/resume-100-to-2253-micro32"
run="$experiment/resume-$step-to-2253-save10"
batch=batch-32-rollout-128
output="$run/$batch/train"
code="$panel/code-panel"
runtime="$code/.conda-fp4/bin/python"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
guard="$script_dir/checkpoint-guard.py"
if [[ ! -f "$guard" ]]; then
    guard="$script_dir/../../tools/guard_grpo_checkpoints.py"
fi

case "$action" in
    prepare)
        source="$old/$batch/train/checkpoint-$step"
        seed="$run/resume-input/checkpoint-$step"
        mkdir "$run"
        mkdir -p "$seed" "$output"
        "$runtime" - "$guard" "$source" "$seed" "$step" <<'PY'
import json
import runpy
import sys
from pathlib import Path

guard, source, seed = map(Path, sys.argv[1:4])
step = int(sys.argv[4])
signature = runpy.run_path(str(guard))["signature"]
if signature(source, step, 2) is None:
    raise SystemExit(f"Incomplete checkpoint: {source}")
state = json.loads((source / "trainer_state.json").read_text())
if (state["train_batch_size"], state["save_steps"], state["max_steps"]) != (32, 100, 2253):
    raise SystemExit("Unexpected checkpoint configuration")
state["save_steps"] = 10
for path in source.iterdir():
    if path.name != "trainer_state.json":
        (seed / path.name).symlink_to(path)
(seed / "trainer_state.json").write_text(json.dumps(state, indent=2) + "\n")
if signature(seed, step, 2) is None:
    raise SystemExit(f"Incomplete resume input: {seed}")
PY
        ln -s "$seed" "$output/checkpoint-$step"
        printf 'source_snapshot=%s\nresume_checkpoint=%s\nresume_metadata_override=save_steps:100->10\n' \
            "$code" "$source" > "$run/source.txt"
        cp "$old/source.txt" "$run/previous-source.txt"
        cp "$0" "$run/launch.sh"
        cp "$guard" "$run/checkpoint-guard.py"
        sha256sum "$run/launch.sh" "$run/checkpoint-guard.py" >> "$run/source.txt"
        ;;
    train)
        test -s "$output/checkpoint-$step/trainer_state.json"
        cd "$code"
        CUDA_VISIBLE_DEVICES=3,4 PYTORCH_ALLOC_CONF=expandable_segments:True \
            GRPO_MAX_STEPS=2253 GRPO_SAVE_STEPS=10 GRPO_SAVE_ONLY_MODEL=false \
            GRPO_RESUME=true GRPO_LR_SCHEDULER=constant \
            bash scripts/grpo/run_native_small_fast.sh "$run" \
                /cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B moving_mean_64_w_svd 32:128 \
                >> "$run/queue.log" 2>&1
        ;;
    guard)
        exec "$runtime" -u "$run/checkpoint-guard.py" "$output" --ranks 2 --final-step 2253 \
            >> "$run/checkpoint-guard.log" 2>&1
        ;;
    *)
        exit 2
        ;;
esac
