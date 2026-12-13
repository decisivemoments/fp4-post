#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared PPU workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the handoff experiment directory}")
case "$(hostname)" in post3--*) ;; *) exit 2 ;; esac
test -n "${TMUX:-}"

model=Qwen3-4B-Instruct-2507
previous=$(realpath "outputs/grpo/ppu-qad-batch512-2026-12-11/post1/$model/micro-16/teacher-short")
code="$root/code"
run="$root/$model"
mkdir "$run"
exec >> "$root/queue.log" 2>&1
log() { printf '%s node=%s model=%s %s\n' "$(date -Is)" "$(hostname)" "$model" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT

cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
python_bin="$workspace/runtime/envs/fp4-ppu/bin/python"
export QAD_CODE_DIR="$code" QAD_BASE_MODEL="$workspace/$model"
export QAD_DATA_DIR="$(realpath outputs/assets/deepmath-103K-batch512-2026-12-11/train-data)"
export QAD_DEEPSPEED_CONFIG="$code/zero2-fp32-communication.json"
export QAD_CHECK_FINITE_UPDATES=true QAD_PPU_FP32_ZERO2_NORM=enabled
export QAD_SKIP_SMOKE=true QAD_KEEP_TEACHER_ON_DEVICE=false
test -s "$QAD_DATA_DIR/train.parquet"
test -s "$QAD_DATA_DIR/manifest.json"
test -s "$QAD_BASE_MODEL/config.json"

for micro in 16 8 4; do
    export QAD_MICRO_BATCH="$micro" QAD_ACCUMULATION="$((64 / micro))"
    layout="$run/micro-$micro"
    export QAD_RUN_DIR="$layout/direct_g4" QAD_TRAIN_TEACHER_CACHE="$layout/teacher-short"
    mkdir -p "$QAD_TRAIN_TEACHER_CACHE"
    if [[ "$micro" == 16 ]]; then
        log "verify-teacher-cache source=$previous"
        CUDA_VISIBLE_DEVICES='' "$python_bin" - "$previous" "$QAD_TRAIN_TEACHER_CACHE" "$QAD_BASE_MODEL/config.json" <<'PY'
import json
import os
import sys
from pathlib import Path
import torch

source, cache, config = map(Path, sys.argv[1:])
vocab = json.loads(config.read_text())["vocab_size"]
reused = 0
for entry in sorted(source.glob("e0-b*-r*.pt")):
    ids, attention, response, scores, indices = torch.load(entry, map_location="cpu", weights_only=True)
    if (
        ids.shape == attention.shape and ids.shape[0] == 16
        and scores.shape == indices.shape == (*response.shape, 100)
        and torch.isfinite(scores).all().item()
        and 0 <= indices.min().item() <= indices.max().item() < vocab
    ):
        os.link(entry, cache / entry.name)
        reused += 1
    else:
        print(f"Skipping invalid cache entry {entry.name}", flush=True)
print(f"Reused {reused} verified teacher cache files", flush=True)
PY
    fi
    log "direct-g4-start microbatch=$micro accumulation=$QAD_ACCUMULATION global_batch=512"
    if bash "$code/run_ppu_qad_pair.sh" "$workspace" "$layout" none direct_g4; then
        printf '%s\n' "$layout" > "$run/selected-layout.txt"
        log "direct-g4-complete layout=$layout"
        mkdir "$layout/eval"
        QAD_EVAL_MODEL="$QAD_BASE_MODEL" QAD_EVAL_MODES=direct_g4 QAD_EVAL_RUNTIME_CODE="$code" \
            bash "$code/run_ppu_qad_heldout.sh" "$workspace" "$layout/eval" "$layout"
        exit 0
    fi
    grep -qiE 'out of memory|allocation failed|alloc_failed' "$QAD_RUN_DIR/top100/run.log" || exit 1
    log "memory-fallback microbatch=$micro"
done
exit 1
