#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the experiment directory}")
case "$(hostname)" in post2--*) ;; *) exit 2 ;; esac
test -n "${TMUX:-}"
ppu-smi | grep -F 'No running processes found' >/dev/null

outputs=$(realpath outputs/grpo)
code="$root/code"
name=Qwen3-0.6B
model="$workspace/$name"
direct="$outputs/ppu-qad-local-model-2026-12-11/$name/direct_g4/top100"
full="$outputs/ppu-qad-svd-extension-2026-12-12/$name/svd_mean_g4/top100"
cache="$outputs/ppu-qad-local-model-2026-12-11/$name/eval/full_kl/teacher-cache"
reference="$outputs/ppu-qad-qwen3-0p6-2026-12-11"
data="$reference/data/heldout.parquet"

exec >> "$root/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
python="$workspace/runtime/envs/fp4-ppu/bin/python"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$PWD/src:$PWD/src/grpo:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

replay() {
    local stage=$1 mode=$2 checkpoint=$3 prompts=$4 cap=$5 status=0 start=$SECONDS
    local out="$root/$stage"
    if [[ -s "$out/summary.json" ]] && grep -qx 'exit_status=0' "$out/walltime.txt"; then
        log "stage=$stage reuse"
        return
    fi
    test -s "$checkpoint/qat_resume_state.json"
    mkdir "$out"
    local -a launch=("$python" -m torch.distributed.run --standalone --nproc-per-node 8
        "$code/eval_qad_teacher_replay.py" eval --model "$model" --mode "$mode" --checkpoint "$checkpoint"
        --prompts "$prompts" --batch 2 --max-answer-tokens "$cap" --teacher-cache "$cache" --data "$data" --output "$out")
    printf '%q ' "${launch[@]}" > "$out/command.sh"
    printf '\n' >> "$out/command.sh"
    log "stage=$stage start prompts=$prompts max_answer_tokens=$cap"
    "${launch[@]}" > "$out/run.log" 2>&1 || status=$?
    if ((status == 0)); then
        "$python" "$code/eval_qad_teacher_replay.py" summarize "$out" "$prompts" >> "$out/run.log" 2>&1 || status=$?
    fi
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS-start))" "$status" > "$out/walltime.txt"
    log "stage=$stage exit_status=$status"
    return "$status"
}

replay smoke-full svd_mean_qdq "$full/checkpoint-10" 16 64
for step in 10 100; do
    replay "direct-$step" direct_qdq "$direct/checkpoint-$step" 64 1024
    replay "full-$step" svd_mean_qdq "$full/checkpoint-$step" 64 1024
done

"$python" - "$root" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
result, expected = {}, None
for stage in ("direct-10", "direct-100", "full-10", "full-100"):
    files = sorted((root / stage).glob("rank-*.jsonl"))
    keys = {}
    for file in files:
        with file.open() as handle:
            for line in handle:
                row = json.loads(line)
                keys[row["id"]] = row["tokens"]
    if expected is None:
        expected = keys
    elif keys != expected:
        raise ValueError(f"Mismatched trajectory IDs or masks at {stage}")
    result[stage] = json.loads((root / stage / "summary.json").read_text())
(root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
PY
