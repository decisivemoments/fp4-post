#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared PPU workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the follow-up directory}")
previous=$(realpath "${3:?Pass the preceding run directory}")
test -n "${TMUX:-}"
case "$(hostname)" in test--*) ;; *) exit 2 ;; esac

code="$root/code"
qwen=Qwen3-1.7B
math=Qwen2.5-Math-1.5B
g4="$root/direct_g4/$qwen/direct_g4/micro-8"
producer="$root/direct_g16/$qwen/direct_g16/micro-8/top100"
checkpoint="$g4/top100/checkpoint-10"
resume_base="$g4/after-cache"
cache="$root/teacher-cache-1.7b"
reference=$(realpath outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11)
old_eval=$(realpath "outputs/grpo/ppu-qad-full-vocab-2026-12-12/$math/eval")

exec >> "$root/g4-resume-after-cache.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "resume-queue-exit status=$status"' EXIT
test -s "$checkpoint/qat_resume_state.json"
test -s "$g4/top100/command.sh"
test "$(find "$checkpoint/accelerator_state" -type f -name '*optim_states*' | wc -l)" -eq 8

log 'waiting for cached 4B then 7B training on test'
while tmux has-session -t =qad-svd-extension-20261212 2>/dev/null; do sleep 20; done
while ! ppu-smi | grep -F 'No running processes found' >/dev/null; do sleep 10; done

eval_pair() {
    local model=$1 g16_base=$2 g4_base=$3 old=$4 out pair
    out="$root/eval/$model"
    pair="$out/inputs"
    if [[ -s "$out/queue.log" ]]; then
        grep -q 'queue-exit status=0$' "$out/queue.log"
        return
    fi
    grep -qx 'exit_status=0' "$g16_base/top100/walltime.txt" || return
    grep -qx 'exit_status=0' "$g4_base/top100/walltime.txt" || return
    mkdir -p "$pair"
    ln -s "$g16_base" "$pair/fixed_direct_g16" || return
    ln -s "$g4_base" "$pair/fixed_direct_g4" || return
    log "start held-out evaluation for $model"
    QAD_EVAL_MODEL="$workspace/$model" QAD_EVAL_MODES='fixed_direct_g16 fixed_direct_g4' \
        QAD_EVAL_STEPS='10 25 50 100' QAD_EVAL_SKIP_GRPO_START=true QAD_EVAL_REUSE_DIR="$old" \
        QAD_EVAL_CODE_DIR="$code" QAD_EVAL_RUNTIME_CODE="$code" \
        bash "$code/run_ppu_qad_heldout.sh" "$workspace" "$out" "$pair"
}

eval_math() {
    eval_pair "$math" "$previous/direct_g16/$math/direct_g16/micro-8" \
        "$previous/direct_g4/$math/direct_g4/micro-8" "$old_eval"
}

failed=0
if [[ ! -s "$producer/walltime.txt" ]]; then
    log '1.7B cache still in production; using the gap for Math-1.5B holdout'
    eval_math || failed=1
fi

log "waiting for $qwen Direct G16 and complete teacher cache"
while ! grep -q '^exit_status=' "$producer/walltime.txt" 2>/dev/null; do sleep 30; done
grep -qx 'exit_status=0' "$producer/walltime.txt"
test "$(find "$cache" -maxdepth 1 -type f -name 'e0-b*-r*.pt' -size +0c -printf . | wc -c)" -eq 6400

cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
python="$workspace/runtime/envs/fp4-ppu/bin/python"
export PYTHON_EXEC="$python" PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$PWD/src:$PWD/src/grpo:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR QAD_PPU_FP32_ZERO2_NORM=enabled
TRITON_CACHE_DIR=$(mktemp -d /tmp/qad-g4-after-cache-triton.XXXXXXXX)
out="$resume_base/top100"
mkdir -p "$out"
ln -s "$checkpoint" "$out/checkpoint-10"
mapfile -d '' -t cmd < <("$python" - "$g4/top100/command.sh" "$out" "$checkpoint" <<'PY'
import shlex
import sys
from pathlib import Path

args = shlex.split(Path(sys.argv[1]).read_text())
for flag, value in zip(("--output_dir", "--resume_from_checkpoint"), sys.argv[2:]):
    args[args.index(flag) + 1] = value
sys.stdout.write("\0".join(args) + "\0")
PY
)
test "${#cmd[@]}" -gt 0
printf '%q ' "${cmd[@]}" > "$out/command.sh"
printf '\n' >> "$out/command.sh"
log "start cached $qwen G4 from $checkpoint"
start=$SECONDS
status=0
"${cmd[@]}" > "$out/run.log" 2>&1 || status=$?
printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS-start))" "$status" > "$out/walltime.txt"
if (( status == 0 )); then
    eval_pair "$qwen" "${producer%/top100}" "$resume_base" "" || failed=1
else
    log "failed $qwen G4 resume status=$status"
    failed=1
fi
if [[ ! -s "$root/eval/$math/queue.log" ]]; then
    eval_math || failed=1
fi
exit "$failed"
