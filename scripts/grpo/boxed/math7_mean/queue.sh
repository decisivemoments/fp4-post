#!/bin/bash
set -eo pipefail
w=$1
d=$PWD
code=$d/code
old=$d/../ppu-q06-aligned-post2-1217-1/resume950
[[ -n $TMUX && $(basename "$d") == ppu-math7-mean-1219 ]]
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$d"
export PYTHON_EXEC=$w/runtime/envs/fp4-ppu/bin/python
export PATH="$(dirname "$PYTHON_EXEC"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code/tools:$code/scripts/grpo/fixed_svd:$code:$d/../ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=$(mktemp -d /tmp/mean7.XXXXXXXX)
unset MATH7_BATCH_PROBE Q17_ROOT
log() { echo "$(date -Is) $*"; }
trap 'rc=$?; log "exit $rc"' EXIT
log "$(hostname) $(cat commit) $2"
export CUDA_VISIBLE_DEVICES=""
if [[ $2 == prepare ]]; then
    "$PYTHON_EXEC" -u "$code/scripts/grpo/boxed/math7_mean/prepare.py"
    find code -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum >inputs.sha256
    sha256sum kall.pt manifest.json command.sh commit >>inputs.sha256
    sha256sum -c inputs.sha256 >checked.log
    log READY
    exit
fi
sha256sum -c inputs.sha256 >"checked-$2.log"
if [[ $2 == smoke ]]; then
    [[ $(hostname) == kvcache3--* ]]
    ppu-smi | awk '/MiB \// && !n++ {ok=($9=="1MiB" && $13=="0%")} END{exit !ok}'
    CUDA_VISIBLE_DEVICES=0 "$PYTHON_EXEC" -u "$code/scripts/grpo/fixed_svd/aligned_smoke.py" "$w/Qwen2.5-Math-7B" "$d/kall.pt" mean-only
    exit
fi
[[ $2 == wait && $(hostname) == post2--* && ! -e batch-64 ]]
grep -q '^SMOKE_OK' smoke.log
grep -q 'exit 0$' smoke.log
exec 9>queue.lock
flock -n 9
pane=$(tmux display-message -p -t q06-resume:0.0 '#{pane_id}')
pid=$(tmux display-message -p -t "$pane" '#{pane_pid}')
match_old() {
    [[ $(tmux display-message -p -t "$pane" '#{session_name} #{pane_pid}') == "q06-resume $pid" &&
       $(readlink "/proc/$pid/cwd") == "$(realpath "$old")" ]]
}
match_old
log "watching $old pane=$pane pid=$pid"
"$PYTHON_EXEC" -u - "$old" <<'PY'
from pathlib import Path
import sys,time,re
from guard_grpo_checkpoints import signature,log
old=Path(sys.argv[1])
ck=old/'train/checkpoint-1000'
while True:
    if 'confirmed checkpoint-1000\n' in (old/'guard.log').read_text():
        state=signature(ck,1000,8)
        time.sleep(3)
        if state and state==signature(ck,1000,8):
            log(f'validated 1000: {len(state)} files')
            break
    if ' exit ' in (old/'queue.log').read_text():
        raise RuntimeError('old run exited before validation')
    n=int(re.findall(r'(\d+)/1569',(old/'run.log').read_text())[-1])
    log(f'post2 {n}/1000, remaining {1000-n}')
    time.sleep(5 if n>=999 else 60)
PY
match_old
tmux send-keys -t "$pane" C-c
log "sent interrupt to verified q06-resume after checkpoint-1000"
for i in {1..90}; do
    if ! tmux has-session -t '=q06-resume' 2>/dev/null && ppu-smi | grep -q 'No running processes found'; then break; fi
    sleep 4
done
! tmux has-session -t '=q06-resume' 2>/dev/null || exit 1
ppu-smi >devices.log
grep 'No running processes found' devices.log
sha256sum -c inputs.sha256 >checked-start.log
mkdir -p batch-64/train
cp command.sh batch-64/
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
log 'start Math-7B Base fixed_mean_qdq, 8 x 8 x 8, horizon 1569'
"$PYTHON_EXEC" -u "$code/tools/guard_grpo_checkpoints.py" "$d/batch-64/train" --ranks 8 --final-step 1569 --interval 10 --keep-step 100 --keep-step 170 --keep-step 200 >guard.log 2>&1 &
guard=$!
cd "$w/fp4-post"
if bash "$d/command.sh" >"$d/batch-64/run.log" 2>&1; then wait "$guard"; else kill "$guard" || true; exit 1; fi
