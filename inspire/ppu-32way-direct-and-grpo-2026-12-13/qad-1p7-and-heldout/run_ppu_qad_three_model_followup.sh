#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared PPU workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the follow-up directory}")
previous=$(realpath "${3:?Pass the preceding experiment directory}")
lane=${4:?Pass direct_g4 or direct_g16}
role=${5:?Pass the instance role}
old_pid=${6:?Pass the preceding queue pane PID}
code="$root/code"
runner="$root/run_ppu_qad_direct_rerun.sh"
session=qad-full-vocab-20261212
math=Qwen2.5-Math-1.5B
qwen=Qwen3-1.7B
original_outputs=$(realpath outputs/grpo)
test -n "${TMUX:-}"
case "$(hostname)" in "$role"--*) ;; *) exit 2 ;; esac
case "$lane" in direct_g4|direct_g16) ;; *) exit 2 ;; esac

exec >> "$root/handoff-$lane.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "follow-up-exit status=$status"' EXIT
mathlog="$previous/$lane/$math/$lane/micro-8/top100/walltime.txt"
log "waiting for $math on $lane before starting $qwen"
while ! grep -q '^exit_status=' "$mathlog" 2>/dev/null; do
    if ! tmux has-session -t "=$session" 2>/dev/null; then
        log "preceding queue exited before writing $mathlog"
        exit 1
    fi
    sleep 2
done
if tmux has-session -t "=$session" 2>/dev/null; then
    actual_pid=$(tmux list-panes -t "=$session" -F '#{pane_pid}')
    if [[ "$actual_pid" != "$old_pid" ]]; then log "preceding queue changed PID"; exit 2; fi
    pkill -TERM -P "$old_pid" -f 'accelerate.commands.launch' || true
    tmux kill-session -t "=$session"
fi
log "preserved $math status=$(sed -n 's/^exit_status=//p' "$mathlog") and switched queue"

export QAD_17B_TEACHER_CACHE="$root/teacher-cache-1.7b"
failed=0
if ! QAD_RERUN_MODELS="$qwen" bash "$runner" "$workspace" "$root/$lane" "$lane" "$role"; then
    log "$qwen training exited with an error; proceeding with available evaluations"
    failed=1
fi

run_eval() {
    local name=$1 micro=$2 source base mode out pair old_eval
    out="$root/eval/$name"
    pair="$out/inputs"
    mkdir -p "$pair"
    for mode in direct_g16 direct_g4; do
        if [[ "$name" == "$qwen" ]]; then source="$root"; else source="$previous"; fi
        base="$source/$mode/$name/$mode/micro-$micro"
        if ! grep -qx 'exit_status=0' "$base/top100/walltime.txt" 2>/dev/null; then
            log "cannot evaluate $name without a completed $mode checkpoint set"
            return 1
        fi
        ln -s "$base" "$pair/fixed_$mode" || return
    done
    old_eval="$original_outputs/ppu-qad-full-vocab-2026-12-12/$name/eval"
    if [[ ! -s "$old_eval/full_kl/summary.json" || ! -d "$old_eval/full_kl/teacher-cache" ]]; then
        old_eval=
    fi
    log "start held-out evaluation for $name"
    QAD_EVAL_MODEL="$workspace/$name" QAD_EVAL_MODES='fixed_direct_g16 fixed_direct_g4' \
        QAD_EVAL_STEPS='10 25 50 100' QAD_EVAL_SKIP_GRPO_START=true QAD_EVAL_REUSE_DIR="$old_eval" \
        QAD_EVAL_CODE_DIR="$code" QAD_EVAL_RUNTIME_CODE="$code" \
        bash "$code/run_ppu_qad_heldout.sh" "$workspace" "$out" "$pair"
}

if [[ "$lane" == direct_g4 ]]; then
    run_eval "$math" 8 || failed=1
else
    run_eval Qwen3-0.6B 16 || failed=1
    otherlog="$root/direct_g4/$qwen/direct_g4/micro-8/top100/walltime.txt"
    otherqueue="$root/direct_g4/queue.log"
    while ! grep -q '^exit_status=' "$otherlog" 2>/dev/null &&
          ! grep -q 'queue-exit status=' "$otherqueue" 2>/dev/null; do
        if [[ ! -f "$otherqueue" ]] && ! grep -q 'waiting for' "$root/handoff-direct_g4.log" 2>/dev/null; then break; fi
        sleep 30
    done
    run_eval "$qwen" 8 || failed=1
fi

log 'following with 4B and 7B'
QAD_RERUN_MODELS='Qwen3-4B-Instruct-2507 Qwen2.5-Math-7B' \
    bash "$runner" "$workspace" "$root/$lane" "$lane" "$role" || failed=1
exit "$failed"
