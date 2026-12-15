#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared PPU workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the follow-up directory}")
previous=$(realpath "${3:?Pass the preceding run directory}")
old_pid=${4:?Pass the running 4B G4 queue pane PID}
test -n "${TMUX:-}"
case "$(hostname)" in test--*) ;; *) exit 2 ;; esac

session=qad-svd-extension-20261212
priority="$root/test-priority"
runner="$root/run_ppu_qad_direct_rerun.sh"
four_b=Qwen3-4B-Instruct-2507
seven_b=Qwen2.5-Math-7B
walltime="$root/direct_g4/$four_b/direct_g4/micro-8/top100/walltime.txt"
exec >> "$priority/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "priority-queue-exit status=$status"' EXIT

log 'waiting for 4B Direct G4; next 4B Direct G16, 7B Direct G16, 7B Direct G4'
while ! grep -q '^exit_status=' "$walltime" 2>/dev/null; do
    if ! tmux has-session -t "=$session" 2>/dev/null; then
        log 'original 4B Direct G4 queue exited without a completion record'
        break
    fi
    sleep 2
done
if tmux has-session -t "=$session" 2>/dev/null; then
    actual_pid=$(tmux list-panes -t "=$session" -F '#{pane_pid}')
    if [[ "$actual_pid" != "$old_pid" ]]; then log 'original queue changed PID'; exit 2; fi
    pkill -TERM -P "$old_pid" -f 'accelerate.commands.launch' || true
    tmux kill-session -t "=$session"
fi
if [[ -s "$walltime" ]]; then
    log "original 4B Direct G4 status=$(sed -n 's/^exit_status=//p' "$walltime")"
fi

failed=0
QAD_RERUN_MODELS="$four_b $seven_b" \
    bash "$runner" "$workspace" "$priority/direct_g16" direct_g16 test || failed=1
QAD_RERUN_MODELS="$seven_b" \
    bash "$runner" "$workspace" "$priority/direct_g4" direct_g4 test || failed=1
bash "$root/run_ppu_qad_g4_resume_after_cache.sh" "$workspace" "$root" "$previous" || failed=1
exit "$failed"
