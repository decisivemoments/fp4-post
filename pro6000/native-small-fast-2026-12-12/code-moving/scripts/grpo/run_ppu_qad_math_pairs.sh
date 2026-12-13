#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the PPU shared workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the experiment root}")
export QAD_CODE_DIR="$root/code"
test -n "${TMUX:-}"
exec >> "$root/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
log 'queue-start'
status=0
for model in Qwen2.5-Math-1.5B Qwen2.5-Math-7B; do
    run="$root/$model"
    mkdir -p "$run/teacher-smoke" "$run/teacher-short"
    export QAD_BASE_MODEL="$workspace/$model"
    if [[ "$model" == Qwen2.5-Math-1.5B ]]; then
        export QAD_MICRO_BATCH=2 QAD_ACCUMULATION=2
    else
        export QAD_MICRO_BATCH=1 QAD_ACCUMULATION=4
    fi
    if [[ ! -s "$QAD_BASE_MODEL/config.json" || ! -s "$QAD_BASE_MODEL/tokenizer.json" ]]; then
        log "model=$model missing-assets"
        status=1
        continue
    fi
    for mode in direct_g16 mean_g4; do
        log "model=$model mode=$mode start"
        if QAD_RUN_DIR="$run/$mode" bash "$QAD_CODE_DIR/scripts/grpo/run_ppu_qad_pair.sh" "$workspace" "$run" none "$mode"; then
            log "model=$model mode=$mode complete"
        else
            log "model=$model mode=$mode failed exit_status=$?"
            status=1
        fi
    done
done
log "queue-end exit_status=$status"
exit "$status"
