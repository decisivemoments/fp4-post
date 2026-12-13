#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the PPU workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the experiment root}")
role=${3:?Pass test, post2, or post1}
data=$(realpath -m outputs/assets/deepmath-103K-batch512-2026-12-11/train-data)
export QAD_CODE_DIR="$root/code"
runner="$QAD_CODE_DIR/scripts/grpo/run_ppu_qad_pair.sh"
test -n "${TMUX:-}"
exec >> "$root/queue-$role.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
case "$(hostname)" in "$role"--*) ;; *) exit 2 ;; esac

if [[ "$role" == post1 ]]; then
    while tmux has-session -t =qad-20261211 2>/dev/null; do sleep 10; done
fi

run_arm() {
    local layout=$1 mode=$2 phase=$3
    if [[ "$phase" == probe ]]; then
        QAD_RUN_DIR="$layout/probe-$mode" QAD_ACCUMULATION=1 QAD_SMOKE_ONLY=true \
            QAD_SMOKE_STEPS=1 QAD_SMOKE_LENGTH=1024 bash "$runner" "$workspace" "$layout" none "$mode"
    else
        QAD_RUN_DIR="$layout/$mode" QAD_DATA_DIR="$data" QAD_SKIP_SMOKE=true \
            bash "$runner" "$workspace" "$layout" none "$mode"
    fi
}

run_model() {
    local model=$1
    shift
    local micro mode model_root layout phase failed log_dir status
    model_root="$root/$role/$model"
    mkdir -p "$model_root"
    export QAD_BASE_MODEL="$workspace/$model"
    test -s "$QAD_BASE_MODEL/config.json" || { log "model=$model missing-assets"; return 1; }
    for micro in 32 16 8 4 2 1; do
        export QAD_MICRO_BATCH="$micro" QAD_ACCUMULATION="$((64 / micro))"
        layout="$model_root/micro-$micro"
        mkdir -p "$layout/teacher-smoke" "$layout/teacher-short"
        log "model=$model try microbatch=$micro accumulation=$QAD_ACCUMULATION global_batch=512"
        failed=false
        for phase in probe train; do
            if [[ "$phase" == train ]]; then
                log "model=$model waiting-for-51200-unique-training-prompts"
                until test -s "$data/manifest.json" && test -s "$data/train.parquet"; do sleep 10; done
            fi
            for mode in "$@"; do
                if run_arm "$layout" "$mode" "$phase"; then
                    continue
                else
                    status=$?
                fi
                if [[ "$phase" == probe ]]; then log_dir="$layout/probe-$mode/smoke"
                else log_dir="$layout/$mode/top100"; fi
                if [[ -f "$log_dir/run.log" ]] && grep -qiE 'out of memory|allocation failed|alloc_failed' "$log_dir/run.log"; then
                    log "model=$model mode=$mode phase=$phase memory-fallback microbatch=$micro"
                    failed=true
                    break 2
                fi
                log "model=$model mode=$mode phase=$phase failed status=$status"
                return "$status"
            done
        done
        if "$failed"; then continue; fi
        printf '%s\n' "$layout" > "$model_root/selected-layout.txt"
        log "model=$model train-complete microbatch=$micro accumulation=$QAD_ACCUMULATION"
        until test -s "$root/code/eval-ready"; do sleep 10; done
        mkdir "$layout/eval"
        QAD_EVAL_MODEL="$QAD_BASE_MODEL" QAD_EVAL_MODES="$*" bash "$root/code/run_ppu_qad_heldout.sh" \
            "$workspace" "$layout/eval" "$layout"
        return $?
    done
    log "model=$model no-memory-safe-layout"
    return 1
}

run_and_log() {
    local model=$1 status
    if run_model "$@"; then
        log "model=$model complete"
    else
        status=$?
        log "model=$model failed status=$status"
    fi
}

case "$role" in
    test) run_and_log Qwen3-0.6B direct_g16 mean_g4 ;;
    post2) run_and_log Qwen2.5-Math-1.5B direct_g16 mean_g4 ;;
    post1)
        for model in Qwen3-4B-Instruct-2507 Qwen3-1.7B Qwen2.5-Math-1.5B Qwen3-4B; do
            run_and_log "$model" direct_g4
        done
        exit 0
        ;;
esac
if mkdir "$root/claim-Qwen2.5-Math-7B" 2>/dev/null; then
    printf '%s\n' "$role" > "$root/claim-Qwen2.5-Math-7B/role"
    run_and_log Qwen2.5-Math-7B direct_g16 mean_g4
else
    log 'Math-7B claimed by the other paired queue'
fi
