#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the three-arm experiment root}")
role=${3:?Pass post1, test, or post2}
old=$(realpath outputs/grpo/ppu-qad-batch512-2026-12-11)
data=$(realpath outputs/assets/deepmath-103K-batch512-2026-12-11/train-data)
export QAD_CODE_DIR="$root/code" QAD_DATA_DIR="$data"
runner="$QAD_CODE_DIR/scripts/grpo/run_ppu_qad_pair.sh"
test -n "${TMUX:-}"
case "$(hostname)" in "$role"--*) ;; *) exit 2 ;; esac
exec >> "$root/queue-$role.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
log 'waiting-for-previous-session'
while tmux has-session -t =qad-batch512-20261211 2>/dev/null; do sleep 5; done

read_layout() {
    local model=$1 layout_file="$root/$1/layout.txt"
    until test -s "$layout_file"; do
        if test -s "$root/$model/producer-failed"; then log "model=$model producer-failed"; return 1; fi
        sleep 10
    done
    read -r QAD_MICRO_BATCH QAD_ACCUMULATION QAD_TRAIN_TEACHER_CACHE < "$layout_file"
    export QAD_MICRO_BATCH QAD_ACCUMULATION QAD_TRAIN_TEACHER_CACHE
}

consume() {
    local model=$1 mode=$2 run="$root/$1"
    read_layout "$model"
    export QAD_BASE_MODEL="$workspace/$model"
    log "model=$model arm=$mode read-only microbatch=$QAD_MICRO_BATCH accumulation=$QAD_ACCUMULATION source=$QAD_TRAIN_TEACHER_CACHE"
    QAD_TEACHER_CACHE_READ_ONLY=true QAD_SKIP_SMOKE=true QAD_RUN_DIR="$run/$mode" \
        bash "$runner" "$workspace" "$run" none "$mode"
}

producer_seven_b() {
    local model=Qwen2.5-Math-7B run="$root/Qwen2.5-Math-7B" micro layout
    export QAD_BASE_MODEL="$workspace/$model"
    for micro in 32 16 8 4 2 1; do
        export QAD_MICRO_BATCH="$micro" QAD_ACCUMULATION="$((64 / micro))"
        layout="$run/micro-$micro"
        mkdir -p "$layout/teacher-short"
        log "model=$model arm=direct_g16 producer microbatch=$micro accumulation=$QAD_ACCUMULATION"
        if QAD_TRAIN_TEACHER_CACHE="$layout/teacher-short" QAD_SKIP_SMOKE=true QAD_RUN_DIR="$layout/direct_g16" \
            bash "$runner" "$workspace" "$run" none direct_g16; then
            ln -s "$layout/direct_g16" "$run/direct_g16"
            printf '%s %s %s\n' "$micro" "$QAD_ACCUMULATION" "$layout/teacher-short" > "$run/.layout.tmp"
            mv "$run/.layout.tmp" "$run/layout.txt"
            log "model=$model producer-complete"
            return 0
        fi
        if ! grep -qiE 'out of memory|allocation failed|alloc_failed' "$layout/direct_g16/top100/run.log"; then break; fi
    done
    date -Is > "$run/producer-failed"
    return 1
}

wait_and_eval() {
    local model=$1 run="$root/$1" arm file
    for arm in direct_g16 direct_g4 mean_g4; do
        file="$run/$arm/top100/walltime.txt"
        until test -s "$file"; do sleep 15; done
        grep -qx 'exit_status=0' "$file"
    done
    until test -s "$root/code/eval-ready"; do sleep 10; done
    mkdir "$run/eval"
    log "model=$model heldout-start"
    QAD_EVAL_MODEL="$workspace/$model" QAD_EVAL_MODES='direct_g16 direct_g4 mean_g4' \
        bash "$root/code/run_ppu_qad_heldout.sh" "$workspace" "$run/eval" "$run"
    until test -s "$root/code/grpo-ready"; do sleep 15; done
    log "model=$model grpo-start"
    bash "$root/code/run_ppu_qad_grpo_comparison.sh" "$workspace" "$root" "$model"
}

case "$role" in
    post1)
        for model in Qwen2.5-Math-1.5B Qwen3-0.6B Qwen2.5-Math-7B; do consume "$model" direct_g4; done
        ;;
    test)
        for model in Qwen2.5-Math-1.5B Qwen3-0.6B Qwen2.5-Math-7B; do
            consume "$model" mean_g4
            wait_and_eval "$model"
        done
        ;;
    post2)
        grep -qx 'exit_status=0' "$old/post2/Qwen2.5-Math-1.5B/micro-32/direct_g16/top100/walltime.txt"
        producer_seven_b
        ;;
esac
