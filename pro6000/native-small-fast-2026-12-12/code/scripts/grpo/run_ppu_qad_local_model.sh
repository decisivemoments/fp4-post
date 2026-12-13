#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared PPU workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the experiment root}")
role=${3:?Pass the instance name}
previous=$(realpath outputs/grpo/ppu-qad-three-arm-2026-12-11)
case "$role" in
    test) model=Qwen3-0.6B ;;
    post2) model=Qwen2.5-Math-1.5B ;;
    post1) model=Qwen2.5-Math-7B ;;
    *) exit 2 ;;
esac
case "$(hostname)" in "$role"--*) ;; *) exit 2 ;; esac
test -n "${TMUX:-}"
run="$root/$model"
export QAD_CODE_DIR="$root/code" QAD_BASE_MODEL="$workspace/$model"
export QAD_DATA_DIR="$(realpath outputs/assets/deepmath-103K-batch512-2026-12-11/train-data)"
runner="$QAD_CODE_DIR/scripts/grpo/run_ppu_qad_pair.sh"
exec >> "$root/queue-$role.log" 2>&1
log() { printf '%s node=%s model=%s %s\n' "$(date -Is)" "$(hostname)" "$model" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
log 'waiting-for-existing-local-producer-or-handoff'
while tmux has-session -t =qad-batch512-20261211 2>/dev/null || tmux has-session -t =qad-three-arm-20261211 2>/dev/null; do
    sleep 5
done

if [[ "$role" == post1 ]]; then
    for micro in 32 16 8 4 2 1; do
        export QAD_MICRO_BATCH="$micro" QAD_ACCUMULATION="$((64 / micro))"
        layout="$run/micro-$micro"
        mkdir -p "$layout/teacher-short"
        export QAD_TRAIN_TEACHER_CACHE="$layout/teacher-short"
        log "arm=direct_g16 producer microbatch=$micro accumulation=$QAD_ACCUMULATION"
        if QAD_SKIP_SMOKE=true QAD_RUN_DIR="$layout/direct_g16" bash "$runner" "$workspace" "$run" none direct_g16; then
            ln -s "$layout/direct_g16" "$run/direct_g16"
            break
        fi
        grep -qiE 'out of memory|allocation failed|alloc_failed' "$layout/direct_g16/top100/run.log" || exit 1
    done
else
    read -r QAD_MICRO_BATCH QAD_ACCUMULATION QAD_TRAIN_TEACHER_CACHE < "$previous/$model/layout.txt"
    export QAD_MICRO_BATCH QAD_ACCUMULATION QAD_TRAIN_TEACHER_CACHE
fi

grep -qx 'exit_status=0' "$run/direct_g16/top100/walltime.txt"
expected=$((100 * 8 * QAD_ACCUMULATION))
actual=$(find "$QAD_TRAIN_TEACHER_CACHE" -maxdepth 1 -type f -name 'e*-b*-r*.pt' | wc -l)
if (( actual != expected )); then
    log "teacher-cache-incomplete expected=$expected actual=$actual"
    exit 1
fi
printf '%s %s %s\n' "$QAD_MICRO_BATCH" "$QAD_ACCUMULATION" "$QAD_TRAIN_TEACHER_CACHE" > "$run/layout.txt"
log "teacher-cache-complete files=$actual microbatch=$QAD_MICRO_BATCH accumulation=$QAD_ACCUMULATION"

for mode in direct_g4 mean_g4; do
    resume=''
    prior="$previous/$model/$mode/top100"
    if [[ "$model" == Qwen2.5-Math-1.5B && "$mode" == direct_g4 ]]; then
        for step in 50 25 10; do
            checkpoint="$prior/checkpoint-$step"
            if test -s "$checkpoint/qat_resume_state.json" && test -d "$checkpoint/accelerator_state"; then
                resume="$checkpoint"
                break
            fi
        done
    fi
    log "arm=$mode read-only resume=${resume:-none}"
    QAD_TEACHER_CACHE_READ_ONLY=true QAD_SKIP_SMOKE=true QAD_RUN_DIR="$run/$mode" \
        QAD_RESUME_FROM_CHECKPOINT="$resume" QAD_PRIOR_SNAPSHOTS_DIR="$prior" \
        bash "$runner" "$workspace" "$run" none "$mode"
done

mkdir "$run/eval"
log 'heldout-start'
QAD_EVAL_MODEL="$QAD_BASE_MODEL" QAD_EVAL_MODES='direct_g16 direct_g4 mean_g4' \
    bash "$root/code/run_ppu_qad_heldout.sh" "$workspace" "$run/eval" "$run"
log 'grpo-start'
bash "$root/code/run_ppu_qad_grpo_comparison.sh" "$workspace" "$root" "$model"
