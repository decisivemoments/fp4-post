#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the recovery directory}")
case "$(hostname)" in post2--*) ;; *) exit 2 ;; esac
test -n "${TMUX:-}"

model=Qwen2.5-Math-1.5B
previous=$(realpath outputs/grpo/ppu-qad-local-model-2026-12-11)/"$model"
code="$root/code"
run="$root/$model"
mkdir "$run"
exec >> "$root/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT

read -r source_micro source_acc cache < "$previous/layout.txt"
test "$source_micro $source_acc" = '32 2'
test "$(find "$cache" -maxdepth 1 -type f -name 'e0-b*-r*.pt' | wc -l)" -eq 1600
export QAD_CODE_DIR="$code" QAD_BASE_MODEL="$workspace/$model"
export QAD_DATA_DIR="$(realpath outputs/assets/deepmath-103K-batch512-2026-12-11/train-data)"
export QAD_TRAIN_TEACHER_CACHE="$cache" QAD_TEACHER_CACHE_READ_ONLY=true
export QAD_CACHE_SOURCE_MICRO_BATCH="$source_micro"
export QAD_SKIP_SMOKE=true QAD_CHECK_FINITE_UPDATES=true
export QAD_CHECKPOINT_STEPS=10,25,35,50,65,80,90,100
test -s "$previous/direct_g4/top100/checkpoint-25/qat_resume_state.json"
ln -s "$previous/direct_g16" "$run/direct_g16"

collect_checkpoints() {
    local source=$1 destination=$2 checkpoint ready
    for checkpoint in "$source"/checkpoint-*; do
        test -s "$checkpoint/qat_resume_state.json" || continue
        ready="$destination/${checkpoint##*/}"
        if [[ ! -e "$ready" ]]; then ln -s "$(realpath "$checkpoint")" "$ready"; fi
    done
}

micro_limit=32
for mode in direct_g4 mean_g4; do
    mode_dir="$run/$mode"
    mkdir -p "$mode_dir/top100"
    snapshots="$mode_dir/top100"
    resume_acc="$source_acc"
    if [[ "$mode" == direct_g4 ]]; then
        collect_checkpoints "$previous/$mode/top100" "$snapshots"
    fi
    for micro in 32 16 8 4; do
        (( micro <= micro_limit )) || continue
        accumulation=$((64 / micro))
        resume=$(find "$snapshots" -maxdepth 1 -name 'checkpoint-*' | sort -V | tail -1)
        attempt="$mode_dir/micro-$micro"
        log "arm=$mode microbatch=$micro accumulation=$accumulation global_batch=512 resume=${resume##*/}"
        status=0
        QAD_RUN_DIR="$attempt" QAD_MICRO_BATCH="$micro" QAD_ACCUMULATION="$accumulation" \
            QAD_RESUME_FROM_CHECKPOINT="$resume" QAD_PRIOR_SNAPSHOTS_DIR="$snapshots" \
            QAD_RESUME_SOURCE_ACCUMULATION="$resume_acc" \
            bash "$code/run_ppu_qad_pair.sh" "$workspace" "$mode_dir" none "$mode" || status=$?
        collect_checkpoints "$attempt/top100" "$snapshots"
        latest=$(find "$snapshots" -maxdepth 1 -name 'checkpoint-*' | sort -V | tail -1)
        if [[ "$latest" != "$resume" ]]; then resume_acc="$accumulation"; fi
        if test -s "$snapshots/checkpoint-100/qat_resume_state.json"; then
            micro_limit="$micro"
            log "arm=$mode complete microbatch=$micro"
            break
        fi
        if ! grep -qiE 'out of memory|allocation failed|alloc_failed' "$attempt/top100/run.log"; then
            log "arm=$mode failed status=$status"
            exit 1
        fi
        log "arm=$mode oom microbatch=$micro last_complete=${latest##*/}"
    done
    test -s "$snapshots/checkpoint-100/qat_resume_state.json"
done

for batches in 2:16 1:8 1:2; do
    eval_dir="$run/eval-${batches/:/-}"
    mkdir "$eval_dir"
    log "heldout-and-grpo-start kl_batch=${batches%:*} rollout_batch=${batches#*:}"
    if QAD_EVAL_MODEL="$QAD_BASE_MODEL" QAD_EVAL_MODES='direct_g16 direct_g4 mean_g4' \
        QAD_EVAL_RUNTIME_CODE="$code" QAD_EVAL_KL_BATCH="${batches%:*}" \
        QAD_EVAL_ROLLOUT_BATCH="${batches#*:}" bash "$code/run_ppu_qad_heldout.sh" "$workspace" "$eval_dir" "$run"; then
        ln -s "$eval_dir" "$run/eval"
        log 'heldout-and-grpo-start-complete'
        exit 0
    fi
    if ! grep -RqiE --include=run.log 'out of memory|allocation failed|alloc_failed' "$eval_dir"; then
        exit 1
    fi
done
exit 1
