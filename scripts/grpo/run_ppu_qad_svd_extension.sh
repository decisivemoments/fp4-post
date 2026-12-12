#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the experiment directory}")
role=${3:?Pass the PPU instance name}
test -n "${TMUX:-}"
case "$(hostname)" in "$role"--*) ;; *) exit 2 ;; esac

outputs=$(realpath outputs/grpo)
local_model="$outputs/ppu-qad-local-model-2026-12-11"
recovery="$outputs/ppu-qad-resume-2026-12-12"
math7="$outputs/ppu-qad-7b-recovery-2026-12-11"
instruct="$outputs/ppu-qad-post3-handoff-2026-12-11"
code="$root/code/$role"
case "$role" in
    test)
        model=Qwen3-0.6B
        baseline="$local_model/$model"
        previous_eval="$baseline/eval"
        ;;
    post2)
        model=Qwen2.5-Math-1.5B
        baseline="$outputs/ppu-qad-math15-overnight-2026-12-11/$model"
        previous_eval="$recovery/post2/eval"
        rollout_batch=16
        ;;
    post1)
        model=Qwen2.5-Math-7B
        baseline="$math7/$model"
        previous_eval="$baseline/eval"
        incumbent=qad-7b-zero2-20261211
        rollout_batch=4
        ;;
    post3)
        model=Qwen3-4B-Instruct-2507
        baseline=$(cat "$instruct/$model/selected-layout.txt")
        previous_eval="$baseline/eval"
        incumbent=qad-post3-20261211
        rollout_batch=8
        ;;
    *) exit 2 ;;
esac

run="$root/$model"
mkdir "$run"
exec >> "$run/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
log "waiting incumbent=${incumbent:-none} and qad-resume-20261212"
while tmux has-session -t =qad-resume-20261212 2>/dev/null ||
    { [[ -n "${incumbent:-}" ]] && tmux has-session -t "=$incumbent" 2>/dev/null; }; do
    sleep 30
done
if [[ -s "$recovery/$role/eval/full_kl/summary.json" ]]; then
    previous_eval="$recovery/$role/eval"
fi

case "$role" in
    test|post2) read -r source_micro source_accumulation cache < "$local_model/$model/layout.txt" ;;
    post1) source_micro=8; source_accumulation=8; cache="$baseline/teacher-cache" ;;
    post3) source_micro=16; source_accumulation=4; cache="$baseline/teacher-short" ;;
esac
python3 - "$cache" "$source_accumulation" <<'PY'
from pathlib import Path
import sys
cache, accumulation = Path(sys.argv[1]), int(sys.argv[2])
expected = {f"e0-b{step}-r{rank}.pt" for step in range(100 * accumulation) for rank in range(8)}
actual = {path.name for path in cache.glob("e0-b*-r*.pt") if path.stat().st_size}
if actual != expected:
    raise SystemExit(f"Teacher cache does not match layout: missing={len(expected - actual)} extra={len(actual - expected)}")
print(f"Verified {len(actual)} nonempty teacher cache entries under {cache}")
PY
printf '%s %s %s\n' "$source_micro" "$source_accumulation" "$cache" > "$run/teacher-cache-layout.txt"
export QAD_CODE_DIR="$code" QAD_BASE_MODEL="$workspace/$model"
export QAD_DATA_DIR="$(realpath outputs/assets/deepmath-103K-batch512-2026-12-11/train-data)"
export QAD_TEACHER_CACHE_READ_ONLY=true QAD_TRAIN_TEACHER_CACHE="$cache"
export QAD_CACHE_SOURCE_MICRO_BATCH="$source_micro" QAD_CHECK_FINITE_UPDATES=true
if [[ "$role" == post1 || "$role" == post3 ]]; then
    export QAD_DEEPSPEED_CONFIG="$code/zero2-fp32-communication.json" QAD_PPU_FP32_ZERO2_NORM=enabled
fi

arm() {
    local mode=$1 micro=$source_micro attempt status
    while ((micro >= 1)); do
        attempt="$run/attempts/$mode-micro-$micro"
        export QAD_MICRO_BATCH="$micro" QAD_ACCUMULATION="$((64 / micro))"
        log "train arm=$mode microbatch=$micro accumulation=$QAD_ACCUMULATION cache=read-only"
        status=0
        QAD_RUN_DIR="$attempt" QAD_SMOKE_ONLY=true QAD_SMOKE_DIAGNOSTIC=true \
            QAD_SMOKE_LENGTH=1024 QAD_SMOKE_TEACHER_CACHE="$cache" \
            bash "$root/code/run_ppu_qad_pair.sh" "$workspace" "$run" none "$mode" || status=$?
        if ((status == 0)); then
            QAD_RUN_DIR="$attempt/full" QAD_SKIP_SMOKE=true \
                QAD_RESUME_FROM_CHECKPOINT="$attempt/smoke/checkpoint-2" \
                QAD_PRIOR_SNAPSHOTS_DIR="$attempt/smoke" \
                bash "$root/code/run_ppu_qad_pair.sh" "$workspace" "$run" none "$mode" || status=$?
        fi
        if ((status == 0)); then
            ln -s "$attempt/full" "$run/$mode"
            return 0
        fi
        if ! grep -qiE 'out of memory|allocation failed|alloc_failed' "$attempt/smoke/run.log" "$attempt/full/top100/run.log" 2>/dev/null; then
            log "arm=$mode failed status=$status"
            return "$status"
        fi
        log "arm=$mode OOM at microbatch=$micro"
        micro=$((micro / 2))
    done
    return 1
}

mkdir "$run/attempts"
for mode in direct_g16 direct_g4 mean_g4; do
    if [[ "$role" == post3 && "$mode" != direct_g4 ]]; then
        arm "$mode"
    else
        test -s "$baseline/$mode/top100/checkpoint-100/qat_resume_state.json"
        ln -s "$baseline/$mode" "$run/$mode"
    fi
done
modes='direct_g16 direct_g4 mean_g4'
svd_status=0
arm svd_mean_g4 || svd_status=$?
if ((svd_status == 0)); then
    python_bin="$workspace/runtime/envs/fp4-ppu/bin/python"
    mkdir "$run/merged"
    for step in 10 25 50 100; do
        log "merge SVD checkpoint step=$step for common Direct W4A4 evaluation"
        "$python_bin" "$code/convert_bitlinear_to_standard.py" \
            "$run/svd_mean_g4/top100/checkpoint-$step" "$run/merged/svd_mean_g4-$step" --verify --quiet
    done
    modes+=' svd_mean_g4'
elif [[ "$role" != post3 ]]; then
    exit "$svd_status"
fi

mkdir "$run/eval"
log "evaluate modes=$modes previous=$previous_eval"
QAD_EVAL_MODEL="$QAD_BASE_MODEL" QAD_EVAL_MODES="$modes" QAD_EVAL_REUSE_DIR="$previous_eval" \
    QAD_EVAL_CODE_DIR="$code" QAD_EVAL_RUNTIME_CODE="$code" QAD_EVAL_MERGED_DIR="$run/merged" \
    QAD_EVAL_ROLLOUT_BATCH="${rollout_batch:-16}" \
    bash "$root/code/run_ppu_qad_heldout.sh" "$workspace" "$run/eval" "$run"
if [[ "$role" != post3 ]]; then export QAD_GRPO_ONLY_MODE=svd_mean_g4; fi
log "GRPO from selected snapshots"
QAD_GRPO_CODE_DIR="$code" QAD_GRPO_EVAL_DIR="$run/eval" \
    bash "$root/code/run_ppu_qad_grpo_comparison.sh" "$workspace" "$root" "$model"
exit "$svd_status"
