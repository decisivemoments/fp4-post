#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared workspace}
cd "$workspace/fp4-post"
repair=$(realpath "${2:?Pass the recovery experiment directory}")
role=${3:?Pass the PPU instance name}
test -n "${TMUX:-}"
case "$(hostname)" in "$role"--*) ;; *) exit 2 ;; esac

outputs=$(realpath outputs/grpo)
tools="$repair/code"
result="$repair/$role"
mkdir "$result"
exec >> "$result/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT

case "$role" in
    test)
        experiment="$outputs/ppu-qad-local-model-2026-12-11"
        model=Qwen3-0.6B
        pair="$experiment/$model"
        previous_eval="$pair/eval"
        ;;
    post2)
        experiment="$outputs/ppu-qad-math15-overnight-2026-12-11"
        model=Qwen2.5-Math-1.5B
        pair="$experiment/$model"
        previous_eval="$pair/eval-2-4"
        rollout_batch=16
        ;;
    post1)
        experiment="$outputs/ppu-qad-7b-recovery-2026-12-11"
        model=Qwen2.5-Math-7B
        pair="$experiment/$model"
        previous_eval="$pair/eval"
        incumbent=qad-7b-zero2-20261211
        rollout_batch=4
        ;;
    post3)
        experiment="$outputs/ppu-qad-post3-handoff-2026-12-11"
        model=Qwen3-4B-Instruct-2507
        pair=$(cat "$experiment/$model/selected-layout.txt")
        previous_eval="$pair/eval"
        incumbent=qad-post3-20261211
        rollout_batch=8
        ;;
    *) exit 2 ;;
esac
if [[ -n "${incumbent:-}" ]]; then
    log "waiting for $incumbent"
    while tmux has-session -t "=$incumbent" 2>/dev/null; do sleep 30; done
fi
code="$tools/$role"
eval_dir="$previous_eval"
if ! grep -q 'queue-exit status=0$' "$previous_eval/queue.log"; then
    eval_dir="$result/eval"
    mkdir "$eval_dir"
    modes='direct_g16 direct_g4 mean_g4'
    if [[ "$role" == post3 ]]; then modes=direct_g4; fi
    log "resume held-out rollout and G8 start from $previous_eval"
    QAD_EVAL_REUSE_DIR="$previous_eval" QAD_EVAL_MODEL="$workspace/$model" \
        QAD_EVAL_RUNTIME_CODE="$code" QAD_EVAL_CODE_DIR="$code" QAD_EVAL_MODES="$modes" \
        QAD_EVAL_ROLLOUT_BATCH="$rollout_batch" \
        bash "$tools/run_ppu_qad_heldout.sh" "$workspace" "$eval_dir" "$pair"
fi
if [[ "$role" != post3 ]] && ! grep -qs 'queue-exit status=0$' "$pair/grpo/queue.log"; then
    log "start 20-step GRPO comparison from $eval_dir"
    QAD_GRPO_CODE_DIR="$code" QAD_GRPO_EVAL_DIR="$eval_dir" QAD_GRPO_OUTPUT_DIR="$result/grpo" \
        bash "$tools/run_ppu_qad_grpo_comparison.sh" "$workspace" "$experiment" "$model"
fi
