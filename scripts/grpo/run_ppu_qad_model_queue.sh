#!/usr/bin/env bash
set -euo pipefail

root=$(realpath -m "${1:?Pass the experiment root}")
reference=$(realpath "${2:?Pass the Qwen3-0.6B reference run}")
wait_for=${3:?Pass a prior training walltime file or none}
shift 3
models=("$@")
test "${#models[@]}" -gt 0
code="$root/code"
tb="$reference/dependencies/tb-python"
math_deps=/tmp/fp4-qad-20261211-deps
export PYTHONPATH="$tb:$math_deps:$PWD/src:$PWD/src/grpo${PYTHONPATH:+:$PYTHONPATH}"
export QAD_CODE_DIR="$code" QAD_REQUIRE_TENSORBOARD=true QAD_EVAL_LIMIT=64
export QAD_TRITON_CACHE_DIR="/tmp/fp4-qad-multimodel-triton-$(hostname)"
runner="$code/run_ppu_qad_budget.sh"

if [[ "$wait_for" != none ]]; then
    until test -s "$wait_for"; do sleep 15; done
fi
until test -s "$reference/dependencies/tb-ready" || test -f "$reference/dependencies/tb-ready"; do sleep 5; done
python -c 'from torch.utils.tensorboard import SummaryWriter'

log() {
    printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*" | tee -a "$root/queue-$(hostname).log"
}

run_model() {
    local name=$1 run="$root/$1"
    export QAD_BASE_MODEL
    QAD_BASE_MODEL=$(realpath "../$name")
    case "$name" in
        Qwen3-0.6B-Base) export QAD_MICRO_BATCH=4 QAD_ACCUMULATION=1 QAD_EVAL_BATCH=8 ;;
        Qwen3-1.7B*|Qwen2.5-Math-1.5B) export QAD_MICRO_BATCH=2 QAD_ACCUMULATION=2 QAD_EVAL_BATCH=8 ;;
        *) export QAD_MICRO_BATCH=1 QAD_ACCUMULATION=4 QAD_EVAL_BATCH=4 ;;
    esac
    mkdir -p "$run"
    ln -s "$reference/data" "$run/data"
    log "$name smoke-start"
    bash "$runner" "$run" smoke || return
    local event
    event=$(find "$run/smoke/runs" -type f -name 'events.out.tfevents*' -print -quit)
    test -n "$event" || return 1
    python - "$run/smoke/runs" <<'PY' || return
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
events = EventAccumulator(sys.argv[1]).Reload()
assert len(events.Scalars("time/step_seconds")) == 2, events.Tags()
PY
    log "$name smoke-pass tensorboard=$event"
    log "$name paired-baseline-start"
    bash "$runner" "$run" bf16 || return
    bash "$runner" "$run" direct_qdq || return
    log "$name 100-step-start"
    bash "$runner" "$run" train || return
    for step in 10 25 50 100; do
        bash "$runner" "$run" snapshot "$step" || return
    done
}

pending=("${models[@]}")
while (("${#pending[@]}")); do
    next=()
    progress=false
    for model in "${pending[@]}"; do
        if [[ "$model" != Qwen3-1.7B && "$model" != Qwen3-4B-Instruct-2507 && ! -f "../$model/.qad-download-ready" ]]; then
            next+=("$model")
            continue
        fi
        progress=true
        if run_model "$model"; then
            log "$model finished"
        else
            status=$?
            log "$model failed exit_status=$status"
        fi
    done
    pending=("${next[@]}")
    if ! "$progress" && (("${#pending[@]}")); then
        log "waiting_for_weights=${pending[*]}"
        sleep 60
    fi
done
