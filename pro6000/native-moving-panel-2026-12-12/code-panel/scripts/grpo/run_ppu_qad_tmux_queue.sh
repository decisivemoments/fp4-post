#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared PPU workspace}
root=${2:?Pass the original experiment root relative to the repo}
reference=${3:?Pass the reference run relative to the repo}
incumbent=${4:?Pass the incumbent experiment name}
name=${5:?Pass the queued experiment name}
retry_id=${6:?Pass the retry directory name}

cd "$workspace/fp4-post"
root=$(realpath "$root")
reference=$(realpath "$reference")
node=$(hostname)
legacy_log="$root/queue-$node.log"
retry="$root/$retry_id"
run="$retry/$name"
mkdir -p "$retry"
exec >> "$retry/queue-$node.log" 2>&1

log() {
    printf '%s node=%s model=%s %s\n' "$(date -Is)" "$node" "$name" "$*"
}

node_idle() {
    local status
    status=$(ppu-smi) || return 1
    awk '/Processes:/ { found=1 } found && $2 ~ /^[0-9]+$/ { busy=1 }
        END { exit !(found && !busy) }' <<< "$status"
}

test -n "${TMUX:-}"
test -f "$legacy_log"
trap 'status=$?; log "queue-exit status=$status"' EXIT
log "waiting-for=$incumbent"
while ! awk -v model="$incumbent" '$3 == model && ($4 == "finished" || $4 == "failed") {
    ended=1
} END { exit !ended }' "$legacy_log" || ! node_idle; do
    sleep 30
done
log "incumbent-ended-and-ppu-idle"

cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
export PYTHONPATH="$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:$PWD/src:$PWD/src/grpo${PYTHONPATH:+:$PYTHONPATH}"
export QAD_CODE_DIR="$root/code" QAD_BASE_MODEL="$workspace/$name"
export QAD_REQUIRE_TENSORBOARD=true QAD_EVAL_LIMIT=64
export QAD_TRITON_CACHE_DIR="/tmp/fp4-qad-multimodel-triton-$node"
python -c 'from torch.utils.tensorboard import SummaryWriter'

runner=$(mktemp /tmp/fp4-qad-budget.XXXXXX)
cp "$QAD_CODE_DIR/run_ppu_qad_budget.sh" "$runner"
trap 'status=$?; rm -f -- "$runner"; log "queue-exit status=$status"' EXIT

stage() {
    log "stage=$* start"
    bash "$runner" "$run" "$@" || return $?
    log "stage=$* complete"
}

reuse() {
    local relative=$1
    local source_path="$root/$name/$relative"
    test -s "$source_path/summary.json" ||
        { log "missing-reusable-summary=$source_path"; return 1; }
    mkdir -p "$(dirname "$run/$relative")"
    ln -s "$source_path" "$run/$relative"
    log "reused=$source_path"
}

mkdir "$run"
ln -s "$reference/data" "$run/data"
case "$name" in
    Qwen3-1.7B)
        export QAD_MICRO_BATCH=2 QAD_ACCUMULATION=2 QAD_EVAL_BATCH=8
        reuse smoke/readback
        reuse baseline/bf16
        reuse baseline/direct_qdq
        ;;
    Qwen3-4B-Instruct-2507)
        export QAD_MICRO_BATCH=1 QAD_ACCUMULATION=4 QAD_EVAL_BATCH=4
        reuse smoke/readback
        reuse baseline/bf16
        stage direct_qdq
        ;;
    Qwen2.5-Math-1.5B)
        export QAD_MICRO_BATCH=2 QAD_ACCUMULATION=2 QAD_EVAL_BATCH=8
        test -f "$QAD_BASE_MODEL/.qad-download-verified"
        stage smoke
        python - "$run/smoke/runs" <<'PY'
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

events = EventAccumulator(sys.argv[1]).Reload()
assert [event.step for event in events.Scalars("time/step_seconds")] == [1, 2]
PY
        stage bf16
        stage direct_qdq
        ;;
    *) log "unsupported-model"; exit 2 ;;
esac
stage train
failed=0
for step in 10 25 50 100; do
    stage snapshot "$step" || { log "snapshot-failed step=$step"; failed=1; }
done
exit "$failed"
