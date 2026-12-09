#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

root=${1:?Usage: run_native_rollout_probabilities.sh OUTPUT_ROOT REFERENCE WAIT_LANE GPU...}
reference=${2:?Original response repair run}
wait_lane=${3:?Training lane to finish before using its GPUs, or -}
shift 3
(( $# > 0 )) || exit 2
export PATH="$PWD/.conda-fp4/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/src/grpo:${PYTHONPATH:-}"
export FP4_CAPTURE_TOKEN_DISTRIBUTIONS=true TZ=Asia/Shanghai
mkdir -p "$root"
printf '%q ' bash scripts/grpo/run_native_rollout_probabilities.sh "$root" "$reference" "$wait_lane" "$@" > "$root/probability-command.txt"
printf '\n' >> "$root/probability-command.txt"
for file in prompts.json development.json inspected-prompts.json; do
    cp "$reference/$file" "$root/$file"
done
printf '[%(%F %T %z)T] Waiting for %s before acquiring GPUs %s\n' -1 "$wait_lane" "$*"
if [[ $wait_lane != - ]]; then
    while [[ ! -f "$wait_lane/queue.exit" ]]; do sleep 30; done
fi
printf '[%(%F %T %z)T] Starting probability capture\n' -1
bash scripts/grpo/run_native_response_repair.sh "$root" "$@"
printf '[%(%F %T %z)T] Capture complete and verified; analysis can be run separately\n' -1
