#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$1" && pwd -P)
recipe=$2
run="$root/$recipe"
while tmux has-session -t "=fixed450-$recipe-train" 2>/dev/null; do sleep 60; done
test -f "$run/working-size"
test -s "$run/batch-32-rollout-128/train/checkpoint-450/trainer_state.json"
exec bash "$root/run.sh" "$root" eval "$recipe"
