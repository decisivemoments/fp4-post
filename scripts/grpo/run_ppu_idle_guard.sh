#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared workspace}
output=${2:?Pass a new output directory under outputs/grpo}
deadline=${3:?Pass the stop time as an ISO timestamp with timezone}
shift 3
case "$(hostname)" in test--*|post1--*|post2--*|post3--*) ;; *) exit 2 ;; esac
case "$output" in outputs/grpo/*) ;; *) exit 2 ;; esac
test -n "${TMUX:-}"
source_dir=$(dirname "$(realpath "$0")")
cd "$workspace/fp4-post"
mkdir -p "$(dirname "$output")"
mkdir "$output"
printf '%q ' bash "$0" "$workspace" "$output" "$deadline" "$@" > "$output/command.sh"
printf '\n' >> "$output/command.sh"
output=$(realpath "$output")
exec >> "$output/guard.log" 2>&1

cd "$workspace"
source runtime/activate-fp4-ppu.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$workspace/runtime/envs/fp4-ppu/bin/python" "$source_dir/ppu_idle_guard.py" "$output" "$deadline" "$@"
