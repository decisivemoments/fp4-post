#!/bin/bash
set -eo pipefail
w=$1
r=$2
[[ -n "$TMUX" && $(hostname) == kvcache5--* ]]
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$r"
export PYTHONPATH="$r/src:$r/src/grpo:$r:$w/fp4-post/outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$(mktemp -d /tmp/q06cross.XXXXXXXX)
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
ppu-smi > devices.log
grep -F 'No running processes found' devices.log
CUDA_VISIBLE_DEVICES=6 "$w/runtime/envs/fp4-ppu/bin/python" -u scripts/grpo/fixed_svd/matched_prefix.py "$r" "$w/Qwen3-0.6B" D 450 ppu
