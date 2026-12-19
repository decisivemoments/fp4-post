#!/bin/bash
set -eo pipefail
w=$1
out=$PWD
[[ -n $TMUX && $(hostname) == kvcache3--* ]]
export SOURCE=$w/fp4-post/outputs/grpo/ppu-math7-base-1218 BASE=$w/Qwen2.5-Math-7B
export PANEL=$SOURCE/../math7-grad-1219/kc3
[[ $(cat "$SOURCE/commit") == c8bf0dc996eaf5e4139e5106c83dcaea42d5234f ]]
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$out"
code=$SOURCE/code
export PYTHONPATH="$code/tools:$code/src:$code/src/grpo:$code:$SOURCE/../ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py=$w/runtime/envs/fp4-ppu/bin/python
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
echo "$(date -Is) $(hostname) $(cat commit)"
sha256sum -c probe.sha256
cmp probe/probe.py "$PANEL/probe/probe.py"
(cd "$PANEL"; sha256sum -c panel.sha256)
CUDA_VISIBLE_DEVICES="" "$py" -u probe/hidden.py check
cards=(0 2 3)
for i in "${cards[@]}"; do
    ppu-smi | awk -v card="$i" '/MiB / {if (i++==card && $9=="1MiB" && $13=="0%") ok=1} END {exit !ok}'
done
pids=()
for rank in 0 1 2; do
    echo "$(date -Is) rank=$rank device=${cards[$rank]}"
    CUDA_VISIBLE_DEVICES=${cards[$rank]} TRITON_CACHE_DIR=$(mktemp -d /tmp/h7.XXXXXXXX) "$py" -u probe/hidden.py "$rank" >"worker-$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ $failed == 0 ]]
echo "$(date -Is) HIDDEN_OK 252"
