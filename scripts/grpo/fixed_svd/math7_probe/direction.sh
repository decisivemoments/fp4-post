#!/bin/bash
set -eo pipefail
w=$1
out=$PWD
[[ -n $TMUX && $(hostname) == kvcache3--* ]]
root=$w/fp4-post/outputs/grpo
export PANEL=$root/math7-grad-1219/kc3
count=252
if [[ ${2:-7} == 0.6 ]]; then
    export SOURCE=$root/ppu-q06-aligned-post2-1217-1 BASE=$w/Qwen3-0.6B
    [[ $(cat "$SOURCE/commit") == 04845dc1889e77d9286d7b72548815610be53642 ]]
    count=336
elif [[ ${2:-7} == 1.5 ]]; then
    export SOURCE=$root/ppu-math15-base-1218/test BASE=$w/Qwen2.5-Math-1.5B
    [[ $(cat "$SOURCE/commit") == 17800b1d8c5e2c311aa04d57611c080ff737c8f5 ]]
    cmp "$BASE/tokenizer.json" "$w/Qwen2.5-Math-7B/tokenizer.json"
else
    [[ ${2:-7} == 7 ]]
    export SOURCE=$root/ppu-math7-base-1218 BASE=$w/Qwen2.5-Math-7B
    [[ $(cat "$SOURCE/commit") == c8bf0dc996eaf5e4139e5106c83dcaea42d5234f ]]
fi
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$out"
code=$SOURCE/code
export PYTHONPATH="$code/tools:$code/src:$code/src/grpo:$code:$root/ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py=$w/runtime/envs/fp4-ppu/bin/python
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
echo "$(date -Is) $(hostname) $(cat commit)"
sha256sum -c probe.sha256
echo 6e02259aea225ff165e0bb5b06dde96460ed6cd81d5bab4d920ea4146b78cba6 "$PANEL/probe/probe.py" | sha256sum -c -
(cd "$PANEL"; sha256sum -c panel.sha256)
CUDA_VISIBLE_DEVICES="" "$py" -u probe/hidden.py check
worker=direction.py
if [[ ${3:-} == ste ]]; then
    [[ $2 == 7 ]]
    worker=forward_ste.py
    CUDA_VISIBLE_DEVICES="" "$py" -u probe/forward_ste.py check
fi
cards=(0 2 3)
for i in "${cards[@]}"; do
    ppu-smi | awk -v card="$i" '/MiB / {if (i++==card && $9=="1MiB" && $13=="0%") ok=1} END {exit !ok}'
done
pids=()
for rank in 0 1 2; do
    echo "$(date -Is) rank=$rank device=${cards[$rank]}"
    CUDA_VISIBLE_DEVICES=${cards[$rank]} TRITON_CACHE_DIR=$(mktemp -d /tmp/h7.XXXXXXXX) "$py" -u "probe/$worker" "$rank" >"worker-$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ $failed == 0 ]]
if [[ $worker == forward_ste.py ]]; then
    echo "$(date -Is) STE_OK 126"
else
    echo "$(date -Is) DIRECTION_OK $((count*2))"
fi
