#!/bin/bash
# Run from a separate experiment directory, with this directory copied as probe/.
set -eo pipefail
w=$1
out=$PWD
export SOURCE=$w/fp4-post/outputs/grpo/ppu-math7-base-1218 BASE=$w/Qwen2.5-Math-7B
[[ -n "$TMUX" && $(cat "$SOURCE/commit") == c8bf0dc996eaf5e4139e5106c83dcaea42d5234f ]]
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$out"
code=$SOURCE/code
export PYTHONPATH="$code/tools:$code/src:$code/src/grpo:$code:$SOURCE/../ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py=$w/runtime/envs/fp4-ppu/bin/python
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
echo "$(date -Is) $(hostname) $2"
sha256sum -c probe.sha256
if [[ $2 == check ]]; then
    CUDA_VISIBLE_DEVICES="" "$py" -u probe/probe.py check
    exit
fi
[[ $2 == run && ! -e panel-0.json && ! -e rank-0.jsonl ]]
grep -q 'confirmed checkpoint-200' "$SOURCE/guard.log"
CUDA_VISIBLE_DEVICES="" "$py" -u probe/probe.py ready
cards=(0 1 2 3 4 5 6 7)
if [[ $3 == kc3 ]]; then
    [[ $(hostname) == kvcache3--* ]]
    cards=(0 2 3)
elif [[ -n $3 ]]; then
    exit 2
fi
idle() {
    ppu-smi | awk -v card="$1" '/MiB / {if (i++==card && $9=="1MiB" && $13=="0%") ok=1} END {exit !ok}'
}
for card in "${cards[@]}"; do idle "$card"; done
worker() {
    local i card=${cards[$1]}
    export CUDA_VISIBLE_DEVICES=$card
    TRITON_CACHE_DIR=$(mktemp -d /tmp/m7p.XXXXXXXX)
    export TRITON_CACHE_DIR
    "$py" -c 'import torch; assert torch.cuda.device_count()==1; x=torch.ones((256,256),device="cuda",dtype=torch.bfloat16); assert (x@x==256).all().item()'
    for ((i=$1;i<8;i+=${#cards[@]})); do
        echo "$(date -Is) card=$card shard=$i generate"
        "$py" -u probe/probe.py generate "$i" >"generate-$i.log" 2>&1
        sha256sum "panel-$i.json" >"panel-$i.sha256"
        echo "$(date -Is) card=$card shard=$i replay"
        "$py" -u probe/probe.py replay "$i" >"replay-$i.log" 2>&1
        echo "$(date -Is) card=$card shard=$i done"
    done
}
pids=()
for slot in "${!cards[@]}"; do
    worker "$slot" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ $failed == 0 ]]
cat panel-{0..7}.sha256 >panel.sha256
sha256sum -c panel.sha256
"$py" probe/report.py
