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
ppu-smi | grep 'No running processes found'
for stage in generate replay; do
    pids=()
    for i in {0..7}; do
        CUDA_VISIBLE_DEVICES=$i TRITON_CACHE_DIR=$(mktemp -d /tmp/m7p.XXXXXXXX) "$py" -u probe/probe.py "$stage" "$i" >"$stage-$i.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    [[ $failed == 0 ]]
    if [[ $stage == generate ]]; then sha256sum panel-*.json >panel.sha256; fi
    echo "$(date -Is) finished $stage"
done
sha256sum -c panel.sha256
"$py" probe/report.py
