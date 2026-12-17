#!/bin/bash
set -eo pipefail
[[ -n "$TMUX" ]]
r=$(realpath "$1")
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
if [[ "$2" == ppu ]]; then
    w=$3
    [[ $(hostname) == kvcache5--* ]]
    cd "$w"
    source runtime/activate-fp4-ppu.sh
    export PYTHONPATH="$r/src:$r/src/grpo:$r:$w/fp4-post/outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
    export MKL_NUM_THREADS=1
    base="$w/Qwen3-0.6B"
    python="$w/runtime/envs/fp4-ppu/bin/python"
    ppu-smi > "$r/devices.log"
    grep -F 'No running processes found' "$r/devices.log"
else
    [[ "$2" == pro ]]
    export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
    export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="$r/src:$r/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
    export METIS_NATIVE_FP4_QUANTIZER=te PYTORCH_ALLOC_CONF=expandable_segments:True
    base=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B
    python="$r/.conda-fp4/bin/python"
    for gpu in 2 3 4 7; do
        used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        ((used<100))
    done
fi
cd "$r"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p paired shards
jobs=()
start=0
for gpu in 2 3 4 7; do
    echo "$(date -Is) gpu=$gpu offset=$start"
    TRITON_CACHE_DIR=$(mktemp -d /tmp/codeq06.XXXXXXXX) CUDA_VISIBLE_DEVICES=$gpu "$python" -u scripts/grpo/fixed_svd/code_only.py "$r" "$base" "$start" "$((start+32))" >"code-$gpu.log" 2>&1 &
    jobs+=($!)
    start=$((start+32))
done
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
((rc==0))
mv paired/450-D-code-*.jsonl shards/
cat shards/450-D-code-*.jsonl >paired/450-D-code.partial
[[ $(wc -l <paired/450-D-code.partial) == 1024 ]]
mv paired/450-D-code.{partial,jsonl}
"$python" scripts/grpo/fixed_svd/answer_structure.py "$r" "$base" >boxes.csv
