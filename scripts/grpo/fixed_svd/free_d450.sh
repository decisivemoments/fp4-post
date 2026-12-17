#!/bin/bash
set -eo pipefail
[[ -n "$TMUX" ]]
r=$(realpath "$1")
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
    specs=(6:qdq 7:rounded)
else
    [[ "$2" == pro ]]
    export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
    export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="$r/src:$r/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
    export METIS_NATIVE_FP4_QUANTIZER=te PYTORCH_ALLOC_CONF=expandable_segments:True
    base=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B
    python="$r/.conda-fp4/bin/python"
    specs=(4:native 6:qdq 7:rounded)
    for spec in "${specs[@]}"; do
        used=$(nvidia-smi -i "${spec%:*}" --query-gpu=memory.used --format=csv,noheader,nounits)
        ((used<100))
    done
fi
cd "$r"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p paired
jobs=()
for spec in "${specs[@]}"; do
    mode=${spec#*:}
    echo "$(date -Is) $spec"
    TRITON_CACHE_DIR=$(mktemp -d /tmp/freeq06.XXXXXXXX) CUDA_VISIBLE_DEVICES=${spec%:*} "$python" -u scripts/grpo/fixed_svd/free_d450.py "$r" "$base" "$mode" >"$mode.log" 2>&1 &
    jobs+=($!)
done
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
echo "$(date -Is) exit $rc"
exit "$rc"
