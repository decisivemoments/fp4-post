#!/bin/bash
# Run inside Pro tmux from an archived source tree with the six Pro checkpoints linked.
set -euo pipefail
[[ -n "$TMUX" ]]
r=$(realpath "$1")
cd "$r"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$r/src:$r/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export METIS_NATIVE_FP4_QUANTIZER=te PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
base=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B
mkdir -p paired
worker() {
    local gpu=$1 arm=$2 step=$3 mode used
    export CUDA_VISIBLE_DEVICES=$gpu TRITON_CACHE_DIR="$r/cache-$gpu"
    for mode in bf16 native rounded; do
        used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        if ((used>100)); then echo "busy $gpu"; return 1; fi
        echo "$(date -Is) $gpu $arm $step $mode"
        "$r/.conda-fp4/bin/python" -u - "$r" "$base" "$arm" "$step" "$mode" >>"$step-$arm-$mode.log" 2>&1 <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, 'scripts/grpo/fixed_svd')
from aligned_pair import Native, Aligned, panel
root, base, arm, step, mode = sys.argv[1:]
panel.Projection = {'native': Native, 'rounded': Aligned, 'bf16': panel.Projection}[mode]
panel.main(Path(root), base, arm, int(step), mode, 16)
PY
    done
}
jobs=()
for spec in 1:A:450 2:B:450 3:C:450 4:D:450 6:B:1000 7:D:1000; do
    IFS=: read -r gpu arm step <<< "$spec"
    worker "$gpu" "$arm" "$step" &
    jobs+=($!)
done
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
echo "$(date -Is) exit $rc"
exit "$rc"
