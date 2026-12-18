#!/bin/bash
# Run inside Pro tmux from an archived source tree with the six Pro checkpoints linked.
set -euo pipefail
[[ -n "$TMUX" ]]
r=$(realpath "$1")
cd "$r"
template=${2:-nonthinking}
[[ $template == nonthinking || $template == default ]]
echo "$(date -Is) template=$template dual EOS"
if ! (set -C; echo "$template" >template.txt) 2>/dev/null; then
    [[ $(cat template.txt) == "$template" ]]
fi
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
    shift 3
    for mode in "$@"; do
        [[ ! -f paired/$step-$arm-$mode.jsonl ]] || continue
        used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        if ((used>100)); then echo "busy $gpu"; return 1; fi
        echo "$(date -Is) $gpu $arm $step $mode"
        "$r/.conda-fp4/bin/python" -u - "$r" "$base" "$arm" "$step" "$mode" "$template" >>"$step-$arm-$mode.log" 2>&1 <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, 'scripts/grpo/fixed_svd')
from aligned_pair import Native, Aligned, panel
root, base, arm, step, mode, template = sys.argv[1:]
panel.Projection = {'native': Native, 'rounded': Aligned, 'bf16': panel.Projection}[mode]
panel.main(Path(root), base, arm, int(step), mode, 16, default_thinking=template == "default")
PY
    done
}
for step in 450 1000; do
    jobs=()
    if [[ $step == 450 ]]; then
        specs=(1:A 2:B 3:C 4:D)
    else
        specs=(1:B:rounded 2:B:bf16 3:D:rounded 4:D:bf16)
    fi
    for spec in "${specs[@]}"; do
        IFS=: read -r gpu arm first <<< "$spec"
        case "$first" in
            rounded) modes=(rounded) ;;
            bf16) modes=(bf16 native) ;;
            *) modes=(bf16 native rounded) ;;
        esac
        worker "$gpu" "$arm" "$step" "${modes[@]}" &
        jobs+=($!)
    done
    rc=0
    for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
    if ((rc)); then echo "$(date -Is) failed $step"; exit 1; fi
done
"$r/.conda-fp4/bin/python" scripts/grpo/fixed_svd/pro_recheck_summary.py >summary.tmp
mv summary.tmp summary.csv
echo "$(date -Is) exit 0"
