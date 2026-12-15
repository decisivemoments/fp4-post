#!/bin/bash
set -eo pipefail
[[ -n "$TMUX" && $(hostname) == post2--* ]]
w=$1
d=$2
code=$d/diagnostic
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$w/fp4-post"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$PWD/outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$d/paired"
log(){ echo "$(date -Is)" "$@"; }
grep -qx exit_status=0 outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13/bf16-high-batch/batch-64/walltime.txt
shift 2
if (( !$# )); then set -- 200 100 300 400 450; fi
for s in "$@"; do
    until [[ -s $d/control/$s.sha256 ]] && ppu-smi | grep -F 'No running processes found' >/dev/null; do
        log waiting "$s"
        sleep 120
    done
    log start "$s"
    pids=()
    i=0
    for arm in A B C D; do
        for mode in bf16 qdq; do
            (export CUDA_VISIBLE_DEVICES=$i
             python -u "$code/scripts/grpo/fixed_svd/ppu_paired.py" "$d" "$w/Qwen3-0.6B" "$arm" "$s" "$mode" 16
            ) >"$d/paired/$s-$arm-$mode.log" 2>&1 &
            pids+=($!)
            i=$((i+1))
        done
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    log finished "$s" status=$status
    if ((status)); then exit 1; fi
done
