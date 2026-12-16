#!/bin/bash
set -eo pipefail
[[ -n "$TMUX" && $(hostname) == kvcache3--* ]]
w=$1
root=$(realpath "$2")
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$root"
p=$root/scripts/grpo/fixed_svd/q17_half
code=$root/code
python=$w/runtime/envs/fp4-ppu/bin/python
export PYTHON_EXEC=$python PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$w/fp4-post/outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TRITON_CACHE_DIR=$(mktemp -d /tmp/q17half.XXXXXXXX)
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
sha256sum -c fork.sha256
sha256sum -c inputs.sha256
if [[ $3 == trial ]]; then
    echo "$(date -Is) isolated 200 to 201"
    "$python" -u "$p/launch.py" 200
    [[ $(grep -c TRIAL_COMPLETE_201 trial/train.log) == 8 ]]
    date -Is > trial/done
else
    [[ $3 == train && -s trial/done ]]
    probe=../q17-layer-probe-1216
    echo "$(date -Is) waiting for 300 replay"
    until [[ -s $probe/step-300/done && -s $probe/step-300/summary.txt ]] && ppu-smi | grep -F 'No running processes found' >/dev/null; do sleep 10; done
    sha256sum -c fork.sha256
    echo "$(date -Is) resume 300"
    "$python" -u "$p/launch.py" 300
    test -s batch-16/train/checkpoint-1000/resume-ready.json
fi
