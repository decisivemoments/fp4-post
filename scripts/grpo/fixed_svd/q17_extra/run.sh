#!/bin/bash
set -eo pipefail
[[ -n "$TMUX" && $(hostname) == kvcache3--* ]]
w=$1
root=$(realpath "$2")
export BACKEND=$3
shift 3
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$root"
export PROBE_ROOT="$root" PROBE_BASE="$w/Qwen3-1.7B" EXTRA_OUT="$root/$BACKEND"
python=$w/runtime/envs/fp4-ppu/bin/python
p=$root/scripts/grpo/fixed_svd
export PYTHONPATH="$p/q17_probe:$root/code/src:$root/code/src/grpo:$root/code:$w/fp4-post/outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$(mktemp -d /tmp/q17extra.XXXXXXXX)
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
sha256sum -c inputs.sha256
sha256sum -c panel.sha256
sha256sum -c extra.sha256
src=$root/../q17-nothink-fixed-post2-1215/batch-16/train
for step in "$@"; do
    echo "$(date -Is) waiting $step"
    until [[ -s $src/checkpoint-$step/resume-ready.json ]]; do sleep 30; done
    dest=$EXTRA_OUT/step-$step
    mkdir "$dest"
    echo "$(date -Is) replay $step $BACKEND"
    if [[ $BACKEND == cuda ]]; then
        [[ $step != 300 && ! -e $src/checkpoint-300/resume-ready.json ]]
        export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        jobs=()
        for i in {0..7}; do
            CUDA_VISIBLE_DEVICES=$i "$python" -u "$p/q17_extra/extra.py" "$i" "$step" > "$dest/$i.log" 2>&1 &
            jobs+=($!)
        done
        status=0
        for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
        ((status==0))
    else
        [[ $BACKEND == cpu ]]
        export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
        nice -n 15 "$python" -u "$p/q17_extra/svd.py" "$EXTRA_OUT" "$step"
        echo "$(date -Is) SVD complete $step"
        for offset in 0 4; do
            jobs=()
            for i in $(seq "$offset" "$((offset+3))"); do
                nice -n 15 "$python" -u "$p/q17_extra/extra.py" "$i" "$step" > "$dest/$i.log" 2>&1 &
                jobs+=($!)
            done
            status=0
            for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
            ((status==0))
        done
    fi
    "$python" "$p/q17_extra/report_extra.py" "$EXTRA_OUT" "$step" >"$dest/summary.txt"
    date -Is > "$dest/done"
    echo "$(date -Is) complete $step"
done
