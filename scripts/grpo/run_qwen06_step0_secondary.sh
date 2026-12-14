#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?Supply the evaluation directory}" && pwd -P)
shift
repo=/home/zhangjunyi/pro/fp4-post
cd "$repo"
panel=outputs/grpo/native-moving-panel-2026-12-12
code="$repo/$panel/code-panel"
export PATH="$code/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TZ=Asia/Shanghai OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
exec >>"$root/secondary.log" 2>&1
run_slot() {
    export CUDA_VISIBLE_DEVICES="$1"
    for mode in D F E G C B A; do
        [[ ! -s "$root/extra-$mode.npz" ]] || continue
        mkdir "$root/extra-$mode.lock" 2>/dev/null || continue
        echo "$(date -Is) gpu=$1 $mode start"
        if ! python -u "$root/code/qwen06_step0_secondary.py" "$root" "$mode"; then
            rmdir "$root/extra-$mode.lock"
            return 1
        fi
        rmdir "$root/extra-$mode.lock"
        echo "$(date -Is) gpu=$1 $mode done $(find "$root" -maxdepth 1 -name 'extra-?.npz' | wc -l)/7"
    done
}
pids=()
for gpu in "$@"; do run_slot "$gpu" & pids+=("$!"); done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
echo "$(date -Is) finished failed=$failed"
exit "$failed"
