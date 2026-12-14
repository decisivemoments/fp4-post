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
exec >>"$root/queue.log" 2>&1
entry="$root/code/qwen06_step0_panel.py"
gpu_list=("$@")
[[ $# -gt 0 ]]
echo "$(date -Is) launch $*"
python -u "$entry" "$root" prepare
run_slot() {
    export CUDA_VISIBLE_DEVICES="$1"
    if [[ "$1" = "${gpu_list[0]}" && ! -s "$root/profile.pt" ]]; then
        echo "$(date -Is) calibrating on GPU $1"
        python -u "$entry" "$root" calibrate >> "$root/calibrate.log" 2>&1 || return 1
        echo "$(date -Is) profile ready"
    fi
    for start in 0 64 128 192; do
        for mode in D B C A F E G; do
            job="$mode-$start"
            [[ ! -e "$root/$job.done" ]] || continue
            mkdir "$root/$job.lock" 2>/dev/null || continue
            if [[ "$mode" =~ [EFG] && ! -s "$root/profile.pt" ]]; then
                echo "Missing calibration for $job"
                rmdir "$root/$job.lock"
                return 1
            fi
            echo "$(date -Is) gpu=$1 $job start"
            if python -u "$entry" "$root" "$mode" "$start" "$((start+64))" >> "$root/$job.log" 2>&1; then
                touch "$root/$job.done"
                echo "$(date -Is) gpu=$1 $job complete $(find "$root" -maxdepth 1 -name '*.done' | wc -l)/28"
            else
                echo "$(date -Is) gpu=$1 $job failed"
                rmdir "$root/$job.lock"
                return 1
            fi
            rmdir "$root/$job.lock"
        done
    done
}
pids=()
for gpu in "$@"; do run_slot "$gpu" & pids+=("$!"); done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
echo "$(date -Is) finished failed=$failed"
exit "$failed"
