#!/usr/bin/env bash
set -euo pipefail
d=$(realpath "$1")
src=outputs/grpo/qwen06-downstream1024-2026-12-15
test ! -e "$d/code"
cp -a "$src/code" "$d/code"
cp "$src"/{convert_bitlinear_to_standard.py,k0.pt,k64.pt,kall.pt,manifest.json} "$d/"
cp outputs/grpo/qwen06-step0-quality-2026-12-14/calibration.pt "$d/"
cp "$d"/scripts/grpo/fixed_svd/{fixed_svd.py,drift/drift.py} "$d/"
cmp "$src/fixed_svd.py" "$d/fixed_svd.py"
(cd "$d"; sha256sum *.py *.pt manifest.json > inputs.sha256)
code=$d/code
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$d:$code:$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TZ=Asia/Shanghai PYTORCH_ALLOC_CONF=expandable_segments:True
jobs=(base-0 amax-200 amax-300 amax-400 amax-450 mean64-300 mean64-400 mean64-450)
pids=()
for gpu in "${!jobs[@]}"; do
    job=${jobs[gpu]}
    echo "$(date -Is) gpu=$gpu start $job"
    CUDA_VISIBLE_DEVICES=$gpu "$code/.conda-fp4/bin/python" -u "$d/drift.py" "$d" "$job" >"$d/$job.log" 2>&1 &
    pids+=("$!")
done
status=0
for i in "${!jobs[@]}"; do
    if wait "${pids[i]}"; then echo "$(date -Is) done ${jobs[i]}"; else echo "$(date -Is) failed ${jobs[i]}"; status=1; fi
done
exit "$status"
