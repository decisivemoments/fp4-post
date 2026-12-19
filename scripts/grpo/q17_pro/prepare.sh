set -euo pipefail
d=$(realpath "$1")
src=outputs/grpo/qwen06-fixed-full-factorial-2026-12-15
test ! -e "$d/code"
cp -a "$src"/{code,manifest.json,checkpoint-guard.py} "$d/"
cp "$src/commit" "$d/factorial.commit"
cd "$d/code"
export CUDA_VISIBLE_DEVICES=4 PYTHONPATH="$PWD/src/grpo" OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
date -Is
.conda-fp4/bin/python -u "$d/calibrate.py" "$d" /cfs/users/zhangjunyi/fp4-post-models/Qwen3-1.7B
sha256sum "$d"/{manifest.json,calibration.pt,kall.pt} > "$d/calibration.sha256"
date -Is
