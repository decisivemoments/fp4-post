#!/usr/bin/env bash
set -euo pipefail
d=$(realpath "$1")
source_run=outputs/grpo/qwen06-fixed-svd-200-450-2026-12-14
p=outputs/grpo/qwen06-step0-quality-2026-12-14
test ! -e "$d/code"
cp -a "$source_run/code" "$d/code"
cp "$source_run"/{source.txt,profile.pt} "$d/"
cp "$p"/{calibration.pt,manifest.json} "$d/"
ln -s "$(realpath "$source_run/amax/batch-32-rollout-128/train/checkpoint-200")" "$d/checkpoint-200"
cp "$d"/scripts/grpo/fixed_svd/{fixed_svd.py,width/*.py,width/*.sh} "$d/"
sed 's/choices=("bf16", "direct"/choices=("direct_k0","direct_k16","direct_k32","direct_k64","direct_kall","svd_k0","svd_k16","svd_k32","svd_k64","svd_kall","bf16", "direct"/' "$d/tools/eval_native_downstream.py" >"$d/eval_native_downstream.py"
(cd "$d"; sha256sum *.py *.sh *.pt manifest.json checkpoint-200/model.safetensors > inputs.sha256)
if [[ ${2:-} == direct ]]; then
    cp "$d/tools/convert_bitlinear_to_standard.py" "$d/"
    touch "$d/direct"
    (cd "$d"; sha256sum convert_bitlinear_to_standard.py >> inputs.sha256)
fi
