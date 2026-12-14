#!/usr/bin/env bash
set -euo pipefail
d=$(realpath "$1")
src=outputs/grpo/qwen06-direct200-width-2026-12-14
test ! -e "$d/code"
test -f "$src/calibrated"
cp -a "$src/code" "$d/"
cp "$src"/{manifest.json,k0.pt,k16.pt,k32.pt,k64.pt,kall.pt,eval_native_downstream.py} "$d/"
cp "$d"/scripts/grpo/fixed_svd/{fixed_svd.py,width/*.py,width/run.sh} "$d/"
cmp "$src/fixed_svd.py" "$d/fixed_svd.py"
cmp "$src/manifest.json" "$d/manifest.json"
touch "$d/step0" "$d/calibrated"
(cd "$d"; sha256sum *.py *.pt *.sh manifest.json > inputs.sha256)
