#!/usr/bin/env bash
set -euo pipefail
d=$(realpath "$1")
src=outputs/grpo/qwen06-direct200-width-2026-12-14
fixed=outputs/grpo/qwen06-fixed-svd-200-450-2026-12-14
bash "$d/scripts/grpo/fixed_svd/width/step0.sh" "$d"
cp "$src/convert_bitlinear_to_standard.py" "$d/"
ln -s "$(realpath "$src/checkpoint-200")" "$d/ck200"
for arm in amax mean64; do
    ln -s "$(realpath "$fixed/$arm/batch-32-rollout-128/train/checkpoint-450")" "$d/ck450-$arm"
done
for ck in "$d"/ck*; do test -s "$ck/model.safetensors"; done
sed -i 's/max_tokens=2048/max_tokens=1024/' "$d/eval_native_downstream.py"
grep -q 'max_tokens=1024' "$d/eval_native_downstream.py"
touch "$d/budget1024"
(cd "$d"; sha256sum *.py *.pt *.sh manifest.json ck*/{trainer_state.json,model.safetensors} > inputs.sha256)
bash "$d/run.sh" "$d" check
