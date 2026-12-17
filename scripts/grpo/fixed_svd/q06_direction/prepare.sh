#!/bin/bash
# From the repository root, export a new read-only training-code copy for each run.
set -euo pipefail
box=$PWD/outputs/grpo/ppu-deepmath-boxed-1216
p=scripts/grpo/fixed_svd
arm=$1
[[ $arm == post3 || $arm == test ]]
dest=$box/$2
[[ $2 =~ ^direction-[a-zA-Z0-9-]+$ ]]
mkdir "$dest"
git rev-parse HEAD > "$dest/source-commit.txt"
git archive HEAD "$p/q06_direction" "$p/q17_probe/replay.py" | tar xf - -C "$dest"
cp "$dest/$p/q17_probe/replay.py" "$dest/$p/q06_direction/"
cp -a "$box/$arm/code" "$dest/code"
cp "$box/$arm/source-commit.txt" "$dest/training-commit.txt"
cd "$dest"
echo "$arm" > arm
sha256sum scripts/grpo/fixed_svd/q06_direction/*.* code/src/Metis/Metis/{quant,bitlinear}.py code/src/grpo/grpo.py > inputs.sha256
