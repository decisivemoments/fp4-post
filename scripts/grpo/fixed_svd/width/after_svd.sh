#!/usr/bin/env bash
set -euo pipefail
d=$(realpath "$1")
svd=$(realpath "$2")
test -f "$d/direct"
test "$(realpath "$d/checkpoint-200")" = "$(realpath "$svd/checkpoint-200")"
cmp "$d/manifest.json" "$svd/manifest.json"
echo "$(date -Is) Direct: 30 jobs, waiting for W-SVD queue $svd"
while tmux has-session -t '=qwen06-width200' 2>/dev/null; do sleep 20; done
if [[ -f "$svd/calibrated" ]]; then
    for k in 0 16 32 64 all; do
        cp "$svd/k$k.pt" "$d/"
        cmp "$svd/k$k.pt" "$d/k$k.pt"
    done
    (cd "$d"; sha256sum k*.pt > profiles.sha256)
    touch "$d/calibrated"
    echo "$(date -Is) shared profiles verified"
else
    echo "$(date -Is) previous calibration unavailable, replaying archived inputs"
fi
exec bash "$d/run.sh" "$d"
