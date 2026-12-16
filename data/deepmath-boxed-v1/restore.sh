#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
rev=21518940980567d7b3b7289152f96dc4118891be
dest=${1:-outputs/grpo/deepmath-boxed-v1}
[[ ! -e $dest && ! -L $dest ]] || { echo "Destination exists: $dest" >&2; exit 1; }
if ! git cat-file -e "$rev^{commit}" 2>/dev/null; then
    git fetch --no-tags origin refs/heads/codex/deepmath-boxed-v1
fi
mkdir -p "$(dirname "$dest")"
tmp=$(mktemp -d "$dest.tmp.XXXXXXXX")
git archive "$rev" | tar xf - -C "$tmp"
PYTHONPATH=src/grpo python3 - "$tmp" <<'PY'
from pathlib import Path
import sys
from boxed_guard import CAL, check_file, validate
base = Path(sys.argv[1])
check_file(base / 'preflight/calibration.json', CAL)
print('Validated rows', validate(base / 'train-data'))
PY
mv -T -n "$tmp" "$dest"
[[ ! -d $tmp ]]
echo "Restored $rev to $dest"
