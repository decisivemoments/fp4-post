#!/usr/bin/env bash
set -euo pipefail

name=${1:?Supply Qwen3-0.6B or Qwen3-1.7B}
case "$name" in
    Qwen3-0.6B|Qwen3-1.7B) ;;
    *) exit 2 ;;
esac
root=${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}
cli=${MODELSCOPE_BIN:-$PWD/.conda-fp4/bin/modelscope}
model_dir="$root/$name"
printf '%s ModelScope download Qwen/%s to %s\n' "$(date -Is)" "$name" "$model_dir"
PYTHONUNBUFFERED=1 "$cli" download --model "Qwen/$name" --local_dir "$model_dir"
"${cli%/*}/python" - "$model_dir" <<'PY'
import json
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1])
config = json.loads((root / "config.json").read_text())
assert config["model_type"] == "qwen3"
for name in ("tokenizer_config.json", "tokenizer.json", "generation_config.json"):
    assert (root / name).is_file(), name
weights = sorted(root.glob("*.safetensors"))
assert weights
for path in weights:
    with path.open("rb") as file:
        size, = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
        end = max(tensor["data_offsets"][1] for name, tensor in header.items() if name != "__metadata__")
        assert path.stat().st_size == 8 + size + end, path
(root / ".modelscope-ready").write_text(f"Qwen/{root.name}\n")
PY
printf '%s verified %s\n' "$(date -Is)" "$model_dir"
