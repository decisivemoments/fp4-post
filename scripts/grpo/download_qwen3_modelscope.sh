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
source=${MODEL_DOWNLOAD_SOURCE:-modelscope}
printf '%s %s download Qwen/%s to %s\n' "$(date -Is)" "$source" "$name" "$model_dir"
case "$source" in
    modelscope) PYTHONUNBUFFERED=1 "$cli" download --model "Qwen/$name" --local_dir "$model_dir" ;;
    huggingface)
        HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1 "${cli%/*}/hf" download "Qwen/$name" --local-dir "$model_dir"
        ;;
    *) exit 2 ;;
esac
"${cli%/*}/python" - "$model_dir" "$source" <<'PY'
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
marker = root / f".{sys.argv[2]}-ready"
temporary = marker.with_suffix(".tmp")
temporary.write_text(f"Qwen/{root.name}\n")
temporary.replace(marker)
PY
printf '%s verified %s\n' "$(date -Is)" "$model_dir"
