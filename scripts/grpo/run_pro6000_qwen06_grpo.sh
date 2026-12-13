#!/usr/bin/env bash
set -euo pipefail

root=${1:?Supply the output directory}
mode=${2:?Supply bf16 or moving_mean_64_w_svd}
model=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B
dataset=outputs/grpo/native-fixed-mean16-2026-12-06/initial/train
case "$mode" in
    bf16) export GRPO_GENERATION_CUDA_GRAPH=false ;;
    moving_mean_64_w_svd) export GRPO_GENERATION_CUDA_GRAPH=true ;;
    *) printf 'Unknown mode %s\n' "$mode" >&2; exit 2 ;;
esac

if [[ ! ${CUDA_VISIBLE_DEVICES:?Select one GPU} =~ ^[0-9]+$ ]]; then
    printf 'Expected one physical GPU per run\n' >&2
    exit 2
fi

mkdir -p "$root"
exec >> "$root/queue.log" 2>&1
trap 'status=$?; printf "%s exit status=%s\n" "$(date -Is)" "$status"' EXIT
read -r prompts steps < <(.conda-fp4/bin/python - "$dataset" <<'PY'
import sys
from pathlib import Path

from pyarrow.parquet import ParquetFile

shards = sorted(Path(sys.argv[1]).glob("*.parquet"))
if not shards:
    raise SystemExit("No training parquet shards")
rows = sum(ParquetFile(shard).metadata.num_rows for shard in shards)
print(rows, rows // 32)
PY
)
export GRPO_MAX_STEPS="$steps" GRPO_LR_SCHEDULER=constant
export GRPO_SAVE_STEPS=100 GRPO_SAVE_ONLY_MODEL=false GRPO_TIM_STEPS=
printf '%s mode=%s gpu=%s dataset=%s prompts=%s full_updates=%s\n' \
    "$(date -Is)" "$mode" "$CUDA_VISIBLE_DEVICES" "$dataset" "$prompts" "$steps"
printf '%q ' bash scripts/grpo/run_native_small_fast.sh "$root" "$model" "$mode" '64:128,32:128,32:64,16:64'
printf '\n'
bash scripts/grpo/run_native_small_fast.sh "$root" "$model" "$mode" '64:128,32:128,32:64,16:64'
