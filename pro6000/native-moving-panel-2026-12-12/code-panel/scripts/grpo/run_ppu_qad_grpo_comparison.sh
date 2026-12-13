#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the PPU workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the three-arm experiment root}")
name=${3:?Pass the model name}
run="$root/$name"
code=${QAD_GRPO_CODE_DIR:-"$root/code"}
out=${QAD_GRPO_OUTPUT_DIR:-"$run/grpo"}
eval_dir=${QAD_GRPO_EVAL_DIR:-"$run/eval"}
model="$workspace/$name"
reference=$(realpath outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11)
train_source=$(realpath outputs/assets/deepmath-103K-batch512-2026-12-11/train-data/train.parquet)
test -n "${TMUX:-}"
mkdir "$out"
exec >> "$out/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
export TRITON_CACHE_DIR
TRITON_CACHE_DIR=$(mktemp -d /tmp/qad-grpo-triton.XXXXXXXX)
python_bin="$workspace/runtime/envs/fp4-ppu/bin/python"
export PYTHON_EXEC="$python_bin" PATH="$(dirname "$python_bin"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$PWD/src:$PWD/src/grpo:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir "$out/train-data"
"$python_bin" - "$out/train-data/train.parquet" "$train_source" <<'PY'
import sys
import pyarrow as pa
import pyarrow.parquet as pq
from math_verify import parse
from eval_qad_rollout import normalized_gold
rows = next(pq.ParquetFile(sys.argv[2]).iter_batches(batch_size=512)).to_pylist()
assert len(rows) == 512 and len({row['id'] for row in rows}) == 512
for row in rows:
    row['solution'] = normalized_gold(row['solution'], parse)
pq.write_table(pa.Table.from_pylist(rows), sys.argv[1])
PY

timed() {
    local dir=$1 status=0 start=$SECONDS
    shift
    mkdir "$dir"
    printf '%q ' "$@" > "$dir/command.sh"
    printf '\n' >> "$dir/command.sh"
    log "stage=${dir##*/} start"
    "$@" > "$dir/run.log" 2>&1 || status=$?
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS - start))" "$status" > "$dir/.walltime.tmp"
    mv "$dir/.walltime.tmp" "$dir/walltime.txt"
    log "stage=${dir##*/} exit_status=$status"
    return "$status"
}

grpo() {
    local source=$1 dest=$2 steps=$3 length=$4
    timed "$dest" "$python_bin" -m accelerate.commands.launch --config_file configs/grpo/multi_gpu_ds.yaml \
        --num_processes 8 --main_process_port 29657 "$code/src/grpo/grpo.py" \
        --model_name_or_path "$source" --attn_implementation sdpa --dataset_name "$out/train-data" \
        --dataset_train_split train --output_dir "$dest" --max_steps "$steps" --num_train_epochs 1 \
        --deepspeed configs/grpo/ds_config_zero2_no_offload.json --bf16 true --gradient_checkpointing true \
        --per_device_train_batch_size 1 --gradient_accumulation_steps 8 --steps_per_generation 8 \
        --num_generations 8 --learning_rate 1e-6 --beta 0 --seed 42 --max_completion_length "$length" \
        --reward_funcs accuracy_reward --logging_steps 1 --report_to tensorboard --eval_strategy no \
        --save_strategy steps --save_steps "$steps" --use_metis true --metis_native_fp4 false \
        --metis_enable_forward_svd false --metis_forward_svd_rank 0 --metis_enable_activation_svd false \
        --metis_enable_backward_svd false --metis_cache_quantized_weight true --analyze_rollout true
}

mapfile -t selected < "$eval_dir/grpo-start/selected.txt"
test "${#selected[@]}" -ge 2
if [[ -n ${QAD_GRPO_ONLY_MODE:-} ]]; then
    selected=($(grep -E "^${QAD_GRPO_ONLY_MODE}-[0-9]+$" "$eval_dir/grpo-start/selected.txt"))
    test "${#selected[@]}" -eq 1
fi
grpo "$model" "$out/smoke" 2 64
for variant in "${selected[@]}"; do
    source="$model"
    if [[ "$variant" != original ]]; then
        mode=$(cut -d- -f1 <<< "$variant")
        step=$(cut -d- -f2 <<< "$variant")
        source="$out/$variant-merged"
        "$python_bin" "$code/convert_bitlinear_to_standard.py" "$run/$mode/top100/checkpoint-$step" "$source" --verify --quiet
    fi
    dest="$out/$variant"
    grpo "$source" "$dest" 20 1024
    timed "$out/$variant-heldout" "$python_bin" -m torch.distributed.run --standalone --nproc-per-node 8 \
        "$code/eval_qad_rollout.py" eval --model "$model" --checkpoint "$dest/checkpoint-20" \
        --data "$reference/data/heldout.parquet" --mode direct_qdq --output "$out/$variant-heldout" \
        --limit 128 --batch 4 --generations 4 --max-new-tokens 2048
    "$python_bin" "$code/eval_qad_rollout.py" summarize "$out/$variant-heldout" 128 4
done
