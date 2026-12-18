#!/bin/bash
set -eo pipefail
w=$1
root=$(realpath "$(dirname "$0")")
code=$root/code
base=$w/fp4-post/outputs/grpo/ppu-deepmath-boxed-1216
model=Qwen3-0.6B
mb=32
acc=4
[[ $(hostname) == kvcache3--* && -n $TMUX && ! -e $root/batch-64 && $((mb*4*acc)) == 512 ]]
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$root"
python=$w/runtime/envs/fp4-ppu/bin/python
export PYTHON_EXEC=$python PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$base/../ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export TRITON_CACHE_DIR=$(mktemp -d /tmp/fixed-baseline.XXXXXXXX)
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
echo "$(date -Is) $(hostname) $(cat commit) BF16 $model mb=$mb"
cp "$base/test/code/zero2-fp32-communication.json" "$code/"
sed 's/^num_processes: 8$/num_processes: 4/' "$base/test/code/configs/grpo/multi_gpu_ds.yaml" > "$code/configs/grpo/multi_gpu_ds.yaml"
"$python" - "$base" <<'PY'
import sys,torch
from pathlib import Path
from grpo import custom_accuracy_reward
from boxed_guard import validate,check_file,CAL,check_reward
from qwen_protocol import align_positions
b=Path(sys.argv[1])
assert validate(b/'train-data')==100435
check_file(b/'preflight/calibration.json',CAL)
check_reward(custom_accuracy_reward)
kw={'attention_mask':torch.tensor([[0,0,1,1],[0,1,1,1]])}
align_positions(torch.nn.Identity(),(),kw)
assert kw['position_ids'].tolist()==[[1,1,0,1],[1,0,1,2]]
assert torch.cuda.device_count()==4
print("BF16_REWARD_POSITIONS_OK 4x32x4=512")
PY
out=$root/batch-64
cmd=("$python" -m accelerate.commands.launch --config_file "$code/configs/grpo/multi_gpu_ds.yaml"
    --num_processes 4 --main_process_port 29685 "$code/src/grpo/grpo.py"
    --model_name_or_path "$w/$model" --attn_implementation sdpa --dtype bfloat16
    --dataset_name "$base/train-data" --dataset_train_split train --output_dir "$out/train"
    --num_train_epochs 1 --max_steps 1569 --deepspeed "$code/zero2-fp32-communication.json"
    --bf16 true --gradient_checkpointing true --dataloader_drop_last true
    --per_device_train_batch_size "$mb" --gradient_accumulation_steps "$acc" --steps_per_generation "$acc"
    --num_generations 8 --max_completion_length 1024 --use_vllm false --beta 0
    --learning_rate 1e-6 --lr_scheduler_type linear --seed 42 --data_seed 42
    --reward_funcs accuracy_reward --logging_steps 1 --report_to tensorboard --eval_strategy no
    --save_strategy steps --save_steps 10 --save_only_model false
    --generation_use_cache true --generation_cuda_graph true --analyze_rollout false
    --use_metis false --metis_enable_forward_svd false --metis_enable_activation_svd false --metis_enable_backward_svd false --align_position_ids true)
printf '%q ' "${cmd[@]}" > command.sh
printf '\n' >> command.sh

ppu-smi | grep 'No running processes found'
mkdir -p "$out/train"
cp command.sh "$out/"
"$python" -u "$code/tools/guard_grpo_checkpoints.py" "$out/train" --ranks 4 --final-step 1569 --interval 10 >guard.log 2>&1 &
guard=$!
cd "$w/fp4-post"
echo "$(date -Is) start 1569 steps"
if "${cmd[@]}" >"$out/run.log" 2>&1; then wait "$guard"; else kill "$guard" || true; exit 1; fi
