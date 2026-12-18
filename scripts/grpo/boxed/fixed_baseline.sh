#!/bin/bash
# From a git archive at ROOT/code, with ROOT/commit and a model-specific CAL directory.
# bash ROOT/code/scripts/grpo/boxed/fixed_baseline.sh WORKSPACE ARM MODEL CAL MB prepare|run
set -eo pipefail
w=$(realpath "$1")
code=$(realpath "$(dirname "$0")/../../..")
root=$(dirname "$code")
base=$w/fp4-post/outputs/grpo/ppu-deepmath-boxed-1216
arm=$2
model=$3
cal=$(realpath "$4")
mb=$5
action=$6
[[ -n "$TMUX" && $root == "$w"/fp4-post/outputs/grpo/* && -s $root/commit && ! -e "$root/batch-64" ]]
[[ $action == prepare || $action == run ]]
[[ $model == Qwen3-0.6B || $model == Qwen2.5-Math-1.5B ]]
[[ $mb =~ ^(1|2|4|8|16|32|64)$ ]]
case $arm in direct) rotate=false ;; hadamard) rotate=true ;; *) exit 2 ;; esac
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$root"
python=$w/runtime/envs/fp4-ppu/bin/python
export PYTHON_EXEC=$python PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$base/../ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export TRITON_CACHE_DIR=$(mktemp -d /tmp/fixed-baseline.XXXXXXXX)
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
echo "$(date -Is) $(hostname) $(cat commit) $arm $model mb=$mb"
(cd "$cal"; sha256sum -c kall.sha256)
cp "$cal"/{kall.pt,manifest.json} .
cp "$base/test/code/zero2-fp32-communication.json" "$code/"
cp "$base/test/code/configs/grpo/multi_gpu_ds.yaml" "$code/configs/grpo/"
"$python" - "$base" "$w/$model" "$rotate" <<'PY'
import json,sys,torch
from pathlib import Path
from boxed_guard import validate,check_reward,check_file,CAL
from grpo import MetisArgs,custom_accuracy_reward,install_fixed_amax_qdq,replace_model_with_metis
from transformers import AutoConfig,AutoModelForCausalLM
from qwen_protocol import align_positions
b=Path(sys.argv[1])
validate(b/'train-data')
check_file(b/'preflight/calibration.json',CAL)
assert json.loads(Path('manifest.json').read_text())['calibration']==json.loads((b/'preflight/calibration.json').read_text())['calibration']
check_reward(custom_accuracy_reward)
kw={'attention_mask':torch.tensor([[0,0,1,1],[0,1,1,1]])}
align_positions(torch.nn.Identity(),(),kw)
assert kw['position_ids'].tolist()==[[1,1,0,1],[1,0,1,2]]
cfg=AutoConfig.from_pretrained(sys.argv[2],local_files_only=True)
with torch.device('meta'):
    model=AutoModelForCausalLM.from_config(cfg)
args=MetisArgs(enable_forward_svd=False,enable_activation_svd=False,enable_backward_svd=False,
               enable_nv_recipe=sys.argv[3]=='true',hadamard_backend='torch_gemm',te_backward_sr=True)
args.device='meta'
replace_model_with_metis(model,args)
install_fixed_amax_qdq(model,'kall.pt')
print('PROFILE_REWARD_POSITIONS_OK',cfg.model_type,cfg.hidden_size)
PY
acc=$((64/mb))
out=$root/batch-64
cmd=("$python" -m accelerate.commands.launch --config_file "$code/configs/grpo/multi_gpu_ds.yaml"
    --num_processes 8 --main_process_port 29685 "$code/src/grpo/grpo.py"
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
    --metis_native_fp4 false --metis_enable_activation_svd false --metis_enable_backward_svd false
    --use_metis true --metis_enable_forward_svd false --metis_native_fixed_mode fixed_amax_qdq
    --metis_native_calibration "$root/kall.pt" --metis_cache_quantized_weight true --metis_te_backward_sr true
    --metis_enable_nv_recipe "$rotate" --metis_hadamard_backend torch_gemm --metis_hadamard_tile_size 16
    --align_position_ids true --metis_merge_rollout_weights false)
printf '%q ' "${cmd[@]}" > command.sh
printf '\n' >> command.sh
if [[ $action == prepare ]]; then echo PREPARED; exit 0; fi
ppu-smi | grep 'No running processes found'
mkdir -p "$out/train"
cp command.sh "$out/"
"$python" -u "$code/tools/guard_grpo_checkpoints.py" "$out/train" --ranks 8 --final-step 1569 --interval 10 >guard.log 2>&1 &
guard=$!
cd "$w/fp4-post"
echo "$(date -Is) start 1569 steps"
if "${cmd[@]}" >"$out/run.log" 2>&1; then wait "$guard"; else kill "$guard" || true; exit 1; fi
