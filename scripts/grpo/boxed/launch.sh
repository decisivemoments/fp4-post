#!/bin/bash
set -eo pipefail
w=$1
root=$(realpath "$(dirname "$0")")
role=$(basename "$root")
base=$(dirname "$root")
[[ -n $TMUX ]]
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$root"
code=$root/code
python=$w/runtime/envs/fp4-ppu/bin/python
export PYTHON_EXEC=$python PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$base/../ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export TRITON_CACHE_DIR=$(mktemp -d /tmp/boxed.XXXXXXXX)
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
sha256sum -c inputs.sha256 > "$3.sha.log"
data=$base/train-data
n=$("$python" "$code/src/grpo/boxed_guard.py" "$data")
mb=64
size=0.6
mode=fixed_all_w_svd_qdq
svd=true
case "$role" in
    post1|kvcache4) mode=fixed_all_direct_qdq; svd=false ;;
    post2) mb=16; size=1.7 ;;
    test|post3) ;;
    *) exit 2 ;;
esac
out=$root/batch-$mb
model=$w/Qwen3-${size}B
if [[ $3 == smoke ]]; then
    [[ $(hostname) == kvcache3--* ]]
    CUDA_VISIBLE_DEVICES=$2 "$python" -u "$code/scripts/grpo/fixed_svd/ppu_smoke.py" "$model" "$root/kall.pt" >smoke.log 2>&1
    grep -q '^SMOKE_OK' smoke.log
    date -Is >smoke.ok
    exit 0
fi
[[ $(hostname) == "$role"--* && -s smoke.ok && ! -e $out && $n == 100435 ]]
steps=$((n/64))
count=$((64/mb))
cmd=("$python" -m accelerate.commands.launch --config_file "$code/configs/grpo/multi_gpu_ds.yaml"
    --num_processes 8 --main_process_port 29685 "$code/src/grpo/grpo.py"
    --model_name_or_path "$model" --attn_implementation sdpa --dtype bfloat16
    --dataset_name "$data" --dataset_train_split train --output_dir "$out/train"
    --num_train_epochs 1 --max_steps "$steps" --deepspeed "$code/zero2-fp32-communication.json"
    --bf16 true --gradient_checkpointing true --dataloader_drop_last true
    --per_device_train_batch_size "$mb" --gradient_accumulation_steps "$count" --steps_per_generation "$count"
    --num_generations 8 --max_completion_length 1024 --use_vllm false --beta 0
    --learning_rate 1e-6 --lr_scheduler_type linear --seed 42 --data_seed 42
    --reward_funcs accuracy_reward --logging_steps 1 --report_to tensorboard --eval_strategy no
    --save_strategy steps --save_steps 10 --save_only_model false
    --generation_use_cache true --generation_cuda_graph true --analyze_rollout false
    --metis_native_fp4 false --metis_enable_activation_svd false --metis_enable_backward_svd false
    --use_metis true --metis_enable_forward_svd "$svd" --metis_native_fixed_mode "$mode"
    --metis_native_calibration "$root/kall.pt" --metis_cache_quantized_weight true --metis_merge_rollout_weights false)
if [[ $svd == true ]]; then cmd+=(--metis_forward_svd_rank 64); fi
if [[ $3 == switch ]]; then
    "$python" switch.py switch >handoff.log 2>&1
elif [[ $3 != idle ]]; then exit 1; fi
for i in {1..90}; do
    if ppu-smi |grep -F 'No running processes found' >/dev/null; then break; fi
    sleep 2
done
ppu-smi |grep -F 'No running processes found' >/dev/null
mkdir "$out"
if [[ $role == post2 ]];then export Q17_ROOT=$root;fi
printf '%q ' "${cmd[@]}" > "$out/command.sh"
printf '\n' >> "$out/command.sh"
echo "$(date -Is) start $role $mode $n $steps"
(while [[ ! -d $out/train ]];do sleep 5;done; exec "$python" -u guard_grpo_checkpoints.py "$out/train" --ranks 8 --final-step "$steps" --interval 10) > guard.log 2>&1 &
guard=$!
cd "$w/fp4-post"
"${cmd[@]}" > "$out/run.log" 2>&1
wait "$guard"
