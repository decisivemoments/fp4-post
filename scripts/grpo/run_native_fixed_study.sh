#!/usr/bin/env bash
set -euo pipefail

if (( $# != 5 )); then
    printf 'Usage: %s MODEL DATASET MODE CALIBRATION OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
model=$1
dataset=$2
mode=$3
calibration=$4
output=$5

weight_args=(--metis_enable_forward_svd false)
precision_args=(--use_metis true --metis_native_fp4 true --metis_native_bf16_backward false)
native_mode=$mode
case "$mode" in
    bf16)
        calibration_args=()
        precision_args=(--use_metis false --metis_native_fp4 false)
        native_mode=direct
        ;;
    direct|dynamic_local_mean_16|moving_mean_16) calibration_args=() ;;
    moving_mean_64_w_svd)
        calibration_args=()
        weight_args=(--metis_enable_forward_svd true --metis_forward_svd_rank 64)
        ;;
    fixed|fixed_mean_bias16) calibration_args=(--metis_native_calibration "$calibration") ;;
    *) printf 'Unknown Native FP4 mode: %s\n' "$mode" >&2; exit 2 ;;
esac

IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Select the run GPUs with CUDA_VISIBLE_DEVICES}"
ranks=${#devices[@]}
microbatch=${GRPO_BATCH_SIZE:-8}
global_batch=${GRPO_GLOBAL_BATCH_SIZE:-256}
generations=${GRPO_NUM_GENERATIONS:-4}
generation_steps=${GRPO_STEPS_PER_GENERATION:-4}
for value in "$ranks" "$microbatch" "$global_batch" "$generations" "$generation_steps"; do
    if ! [[ $value =~ ^[1-9][0-9]*$ ]]; then
        printf 'Batch sizes, generations and ranks must be positive integers.\n' >&2
        exit 2
    fi
done
rank_batch=$((ranks * microbatch))
if (( global_batch % rank_batch || rank_batch * generation_steps % generations || generations < 2 )); then
    printf 'Optimizer and rollout batches must contain whole microbatches and prompt groups.\n' >&2
    exit 2
fi
accumulation=$((global_batch / rank_batch))
max_steps=${GRPO_MAX_STEPS:-20}
seed=${GRPO_SEED:-42}
export TOKENIZERS_PARALLELISM=false METIS_NATIVE_FP4_QUANTIZER=te
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
entry=src/grpo/grpo.py
save_strategy=steps
if [[ ${GRPO_PROFILE_PHASES:-false} == true ]]; then
    entry=tools/profile_native_grpo_phases.py
    save_strategy=no
fi

printf 'Native FP4: %s, ranks=%d, microbatch=%d, accumulation=%d, rollout=%d, generations_per_prompt=%d, seed=%s\n' \
    "$mode" "$ranks" "$microbatch" "$accumulation" "$((rank_batch * generation_steps))" "$generations" "$seed"
python -m torch.distributed.run --standalone --nproc-per-node="$ranks" "$entry" \
    --dataset_name "$dataset" --dataset_train_split train \
    --model_name_or_path "$model" --dtype bfloat16 --output_dir "$output" \
    --report_to "${GRPO_REPORT_TO:-none}" \
    --max_steps "$max_steps" --per_device_train_batch_size "$microbatch" \
    --gradient_accumulation_steps "$accumulation" --steps_per_generation "$generation_steps" \
    --num_generations "$generations" --max_completion_length "${GRPO_MAX_COMPLETION_LENGTH:-1024}" \
    --learning_rate 1e-6 --lr_scheduler_type "${GRPO_LR_SCHEDULER:-linear}" --optim adamw_torch --seed "$seed" --data_seed "$seed" \
    --reward_funcs accuracy_reward --eval_strategy no --save_strategy "$save_strategy" --save_steps "${GRPO_SAVE_STEPS:-5}" \
    --save_only_model "${GRPO_SAVE_ONLY_MODEL:-true}" --resume_from_checkpoint "${GRPO_RESUME:-false}" \
    --deepspeed configs/grpo/ds_config_zero2_no_offload.json --bf16 true --use_vllm false \
    --gradient_checkpointing true --logging_steps 1 --generation_use_cache true \
    --generation_cuda_graph "${GRPO_GENERATION_CUDA_GRAPH:-false}" \
    --repair_rollouts "${GRPO_REPAIR_ROLLOUTS:-false}" \
    --analyze_rollout false --same_weight_logprob_steps "${GRPO_TIM_STEPS-0,4,9,19}" \
    "${precision_args[@]}" \
    "${weight_args[@]}" --metis_enable_activation_svd false --metis_enable_backward_svd false \
    --metis_enable_nv_recipe false --metis_native_fixed_mode "$native_mode" "${calibration_args[@]}"
