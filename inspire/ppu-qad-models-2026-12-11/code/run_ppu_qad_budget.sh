#!/usr/bin/env bash
set -euo pipefail
root=${1:?Pass an experiment directory under outputs/grpo}
stage=${2:?Pass prepare, bf16, direct_qdq, smoke, train, or snapshot}
model=${QAD_BASE_MODEL:-../Qwen3-0.6B}
root=$(realpath -m "$root")
code=${QAD_CODE_DIR:-"$root/code"}
eval_entry="$code/eval_qad_rollout.py"
qat_entry="$code/qat_distill_graph.py"
export PYTHONPATH="$PWD/src:$PWD/src/grpo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export TRITON_CACHE_DIR=${QAD_TRITON_CACHE_DIR:-/tmp/fp4-qad-triton-$(hostname)}
devices=${QAD_DEVICES:-8}

timed() {
    local out=$1
    shift
    local start=$SECONDS status=0
    mkdir -p "$out"
    printf '%q ' "$@" > "$out/command.sh"
    printf '\n' >> "$out/command.sh"
    "$@" > "$out/run.log" 2>&1 || status=$?
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS - start))" "$status" > "$out/.walltime.tmp"
    mv "$out/.walltime.tmp" "$out/walltime.txt"
    return "$status"
}

eval_panel() {
    local mode=$1 out=$2 limit=$3 length=$4
    shift 4
    timed "$out" python -m torch.distributed.run --standalone --nproc-per-node "$devices" "$eval_entry" eval \
        --model "$model" --data "$root/data/dev.parquet" --mode "$mode" --output "$out" \
        --limit "$limit" --batch "${QAD_EVAL_BATCH:-16}" --generations 4 --max-new-tokens "$length" "$@"
    python "$eval_entry" summarize "$out" "$limit" 4
}

train_qad() {
    local out=$1 steps=$2 length=$3 saves=$4
    timed "$out" python -m accelerate.commands.launch --config_file configs/grpo/multi_gpu_ds.yaml \
        --num_processes "$devices" --main_process_port 29651 \
        --deepspeed_config_file configs/grpo/ds_config_zero2_no_offload.json "$qat_entry" \
        --model_name_or_path "$model" --attn_implementation sdpa --dataset_name "$root/data" \
        --dataset_train_split train --output_dir "$out" --max_steps "$steps" --checkpoint_steps "$saves" \
        --per_device_train_batch_size "${QAD_MICRO_BATCH:-4}" --gradient_accumulation_steps "${QAD_ACCUMULATION:-1}" \
        --max_prompt_length 1024 --max_new_tokens "$length" --logging_steps 1 --kl_top_k 100 \
        --seed 42 --keep_teacher_on_device true --require_tensorboard "${QAD_REQUIRE_TENSORBOARD:-false}" \
        --teacher_cuda_graph "${QAD_TEACHER_CUDA_GRAPH:-true}" \
        --use_metis true --metis_mode mean \
        --metis_enable_forward_svd false --metis_enable_activation_svd false --metis_enable_backward_svd false \
        --metis_forward_svd_rank 0 --metis_cache_quantized_weight true
}

case "$stage" in
    prepare)
        python "$eval_entry" prepare outputs/assets/deepmath-103K-grpo/train-00001-of-00010.parquet "$root/data"
        ;;
    bf16|direct_qdq)
        eval_panel "$stage" "$root/baseline/$stage" "${QAD_EVAL_LIMIT:-128}" "${QAD_PANEL_LENGTH:-1024}"
        ;;
    baseline_long)
        mode=${3:?Pass bf16 or direct_qdq}
        eval_panel "$mode" "$root/baseline2048/$mode" 64 2048
        ;;
    smoke)
        train_qad "$root/smoke" 2 "${QAD_SMOKE_LENGTH:-128}" 2
        grep -q 'step 2/2' "$root/smoke/run.log"
        bash "$0" "$root" readback
        ;;
    readback)
        eval_panel direct_qdq "$root/smoke/readback" "$devices" 16 --checkpoint "$root/smoke/checkpoint-2"
        ;;
    train)
        test -s "$root/smoke/readback/summary.json"
        ln -s "$(realpath "$model")" "$root/step-0"
        train_qad "$root/top100" 100 "${QAD_PANEL_LENGTH:-1024}" 10,25,50,100
        ;;
    snapshot)
        step=${3:?Pass a QAD checkpoint step}
        checkpoint="$root/top100/checkpoint-$step"
        until test -s "$checkpoint/qat_resume_state.json"; do
            if test -s "$root/top100/walltime.txt"; then
                echo "Training exited before checkpoint $step became ready" >&2
                exit 1
            fi
            sleep 30
        done
        eval_panel direct_qdq "$root/rollout/step-$step" "${QAD_EVAL_LIMIT:-128}" "${QAD_PANEL_LENGTH:-1024}" --checkpoint "$checkpoint"
        ;;
    *) printf 'Unknown stage %s\n' "$stage" >&2; exit 2 ;;
esac
