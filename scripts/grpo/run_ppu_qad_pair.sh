#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared workspace}
root=${2:?Pass the new experiment directory relative to fp4-post}
incumbent=${3:?Pass the current model on this instance}
mode=${4:?Pass direct_g16, direct_g4, mean_g4 or svd_mean_g4}
svd=false
svd_rank=0
case "$mode" in
    direct_g16) bf16=true; mean=false ;;
    mean_g4) bf16=false; mean=true ;;
    direct_g4) bf16=false; mean=false ;;
    svd_mean_g4) bf16=false; mean=true; svd=true; svd_rank=64 ;;
    *) exit 2 ;;
esac

cd "$workspace/fp4-post"
root=$(realpath "$root")
reference=$(realpath outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11)
node=$(hostname)
legacy="outputs/grpo/ppu-qad-models-2026-12-11/queue-$node.log"
run=${QAD_RUN_DIR:-"$root/$mode"}
code=${QAD_CODE_DIR:-"$root/code"}
model=${QAD_BASE_MODEL:-"$workspace/Qwen3-0.6B"}
test -n "${TMUX:-}"
mkdir "$run"
exec >> "$run/queue.log" 2>&1
log() { printf '%s node=%s mode=%s %s\n' "$(date -Is)" "$node" "$mode" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
log "waiting-for=$incumbent"
until { [[ "$incumbent" == none ]] || awk -v model="$incumbent" '$3 == model && ($4 == "finished" || $4 == "failed") { ended=1 }
    END { exit !ended }' "$legacy"; } && ppu-smi | awk '/Processes:/ { found=1 }
    found && $2 ~ /^[0-9]+$/ { busy=1 } END { exit !(found && !busy) }'; do
    sleep 10
done
log "incumbent-ended-and-ppu-idle"

cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
python_bin="$workspace/runtime/envs/fp4-ppu/bin/python"
test -x "$python_bin"
data=${QAD_DATA_DIR:-"$reference/data"}
export PYTHON_EXEC="$python_bin"
export PATH="$(dirname "$python_bin"):$PATH"
export PYTHONPATH="$code/src:$PWD/src:$PWD/src/grpo:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TRITON_CACHE_DIR="/tmp/fp4-qad-pair-triton-$node"

train() {
    local phase=$1 steps=$2 length=$3 saves=$4 cache=$5
    local out="$run/$phase" status=0 start=$SECONDS
    mkdir "$out"
    local -a command=("$python_bin" -m accelerate.commands.launch --config_file configs/grpo/multi_gpu_ds.yaml
        --num_processes 8 --main_process_port 29652
        --deepspeed_config_file "${QAD_DEEPSPEED_CONFIG:-configs/grpo/ds_config_zero2_no_offload.json}" "$code/src/grpo/qat_distill.py"
        --model_name_or_path "$model" --attn_implementation sdpa --dataset_name "$data"
        --dataset_train_split train --output_dir "$out" --max_steps "$steps" --checkpoint_steps "$saves"
        --per_device_train_batch_size "${QAD_MICRO_BATCH:-4}"
        --gradient_accumulation_steps "${QAD_ACCUMULATION:-1}" --max_prompt_length 1024
        --max_new_tokens "$length" --logging_steps 1 --kl_top_k 100 --seed 42
        --keep_teacher_on_device "${QAD_KEEP_TEACHER_ON_DEVICE:-true}" --require_tensorboard true --teacher_cache_dir "$cache"
        --teacher_cache_read_only "${QAD_TEACHER_CACHE_READ_ONLY:-false}"
        --teacher_cache_wait_seconds "${QAD_TEACHER_CACHE_WAIT_SECONDS:-900}"
        --teacher_cuda_graph "${QAD_TEACHER_CUDA_GRAPH:-true}"
        --use_metis true --metis_mode mean --metis_enable_forward_svd "$svd" --metis_forward_svd_rank "$svd_rank"
        --metis_enable_activation_svd "$mean" --metis_enable_backward_svd "$mean"
        --metis_qdq_bf16_backward "$bf16" --metis_cache_quantized_weight true)
    if [[ ${QAD_CHECK_FINITE_UPDATES:-false} == true ]]; then
        command+=(--check_finite_updates true)
    fi
    if [[ "$svd" == true ]]; then
        command+=(--metis_activation_lowrank_svd 64 --metis_backward_lowrank_svd 64)
    fi
    if [[ "$phase" == smoke && ${QAD_SMOKE_DIAGNOSTIC:-false} == true ]]; then
        command+=(--diagnostic_updates "${QAD_SMOKE_STEPS:-2}")
    fi
    if [[ -n ${QAD_CACHE_SOURCE_MICRO_BATCH:-} ]]; then
        command+=(--teacher_cache_source_microbatch "$QAD_CACHE_SOURCE_MICRO_BATCH")
    fi
    if [[ "$phase" == top100 && -n ${QAD_RESUME_FROM_CHECKPOINT:-} ]]; then
        local snapshot
        for snapshot in "$QAD_PRIOR_SNAPSHOTS_DIR"/checkpoint-*; do
            if test -s "$snapshot/qat_resume_state.json"; then
                ln -s "$(realpath "$snapshot")" "$out/$(basename "$snapshot")"
            fi
        done
        command+=(--resume_from_checkpoint "$QAD_RESUME_FROM_CHECKPOINT")
        if [[ -n ${QAD_RESUME_SOURCE_ACCUMULATION:-} ]]; then
            command+=(--resume_source_accumulation "$QAD_RESUME_SOURCE_ACCUMULATION")
        fi
    fi
    printf '%q ' "${command[@]}" > "$out/command.sh"
    printf '\n' >> "$out/command.sh"
    log "stage=$phase start steps=$steps"
    "${command[@]}" > "$out/run.log" 2>&1 || status=$?
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS - start))" "$status" > "$out/.walltime.tmp"
    mv "$out/.walltime.tmp" "$out/walltime.txt"
    log "stage=$phase exit_status=$status"
    return "$status"
}

if [[ ${QAD_SKIP_SMOKE:-false} != true ]]; then
    smoke_steps=${QAD_SMOKE_STEPS:-2}
    smoke_length=${QAD_SMOKE_LENGTH:-128}
    smoke_total=$smoke_steps
    if [[ ${QAD_SMOKE_DIAGNOSTIC:-false} == true ]]; then
        smoke_total=100
    fi
    train smoke "$smoke_total" "$smoke_length" "$smoke_steps" "${QAD_SMOKE_TEACHER_CACHE:-$root/teacher-smoke}"
    test -s "$run/smoke/checkpoint-$smoke_steps/qat_resume_state.json"
fi
if [[ ${QAD_SMOKE_ONLY:-false} == true ]]; then
    exit 0
fi
train top100 100 1024 "${QAD_CHECKPOINT_STEPS:-10,25,50,100}" "${QAD_TRAIN_TEACHER_CACHE:-$root/teacher-short}"
test -s "$run/top100/checkpoint-100/qat_resume_state.json"
