#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the PPU workspace}
root=$(realpath "${2:?Pass the experiment output directory}")
role=${3:?Pass post1 or test}
action=${4:-run}
code="$root/code"
repo="$workspace/fp4-post"
previous="$repo/outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13/qad-1p7-and-heldout"
reference="$repo/outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11"
train="$repo/outputs/grpo/ppu-qad-resume-2026-12-12/test/grpo/train-data"
heldout="$reference/data/heldout.parquet"
python_bin="$workspace/runtime/envs/fp4-ppu/bin/python"
steps=20
eval_prompts=128
eval_generations=4

case "$role" in
    post1)
        predecessor=qad-eight-card-post1
        models=(Qwen3-0.6B Qwen2.5-Math-1.5B Qwen2.5-Math-7B)
        ;;
    test)
        predecessor=qad-eight-card-test
        models=(Qwen3-1.7B Qwen3-4B-Instruct-2507)
        ;;
    *) exit 2 ;;
esac
[[ $(hostname) == "$role"--* ]]

checkpoint() {
    local eval_name=$1
    if [[ "$eval_name" == Qwen3-0.6B ]]; then eval_name=Qwen3-0.6B-dual-host; fi
    realpath -e "$previous/eval/$eval_name/inputs/fixed_direct_g4/top100/checkpoint-50"
}

baseline_run() {
    local grpo="$repo/outputs/grpo"
    case "$1" in
        Qwen3-0.6B) printf '%s\n' "$grpo/ppu-qad-resume-2026-12-12/test/grpo" ;;
        Qwen2.5-Math-1.5B) printf '%s\n' "$grpo/ppu-qad-resume-2026-12-12/post2/grpo" ;;
        Qwen2.5-Math-7B) printf '%s\n' "$grpo/ppu-qad-7b-recovery-2026-12-11/$1/grpo" ;;
        Qwen3-4B-Instruct-2507) printf '%s\n' "$grpo/ppu-qad-svd-extension-2026-12-12/$1/grpo" ;;
    esac
}

cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd "$code"
export PYTHON_EXEC="$python_bin" PATH="$(dirname "$python_bin"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code/tools:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

preflight() {
    local name path prior original
    test -s "$heldout" && test -s "$train/train.parquet" || return 1
    for name in "${models[@]}"; do
        path=$(checkpoint "$name") || return
        test -s "$workspace/$name/config.json" && test -s "$path/qat_resume_state.json" || return 1
        [[ -s "$path/model.safetensors" || -s "$path/model.safetensors.index.json" ]] || return 1
        printf '%s %s\n' "$name" "$path"
        prior=$(baseline_run "$name")
        if [[ -n "$prior" ]]; then
            original="$prior/original/checkpoint-$steps"
            grep -qx 'exit_status=0' "$prior/original/walltime.txt" || return 1
            [[ -s "$original/model.safetensors" || -s "$original/model.safetensors.index.json" ]] || return 1
            cmp -s "$prior/train-data/train.parquet" "$train/train.parquet" || return 1
            printf '%s Direct reuse %s\n' "$name" "$original"
        else
            printf '%s Direct train %s steps\n' "$name" "$steps"
        fi
    done
    "$python_bin" -c 'import accelerate, deepspeed, math_verify, pyarrow, tensorboard, trl'
}

if [[ "$action" == preflight ]]; then preflight; exit; fi
[[ "$action" == run && -n ${TMUX:-} ]]
exec >> "$root/$role.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
preflight
log "queued after $predecessor; order: ${models[*]}"
while tmux has-session -t "=$predecessor" 2>/dev/null; do sleep 30; done
until ppu-smi | grep -F 'No running processes found' >/dev/null; do sleep 15; done
log 'eight PPUs available'
export TRITON_CACHE_DIR
TRITON_CACHE_DIR=$(mktemp -d "/tmp/qad-step50-${role}.XXXXXXXX")

# Reuse the exact normalized training parquet from the earlier Direct arms.
sha256sum "$train/train.parquet" "$heldout"
"$python_bin" - "$train/train.parquet" "$heldout" <<'PY'
import sys

import pyarrow.parquet as pq

train_ids = pq.read_table(sys.argv[1], columns=["id"])["id"].to_pylist()
heldout_ids = pq.read_table(sys.argv[2], columns=["id"])["id"].to_pylist()
assert len(train_ids) == len(set(train_ids)) == 512
assert set(train_ids).isdisjoint(heldout_ids)
PY

timed() {
    local dest=$1 status=0 start=$SECONDS
    shift
    mkdir "$dest" || return
    printf '%q ' "$@" > "$dest/command.sh"
    printf '\n' >> "$dest/command.sh"
    log "stage=${dest#"$root/"} start"
    "$@" > "$dest/run.log" 2>&1 || status=$?
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS - start))" "$status" > "$dest/walltime.txt"
    log "stage=${dest#"$root/"} exit_status=$status elapsed_s=$((SECONDS - start))"
    return "$status"
}

train_arm() {
    local source=$1 dest=$2
    timed "$dest" "$python_bin" -u -m accelerate.commands.launch \
        --config_file "$code/configs/grpo/multi_gpu_ds.yaml" --num_processes 8 --main_process_port 29657 \
        "$code/src/grpo/grpo.py" --model_name_or_path "$source" --attn_implementation sdpa \
        --dataset_name "$train" --dataset_train_split train --output_dir "$dest" \
        --max_steps "$steps" --num_train_epochs 1 \
        --deepspeed "$code/configs/grpo/ds_config_zero2_no_offload.json" --bf16 true --gradient_checkpointing true \
        --per_device_train_batch_size 1 --gradient_accumulation_steps 8 --steps_per_generation 8 \
        --num_generations 8 --learning_rate 1e-6 --beta 0 --seed 42 --data_seed 42 --max_completion_length 1024 \
        --reward_funcs accuracy_reward --logging_steps 1 --report_to tensorboard --eval_strategy no \
        --save_strategy steps --save_steps "$steps" --save_only_model true \
        --use_metis true --metis_native_fp4 false --metis_enable_forward_svd false --metis_forward_svd_rank 0 \
        --metis_enable_activation_svd false --metis_enable_backward_svd false \
        --metis_cache_quantized_weight true --analyze_rollout true
}

evaluate() {
    local model=$1 dest=$2
    shift 2
    timed "$dest" "$python_bin" -u -m torch.distributed.run --standalone --nproc-per-node 8 \
        "$code/tools/eval_qad_rollout.py" eval --model "$model" --data "$heldout" \
        --mode direct_qdq --seed 43 --limit "$eval_prompts" --batch 4 --generations "$eval_generations" \
        --max-new-tokens 2048 --output "$dest" "$@" || return
    "$python_bin" "$code/tools/eval_qad_rollout.py" summarize "$dest" "$eval_prompts" "$eval_generations"
}

run_model() {
    local name=$1 model="$workspace/$1" dest="$root/$role/$1" path prior original=
    path=$(checkpoint "$name") || return
    mkdir "$dest" || return
    log "model=$name QAD initialization=$path"
    timed "$dest/convert" "$python_bin" "$code/tools/convert_bitlinear_to_standard.py" \
        "$path" "$dest/merged-step50" --verify --quiet || return

    local failed=0
    prior=$(baseline_run "$name")
    if [[ -n "$prior" ]]; then
        original="$prior/original/checkpoint-$steps"
        ln -s "$prior/original" "$dest/original-train-reused" || return
        log "model=$name reusing Direct baseline=$original"
    elif train_arm "$model" "$dest/original-train"; then
        original="$dest/original-train/checkpoint-$steps"
    else
        failed=1
    fi
    train_arm "$dest/merged-step50" "$dest/qad-g4-step50-train" || failed=1
    evaluate "$model" "$dest/original-step0" || failed=1
    evaluate "$model" "$dest/qad-g4-step50-step0" --checkpoint "$path" || failed=1
    if [[ -n "$original" ]]; then
        evaluate "$model" "$dest/original-step20" --checkpoint "$original" || failed=1
    fi
    if grep -qx 'exit_status=0' "$dest/qad-g4-step50-train/walltime.txt"; then
        evaluate "$model" "$dest/qad-g4-step50-step20" --checkpoint "$dest/qad-g4-step50-train/checkpoint-$steps" || failed=1
    fi
    return "$failed"
}

mkdir "$root/$role"
failed=0
for model in "${models[@]}"; do
    if run_model "$model"; then
        log "model=$model completed"
    else
        log "model=$model incomplete; see its stage logs"
        failed=1
    fi
done
exit "$failed"
