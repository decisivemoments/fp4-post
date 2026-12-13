#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the experiment directory}")
role=${3:?Pass test or post2}
case "$(hostname)" in "$role"--*) ;; *) exit 2 ;; esac
test -n "${TMUX:-}"
case "$role" in
    test) models=(Qwen3-0.6B Qwen3-4B-Instruct-2507) ;;
    post2) models=(Qwen2.5-Math-1.5B Qwen2.5-Math-7B) ;;
    *) exit 2 ;;
esac

outputs=$(realpath outputs/grpo)
code="$root/code"
reference="$outputs/ppu-qad-qwen3-0p6-2026-12-11"
data=$(realpath outputs/assets/deepmath-103K-batch512-2026-12-11/train-data)
exec >> "$root/queue-$role.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
log "waiting for idle devices"
until ppu-smi | grep -F 'No running processes found' >/dev/null; do sleep 30; done
cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
python="$workspace/runtime/envs/fp4-ppu/bin/python"
export PYTHON_EXEC="$python" PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$PWD/src:$PWD/src/grpo:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR QAD_PPU_FP32_ZERO2_NORM=enabled
TRITON_CACHE_DIR=$(mktemp -d /tmp/qad-full-vocab-triton.XXXXXXXX)

timed() {
    local out=$1 status=0 start=$SECONDS
    shift
    mkdir "$out"
    printf '%q ' "$@" > "$out/command.sh"
    printf '\n' >> "$out/command.sh"
    log "stage=${out#"$root"/} start"
    "$@" > "$out/run.log" 2>&1 || status=$?
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS-start))" "$status" > "$out/walltime.txt"
    log "stage=${out#"$root"/} exit_status=$status"
    return "$status"
}

train() {
    local out=$1 split=$2 saves=$3
    shift 3
    local rank=0
    if [[ "$split" == true ]]; then rank=64; fi
    timed "$out" "$python" -m accelerate.commands.launch --config_file configs/grpo/multi_gpu_ds.yaml \
        --num_processes 8 --main_process_port 29666 --deepspeed_config_file "$code/zero2-fp32-communication.json" \
        "$code/src/grpo/qat_distill.py" --model_name_or_path "$workspace/$name" --attn_implementation sdpa \
        --dataset_name "$data" --dataset_train_split train --output_dir "$out" --max_steps 100 --checkpoint_steps "$saves" \
        --per_device_train_batch_size "$micro" --gradient_accumulation_steps "$((64/micro))" \
        --max_prompt_length 1024 --max_new_tokens 1024 --logging_steps 1 --kl_top_k 0 --seed 42 \
        --teacher_cache_dir "$cache" --teacher_cache_read_only true --teacher_cache_source_microbatch "$source_micro" \
        --teacher_cache_rescore_full_vocab true --teacher_cuda_graph false --keep_teacher_on_device true \
        --use_metis true --metis_enable_forward_svd "$split" --metis_forward_svd_rank "$rank" \
        --metis_enable_activation_svd false --metis_enable_backward_svd false --metis_qdq_bf16_backward true \
        --metis_cache_quantized_weight true --check_finite_updates true --require_tensorboard true "$@"
}

train_layout() {
    local attempt=$1
    mkdir -p "$attempt/full_vocab_direct_g16" "$attempt/full_vocab_svd_g16" || return
    train "$attempt/svd-probe" true 2 --diagnostic_updates 2 || return
    train "$attempt/full_vocab_direct_g16/top100" false 10,25,50,100 || return
    train "$attempt/full_vocab_svd_g16/top100" true 10,25,50,100 \
        --resume_from_checkpoint "$attempt/svd-probe/checkpoint-2"
}

run_model() {
    local name=$1 run="$root/$1" source_micro cache micro attempt previous batch mode step
    local local_model="$outputs/ppu-qad-local-model-2026-12-11"
    local seven="$outputs/ppu-qad-7b-recovery-2026-12-11/$name"
    local four="$outputs/ppu-qad-post3-handoff-2026-12-11/$name/micro-16"
    case "$name" in
        Qwen3-0.6B)
            read -r source_micro _ cache < "$local_model/$name/layout.txt"
            micro=16; batch=16; previous="$local_model/$name/eval" ;;
        Qwen2.5-Math-1.5B)
            read -r source_micro _ cache < "$local_model/$name/layout.txt"
            micro=8; batch=16; previous="$outputs/ppu-qad-resume-2026-12-12/post2/eval" ;;
        Qwen3-4B-Instruct-2507)
            source_micro=16; micro=8; batch=8; cache="$four/teacher-short"; previous="$four/eval" ;;
        Qwen2.5-Math-7B)
            source_micro=8; micro=4; batch=4; cache="$seven/teacher-cache"; previous="$seven/eval" ;;
    esac
    mkdir "$run" || return
    "$python" - "$cache" "$source_micro" <<'PY' || return
from pathlib import Path
import sys

cache, micro = Path(sys.argv[1]), int(sys.argv[2])
expected = {f"e0-b{step}-r{rank}.pt" for step in range(100 * (64 // micro)) for rank in range(8)}
actual = {path.name for path in cache.glob("e0-b*-r*.pt") if path.stat().st_size > 0}
if actual != expected:
    raise SystemExit(f"Teacher cache mismatch at {cache}: missing={len(expected-actual)}, extra={len(actual-expected)}")
PY
    while true; do
        attempt="$run/micro-$micro"
        log "model=$name microbatch=$micro accumulation=$((64/micro)) objective=full_vocab"
        if train_layout "$attempt"; then break; fi
        if ((micro == 1)) ||
            ! grep -hisqE 'out of memory|allocation failed|alloc_failed' "$attempt"/*/run.log "$attempt"/*/top100/run.log; then
            return 1
        fi
        log "model=$name OOM microbatch=$micro; retry both arms at a common smaller layout"
        micro=$((micro / 2))
    done
    for mode in full_vocab_direct_g16 full_vocab_svd_g16; do
        ln -s "$attempt/$mode" "$run/$mode" || return
    done
    mkdir "$run/merged" "$run/eval" || return
    for step in 10 100; do
        "$python" "$code/convert_bitlinear_to_standard.py" \
            "$run/full_vocab_svd_g16/top100/checkpoint-$step" "$run/merged/full_vocab_svd_g16-$step" --verify --quiet || return
    done
    QAD_EVAL_MODEL="$workspace/$name" QAD_EVAL_MODES='full_vocab_direct_g16 full_vocab_svd_g16' \
        QAD_EVAL_STEPS='10 100' QAD_EVAL_SKIP_GRPO_START=true QAD_EVAL_ROLLOUT_BATCH="$batch" \
        QAD_EVAL_REUSE_DIR="$previous" QAD_EVAL_CODE_DIR="$code" QAD_EVAL_RUNTIME_CODE="$code" \
        QAD_EVAL_MERGED_DIR="$run/merged" \
        bash "$code/run_ppu_qad_heldout.sh" "$workspace" "$run/eval" "$run"
}

exit_status=0
for model in "${models[@]}"; do
    if run_model "$model"; then
        log "model=$model complete"
    else
        log "model=$model failed"
        exit_status=1
    fi
done
exit "$exit_status"
