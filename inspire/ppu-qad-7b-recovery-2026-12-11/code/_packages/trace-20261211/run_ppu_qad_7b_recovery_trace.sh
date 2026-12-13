#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared PPU workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the recovery experiment root}")
phase=${3:-initial}
previous=$(realpath outputs/grpo/ppu-qad-local-model-2026-12-11/Qwen2.5-Math-7B/micro-8)
code="$root/code"
model="$workspace/Qwen2.5-Math-7B"
run="$root/Qwen2.5-Math-7B"
cache="$run/teacher-cache"
data=$(realpath outputs/assets/deepmath-103K-batch512-2026-12-11/train-data)
reference=$(realpath outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11)
test -n "${TMUX:-}"
case "$(hostname)" in post1--*) ;; *) exit 2 ;; esac
mkdir -p "$cache"
exec >> "$root/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
if [[ "$phase" != initial ]]; then
    prior=qad-7b-recovery-20261211
    if [[ "$phase" == zero2 ]]; then prior=qad-7b-followup-20261211; fi
    if [[ "$phase" == trace ]]; then prior=qad-7b-zero2-20261211; fi
    while tmux has-session -t "=$prior" 2>/dev/null; do sleep 5; done
    if grep -q 'diagnostic-selected' "$root/queue.log"; then exit 0; fi
    for trial in bf16 fp32-kl fp32-qdq; do
        grep -q 'Nonfinite QAD' "$run/probe-$trial/run.log"
    done
fi
test -z "$(ppu-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
python_bin="$workspace/runtime/envs/fp4-ppu/bin/python"
export PYTHON_EXEC="$python_bin" PATH="$(dirname "$python_bin"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$PWD/src:$PWD/src/grpo:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
if [[ "$phase" == initial ]]; then
    log 'verify-previous-teacher-cache'
    CUDA_VISIBLE_DEVICES='' "$python_bin" - "$previous/teacher-short" "$cache" "$model/config.json" <<'PY'
import json
import os
import sys
from pathlib import Path
import torch

source, target, config = map(Path, sys.argv[1:])
vocab = json.loads(config.read_text())["vocab_size"]
linked = 0
for path in sorted(source.glob('e0-b*-r*.pt')):
    ids, mask, response, scores, indices = torch.load(path, map_location='cpu', weights_only=True)
    compatible = (ids.shape == mask.shape and scores.shape == indices.shape
                  and scores.shape == (*response.shape, 100))
    if compatible and torch.isfinite(scores).all().item() and indices.min().item() >= 0 and indices.max().item() < vocab:
        os.link(path, target / path.name)
        linked += 1
    else:
        print(f"Skipping invalid teacher cache {path.name}", flush=True)
expected = {f"e0-b{batch}-r{rank}.pt" for batch in range(24) for rank in range(8)}
assert expected <= {p.name for p in target.iterdir()}, 'The three diagnostic updates need a complete valid cache prefix.'
print(f"Reused {linked} verified teacher cache files", flush=True)
PY
fi

timed() {
    local out=$1 status=0 start=$SECONDS
    shift
    mkdir "$out"
    printf '%q ' "$@" > "$out/command.sh"
    printf '\n' >> "$out/command.sh"
    log "start $out"
    "$@" > "$out/run.log" 2>&1 || status=$?
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS - start))" "$status" > "$out/.walltime.tmp"
    mv "$out/.walltime.tmp" "$out/walltime.txt"
    log "finish $out status=$status"
    return "$status"
}

qad() {
    local out=$1 bf16=$2 mean=$3 kl=$4 qdq=$5
    shift 5
    timed "$out" "$python_bin" -m accelerate.commands.launch --config_file configs/grpo/multi_gpu_ds.yaml \
        --num_processes 8 --main_process_port 29659 --deepspeed_config_file "$deepspeed_config" \
        "$code/src/grpo/qat_distill.py" --model_name_or_path "$model" --attn_implementation "$attention" \
        --dataset_name "$data" --dataset_train_split train --output_dir "$out" --max_steps 100 \
        --per_device_train_batch_size 8 --gradient_accumulation_steps 8 --max_prompt_length 1024 \
        --max_new_tokens 1024 --logging_steps 1 --kl_top_k 100 --seed 42 --require_tensorboard true \
        --teacher_cache_dir "$cache" --use_metis true --metis_mode mean --metis_enable_forward_svd false \
        --metis_forward_svd_rank 0 --metis_enable_activation_svd "$mean" --metis_enable_backward_svd "$mean" \
        --metis_cache_quantized_weight true --metis_qdq_bf16_backward "$bf16" \
        --check_finite_updates true --fp32_topk_kl "$kl" --metis_fp32_forward_qdq "$qdq" \
        --metis_fp32_backward_gemm "$fp32_bwd" "$@"
}

selected=''
attention=sdpa
fp32_bwd=false
deepspeed_config=configs/grpo/ds_config_zero2_no_offload.json
trials=(bf16 fp32-kl fp32-qdq)
if [[ "$phase" == followup ]]; then trials=(bf16-eager fp32-backward-gemm); fi
if [[ "$phase" == trace ]]; then trials=(local-gradient-trace); fi
if [[ "$phase" == zero2 ]]; then
    trials=(fp32-zero2-norm fp32-zero2-communication)
    "$python_bin" - "$deepspeed_config" "$code/zero2-fp32-communication.json" <<'PY'
import json
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:])
config = json.loads(source.read_text())
config["communication_data_type"] = "fp32"
config["data_types"] = {"grad_accum_dtype": "fp32"}
config["zero_optimization"]["overlap_comm"] = False
output.write_text(json.dumps(config, indent=2))
PY
fi
for trial in "${trials[@]}"; do
    case "$trial" in
        bf16) kl=false; qdq=false ;;
        fp32-kl) kl=true; qdq=false ;;
        fp32-qdq) kl=true; qdq=true ;;
        bf16-eager) kl=false; qdq=false; attention=eager ;;
        fp32-backward-gemm) kl=false; qdq=false; attention=sdpa; fp32_bwd=true ;;
        fp32-zero2-norm) kl=false; qdq=false; export QAD_PPU_FP32_ZERO2_NORM=compare ;;
        fp32-zero2-communication)
            kl=false; qdq=false
            export QAD_PPU_FP32_ZERO2_NORM=compare
            deepspeed_config="$code/zero2-fp32-communication.json"
            ;;
        local-gradient-trace)
            kl=false; qdq=false
            export QAD_PPU_FP32_ZERO2_NORM=compare QAD_PPU_TRACE_LOCAL_GRADS=1
            ;;
    esac
    probe="$run/probe-$trial"
    log "diagnostic mode=$trial from-original-weights"
    if qad "$probe" true false "$kl" "$qdq" --teacher_cache_read_only true --metis_trace_nonfinite_backward true \
        --diagnostic_updates 3 --checkpoint_steps 3; then
        test -s "$probe/checkpoint-3/qat_resume_state.json"
        selected="$probe/checkpoint-3"
        log "diagnostic-selected mode=$trial resume=$selected"
        break
    fi
    grep -qE 'Nonfinite QAD' "$probe/run.log" || exit 1
done
test -n "$selected"
if [[ "$phase" == zero2 ]]; then export QAD_PPU_FP32_ZERO2_NORM=enabled; fi
if [[ "$phase" == trace ]]; then
    export QAD_PPU_FP32_ZERO2_NORM=enabled
    unset QAD_PPU_TRACE_LOCAL_GRADS
fi

mkdir -p "$run/direct_g16"
qad "$run/direct_g16/top100" true false "$kl" "$qdq" --teacher_cuda_graph true \
    --keep_teacher_on_device false --checkpoint_steps 10,25,50,100 --resume_from_checkpoint "$selected"
test -s "$run/direct_g16/top100/checkpoint-100/qat_resume_state.json"
test "$(find "$cache" -maxdepth 1 -type f -name 'e0-b*-r*.pt' | wc -l)" -eq 6400
for mode in direct_g4 mean_g4; do
    mean=false
    if [[ "$mode" == mean_g4 ]]; then mean=true; fi
    mkdir "$run/$mode"
    qad "$run/$mode/top100" false "$mean" "$kl" "$qdq" \
        --teacher_cache_read_only true --checkpoint_steps 10,25,50,100
done

mkdir "$run/eval"
QAD_EVAL_MODEL="$model" QAD_EVAL_MODES='direct_g16 direct_g4 mean_g4' QAD_EVAL_RUNTIME_CODE="$code" \
    bash "$code/run_ppu_qad_heldout.sh" "$workspace" "$run/eval" "$run"
bash "$code/run_ppu_qad_grpo_comparison.sh" "$workspace" "$root" Qwen2.5-Math-7B
