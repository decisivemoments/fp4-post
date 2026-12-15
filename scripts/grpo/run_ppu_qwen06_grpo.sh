#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the PPU shared workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the run directory}")
mode=${3:?Pass bf16, moving_mean_64_w_svd or fixed_all_w_svd_qdq}
role=${4:?Pass the target instance role}
profile=${5:-standard}
test -n "${TMUX:-}"
case "$(hostname)" in "$role"--*) ;; *) exit 2 ;; esac
case "$profile" in
    standard) batches=(16 8) ;;
    high_batch) batches=(64 56 48 40 32) ;;
    high_batch_72) batches=(72 64 56 48 40 32) ;;
    *) exit 2 ;;
esac

code="$root/code"
data="$root/../train-data"
reference=$(realpath outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11)
case "$mode" in
    bf16) quant=(--use_metis false --metis_enable_forward_svd false) ;;
    fixed_all_w_svd_qdq)
        [[ "$profile" == high_batch ]]
        batches=(64 32 16)
        quant=(--use_metis true --metis_enable_forward_svd true --metis_forward_svd_rank 64
            --metis_native_fixed_mode fixed_all_w_svd_qdq --metis_native_calibration "$root/kall.pt"
            --metis_cache_quantized_weight true --metis_merge_rollout_weights false)
        ;;
    moving_mean_64_w_svd)
        quant=(--use_metis true --metis_enable_forward_svd true --metis_forward_svd_rank 64
            --metis_native_fixed_mode moving_mean_64_w_svd --metis_cache_quantized_weight true)
        ;;
    *) exit 2 ;;
esac
exec >> "$root/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT

for attempt in {1..24}; do
    if ppu-smi | grep -F 'No running processes found' >/dev/null; then break; fi
    if (( attempt == 24 )); then log 'PPUs did not become idle'; exit 1; fi
    sleep 5
done
cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
python="$workspace/runtime/envs/fp4-ppu/bin/python"
export PYTHON_EXEC="$python" PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$PWD/src:$PWD/src/grpo:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR NCCL_DEBUG=WARN
TRITON_CACHE_DIR=$(mktemp -d /tmp/ppu-qwen06-grpo-triton.XXXXXXXX)
test -s "$data/manifest.json"
prompts=$("$python" - "$data/manifest.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    print(json.load(f)["train_prompts"])
PY
)
config=configs/grpo/multi_gpu_ds.yaml
if [[ "$mode" == fixed_all_w_svd_qdq ]]; then
    config="$code/configs/grpo/multi_gpu_ds.yaml"
    test "$prompts" = 100818
    (cd "$root" && sha256sum -c inputs.sha256)
    log "preflight: fixed QDQ W-SVD, calibrated all channels"
    CUDA_VISIBLE_DEVICES=0 "$python" -u "$code/scripts/grpo/fixed_svd/ppu_smoke.py" \
        "$workspace/Qwen3-0.6B" "$root/kall.pt" > "$root/smoke.log" 2>&1
    grep -q '^SMOKE_OK' "$root/smoke.log"
    log "preflight passed"
    ppu-smi | grep -F 'No running processes found' >/dev/null
fi
log "start $mode profile=$profile prompts=$prompts devices=$CUDA_VISIBLE_DEVICES"
for microbatch in "${batches[@]}"; do
    out="$root/batch-$microbatch"
    mkdir "$out"
    if [[ "$profile" == high_batch* ]]; then count=1; else count=$((32 / microbatch)); fi
    if [[ "$mode" == fixed_all_w_svd_qdq ]]; then count=$((64 / microbatch)); fi
    prompts_per_update=$((microbatch * count))
    steps=$((prompts / prompts_per_update))
    cmd=("$python" -m accelerate.commands.launch --config_file "$config"
        --num_processes 8 --main_process_port 29669 "$code/src/grpo/grpo.py"
        --model_name_or_path "$workspace/Qwen3-0.6B" --attn_implementation sdpa --dtype bfloat16
        --dataset_name "$data" --dataset_train_split train --output_dir "$out/train"
        --num_train_epochs 1 --max_steps "$steps" --deepspeed "$code/zero2-fp32-communication.json"
        --bf16 true --gradient_checkpointing true --dataloader_drop_last true
        --per_device_train_batch_size "$microbatch" --gradient_accumulation_steps "$count" --steps_per_generation "$count"
        --num_generations 8 --max_completion_length 1024 --use_vllm false --beta 0
        --learning_rate 1e-6 --lr_scheduler_type constant --seed 42 --data_seed 42
        --reward_funcs accuracy_reward --logging_steps 1 --report_to tensorboard --eval_strategy no
        --save_strategy steps --save_steps 100 --save_only_model false
        --generation_use_cache true --generation_cuda_graph true --analyze_rollout false
        --metis_native_fp4 false --metis_enable_activation_svd false --metis_enable_backward_svd false
        "${quant[@]}")
    printf '%q ' "${cmd[@]}" > "$out/command.sh"
    printf '\n' >> "$out/command.sh"
    log "train microbatch=$microbatch update_batch=$((8 * prompts_per_update)) steps=$steps"
    start=$SECONDS
    status=0
    monitor_pid=
    if [[ "$profile" == high_batch* ]]; then
        (
            for sample in {1..120}; do
                ppu-smi | awk -v stamp="$(date -Is)" '
                    /MiB.*Default/ && match($0, /[0-9]+MiB[[:space:]]*\//) {
                        printf "%s%s", count++ ? "," : stamp " ", substr($0, RSTART, RLENGTH) + 0
                    }
                    END {if (count) print ""}
                '
                sleep 3
            done
        ) > "$out/observed-ppu-memory-mib.log" 2>&1 &
        monitor_pid=$!
    fi
    "${cmd[@]}" > "$out/run.log" 2>&1 || status=$?
    if [[ -n "$monitor_pid" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS - start))" "$status" > "$out/walltime.txt"
    if (( status == 0 )); then exit 0; fi
    if ! grep -Eqi 'out of memory|allocation failed|alloc_failed' "$out/run.log" ||
        compgen -G "$out/train/checkpoint-*" >/dev/null; then
        exit "$status"
    fi
    log "out of memory at microbatch=$microbatch"
done
exit 1
