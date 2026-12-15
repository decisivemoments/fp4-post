#!/bin/bash
# Stateful post2 queue. Optional third argument is an explicit resume-ready checkpoint.
set -eo pipefail
[[ -n "$TMUX" && $(hostname) == post2--* ]]
w=$1
root=$(realpath "$2")
warm=${3:-}
code=$root/code
data=$(realpath "$root/../train-data")
d=$(realpath "$root/../../q06-pro-import-1215")
p=$code/scripts/grpo/fixed_svd
base=$w/Qwen3-1.7B
cd "$w"
source runtime/activate-fp4-ppu.sh
cd "$w/fp4-post"
python=$w/runtime/envs/fp4-ppu/bin/python
export PYTHON_EXEC=$python PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$PWD/outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11/dependencies/tb-python:/tmp/fp4-qad-20261211-deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TRITON_CACHE_DIR=$(mktemp -d /tmp/q17-ppu.XXXXXXXX)
log(){ echo "$(date -Is) $(hostname) $*"; }
trap 'status=$?; log "queue exit $status"' EXIT
idle(){ ppu-smi | grep -F 'No running processes found' >/dev/null; }
wait_idle(){ until idle; do log 'waiting for free PPUs'; sleep 15; done; }
diagnose(){
    log 'remaining paired evaluation'
    bash "$p/run_ppu_paired.sh" "$w" "$d" 300 400 450 >> "$d/control/paired.log" 2>&1
    date -Is > "$root/diagnostics.done"
}
log "CPU check of tokenizer, dataset and checkpoint format"
CUDA_VISIBLE_DEVICES= "$python" -u "$p/q17_calibrate.py" "$root" "$base" -1
if [[ -z $warm ]]; then
    # The old paired queue only waits for 300 after both earlier rounds succeed.
    until grep -q 'finished 100 status=0' "$d/control/paired.log"; do
        tmux has-session -t '=q06-pair' || { log "diagnostic queue exited early"; exit 1; }
        log 'waiting for step 100'
        sleep 20
    done
    grep -q 'finished 200 status=0' "$d/control/paired.log"
    for s in 100 200; do
        for arm in A B C D; do
            for mode in bf16 qdq; do
                [[ $(wc -l < "$d/paired/$s-$arm-$mode.jsonl") == 1024 ]]
            done
        done
    done
    if tmux has-session -t '=q06-pair'; then
        # Only retire this experiment's idle polling shell. Never interrupt an evaluation.
        for i in {1..20}; do
            if tail -1 "$d/control/paired.log" | grep -q 'waiting 300'; then break; fi
            sleep 1
        done
        tail -1 "$d/control/paired.log" | grep -q 'waiting 300'
        [[ ! -f $d/control/300.sha256 ]]
        tmux send-keys -t '=q06-pair' C-c
        sleep 3
        if tmux has-session -t '=q06-pair'; then log 'poller still active'; exit 1; fi
    fi
    log 'verified 16 complete paired outputs'
    wait_idle
    if [[ ! -f $root/inputs.sha256 ]]; then
        log calibration
        jobs=()
        for i in {0..7}; do
            CUDA_VISIBLE_DEVICES=$i "$python" -u "$p/q17_calibrate.py" "$root" "$base" "$i" > "$root/calibrate-$i.log" 2>&1 &
            jobs+=($!)
        done
        status=0
        for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
        ((status == 0))
        "$python" -u "$p/q17_calibrate.py" "$root" "$base" merge
        (cd "$root"; sha256sum kall.pt manifest.json source-commit.txt code/zero2-fp32-communication.json \
            ../train-data/train.parquet "$base"/*.safetensors "$base"/{config,tokenizer_config}.json > inputs.tmp; mv inputs.tmp inputs.sha256)
    fi
    wait_idle
    log smoke
    CUDA_VISIBLE_DEVICES=0 "$python" -u "$p/ppu_smoke.py" "$base" "$root/kall.pt" > "$root/smoke.log" 2>&1
    grep -q '^SMOKE_OK' "$root/smoke.log"
    log 'smoke passed'
    batches=(16 8 4)
else
    warm=$(realpath "$warm")
    [[ -s "$warm/resume-ready.json" ]]
    selected=$(basename "$(dirname "$(dirname "$warm")")")
    batches=("${selected#batch-}")
fi
for mb in "${batches[@]}"; do
    out=$root/batch-$mb
    count=$((64/mb))
    if [[ -z $warm ]]; then mkdir "$out"; fi
    while true; do
        wait_idle
        (cd "$root"; sha256sum -c inputs.sha256)
        tag=train
        extra=()
        if [[ -n $warm ]]; then
            tag=resume-$(basename "$warm")-$(date +%s)
            extra=(--resume_from_checkpoint "$warm")
        fi
        cmd=("$python" -m accelerate.commands.launch --config_file "$code/configs/grpo/multi_gpu_ds.yaml"
            --num_processes 8 --main_process_port 29679 "$code/src/grpo/grpo.py"
            --model_name_or_path "$base" --attn_implementation sdpa --dtype bfloat16
            --dataset_name "$data" --dataset_train_split train --output_dir "$out/train"
            --num_train_epochs 1 --max_steps 1000 --deepspeed "$code/zero2-fp32-communication.json"
            --bf16 true --gradient_checkpointing true --dataloader_drop_last true
            --per_device_train_batch_size "$mb" --gradient_accumulation_steps "$count" --steps_per_generation "$count"
            --num_generations 8 --max_completion_length 1024 --use_vllm false --beta 0
            --learning_rate 1e-6 --lr_scheduler_type constant --seed 42 --data_seed 42
            --reward_funcs accuracy_reward --logging_steps 1 --report_to tensorboard --eval_strategy no
            --save_strategy steps --save_steps 100 --save_only_model false
            --generation_use_cache true --generation_cuda_graph true --analyze_rollout false
            --metis_native_fp4 false --metis_enable_activation_svd false --metis_enable_backward_svd false
            --use_metis true --metis_enable_forward_svd true --metis_forward_svd_rank 64
            --metis_native_fixed_mode fixed_all_w_svd_qdq --metis_native_calibration "$root/kall.pt"
            --metis_cache_quantized_weight true --metis_merge_rollout_weights false "${extra[@]}")
        printf '%q ' "Q17_ROOT=$root" "${cmd[@]}" > "$out/command.sh"
        printf '\n' >> "$out/command.sh"
        cp "$out/command.sh" "$out/$tag.command.sh"
        log "start $tag microbatch=$mb accumulation=$count sequences=512"
        status=0
        Q17_ROOT="$root" "${cmd[@]}" > "$out/$tag.log" 2>&1 || status=$?
        log "$tag exit=$status"
        if ((status)); then
            if [[ -z $warm && ! -d $out/train/checkpoint-3 ]] && grep -Eiq 'out of memory|allocation failed|alloc_failed' "$out/$tag.log"; then
                break
            fi
            exit "$status"
        fi
        if [[ -s $out/train/checkpoint-1000/resume-ready.json ]]; then
            log '1000 complete'
            if [[ ! -f $root/diagnostics.done ]]; then diagnose; fi
            exit 0
        fi
        [[ -z $warm && -s $root/pause.path ]]
        warm=$(cat "$root/pause.path")
        test -s "$warm/resume-ready.json"
        log "paused $warm"
        wait_idle
        if bash "$p/run_ppu_paired.sh" "$w" "$d" 300 400 450 >>"$d/control/paired.log" 2>&1; then
            date -Is > "$root/diagnostics.done"
        else
            log 'diagnostics failed; prioritize training, retry after 1000'
        fi
    done
done
exit 1
