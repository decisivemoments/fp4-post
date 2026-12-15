#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Supply the PPU shared workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Supply the experiment directory}")
lane=${3:-both}
role=${4:-post1}
test -n "${TMUX:-}"
case "$(hostname)" in "$role"--*) ;; *) exit 2 ;; esac
if [[ "$role" == post1 && "$lane" == direct_g16 &&
      ${QAD_RERUN_MODELS:-} == 'Qwen3-4B-Instruct-2507 Qwen2.5-Math-7B' &&
      -f "$root/../large-g16-moved-to-test" ]]; then
    printf '%s node=%s 4B and 7B Direct G16 assigned to test\n' "$(date -Is)" "$(hostname)" >> "$root/queue.log"
    exit 0
fi
case "$lane" in
    both)
        ranks=2; devices=0,1
        modes=(direct_g16 direct_g4)
        models=(Qwen3-0.6B Qwen2.5-Math-7B Qwen3-4B-Instruct-2507 Qwen2.5-Math-1.5B)
        ;;
    direct_g16|direct_g4)
        ranks=8; devices=0,1,2,3,4,5,6,7
        modes=("$lane")
        models=(Qwen3-0.6B Qwen2.5-Math-1.5B Qwen3-4B-Instruct-2507 Qwen2.5-Math-7B)
        ;;
    *) exit 2 ;;
esac
if [[ -n ${QAD_RERUN_MODELS:-} ]]; then
    read -r -a models <<< "$QAD_RERUN_MODELS"
fi
code="$root/code"
outputs=$(realpath outputs/grpo)
reference="$outputs/ppu-qad-qwen3-0p6-2026-12-11"
data=$(realpath outputs/assets/deepmath-103K-batch512-2026-12-11/train-data)

exec >> "$root/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT

log 'waiting for the idle guard to release the PPUs'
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
export CUDA_VISIBLE_DEVICES="$devices" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR QAD_PPU_FP32_ZERO2_NORM=enabled
TRITON_CACHE_DIR=$(mktemp -d /tmp/qad-direct-rerun-triton.XXXXXXXX)
"$python" -c 'import sys, torch; assert torch.cuda.device_count() == int(sys.argv[1]); print("PPU devices:", torch.cuda.device_count())' "$ranks"

train() {
    local out=$1 saves=$2 start=$SECONDS status=0
    shift 2
    local cmd=("$python" -m accelerate.commands.launch --config_file configs/grpo/multi_gpu_ds.yaml
        --num_processes "$ranks" --main_process_port 29667 --deepspeed_config_file "$code/zero2-fp32-communication.json"
        "$code/src/grpo/qat_distill.py" --model_name_or_path "$workspace/$name" --attn_implementation sdpa
        --dataset_name "$data" --dataset_train_split train --output_dir "$out" --max_steps 100 --checkpoint_steps "$saves"
        --per_device_train_batch_size "$micro" --gradient_accumulation_steps "$((512 / ranks / micro))"
        --max_prompt_length 1024 --max_new_tokens 1024 --logging_steps 1 --kl_top_k 0 --seed 42
        --teacher_cache_dir "$cache" --teacher_cache_read_only "$cache_read_only"
        --teacher_cache_source_microbatch "$source_micro" --teacher_cache_source_world_size 8
        --teacher_cache_rescore_full_vocab true --teacher_cuda_graph "$teacher_graph" --keep_teacher_on_device true
        --use_metis true --metis_enable_forward_svd false --metis_forward_svd_rank 0
        --metis_enable_activation_svd false --metis_enable_backward_svd false
        --metis_qdq_bf16_backward "$bf16_backward" --metis_cache_quantized_weight true
        --check_finite_updates true --require_tensorboard true "$@")
    mkdir -p "$out"
    printf '%q ' "${cmd[@]}" > "$out/command.sh"
    printf '\n' >> "$out/command.sh"
    log "start ${out#"$root"/} microbatch=$micro accumulated=$((512 / ranks / micro))"
    "${cmd[@]}" > "$out/run.log" 2>&1 || status=$?
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS - start))" "$status" > "$out/walltime.txt"
    log "end ${out#"$root"/} status=$status"
    return "$status"
}

failed=0
for name in "${models[@]}"; do
    streaming_cache=false
    cache_read_only=true
    teacher_graph=false
    case "$name" in
        Qwen3-1.7B)
            source_micro=8; micro=8
            cache=${QAD_17B_TEACHER_CACHE:?Pass the shared 1.7B teacher cache}
            streaming_cache=true
            if [[ "$lane" == direct_g16 ]]; then
                mkdir -p "$cache"
                cache_read_only=false
                teacher_graph=true
            fi
            ;;
        Qwen2.5-Math-7B)
            source_micro=8; micro=4
            cache="$outputs/ppu-qad-7b-recovery-2026-12-11/$name/teacher-cache"
            ;;
        Qwen3-4B-Instruct-2507)
            source_micro=16; micro=8
            cache="$outputs/ppu-qad-post3-handoff-2026-12-11/$name/micro-16/teacher-short"
            ;;
        Qwen2.5-Math-1.5B|Qwen3-0.6B)
            read -r source_micro _ cache < "$outputs/ppu-qad-local-model-2026-12-11/$name/layout.txt"
            if [[ "$name" == Qwen3-0.6B ]]; then micro=16; else micro=8; fi
            ;;
        *) log "unsupported model $name"; exit 2 ;;
    esac
    if [[ "$streaming_cache" == false ]]; then
        cache_count=$(find "$cache" -maxdepth 1 -type f -name 'e0-b*-r*.pt' -size +0c -printf . | wc -c)
        if (( cache_count != 51200 / source_micro )); then
            log "cache incomplete model=$name files=$cache_count expected=$((51200 / source_micro))"
            failed=1
            continue
        fi
    fi
    for mode in "${modes[@]}"; do
        bf16_backward=false
        if [[ "$mode" == direct_g16 ]]; then bf16_backward=true; fi
        run="$root/$name/$mode/micro-$micro"
        if train "$run/probe" 2 --diagnostic_updates 2 &&
            train "$run/top100" 10,25,50,100 --resume_from_checkpoint "$run/probe/checkpoint-2"; then
            log "complete $name $mode"
        else
            failed=1
        fi
    done
done
exit "$failed"
