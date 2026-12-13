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
selection_data="$reference/data/heldout.parquet"
eval_data="$reference/data/dev.parquet"
python_bin="$workspace/runtime/envs/fp4-ppu/bin/python"
steps=20
eval_prompts=128
eval_generations=4

case "$role" in
    post1)
        predecessor=qad-eight-card-post1
        models=(Qwen3-0.6B Qwen2.5-Math-1.5B)
        large_model=Qwen2.5-Math-7B
        ;;
    test)
        predecessor=qad-eight-card-test
        models=(Qwen3-1.7B)
        large_model=Qwen3-4B-Instruct-2507
        ;;
    *) exit 2 ;;
esac
[[ $(hostname) == "$role"--* ]]

selection_dir() {
    local eval_name=$1
    if [[ "$eval_name" == Qwen3-0.6B ]]; then eval_name=Qwen3-0.6B-dual-host; fi
    printf '%s\n' "$previous/eval/$eval_name"
}

checkpoint() {
    local directory=$1 mode=${2%-*} step=${2##*-}
    realpath -e "$directory/inputs/$mode/top100/checkpoint-$step"
}

select_snapshot() {
    "$python_bin" - "$1" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "rollout"
scores = []
for mode in ("g4", "g16"):
    for step in (10, 25, 50, 100):
        variant = f"fixed_direct_{mode}-{step}"
        result = json.loads((root / variant / "summary.json").read_text())
        assert result["prompts"] == 512 and result["completions"] == 2048, variant
        scores.append(((result["correct"], result["effective_groups"], -step, mode == "g4"), variant))
score, variant = max(scores)
print(variant, *score[:2])
PY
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
export TRITON_CACHE_DIR
TRITON_CACHE_DIR=$(mktemp -d "/tmp/qad-step50-${role}.XXXXXXXX")

preflight() {
    local name directory variant path mode step prior original
    test -s "$selection_data" && test -s "$eval_data" && test -s "$train/train.parquet" || return 1
    "$python_bin" - "$train/train.parquet" "$selection_data" "$eval_data" "$eval_prompts" <<'PY' || return
import json
import sys

import pyarrow.parquet as pq

splits = [pq.read_table(path, columns=["id", "prompt"]).to_pylist() for path in sys.argv[1:4]]
splits[2] = splits[2][:int(sys.argv[4])]
assert [len(rows) for rows in splits] == [512, 512, int(sys.argv[4])]
for key in ("id", "prompt"):
    train, selection, evaluation = (
        {json.dumps(row[key], sort_keys=True, ensure_ascii=False) for row in rows} for rows in splits
    )
    assert train.isdisjoint(selection | evaluation), key
    assert selection.isdisjoint(evaluation), key
print("Disjoint training, checkpoint selection, and GRPO evaluation panels: 512 / 512 / 128")
PY
    for name in "${models[@]}" "$large_model"; do
        directory=$(selection_dir "$name")
        test -s "$workspace/$name/config.json" || return 1
        for mode in g4 g16; do
            for step in 10 25 50 100; do
                variant="fixed_direct_$mode-$step"
                path=$(checkpoint "$directory" "$variant") || return
                test -s "$path/qat_resume_state.json" || return 1
                [[ -s "$path/model.safetensors" || -s "$path/model.safetensors.index.json" ]] || return 1
            done
        done
        printf '%s eight QAD candidates in %s\n' "$name" "$directory"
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
if [[ "$action" == select ]]; then select_snapshot "$(selection_dir "${5:?Pass a model name}")"; exit; fi
[[ "$action" == run && -n ${TMUX:-} ]]
exec >> "$root/$role.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
paused_pid=
on_exit() {
    local status=$?
    if [[ -n "$paused_pid" ]] && kill -CONT "$paused_pid" 2>/dev/null; then
        log "resumed $predecessor"
    fi
    log "queue-exit status=$status"
}
trap on_exit EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
preflight

wait_for_small_evaluations() {
    local dispatcher small_child status previous_log
    dispatcher=$(tmux display-message -p -t "$predecessor" '#{pane_pid}') || return
    previous_log="$previous/dual-host-heldout-2026-12-13/$role.log"
    if [[ "$role" == post1 ]]; then
        grep -q 'start Qwen2.5-Math-1.5B' "$previous_log" || return 1
        if grep -q 'start Qwen2.5-Math-7B' "$previous_log"; then return 1; fi
        small_child=$(ps -ww -o pid=,args= --ppid "$dispatcher" | awk '/run_ppu_qad_heldout.sh/ {print $1}') || return
        [[ "$small_child" =~ ^[0-9]+$ ]] || return 1
    else
        tmux has-session -t '=qad-test-large-priority-20261213' 2>/dev/null || return 1
        if grep -q 'start Qwen3-4B-Instruct-2507' "$previous_log"; then return 1; fi
    fi

    # A separate tmux session resumes the dispatcher if this queue is killed.
    tmux new-session -d -s "qad-grpo-resume-$role-$$" bash -c '
        while kill -0 "$1" 2>/dev/null; do sleep 15; done
        if [[ $(tmux display-message -p -t "$3" "#{pane_pid}" 2>/dev/null) == "$2" ]]; then
            kill -CONT "$2" 2>/dev/null || true
        fi
    ' _ "$$" "$dispatcher" "$predecessor" || return
    # Park only the dispatcher. The current small-model evaluation runs to completion.
    kill -STOP "$dispatcher" || return
    paused_pid=$dispatcher
    log "parked $predecessor before the large-model evaluation"
    if [[ "$role" == post1 ]]; then
        while status=$(ps -o stat= -p "$small_child") && [[ "$status" != *Z* ]]; do sleep 15; done
    else
        while tmux has-session -t '=qad-test-large-priority-20261213' 2>/dev/null; do sleep 15; done
    fi
    return 0
}

log "small-model priority: ${models[*]}; conditional large model: $large_model"
if ! wait_for_small_evaluations; then
    log "waiting for $predecessor to finish"
    while tmux has-session -t "=$predecessor" 2>/dev/null; do sleep 30; done
fi
until ppu-smi | grep -F 'No running processes found' >/dev/null; do sleep 15; done
log 'eight PPUs available'

# Reuse the exact normalized training parquet from the earlier Direct arms.
sha256sum "$train/train.parquet" "$selection_data" "$eval_data"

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
        "$code/tools/eval_qad_rollout.py" eval --model "$model" --data "$eval_data" \
        --mode direct_qdq --seed 43 --limit "$eval_prompts" --batch 4 --generations "$eval_generations" \
        --max-new-tokens 2048 --output "$dest" "$@" || return
    "$python_bin" "$code/tools/eval_qad_rollout.py" summarize "$dest" "$eval_prompts" "$eval_generations"
}

run_model() {
    local name=$1 model="$workspace/$1" dest="$root/$role/$1" path prior original=
    local directory selected variant correct effective
    directory=$(selection_dir "$name")
    selected=${2:-}
    if [[ -z "$selected" ]]; then selected=$(select_snapshot "$directory") || return; fi
    read -r variant correct effective <<< "$selected"
    path=$(checkpoint "$directory" "$variant") || return
    mkdir "$dest" || return
    printf '%s\n%s\n' "$selected" "$path" > "$dest/selected.txt" || return
    log "model=$name selected=$variant correct=$correct effective_groups=$effective QAD initialization=$path"
    timed "$dest/convert" "$python_bin" "$code/tools/convert_bitlinear_to_standard.py" \
        "$path" "$dest/merged-qad" --verify --quiet || return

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
    train_arm "$dest/merged-qad" "$dest/qad-train" || failed=1
    evaluate "$model" "$dest/original-step0" || failed=1
    evaluate "$model" "$dest/qad-step0" --checkpoint "$path" || failed=1
    if [[ -n "$original" ]]; then
        evaluate "$model" "$dest/original-step20" --checkpoint "$original" || failed=1
    fi
    if grep -qx 'exit_status=0' "$dest/qad-train/walltime.txt"; then
        evaluate "$model" "$dest/qad-step20" --checkpoint "$dest/qad-train/checkpoint-$steps" || failed=1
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

# Leave two hours for a large-model arm and its four evaluation points.
deadline=$(date -d '2026-12-14T10:00:00+08:00' +%s)
if (( $(date +%s) + 7200 <= deadline )); then
    if run_model "$large_model" "fixed_direct_g4-50 fixed-budget fixed-budget"; then
        log "model=$large_model completed"
    else
        log "model=$large_model incomplete; see its stage logs"
        failed=1
    fi
else
    log "model=$large_model skipped; less than two hours before 10:00 CST"
fi
exit "$failed"
