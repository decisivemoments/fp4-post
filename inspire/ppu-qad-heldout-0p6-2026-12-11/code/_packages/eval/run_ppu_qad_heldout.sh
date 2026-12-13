#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the PPU workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the held-out experiment root}")
pair=$(realpath "${3:?Pass the paired QAD experiment root}")
reference=$(realpath outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11)
code="$root/code"
model="$workspace/Qwen3-0.6B"
data="$reference/data/heldout.parquet"
limit=512
new_tokens=2048
generations=4
test -n "${TMUX:-}"
exec >> "$root/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
python_bin="$workspace/runtime/envs/fp4-ppu/bin/python"
export PYTHON_EXEC="$python_bin" PATH="$(dirname "$python_bin"):$PATH"
export PYTHONPATH="$pair/code/src:$pair/code/src/grpo:$PWD/src:$PWD/src/grpo:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

timed() {
    local out=$1 status=0 start=$SECONDS
    shift
    mkdir "$out"
    printf '%q ' "$@" > "$out/command.sh"
    printf '\n' >> "$out/command.sh"
    log "stage=${out##*/} start"
    "$@" > "$out/run.log" 2>&1 || status=$?
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS - start))" "$status" > "$out/.walltime.tmp"
    mv "$out/.walltime.tmp" "$out/walltime.txt"
    log "stage=${out##*/} exit_status=$status"
    return "$status"
}

test -s "$data"
names=(original)
paths=("")
checkpoints=()
for step in 10 25 50 100; do
    for mode in direct_g16 mean_g4_retry_env; do
        path="$pair/$mode/top100/checkpoint-$step"
        test -s "$path/qat_resume_state.json"
        name="${mode%_retry_env}-$step"
        names+=("$name")
        paths+=("$path")
        checkpoints+=(--checkpoint "$name=$path")
    done
done

dist=("$python_bin" -m torch.distributed.run --standalone --nproc-per-node 8)
common=(--model "$model" --data "$data" --limit "$limit" --max-new-tokens "$new_tokens")
timed "$root/smoke" "${dist[@]}" "$code/eval_qad_heldout_kl.py" eval \
    --model "$model" --data "$data" --limit 8 --max-new-tokens 32 --output "$root/smoke" "${checkpoints[@]}"
"$python_bin" "$code/eval_qad_heldout_kl.py" summarize "$root/smoke" 8
timed "$root/full_kl" "${dist[@]}" "$code/eval_qad_heldout_kl.py" eval \
    "${common[@]}" --batch 2 --output "$root/full_kl" "${checkpoints[@]}"
"$python_bin" "$code/eval_qad_heldout_kl.py" summarize "$root/full_kl" "$limit"

mkdir "$root/rollout"
for i in "${!names[@]}"; do
    variant=${names[$i]}
    out="$root/rollout/$variant"
    launch=("${dist[@]}" "$code/eval_qad_rollout.py" eval "${common[@]}" --mode direct_qdq \
        --batch 16 --generations "$generations" --output "$out")
    if [[ -n "${paths[$i]}" ]]; then
        launch+=(--checkpoint "${paths[$i]}")
    fi
    timed "$out" "${launch[@]}"
    "$python_bin" "$code/eval_qad_rollout.py" summarize "$out" "$limit" "$generations"
done
