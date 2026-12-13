#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the PPU workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the held-out experiment root}")
pair=$(realpath "${3:?Pass the paired QAD experiment root}")
reference=$(realpath outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11)
code=${QAD_EVAL_CODE_DIR:-"$(dirname "$(realpath "$0")")"}
model=${QAD_EVAL_MODEL:-"$workspace/Qwen3-0.6B"}
runtime_code=${QAD_EVAL_RUNTIME_CODE:-${QAD_CODE_DIR:-"$pair/code"}}
read -r -a modes <<< "${QAD_EVAL_MODES:-direct_g16 mean_g4_retry_env}"
read -r -a steps <<< "${QAD_EVAL_STEPS:-10 25 50 100}"
case "$(basename "$model")" in
    *7B*) kl_batch=1; kl_group_size=1; rollout_batch=4 ;;
    *4B*) kl_batch=2; kl_group_size=1; rollout_batch=8 ;;
    *1.5B*|*1.7B*) kl_batch=2; kl_group_size=3; rollout_batch=8 ;;
    *) kl_batch=2; kl_group_size=8; rollout_batch=16 ;;
esac
kl_batch=${QAD_EVAL_KL_BATCH:-$kl_batch}
rollout_batch=${QAD_EVAL_ROLLOUT_BATCH:-$rollout_batch}
previous_eval=${QAD_EVAL_REUSE_DIR:-}
merged_dir=${QAD_EVAL_MERGED_DIR:-}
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
export PYTHONPATH="$runtime_code/src:$runtime_code/src/grpo:$PWD/src:$PWD/src/grpo:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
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
declare -A prior_kl=()
if [[ -n "$previous_eval" ]]; then
    test -s "$previous_eval/full_kl/summary.json"
    keys=$("$python_bin" - "$previous_eval/full_kl/summary.json" <<'PY'
import json, sys
with open(sys.argv[1]) as handle:
    print("\n".join(json.load(handle)["forward_kl"]))
PY
)
    while read -r key; do prior_kl["$key"]=1; done <<< "$keys"
fi
for step in "${steps[@]}"; do
    for mode in "${modes[@]}"; do
        path="$pair/$mode/top100/checkpoint-$step"
        test -s "$path/qat_resume_state.json"
        name="${mode%_retry_env}-$step"
        names+=("$name")
        paths+=("$path")
        if [[ -z "${prior_kl[$name]:-}" ]]; then
            if [[ -n "$merged_dir" && -s "$merged_dir/$name/config.json" ]]; then
                checkpoints+=(--student-model "$name=$merged_dir/$name")
            else
                checkpoints+=(--checkpoint "$name=$path")
            fi
        fi
    done
done

dist=("$python_bin" -m torch.distributed.run --standalone --nproc-per-node 8)
common=(--model "$model" --data "$data" --limit "$limit" --max-new-tokens "$new_tokens")
if [[ -n "$previous_eval" && "${#checkpoints[@]}" -eq 0 ]]; then
    ln -s "$previous_eval/full_kl" "$root/full_kl"
    log "reused full KL from $previous_eval"
else
if [[ -z "$previous_eval" ]]; then
timed "$root/smoke" "${dist[@]}" "$code/eval_qad_heldout_kl.py" eval \
    --model "$model" --data "$data" --limit 8 --max-new-tokens 32 --output "$root/smoke" "${checkpoints[@]:0:2}"
"$python_bin" "$code/eval_qad_heldout_kl.py" summarize "$root/smoke" 8
fi
mkdir "$root/full_kl"
if [[ -n "$previous_eval" ]]; then
    cp -al "$previous_eval/full_kl/teacher-cache" "$root/full_kl/teacher-cache"
    ln -s "$previous_eval/full_kl/summary.json" "$root/full_kl/previous-summary.json"
    log "reused held-out teacher cache from $previous_eval"
fi
for ((i=0; i<${#checkpoints[@]}; i+=2*kl_group_size)); do
    group="$root/full_kl/group-$((i / 2))"
    extra=()
    if ((i > 0)) || [[ -n "$previous_eval" ]]; then extra+=(--skip-original); fi
    timed "$group" "${dist[@]}" "$code/eval_qad_heldout_kl.py" eval "${common[@]}" \
        --batch "$kl_batch" --output "$group" --teacher-cache "$root/full_kl/teacher-cache" \
        "${extra[@]}" "${checkpoints[@]:i:2*kl_group_size}"
    "$python_bin" "$code/eval_qad_heldout_kl.py" summarize "$group" "$limit"
done
"$python_bin" - "$root/full_kl" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
files = list(root.glob("group-*/summary.json")) + list(root.glob("previous-summary.json"))
groups = [json.loads(path.read_text()) for path in files]
assert len({(g["prompts"], g["teacher_response_tokens"]) for g in groups}) == 1
summary = dict(groups[0], forward_kl={key: value for g in groups for key, value in g["forward_kl"].items()})
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
fi

reuse_rollout() {
    local out=$1 prompts=$2 count=$3 previous file
    [[ -n "$previous_eval" ]] || return 1
    previous="$previous_eval/${out#"$root"/}"
    [[ -f "$previous/walltime.txt" ]] && grep -qx 'exit_status=0' "$previous/walltime.txt" || return 1
    mkdir "$out" || exit 1
    for file in "$previous"/rank-*.jsonl "$previous"/timing-rank-*.json; do
        ln -s "$file" "$out/" || exit 1
    done
    "$python_bin" "$code/eval_qad_rollout.py" summarize "$out" "$prompts" "$count" || exit 1
    ln -s "$previous/walltime.txt" "$out/walltime.txt" || exit 1
    log "reused rollout from $previous"
}

mkdir "$root/rollout"
for i in "${!names[@]}"; do
    variant=${names[$i]}
    out="$root/rollout/$variant"
    if reuse_rollout "$out" "$limit" "$generations"; then continue; fi
    launch=("${dist[@]}" "$code/eval_qad_rollout.py" eval "${common[@]}" --mode direct_qdq \
        --batch "$rollout_batch" --generations "$generations" --output "$out")
    if [[ -n "$merged_dir" && -s "$merged_dir/$variant/config.json" ]]; then
        launch+=(--model "$merged_dir/$variant")
    elif [[ -n "${paths[$i]}" ]]; then
        launch+=(--checkpoint "${paths[$i]}")
    fi
    timed "$out" "${launch[@]}"
    "$python_bin" "$code/eval_qad_rollout.py" summarize "$out" "$limit" "$generations"
done

if [[ ${QAD_EVAL_SKIP_GRPO_START:-false} == true ]]; then
    exit 0
fi

mkdir "$root/grpo-start"
probe_data="$reference/data/dev.parquet"
probe_prompts=128
probe_modes=(original)
for mode in "${modes[@]}"; do
    best=$("$python_bin" - "$root/rollout" "${mode%_retry_env}" <<'PY'
import json
import sys
from pathlib import Path
root, mode = Path(sys.argv[1]), sys.argv[2]
def score(path):
    result = json.loads(path.read_text())
    return result["effective_groups"], result["correct"], -int(path.parent.name.rsplit("-", 1)[1])
print(max(root.glob(f"{mode}-*/summary.json"), key=score).parent.name)
PY
)
    probe_modes+=("$best")
done
printf '%s\n' "${probe_modes[@]}" > "$root/grpo-start/selected.txt"
for variant in "${probe_modes[@]}"; do
    out="$root/grpo-start/$variant"
    if reuse_rollout "$out" "$probe_prompts" 8; then continue; fi
    launch=("${dist[@]}" "$code/eval_qad_rollout.py" eval --model "$model" --data "$probe_data" \
        --limit "$probe_prompts" --max-new-tokens "$new_tokens" --mode direct_qdq \
        --batch "$(((rollout_batch + 1) / 2))" --generations 8 --output "$out")
    if [[ -n "$merged_dir" && -s "$merged_dir/$variant/config.json" ]]; then
        launch+=(--model "$merged_dir/$variant")
    else
        for i in "${!names[@]}"; do
            if [[ "${names[$i]}" == "$variant" && -n "${paths[$i]}" ]]; then
                launch+=(--checkpoint "${paths[$i]}")
            fi
        done
    fi
    timed "$out" "${launch[@]}"
    "$python_bin" "$code/eval_qad_rollout.py" summarize "$out" "$probe_prompts" 8
done
