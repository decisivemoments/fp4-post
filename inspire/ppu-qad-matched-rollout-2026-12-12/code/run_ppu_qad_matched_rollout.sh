#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?Pass the shared workspace}
cd "$workspace/fp4-post"
root=$(realpath "${2:?Pass the experiment directory}")
case "$(hostname)" in test--*) ;; *) exit 2 ;; esac
test -n "${TMUX:-}"
ppu-smi | grep -F 'No running processes found' >/dev/null
code="$root/code"
previous=$(realpath outputs/grpo/ppu-qad-svd-extension-2026-12-12)
reference=$(realpath outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11)

exec >> "$root/queue.log" 2>&1
log() { printf '%s node=%s %s\n' "$(date -Is)" "$(hostname)" "$*"; }
trap 'status=$?; log "queue-exit status=$status"' EXIT
cd "$workspace"
source runtime/activate-fp4-ppu.sh
cd fp4-post
python="$workspace/runtime/envs/fp4-ppu/bin/python"
export PYTHONPATH="$code/src:$code/src/grpo:$code:$PWD/src:$PWD/src/grpo:$reference/dependencies/tb-python:/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR
TRITON_CACHE_DIR=$(mktemp -d /tmp/qad-matched-triton.XXXXXXXX)
evaluator="$code/eval_qad_rollout.py"
data="$reference/data/dev.parquet"

rollout() {
    local out=$1 config=$2 model=$3 mode=$4
    shift 4
    local limit=128 count=8 batch=8 length=2048 status=0 start=$SECONDS
    if [[ "$config" == smoke ]]; then limit=8; count=2; batch=2; length=64; fi
    if [[ -s "$out/summary.json" ]] && grep -qx 'exit_status=0' "$out/walltime.txt"; then
        log "stage=${out#"$root"/} reuse"
        return
    fi
    mkdir "$out"
    local -a launch=("$python" -m torch.distributed.run --standalone --nproc-per-node 8
        "$evaluator" eval --model "$model" --mode "$mode" --data "$data" --output "$out"
        --limit "$limit" --batch "$batch" --generations "$count" --max-new-tokens "$length" --seed 42 "$@")
    printf '%q ' "${launch[@]}" > "$out/command.sh"
    printf '\n' >> "$out/command.sh"
    log "stage=${out#"$root"/} start"
    "${launch[@]}" > "$out/run.log" 2>&1 || status=$?
    if ((status == 0)); then
        "$python" "$evaluator" summarize "$out" "$limit" "$count" >> "$out/run.log" 2>&1 || status=$?
    fi
    printf 'wall_seconds=%s\nexit_status=%s\n' "$((SECONDS-start))" "$status" > "$out/.walltime.tmp"
    mv "$out/.walltime.tmp" "$out/walltime.txt"
    log "stage=${out#"$root"/} exit_status=$status"
    return "$status"
}

paired() {
    "$python" - "$1" "$2" "$3" <<'PY'
import json
import random
import sys
from pathlib import Path
from statistics import mean

left, right, output = map(Path, sys.argv[1:])

def read(directory):
    groups = {}
    for path in sorted(directory.glob("rank-*.jsonl")):
        with path.open(encoding="utf-8", newline="\n") as handle:
            for line in handle:
                row = json.loads(line)
                group = groups.setdefault(row["id"], {})
                assert row["sample"] not in group
                group[row["sample"]] = bool(row["reward"])
    assert len(groups) == 128 and all(set(group) == set(range(8)) for group in groups.values())
    return {key: sum(group.values()) for key, group in groups.items()}

baseline, matched = read(left), read(right)
assert baseline.keys() == matched.keys()
accuracy = [(matched[key] - baseline[key]) / 8 for key in baseline]
effective = [int(0 < matched[key] < 8) - int(0 < baseline[key] < 8) for key in baseline]

def interval(values):
    rng = random.Random(42)
    estimates = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return {"delta_pp": 100 * mean(values), "bootstrap_95_pp": [100 * estimates[250], 100 * estimates[9749]]}

correct = interval(accuracy)
report = {"baseline": str(left), "matched": str(right), "correct": correct,
          "effective_groups": interval(effective), "accuracy_improved": correct["bootstrap_95_pp"][0] > 0}
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
PY
}

models=(Qwen3-0.6B Qwen2.5-Math-1.5B)
for name in "${models[@]}"; do
    base="$workspace/$name"
    old="$previous/$name"
    dest="$root/$name"
    mkdir -p "$dest"
    rollout "$dest/smoke-mean" smoke "$base" mean_qdq --checkpoint "$old/mean_g4/top100/checkpoint-10"
    rollout "$dest/smoke-full" smoke "$base" svd_mean_qdq --checkpoint "$old/svd_mean_g4/top100/checkpoint-10"
done

for name in "${models[@]}"; do
    base="$workspace/$name"
    old="$previous/$name"
    dest="$root/$name"
    for step in 10 100; do
        mean="$old/mean_g4/top100/checkpoint-$step"
        split="$old/svd_mean_g4/top100/checkpoint-$step"
        merged="$old/merged/svd_mean_g4-$step"
        rollout "$dest/mean-$step-direct" main "$base" direct_qdq --checkpoint "$mean"
        rollout "$dest/mean-$step-matched" main "$base" mean_qdq --checkpoint "$mean"
        paired "$dest/mean-$step-direct" "$dest/mean-$step-matched" "$dest/mean-$step-paired.json"
        rollout "$dest/full-$step-direct" main "$merged" direct_qdq
        rollout "$dest/full-$step-matched" main "$base" svd_mean_qdq --checkpoint "$split"
        paired "$dest/full-$step-direct" "$dest/full-$step-matched" "$dest/full-$step-paired.json"
        if "$python" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["accuracy_improved"])' "$dest/full-$step-paired.json"; then
            rollout "$dest/full-$step-merged-mean" main "$merged" mean_qdq
            paired "$dest/full-$step-direct" "$dest/full-$step-merged-mean" "$dest/full-$step-merged-mean-paired.json"
            paired "$dest/full-$step-merged-mean" "$dest/full-$step-matched" "$dest/full-$step-retain-svd-paired.json"
        fi
    done
    rollout "$dest/original-direct" main "$base" direct_qdq
    rollout "$dest/original-mean" main "$base" mean_qdq
    rollout "$dest/original-svd-mean" main "$base" svd_mean_qdq
done
