#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?Supply the evaluation directory}" && pwd -P)
shift
gpus=("$@")
steps=(200 300 400)
(( ${#gpus[@]} == ${#steps[@]} ))
repo=/home/zhangjunyi/pro/fp4-post
cd "$repo"
panel=outputs/grpo/native-moving-panel-2026-12-12
code="$repo/$panel/code-panel"
checkpoint_dir="$panel/qwen3-06/moving_mean_64_w_svd/resume-200-to-2253-save10/batch-32-rollout-128/train"
training_data=outputs/grpo/native-fixed-mean16-2026-12-06/initial/train
shard=outputs/assets/deepmath-grpo/train-00003-of-00010.parquet
model=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B

export PATH="$code/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TZ=Asia/Shanghai OMP_NUM_THREADS=4
exec >>"$root/queue.log" 2>&1
printf '%s preparing fixed held-out panel\n' "$(date -Is)"
python - "$root" "$shard" "$training_data" <<'PY'
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

out, shard, training = map(Path, sys.argv[1:])
parts = sorted(training.glob("*.parquet"))
if len(parts) != 7:
    raise ValueError(f"Expected seven training shards: {parts}")

def question(prompt):
    return " ".join(" ".join(m["content"] for m in prompt if m["role"] == "user").split())

seen = {
    question(prompt)
    for part in parts
    for prompt in pq.read_table(part, columns=["prompt"])["prompt"].to_pylist()
}
eligible = []
for i, prompt in enumerate(pq.read_table(shard, columns=["prompt"])["prompt"].to_pylist()):
    q = question(prompt)
    if q and q not in seen:
        eligible.append(i)
        seen.add(q)
ids = random.Random(123).sample(eligible, 128)
manifest = out / "prompt-manifest.json"
if manifest.exists() and json.loads(manifest.read_text()) != ids:
    raise ValueError("Held-out manifest changed")
manifest.write_text(json.dumps(ids, indent=2) + "\n")
print(f"Selected 128 questions from {len(eligible)} unique questions after excluding training data.")
PY
sha256sum "$root/prompt-manifest.json"

pids=()
for i in "${!steps[@]}"; do
    step=${steps[i]}
    out="$root/step-$step"
    checkpoint="$checkpoint_dir/checkpoint-$step"
    if [[ -f "$out/complete" ]]; then continue; fi
    test -s "$checkpoint/model.safetensors"
    mkdir -p "$out"
    attempt=$(mktemp -d "$out/attempt.XXXXXX")
    cmd=(python "$root/code/eval_native_fixed_grpo.py"
        --model "$model" --checkpoint "$checkpoint" --mode moving_mean_64_w_svd
        --shard "$shard" --prompt-manifest "$root/prompt-manifest.json"
        --count 128 --batch 16 --generations 8 --max-new-tokens 1024 --seed 42
        --cuda-graph --save-token-ids --capture-timing --output "$attempt/records.jsonl")
    printf '%s step=%s gpu=%s start %s\n' "$(date -Is)" "$step" "${gpus[i]}" "$attempt"
    printf '%q ' env "CUDA_VISIBLE_DEVICES=${gpus[i]}" "${cmd[@]}" > "$attempt/command.txt"
    printf '\n' >> "$attempt/command.txt"
    (
        CUDA_VISIBLE_DEVICES="${gpus[i]}" "${cmd[@]}" > "$attempt/run.log" 2>&1
        printf '%s\n' "$attempt" > "$out/complete"
        printf '%s step=%s complete\n' "$(date -Is)" "$step"
    ) &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
(( failed == 0 ))

python - "$root" <<'PY'
import csv
import json
import sys
from pathlib import Path
from statistics import mean

out = Path(sys.argv[1])
prompts = json.loads((out / "prompt-manifest.json").read_text())
keys = {(prompt, generation) for prompt in prompts for generation in range(8)}
groups = []
for step in (200, 300, 400):
    attempt = Path((out / f"step-{step}" / "complete").read_text().strip())
    with (attempt / "records.jsonl").open() as handle:
        rows = list(map(json.loads, handle))
    by_key = {(r["prompt_id"], r["generation"]): r for r in rows}
    if len(rows) != len(keys) or by_key.keys() != keys:
        raise ValueError(f"Missing or duplicate sample at step {step}")
    for prompt in prompts:
        samples = [by_key[prompt, generation] for generation in range(8)]
        groups.append(dict(
            step=step, prompt_id=prompt,
            correct=sum(r["reward"] == 1 for r in samples),
            unscored=sum(r["reward"] is None for r in samples),
            capped=sum(r["finish_reason"] == "length" for r in samples),
            correct_and_capped=sum(r["reward"] == 1 and r["finish_reason"] == "length" for r in samples),
            mean_length=mean(r["length"] for r in samples),
        ))
with (out / "paired-prompts.csv").open("w") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(groups[0]))
    writer.writeheader()
    writer.writerows(groups)
PY
printf '%s complete paired-prompts.csv\n' "$(date -Is)"
