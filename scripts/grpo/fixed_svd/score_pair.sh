#!/bin/bash
set -euo pipefail
cd "$1"
base=/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B
code=$PWD/code
export PATH="$code/.conda-fp4/bin:$PATH"
export PYTHONPATH="$code/src:$code/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false
trap 'echo "$(date -Is) score exit $?"' EXIT
until grep -q ' exit 0$' queue.log;do
    if grep -q ' exit ' queue.log; then exit 1; fi
    sleep 10
done
echo "$(date -Is) scoring"
python -u analysis/prefix_score.py . "$base" >prefix.csv &
pid=$!
python analysis/pair_stats.py . >pair.csv
python analysis/answer_structure.py . "$base" >structure.csv
wait "$pid"
wc -l prefix.csv structure.csv pair.csv
