#!/usr/bin/env bash
# Run on the target instance inside tmux, on a fresh, verified snapshot.
set -eo pipefail
w=$1
root=$2
role=$3
cd "$w/fp4-post"
[[ -n "$TMUX" && $(hostname) == "$role"--* && ! -e $root/batch-64 ]]
python3 src/grpo/boxed_guard.py "$root/../train-data"
(cd "$root" && sha256sum -c inputs.sha256)
case "$role" in
    post1|kvcache4) mode=fixed_all_direct_qdq ;;
    test|post3|kvcache3) mode=fixed_all_w_svd_qdq ;;
    *) exit 2 ;;
esac
for i in {1..60}; do
    if ppu-smi | grep -F 'No running processes found' >/dev/null; then
        exec bash "$root/code/scripts/grpo/run_ppu_qwen06_grpo.sh" "$w" "$root" "$mode" "$role" high_batch
    fi
    echo "$(date -Is) waiting for old workers $i/60"
    sleep 5
done
exit 1
