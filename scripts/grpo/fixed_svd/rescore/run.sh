#!/bin/bash
set -eo pipefail
export WORK=$1
source "$2/scripts/grpo/fixed_svd/q17_probe/env.sh" "$@"
export PYTHONPATH="$p:$PYTHONPATH" CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false
trap 'rc=$?; echo "$(date -Is) exit $rc"' EXIT
sha256sum -c inputs.sha256
sha256sum -c panel.sha256
sha256sum -c audit.sha256
echo "$(date -Is) starting $3"
nice -n 15 "$python" -u "$p/../rescore/$3.py" "${@:4}"
