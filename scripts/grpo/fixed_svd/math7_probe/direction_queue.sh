#!/bin/bash
set -eo pipefail
[[ -n $TMUX && $(hostname) == kvcache3--* ]]
for size in 7 1.5 0.6; do
    echo "$(date -Is) start $size"
    mkdir "$size"
    (cd "$size"; ln -s ../{probe,probe.sha256,commit} .; bash probe/direction.sh "$1" "$size" > run.log 2>&1)
    tail -2 "$size/run.log"
done
echo "$(date -Is) QUEUE_OK"
