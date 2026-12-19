#!/bin/bash
set -eo pipefail
[[ -n $TMUX && $(hostname) == kvcache3--* ]]
echo "$(date -Is) waiting for grad-direction-1219"
while tmux has-session -t =dir1219 2>/dev/null; do sleep 5; done
grep -q QUEUE_OK ../queue.log
exec bash probe/direction.sh "$1" 7 ste
