#!/bin/bash
source "$(dirname "$0")/env.sh" "$@"
export ARM=$3
[[ $ARM == test || $ARM == post3 ]]
trap 'echo "$(date -Is) exit $?"' EXIT
hostname
[[ $(cat arm) == "$ARM" ]]
sha256sum -c inputs.sha256
ppu-smi > devices.log
idle
if [[ ! -f panel.sha256 ]]; then
    echo "$(date -Is) generating"
    workers generate panel.py
    sha256sum panel-?.json > panel.sha256
fi
sha256sum -c panel.sha256
idle
echo "$(date -Is) replay"
workers replay direction.py
"$python" "$p/summary.py"
