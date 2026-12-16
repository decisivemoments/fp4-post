source "$(dirname "$0")/env.sh" "$@"
trap 'rc=$?; echo "$(date -Is) diagnostic exit $rc"' EXIT
sha256sum -c inputs.sha256
sha256sum -c replay.sha256
until [[ -s panel.sha256 ]]; do
    if grep -q 'panel exit' generate.log; then exit 1; fi
    sleep 10
done
sha256sum -c panel.sha256
for step in 100 200 300; do
    if [[ -s step-$step/done ]]; then continue; fi
    ck=../q17-nothink-fixed-post2-1215/batch-16/train/checkpoint-$step
    echo "$(date -Is) waiting for $step"
    until [[ -s $ck/resume-ready.json ]] && idle; do sleep 30; done
    echo "$(date -Is) replay $step"
    mkdir "step-$step"
    workers replay-$step replay.py "$step"
    "$python" -u "$p/report.py" "$PWD" "$step" > "step-$step/summary.txt"
    date -Is > "step-$step/done"
    echo "$(date -Is) complete $step"
done
