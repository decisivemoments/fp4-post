set -euo pipefail
d=$(realpath "$1")
cd "$d/code"
sha256sum -c "$d/code.sha256"
sha256sum -c "$d/calibration.sha256"
python3 "$d/select_batch.py" "$d"
for a in B D; do
    m=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["micro"])' "$d/selected.json" "$a")
    t="$d/$a/main/batch-$m-rollout-64/train"
    test ! -e "$d/$a/main"
    tmux new-session -d -s "q17-nt-$a-main" "bash $d/run.sh $d $a $m >$d/$a/main.log 2>&1"
    tmux new-session -d -s "q17-nt-$a-guard" "while ! test -d $t; do sleep 5; done; python3 $d/checkpoint-guard.py $t --ranks 4 --final-step 1000 --interval 10 >$d/$a/guard.log 2>&1"
    echo "$(date -Is) started $a micro=$m"
done
