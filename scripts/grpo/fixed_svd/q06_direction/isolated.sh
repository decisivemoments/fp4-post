set -eo pipefail
source scripts/grpo/fixed_svd/q06_direction/env.sh "$@"
export ARM=post3
trap 'echo "$(date -Is) exit $?"' EXIT
hostname
sha256sum -c inputs.sha256
idle
ppu-smi > devices.log
run_rank(){
 local i=$1 gpu=$2
 if [[ ! -s panel-$i.json ]]; then
   echo "$(date -Is) generate $i $gpu"
   CUDA_VISIBLE_DEVICES=$gpu "$python" -u "$p/panel.py" "$i" >generate-$i.log 2>&1
 fi
}
jobs=()
for i in 0 2 3 4 5 6 7; do
 (run_rank "$i" "$i"; if [[ $i == 0 ]]; then run_rank 1 0; fi) &
 jobs+=($!)
done
for pid in "${jobs[@]}";do wait "$pid";done
sha256sum panel-?.json > panel.sha256
echo "$(date -Is) replay"
idle
jobs=()
for i in 0 2 3 4 5 6 7;do
 (for j in "$i" $(if [[ $i == 0 ]];then echo 1;fi);do CUDA_VISIBLE_DEVICES=$i "$python" -u "$p/direction.py" "$j" > replay-$j.log 2>&1; done) &
 jobs+=($!)
done
for pid in "${jobs[@]}";do wait "$pid";done
"$python" "$p/summary.py"
