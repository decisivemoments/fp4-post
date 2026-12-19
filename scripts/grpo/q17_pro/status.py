"""Read paired Pro Qwen3-1.7B B/D main logs, without touching the training trees."""
import ast
import csv
import datetime as dt
import json
from pathlib import Path
import re
import statistics as st
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
print(now.isoformat(timespec='seconds'), file=sys.stderr)
runs = {}
for arm in 'BD':
    d = root / arm
    path = d / 'main' / 'batch-8-rollout-64'
    text = (path / 'train.log').read_text()
    metrics = [ast.literal_eval(x) for x in re.findall(r"\{'loss': [^\r\n]*?\}", text)
               if 'grad_norm' in x]
    lines = (path / 'train/activation_stats/steps.jsonl').read_text().splitlines(True)
    obs = [json.loads(x) for x in lines if x.endswith('\n')]
    n = min(len(metrics), len(obs))
    if not n or abs(len(metrics)-len(obs)) > 1:
        raise ValueError((arm, len(metrics), len(obs)))
    for i,row in enumerate(obs,1):
        assert row['step'] == i and row['weight_step'] == i-1
    runs[arm] = list(zip(metrics, obs))
    ck = re.findall(r'confirmed checkpoint-(\d+)', (d/'guard.log').read_text())
    speed = st.mean(o['step_seconds'] for _,o in runs[arm][-20:])
    eta = now+dt.timedelta(seconds=max(500-n,0)*speed)
    print(arm, n, 'guard', ck[-1:] or None, 'tracebacks', text.count('Traceback'),
          'seconds', round(speed,2), 'ETA500', eta.strftime('%m-%d %H:%M') if n<500 else 'done',
          'max_step', max(range(n),key=lambda i:metrics[i]['grad_norm'])+1, file=sys.stderr)
n = min(map(len,runs.values()))
mismatches = [i for i,((_,b),(_,d)) in enumerate(zip(runs['B'],runs['D']),1)
              if b['prompt_hash'] != d['prompt_hash']]
print('paired', n, 'different hashes', len(mismatches), mismatches[:10],file=sys.stderr)
w = csv.writer(sys.stdout,lineterminator='\n')
w.writerow('arm,start,end,grad_median,grad_p95,grad_max,entropy,reward,truncated,length,effective,mean_drift,retained,clipped_count_avg'.split(','))
for arm,run in runs.items():
    windows = [(i-49,i) for i in range(50,n+1,50)]
    windows += [(max(1,n-49),n),(max(1,n-19),n),(max(1,len(run)-19),len(run)),(1,len(run))]
    for start,end in dict.fromkeys(windows):
        a = run[start-1:end]
        g = [r['grad_norm'] for r,_ in a]
        vals = [st.median(g),st.quantiles(g,n=20,method='inclusive')[-1] if len(g)>1 else g[0],max(g)]
        vals += [st.mean(r[k] for r,_ in a) for k in ('entropy','reward','completions/clipped_ratio','completions/mean_length')]
        vals.append(1-st.mean(r['frac_reward_zero_std'] for r,_ in a))
        vals += [st.mean(o[k] for _,o in a) for k in ('mean_drift','retained','clipped')]
        w.writerow([arm,start,end,*[round(v,6) for v in vals]])
