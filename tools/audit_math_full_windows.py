"""Summarize each archived Full event separately. Never smooth across resumes."""
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1] / 'docs/results'
events = defaultdict(list)
with (root / 'math_full_110_events_2026-12-14.csv').open() as f:
    for row in csv.DictReader(f):
        events[row['model'], row['event']].append(row)

with (root / 'math_full_windows_1218.csv').open('w') as f:
    writer = csv.writer(f, lineterminator='\n')
    writer.writerow('model event first last n gaps reward_first reward_first10 reward_first50 reward_last50 cap_last50 grad_last50_median grad_peak peak_step reward_min50 min50_end'.split())
    for (model,event), rows in sorted(events.items()):
        steps = [int(r['step']) for r in rows]
        assert sorted(set(steps)) == steps
        reward,cap,grad = [[float(r[k]) for r in rows] for k in ('reward','cap','grad')]
        assert all(map(math.isfinite, reward+cap+grad))
        n = len(steps)
        windows = [(st.mean(reward[i-49:i+1]),steps[i]) for i in range(49,n) if steps[i]-steps[i-49]==49]
        writer.writerow([model,event,steps[0],steps[-1],n,steps[-1]-steps[0]+1-n,reward[0],
                         st.mean(reward[:10]) if n>=10 else '',
                         *([st.mean(reward[:50]),st.mean(reward[-50:]),st.mean(cap[-50:]),st.median(grad[-50:])] if n>=50 else ['']*4),
                         max(grad),steps[grad.index(max(grad))],*min(windows,default=('',''))])
