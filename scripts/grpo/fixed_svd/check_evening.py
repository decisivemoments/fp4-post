"""Run from outputs/grpo. Validate matched samples and bootstrap over questions."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from answer_structure import end_box

tok = Tokenizer.from_file('/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B/tokenizer.json')
out = csv.writer(sys.stdout,lineterminator='\n')
out.writerow('template,arm,step,mode,hits,truncated,endoftext,im_end,think_open,think_close,box_in_final,ended_hit,ended_final_box_hit,hit_no_close'.split(','))
order = None
panels = {}
for template,sub in [('thinking','thinking'),('nonthinking','recheck')]:
    root = Path(f'q06-pro-{sub}-1218')
    summary = list(csv.DictReader((root/'summary.csv').open()))
    assert len(summary)==18
    for r in summary:
        arm,step,mode = r['arm'],r['step'],r['mode']
        rows = [json.loads(t) for t in (root/'paired'/f'{step}-{arm}-{mode}.jsonl').open()]
        ids = [(x['prompt_id'],x['generation']) for x in rows]
        if order is None:
            order = ids
        assert ids==order and len(set(ids))==len(ids)==1024
        metrics = []
        for x in rows:
            t = x['token_ids']
            assert not set(t[:-1]).intersection((151645,151643))
            assert (t[-1] in (151645,151643))==x['terminated']
            assert len(t)==x['length'] and (x['terminated'] or len(t)==1024)
            text = tok.decode(t,skip_special_tokens=False)
            _,sep,after = text.partition('</think>')
            box = bool(end_box(after if template=='thinking' else text))
            hit,stop = bool(x['reward']),x['terminated']
            metrics.append([hit,not stop,t[-1]==151643,t[-1]==151645,'<think>' in text,bool(sep),box,
                            hit and stop,hit and stop and box,hit and not sep if template=='thinking' else False])
        m = np.asarray(metrics,dtype=float)
        assert m[:,0].mean()==float(r['reward']) and m[:,1].mean()==float(r['truncated'])
        out.writerow([template,arm,step,mode,*m.sum(0).astype(int)])
        if mode=='native':
            panels[template,arm+step] = m.reshape(128,8,-1).mean(1)
rng = np.random.default_rng(42)
idx = rng.integers(128,size=(10000,128))
w = csv.writer(sys.stderr,lineterminator='\n')
w.writerow(['template','contrast','metric','diff_pp','lo','hi'])
for t in ('thinking','nonthinking'):
    for a,b in [('B450','A450'),('D450','C450'),('D450','B450'),('D1000','B1000'),('B1000','B450'),('D1000','D450')]:
        for j,name in [(0,'reward'),(1,'trunc'),(7,'ended_hit'),(8,'ended_final_box_hit')]:
            d = (panels[t,a][:,j]-panels[t,b][:,j])*100
            w.writerow([t,a+'-'+b,name,d.mean(),*np.quantile(d[idx].mean(1),[.025,.975])])
