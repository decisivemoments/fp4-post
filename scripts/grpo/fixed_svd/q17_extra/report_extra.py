import json
import csv
import math
from pathlib import Path
import statistics as s
import sys


def read(folder):
    rows = [json.loads(line) for i in range(8) for line in (folder/f'rank-{i}.jsonl').read_text().splitlines()]
    assert len(rows)==len({r['idx'] for r in rows})==13
    return {r['idx']:r for r in rows}


def rms(values):
    return math.sqrt(s.mean(x*x for x in values))


def report(folder,step):
    dest=folder/f'step-{step}'
    orig=read(folder/'step-100')
    current=read(dest)
    assert orig.keys()==current.keys()
    assert all(orig[k]['dz']==v['dz'] for k,v in current.items())
    rows=list(current.values())
    print('step',step,'dz100/current/difference RMS',*[round(rms(r[k] for r in rows),6)
          for k in ('dz','dz_current','dz_diff')])
    print('mode RMS median gain grad_error logp_MAE lower_grad_error lower_MAE')
    with (dest/'layers.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['mode','layer','rms100','rms','error','gain'])
        for key in ('dense','saved','g4','L0-4','L5-11','L12-19','L20-27','L2mlp','X16','W16'):
            norm=rms(r[key]['norm'] for r in rows)
            prev=rms(r[key]['norm'] for r in orig.values())
            print(key,*(round(z,5) for z in (norm,s.median(r[key]['norm'] for r in rows),norm/prev,
                  rms(r[key]['error'] for r in rows),s.mean(r[key]['mae'] for r in rows))),
                  *(sum(r[key][k]<r['saved'][k] for r in rows) for k in ('error','mae')))
            for layer in list(map(str,range(28)))+['outside']:
                pre,post,err=[rms(r[key]['layer'][layer][j] for r in data)
                              for data,j in ((orig.values(),0),(rows,0),(rows,1))]
                w.writerow([key,layer,pre,post,err,post/pre])


if __name__=='__main__':
    report(Path(sys.argv[1]),int(sys.argv[2]))
