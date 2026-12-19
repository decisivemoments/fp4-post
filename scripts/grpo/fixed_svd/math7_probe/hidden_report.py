"""Aggregate per-question residual stream gains. Run on a packed replay or from its output directory."""
from pathlib import Path
from statistics import median, quantiles, mean
from math import isfinite, prod, isclose, log2
import csv
import json
import sys

modes = ['fp4', 'bf16']


def pack(compare=True, count=252):
    prior = Path('../math7-grad-1219/kc3')
    assert f'HIDDEN_OK {count}' in Path('queue.log').read_text()
    old = {}
    for rank in range(8 if compare else 0):
        for line in (prior / f'rank-{rank}.jsonl').read_text().splitlines():
            d = json.loads(line)
            if d['fixed'] and d['mode'] in modes:
                old[d['step'], d['mode'], d['idx']] = d['norm']
    assert not compare or len(old)==252
    data = []
    for rank in range(3):
        for line in Path(f'hidden-{rank}.jsonl').read_text().splitlines():
            r = json.loads(line)
            if compare:
                r['prior'] = old.pop((r['step'],r['mode'],r['idx']))
            data.append(r)
    assert not old
    Path('paired.json').write_text(json.dumps(data, separators=(',',':')))


def report(src, out):
    records = json.loads(src.read_text())
    steps = sorted({d['step'] for d in records})
    assert steps in ([100,170,200],[100,200,400],[100,200,400,1000])
    a,b,c = steps[:3]
    pairs = [(b,a),(c,a),(c,b)] + [(s,t) for s in steps[3:] for t in steps[:3]]
    ids = sorted({d['idx'] for d in records})
    assert len(ids)==42 and len(records)==42*len(steps)*len(modes)
    data = {}
    for d in records:
        key = (d['step'], d['mode'], d['idx'])
        assert key not in data
        h = d['h']
        assert len(h)==57 and all(isfinite(v) and v>0 for v in h)
        assert isclose(prod(h[k]/h[k+1] for k in range(56)), h[0]/h[56], rel_tol=1e-10)
        data[key] = d
    # The first 28 entries give individual layers. Subsequent ones use exact boundary ratios.
    bands = [(i,i+1,str(i)) for i in range(28)]
    bands += [(i,j,f'L{i}-{j-1}') for i,j in [(0,28),(1,28),(2,28),(0,2),(2,10),(10,20),(20,28)]]
    bands += [(0,0,'h0'),(28,28,'h28')]
    rows = []
    for m in modes:
        for s in steps if 'prior' in records[0] else []:
            e = [abs(data[s,m,i]['param']/data[s,m,i]['prior']-1) for i in ids]
            print('parameter norm discrepancy',m,s,median(e),max(e))
        for a,b,label in bands:
            components = [(2*a,2*b,'block')] if a!=b else [(2*a,None,'norm')]
            if b==a+1:
                components.extend([(2*a,2*a+1,'attention'),(2*a+1,2*b,'mlp')])
            for left,right,part in components:
                def gain(h):
                    return h[left]/h[right] if right is not None else h[left]
                g = {s:[gain(data[s,m,i]['h']) for i in ids] for s in steps}
                groups = [(str(s),g[s]) for s in steps]
                groups.extend((f'{s}/{t}',[x/y for x,y in zip(g[s],g[t])]) for s,t in pairs)
                for name,vs in groups:
                    q1,med,q3 = quantiles(vs,n=4,method='inclusive')
                    rows.append(dict(mode=m,layer=label,part=part,comparison=name,questions=len(ids),
                                     median=med,p25=q1,p75=q3,above_one=sum(x>1 for x in vs),
                                     mean_log2=mean(map(log2,vs))))
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('REPORT_OK',len(rows))


if __name__=='__main__':
    if sys.argv[1] in ('pack','pack15','pack06'):
        pack(sys.argv[1]=='pack',336 if sys.argv[1]=='pack06' else 252)
    else:
        report(Path(sys.argv[1]),Path(sys.argv[2]))
