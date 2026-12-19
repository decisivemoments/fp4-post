"""Summarize matched gradient directions. Use the unpacked three-model results root."""
import csv
import json
import math
from pathlib import Path
from statistics import median, quantiles
import sys

MODELS = {'7': (100,170,200), '1.5': (100,200,400), '0.6': (100,200,400,1000)}
PAIRS = ('AB','CB','AD')
GROUPS = ['all','R','V','U','S'] + [
    f'{name}.{layer}' for name in ('dX','layer','R','V','U','S') for layer in range(28)
]


def read(root):
    data = {}
    ids = None
    for model, steps in MODELS.items():
        folder = root/model
        assert f'DIRECTION_OK {len(steps)*168}' in (folder/'run.log').read_text()
        for rank in range(3):
            records = list(map(json.loads,(folder/f'dir-{rank}.jsonl').read_text().splitlines()))
            assert len(records)==14*len(steps)
            for row in records:
                k=(model,row['step'],row['idx'])
                assert row['step'] in steps and k not in data
                pairs=row['pairs']
                assert set(pairs)==set(PAIRS)
                for p in PAIRS:
                    assert set(pairs[p])==set(GROUPS)
                    for group,(cos,err,x,y) in pairs[p].items():
                        assert -1.00001<=cos<=1.00001 and min(x,y)>0
                        assert math.isclose(1+(x/y)**2-2*cos*x/y,err**2,abs_tol=1e-6)
                        assert pairs['AB'][group][2]==pairs['AD'][group][2]
                        assert pairs['AB'][group][3]==pairs['CB'][group][3]
                data[k]=pairs
        for step in steps:
            current={i for m,s,i in data if m==model and s==step}
            assert len(current)==42 and (ids is None or ids==current)
            ids=current
    assert len(data)==420
    return data, sorted(ids)


def summarize(data,ids,out):
    with out.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['model_B','step','group','questions','A_B_cos','C_B_cos','A_D_cos',
                    'A_B_p10','C_B_p10','A_D_p10','A_B_rel','C_B_rel','A_D_rel',
                    'paired_CB_minus_AB','C_better','A_B_below_0.8','A_B_negative'])
        for m,steps in MODELS.items():
            for s in steps:
                rows=[data[m,s,i] for i in ids]
                for g in GROUPS:
                    pairs=[[row[p][g] for row in rows] for p in PAIRS]
                    cs=[[v[0] for v in pair] for pair in pairs]
                    a,c,_=cs
                    diffs=[y-x for x,y in zip(a,c)]
                    vals=[*[median(x) for x in cs],
                          *[quantiles(x,n=10,method='inclusive')[0] for x in cs],
                          *[median(v[1] for v in pair) for pair in pairs],median(diffs)]
                    w.writerow([m,s,g,len(ids),*[round(x,7) for x in vals],
                                sum(x>0 for x in diffs),sum(x<0.8 for x in a),sum(x<0 for x in a)])
                    if g=='all':
                        print(m,s,*[round(x,4) for x in vals],sum(x>0 for x in diffs))


if __name__=='__main__':
    summarize(*read(Path(sys.argv[1])),Path(sys.argv[2]))


def ste(root,out):
    records={}
    folder=root/'ste'
    log=(folder/'run.log').read_text()
    assert 'STE_CHECK_OK' in log and 'STE_OK 126' in log
    for rank in range(3):
        for line in (folder/f'dir-{rank}.jsonl').read_text().splitlines():
            r=json.loads(line)
            assert r['step']==100 and r['idx'] not in records
            records[r['idx']]=r['pairs']
    data,ids=read(root)
    assert sorted(records)==ids
    with out.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['group','questions','A_E_cos','E_B_cos','A_E_p10','E_B_p10','A_E_rel',
                    'E_B_rel','A_repeat_norm_rel','B_repeat_norm_rel'])
        for g in GROUPS:
            for i in ids:
                assert records[i]['AE'][g][3]==records[i]['EB'][g][2]
            ae,eb=([records[i][pair][g] for i in ids] for pair in ('AE','EB'))
            cs=[[x[0] for x in series] for series in (ae,eb)]
            vals=[*[median(x) for x in cs],
                  *[quantiles(x,n=10,method='inclusive')[0] for x in cs],
                  *[median(x[1] for x in series) for series in (ae,eb)],
                  *[median(abs(records[i][pair][g][j]/data['7',100,i]['AB'][g][j]-1)
                           for i in ids) for pair,j in [('AE',2),('EB',3)]]]
            w.writerow([g,42,*[round(x,7) for x in vals]])


if __name__=='__main__' and len(sys.argv)>3:
    ste(Path(sys.argv[1]), Path(sys.argv[3]))
