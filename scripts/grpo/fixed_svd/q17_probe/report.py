"""Unclipped per-question gradient norms. Energy is additive across parameter tensors."""
import csv
import json
import math
from pathlib import Path
import statistics as st
import sys

modes = ('g4','g4b','saved','bf16')


def read(path):
    result = {}
    for i in range(8):
        for line in (path/f'rank-{i}.jsonl').read_text().splitlines():
            row = json.loads(line)
            assert row['rank'] == i and row['idx'] not in result
            assert len(row['saved']['activation']) == 112
            assert all(row[m]['params'].keys() == row['saved']['params'].keys() for m in modes)
            result[row['idx']] = row
    assert result
    return result


def parts(name):
    if not name.startswith('model.layers.'):
        return [name.split('.weight')[0]]
    layer = name.split('.')[2]
    return ['L'+layer, name.split('.')[3], 'L'+layer+'.'+name.split('.')[3],
            'L'+layer+'.'+'.'.join(name.split('.')[3:5]), 'param:'+name]


def energies(row, mode):
    out = {'total':0.0}
    for k,v in row[mode]['params'].items():
        out['total'] += v*v
        for label in set(parts(k)):
            out[label] = out.get(label,0)+v*v
    assert math.isclose(out['total'],row[mode]['norm']**2,rel_tol=0.001)
    return out


def report(root, step):
    a = read(root/'step-100')
    b = read(root/f'step-{step}')
    assert a.keys() == b.keys()
    for key in a:
        assert a[key]['hits']==b[key]['hits']
    print('questions',len(a),'logp_mae',*[round(st.mean(r['logp_mae'] for r in x.values()),5) for x in (a,b)])
    for m in modes:
        x,y = [[energies(block[k],m) for k in sorted(a)] for block in (a,b)]
        def avg(z,key):
            return st.mean(v[key] for v in z)
        delta = avg(y,'total')-avg(x,'total')
        table = []
        for name in x[0]:
            left,right = avg(x,name),avg(y,name)
            table.append(dict(name=name,rms100=left**0.5,rms_end=right**0.5,
                              gain=(right/left)**0.5 if left else None,delta=right-left,
                              share_pct=100*(right-left)/delta if delta else None,
                              increased=sum(v[name]>u[name] for u,v in zip(x,y))))
        table.sort(key=lambda z:-z['delta'])
        with (root/f'step-{step}/{m}.csv').open('w') as f:
            writer = csv.DictWriter(f,fieldnames=table[0].keys())
            writer.writeheader()
            writer.writerows(table)
        print(m,'RMS/median',*[round(t,4) for z in (x,y) for t in
              (avg(z,'total')**0.5,st.median(v['total']**0.5 for v in z))])
        if step!=100:
            for label in ['layers','params']:
                top = [r for r in table if (r['name'].startswith('param:') if label=='params'
                       else '.' not in r['name'] and r['name'].startswith('L'))][:6]
                print(label,[(r['name'].replace('param:model.layers.',''),round(r['share_pct'],2),
                              r['increased']) for r in top])
    with (root/f'step-{step}/activation.csv').open('w') as f:
        out = csv.writer(f)
        out.writerow(['layer','drift100','ppm100','drift_end','ppm_end'])
        for i in range(28):
            values = []
            for data in (a,b):
                rows = [v for row in data.values() for k,v in row['saved']['activation'].items()
                        if k.startswith(f'model.layers.{i}.')]
                assert len(rows)==4*len(data)
                drift,center,clips,count = map(sum,zip(*rows))
                values.extend([(drift/center)**0.5,1e6*clips/count])
            out.writerow([i,*values])


if __name__ == '__main__':
    report(Path(sys.argv[1]),int(sys.argv[2]))
