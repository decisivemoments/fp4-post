"""Compare fixed and refitted centering on a disjoint panel."""
import csv
import sys
from pathlib import Path
import torch

root = Path(__file__).resolve().parent
torch.set_num_threads(1)


def read(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def summarize(prefix):
    (_, initial), (_, ref) = read(root/f'{prefix}-0.pt')
    for path in sorted(root.glob(f'{prefix}-[0-9]*.pt'), key=lambda f: int(f.stem.split('-')[-1])):
        (na, a), (nb, b) = read(path)
        assert a.keys() == b.keys() == initial.keys() == ref.keys()
        for group in ['all', 'q_proj', 'o_proj', 'gate_proj', 'down_proj']:
            keys = [k for k in a if group == 'all' or k.endswith(group)]
            def norm(x):
                return x.double().square().sum().item()
            vals = []
            for k in keys:
                y, e = b[k]
                fixed = initial[k][0].bfloat16().float()
                fresh = a[k][0].bfloat16().float()
                vals.append([norm(y), norm(y-ref[k][0]), norm(y-fixed), norm(y-fresh), e])
            opt, drift, stale, new, energy = torch.tensor(vals, dtype=torch.float64).T
            retained = 100*(1-stale/opt)
            def ratio(x, y):
                return round(float(100*x.sum()/y.sum()), 6)
            yield dict(model=prefix, step=path.stem.split('-')[-1], group=group,
                       tokens_A=na, tokens_B=nb, groups=len(keys),
                       same_inputs=ratio(opt-drift,opt), fixed=ratio(opt-stale,opt),
                       refit=ratio(opt-new,opt), fixed_reduction=ratio(opt-stale,energy),
                       gain_pp=ratio(stale-new,energy), median=round(float(retained.quantile(.5)),5),
                       minimum=round(float(retained.min()),5), negative=int((retained<0).sum()))


for name in sys.argv[1:]:
    rows = list(summarize(name))
    with open(root/f'{name}.csv', 'w') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows[::5]:
        print(*row.values())
