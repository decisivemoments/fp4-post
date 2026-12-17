"""Compare bit patterns without transferring raw activations."""
import csv
import sys


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    result = {r['name']:r for r in rows}
    assert len(result)==len(rows)==192
    return result


a,b = map(read,sys.argv[1:])
assert a.keys()==b.keys()
out = csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['name','n','dtype','identical'])
for name,x in a.items():
    y = b[name]
    assert x['n']==y['n'] and x['dtype']==y['dtype']
    out.writerow([name,x['n'],x['dtype'],int(x['sha256']==y['sha256'])])
