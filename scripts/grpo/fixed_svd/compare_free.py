"""Read validated rollouts and form within-device paired contrasts."""
import csv
from pathlib import Path
import random
from statistics import mean
import sys
from free_summary import read,metrics


def compare(pro,ppu):
    ids, native = read(pro,'native')
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['device','reference','candidate','metric','ref_mean','cand_mean','delta','lo','hi'])
    rng = random.Random(42)
    samples = [rng.choices(range(128),k=128) for _ in range(10000)]
    for device,root in [('pro',pro),('ppu',ppu)]:
        modes = ['qdq','rounded']
        if (root/'paired/450-D-code.jsonl').exists():
            modes.append('code')
        data = {'native':native}
        for mode in modes:
            other,rows = read(root,mode)
            assert other==ids
            data[mode]=rows
        for ref in ('native','qdq','code'):
            for mode in modes:
                if mode==ref or ref not in data or (ref=='code' and mode!='rounded'):
                    continue
                for key,fn in metrics.items():
                    a,b = ([fn(x) for x in data[m]] for m in (ref,mode))
                    d = [mean(b[i:i+8])-mean(a[i:i+8]) for i in range(0,1024,8)]
                    boot = sorted(sum(map(d.__getitem__,s))/128 for s in samples)
                    out.writerow([device,ref,mode,key,mean(a),mean(b),mean(d),boot[250],boot[9749]])


if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))
