"""Check reference encoding on all training rows without touching training."""
import ast
from collections import Counter
from importlib.metadata import version
import json
import multiprocessing as mp
from pathlib import Path
import time

root = Path.cwd()
opposite = {'Yes':'No','No':'Yes','True':'False','False':'True'}


def boxed(s):
    return r'$\boxed{'+s+'}$'


def check(x):
    bad = opposite.get(x, '987654321937' if x.strip()!='987654321937' else '987654321931')
    out = [[dict(role='assistant',content=boxed(t))] for t in (x,bad)]
    refs = [x,x if x in opposite else '$'+x+'$',boxed(x)]
    results={}
    for g in set(refs):
        results[g] = custom(out,[g,g])
    official = accuracy_reward(completions=out,solution=[refs[1]]*2)
    return x, [results[g] for g in refs]+[official]


def main():
    import pyarrow.parquet as pq
    start=time.monotonic()
    data=pq.read_table(root.parent/'train-data/train.parquet',columns=['solution'])['solution'].to_pylist()
    assert len(data)==100818 and all(isinstance(x,str) for x in data)
    empty=[i for i,x in enumerate(data) if not x.strip()]
    print("excluded empty references",empty,flush=True)
    data=[x for x in data if x.strip()]
    freq=Counter(data)
    print(time.strftime('%FT%T'),len(data),len(freq),version('trl'),version('math-verify'),flush=True)
    counts={k:[Counter() for _ in range(4)] for k in ('bool','other')}
    n=0
    with mp.get_context('fork').Pool(24) as pool, open('per_solution.jsonl','x') as f:
        for j,(x,tests) in enumerate(pool.imap_unordered(check,sorted(freq),chunksize=8),1):
            n+=freq[x]
            print(json.dumps([x,freq[x],tests]),file=f)
            for c,(pos,neg) in zip(counts['bool' if x in opposite else 'other'],tests):
                for label,val in [('pos',pos),('neg',neg)]:
                    assert val in (0,1,None)
                    c[label+('NA' if val is None else str(int(val)))]+=freq[x]
            if j%1000==0 or j==len(freq):
                elapsed=time.monotonic()-start
                print(time.strftime('%FT%T'),j,len(freq),n,len(data),round(elapsed),round(elapsed*(len(freq)/j-1)),flush=True)
                f.flush()
    assert n==len(data)
    print(json.dumps(counts),flush=True)
    Path('coverage.json').write_text(json.dumps(counts,indent=2))


if __name__=='__main__':
    from latex2sympy2_extended import NormalizationConfig
    from math_verify import LatexExtractionConfig, parse, verify
    from trl.rewards import accuracy_reward
    code=(root/'code/src/grpo/grpo.py').read_text()
    node=next(n for n in ast.parse(code).body if getattr(n,'name','')=='custom_accuracy_reward')
    exec(ast.get_source_segment(code,node))
    custom=custom_accuracy_reward
    main()
