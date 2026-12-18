"""Select held-out DeepMath prompts, excluding Pro training, old panels and downstream."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import pyarrow.parquet as pq

def key(q):
    q = unicodedata.normalize('NFKC', q).lower().split('please reason step by step')[0]
    return hashlib.sha256(re.sub(r'\s+', '', q).encode()).hexdigest()


def user(p):
    return '\n'.join(m['content'] for m in p if m['role']=='user')


train = sorted(Path('train').glob('*.parquet'))
assert len(train)==7
seen = set()
for f in train:
    seen.update(key(user(p)) for p in pq.read_table(f,columns=['prompt'])['prompt'].to_pylist())
assert len(seen)>60000
def canonical(s):
    # Explicit TeX arguments for shorthand forms unsupported by the verifier.
    s=re.sub(r'\\(d?frac)\s*(\d)',r'\\\1{\2}',s)
    s=re.sub(r'(\\d?frac\{\d+\})\s*(\d)',r'\1{\2}',s)
    return re.sub(r'\\sqrt\s*(\d)',r'\\sqrt{\1}',s)

items = []
for task,n in [('math_500',500),('amc',134)]:
    rows = []
    for f in sorted(Path('downstream').glob(f'k0-bf16-{task}/try1/reviews/*/{task}_*.jsonl')):
        for line in f.open():
            d=json.loads(line)
            q=user(d['messages'])
            assert q and len(d['target'])==1
            rows.append(dict(task=task,uid=key(q),prompt=[dict(role='user',content=q)],
                             solution=r'$\boxed{'+canonical(d['target'][0])+'}$',source=[f.stem,d['index']],train_overlap=key(q) in seen))
    assert len(rows)==n and len({x['uid'] for x in rows})==n
    print(task,n,'training matches',sum(x['train_overlap'] for x in rows))
    items.extend(rows)
seen.update(r['uid'] for r in items)
data=pq.read_table('data/train-00003-of-00010.parquet',columns=['prompt','solution']).to_pylist()
for i in json.loads(Path('manifest.json').read_text())['panel']:
    seen.add(key(user(data[i]['prompt'])))
candidates=[]
for i,d in enumerate(data):
    q=user(d['prompt'])
    uid=key(q)
    if not q or uid in seen or not d['solution'] or not d['solution'].strip():
        continue
    seen.add(uid)
    candidates.append(dict(task='deepmath',uid=uid,source=[3,i],train_overlap=False,**d))
candidates.sort(key=lambda d:hashlib.sha256(('1218:'+d['uid']).encode()).digest())
assert len(candidates)>=512
items=candidates[:512]+items
Path('panel.json').write_text(json.dumps(items,ensure_ascii=False))
print(len(items),hashlib.sha256(Path('panel.json').read_bytes()).hexdigest())
