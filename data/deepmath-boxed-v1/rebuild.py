"""Recreate the frozen split from ten raw shards, without historical experiment directories."""
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'tools'))
from prepare_qad_batch512 import SUFFIX, question_id


def rebuild(raw, out):
    if pa.__version__!='25.0.1':
        raise RuntimeError('Use pyarrow 25.0.1 to reproduce parquet bytes')
    meta=json.loads((here/'manifest.json').read_text())
    sel=json.loads((here/'selection.json').read_text())
    dev=set(sel.pop('holdout'))
    data={}
    answers=defaultdict(set)
    for name,sha in meta['shards'].items():
        p=raw/name
        if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
            raise ValueError(name)
        for row in pq.read_table(p,columns=['question','final_answer']).to_pylist():
            q=row['question']
            key=question_id(q)
            a=row['final_answer']
            answers[key].add(a)
            data.setdefault(key,dict(id=question_id(q+SUFFIX),prompt=[dict(role='user',content=q+SUFFIX)],solution=str(a)))
    keys=[k for i,k in enumerate(sorted(data)) if i not in dev]
    random.Random(meta['seed']).shuffle(keys)
    old=pa.Table.from_pylist([data[k] for k in keys])
    # Match the parent Parquet round trip, including the nested list field name.
    buffer = pa.BufferOutputStream()
    pq.write_table(old, buffer)
    parent = buffer.getvalue()
    if hashlib.sha256(parent).hexdigest() != meta['parent_sha256']:
        raise ValueError('unexpected parent hash')
    old = pq.read_table(pa.BufferReader(parent))
    kept=[]
    quarantine=[]
    for i,k in enumerate(keys):
        why=[r for r,ids in sel.items() if i in ids]
        if why:
            quarantine.append(dict(old_index=i,id=data[k]['id'],reasons=why,answers=sorted(answers[k])))
        else:
            kept.append(i)
    mapping={i:j for j,i in enumerate(kept)}
    if len(kept)!=meta['train_prompts']:
        raise ValueError('selection count')
    out.mkdir()
    folder=out/'train-data'
    folder.mkdir()
    t=old.take(kept)
    field=t.schema.field('solution')
    t=t.set_column(t.schema.get_field_index('solution'),field,
                   pa.array([r'$\boxed{'+data[keys[i]]['solution']+'}$' for i in kept]))
    pq.write_table(t,folder/'train.parquet')
    sha=hashlib.sha256((folder/'train.parquet').read_bytes()).hexdigest()
    print('parquet',sha,flush=True)
    if sha!=meta['train_sha256']:
        raise ValueError('unexpected dataset hash')
    (folder/'manifest.json').write_text(json.dumps(meta,indent=2))
    (out/'quarantine.json').write_text(json.dumps(quarantine,indent=1))
    (out/'old-to-new.json').write_text(json.dumps(mapping))
    old_ids=random.Random(42).sample(range(len(keys)),256)
    (out/'calibration-map.json').write_text(json.dumps([mapping.get(i) for i in old_ids]))
    ids=random.Random(42).sample(range(len(t)),256)
    (out/'preflight').mkdir()
    (out/'preflight/calibration.json').write_text(json.dumps(dict(calibration=ids,seed=42,train_sha256=sha,
                                                     prompt_ids=[t['id'][i].as_py() for i in ids]),indent=2))
    shutil.copy2(here/'NOTICE.md',out)


if __name__=='__main__':
    rebuild(*map(Path,sys.argv[1:]))
