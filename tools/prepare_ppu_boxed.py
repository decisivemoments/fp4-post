"""Build a fresh DeepMath split for PPU GRPO. Run from its own experiment root."""
import ast
import hashlib
import json
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify
from prepare_qad_batch512 import SUFFIX, question_id

ROOT = Path.cwd()
OLD = ROOT.parent / 'ppu-32way-direct-and-grpo-2026-12-13'
PRO = ROOT.parent / 'q06-pro-import-1215'
PRO_SUFFIX = '\n' + r'Please reason step by step and put your final answer in \boxed{}.'
RAW_HASH = '40e44bc36b229758d664b5ec8b18b971c148a8a3113f5f0e28351d4d6d6ad0d7'
PRO_HASH = '77ca9c4e2217aa6393fa4f8bae331a39d122b27a63ffe240518f7447522906ed'


def log(*args):
    print(time.strftime('%FT%T'), *args, flush=True)


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def boxed(x):
    return r'$\boxed{' + x + '}$'


def read(path):
    return json.loads(path.read_text())


def text(prompt):
    if isinstance(prompt, str):
        return prompt
    msg, = prompt
    assert msg['role'] == 'user'
    return msg['content']


def source_data():
    paths = sorted((OLD/'raw-data').glob('train-*-of-00010.parquet'))
    assert len(paths) == 10
    hashes = {p.name: digest(p) for p in paths}
    assert hashlib.sha256(''.join(x+'\n' for x in hashes.values()).encode()).hexdigest() == RAW_HASH
    logical = hashlib.sha256()
    answers = defaultdict(set)
    for p in paths:
        for r in pq.read_table(p, columns=['question','final_answer']).to_pylist():
            q, a = r['question'], r['final_answer']
            logical.update(json.dumps([q+PRO_SUFFIX,boxed(str(a))]).encode())
            answers[question_id(q)].add(a)
    assert logical.hexdigest() == PRO_HASH
    log('source and Pro conversion match', len(answers))
    return answers, hashes


def holdouts():
    excluded = set()
    for split in ('dev','heldout'):
        p = ROOT.parent/'ppu-qad-qwen3-0p6-2026-12-11/data'/f'{split}.parquet'
        for r in pq.read_table(p,columns=['id','prompt']).to_pylist():
            s = text(r['prompt'])
            assert question_id(s) == r['id'] and s.endswith(SUFFIX)
            excluded.add(question_id(s.removesuffix(SUFFIX)))
    assert len(excluded) == 1024
    cols = pq.read_table(PRO/'data/train-00003-of-00010.parquet',columns=['prompt'])['prompt']
    panel = read(PRO/'manifest.json')['panel']
    assert len(set(panel)) == 256
    keys = [question_id(text(cols[i].as_py()).removesuffix(PRO_SUFFIX)) for i in panel]
    return excluded, keys


def positive(x):
    ans = boxed(x)
    return x, reward([[dict(role='assistant',content=ans)]],[ans])[0]


def main():
    start = time.monotonic()
    assert __debug__ and not (ROOT/'train-data').exists()
    stage = ROOT/'staging'
    stage.mkdir()
    path = OLD/'train-data/train.parquet'
    orig = read(path.with_name('manifest.json'))
    assert digest(path) == orig['train_sha256']
    table = pq.read_table(path)
    assert len(table) == orig['train_prompts'] == 100818
    rows = table.to_pylist()
    keys = []
    for r in rows:
        s = text(r['prompt'])
        assert s.endswith(SUFFIX) and r['id'] == question_id(s)
        keys.append(question_id(s.removesuffix(SUFFIX)))
    excluded, panel = holdouts()
    panel_set = set(panel)
    answers, hashes = source_data()
    assert len(set(keys)) == len(keys) and set(keys) == set(answers)-excluded
    assert all(r['solution'] in answers[k] for k,r in zip(keys,rows))
    checks = OLD/'reward-check-v2-1216/per_solution.jsonl'
    counts = Counter(r['solution'] for r in rows if r['solution'].strip())
    prev = {x:(n,t[2]) for x,n,t in map(json.loads,checks.read_text().splitlines())}
    assert counts == {x:n for x,(n,_) in prev.items()}
    assert all(v[1]==0 for _,v in prev.values())
    current = {}
    with mp.get_context('fork').Pool(24) as pool:
        for j,(x,v) in enumerate(pool.imap_unordered(positive,sorted(counts),chunksize=8),1):
            current[x] = v
            if j%3000 == 0 or j==len(counts):
                elapsed = time.monotonic()-start
                log('boxed self-test',j,len(counts),'elapsed/eta',round(elapsed),round(elapsed*(len(counts)/j-1)))
    for gold,bad in [(r'2\sqrt{2}','2'),('12\\pi','12'),('Yes','No'),('False','True'),('3','4')]:
        assert reward([[dict(role='assistant',content=boxed(bad))]],[boxed(gold)])==[0.0]
    kept, quarantined, reasons = [], [], Counter()
    for i,(k,r) in enumerate(zip(keys,rows)):
        x = r['solution']
        why = []
        if not x.strip():
            why.append('blank')
        elif prev[x][1][0]!=1 or current[x]!=1:
            why.append('selfcheck')
        if len(answers[k])>1:
            why.append('ambiguous')
        if k in panel_set:
            why.append('pro_panel')
        if why:
            reasons.update(why)
            quarantined.append(dict(old_index=i,id=r['id'],reasons=why,answers=sorted(answers[k])))
        else:
            kept.append(i)
    (ROOT/'quarantine.json').write_text(json.dumps(quarantined,indent=1))
    assert len(kept)>100000 and not ({keys[i] for i in kept} & (excluded | panel_set))
    mapping = {i:j for j,i in enumerate(kept)}
    oldcal = read(OLD/'q17-nothink-fixed-post2-1215/manifest.json')['calibration']
    (ROOT/'old-to-new.json').write_text(json.dumps(mapping))
    (ROOT/'calibration-map.json').write_text(json.dumps([mapping.get(i) for i in oldcal]))
    out = table.take(kept)
    field = out.schema.field('solution')
    out = out.set_column(out.schema.get_field_index('solution'),field,
                         pa.array([boxed(rows[i]['solution']) for i in kept],type=field.type))
    dest = stage/'train.parquet'
    pq.write_table(out,dest)
    assert pq.read_table(dest).equals(out)
    n = len(out)
    info = dict(source=orig['source'],seed=orig['seed'],train_prompts=n,train_sha256=digest(dest),
                parent_sha256=orig['train_sha256'],format='pro-boxed-v1',shards=hashes,pro_digest=PRO_HASH,
                old_prompts=len(table),excluded_dev_heldout_prompts=len(excluded),overlap=0,
                pro_panel_size=len(panel),pro_overlap=0,quarantined=len(quarantined),reasons=dict(reasons),
                old_calibration_missing=sum(i not in mapping for i in oldcal),full_steps_64=n//64,
                remainder_64=n%64,math_verify=version('math-verify'),previous_checks=digest(checks),
                fresh_failures=sum(counts[x] for x,v in current.items() if v!=1),
                grader_sha256=hashlib.sha256(grader.encode()).hexdigest())
    (stage/'manifest.json').write_text(json.dumps(info,indent=2))
    log('filtered',n,dict(reasons),'calibration missing',info['old_calibration_missing'])
    from datasets import load_dataset
    loaded = load_dataset(str(stage),split='train')
    assert len(loaded)==n and loaded.column_names==out.column_names
    for j in range(0,n,1024):
        assert loaded[j:j+1024]==out.slice(j,1024).to_pydict()
    assert digest(path)==orig['train_sha256']
    stage.rename(ROOT/'train-data')
    log('validated and published',n,info['train_sha256'],round(time.monotonic()-start,1))


if __name__=='__main__':
    code=(ROOT/'grpo.py').read_text()
    grader=ast.get_source_segment(code,next(n for n in ast.parse(code).body if getattr(n,'name','')=='custom_accuracy_reward'))
    exec(grader)
    reward=custom_accuracy_reward
    main()
