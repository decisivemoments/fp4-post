"""Rescore the exact rollout prefix before either model-native stop token."""
import csv
import json
import statistics
import sys
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from grpo import custom_accuracy_reward

root,base=map(Path,sys.argv[1:3])
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
assert (tok.pad_token_id,tok.eos_token_id)==(151643,151645)
assert set(json.loads((base/'generation_config.json').read_text())['eos_token_id'])=={151643,151645}
gold=pq.read_table(root/'data/train-00003-of-00010.parquet',columns=['solution'])['solution']
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['group','n','eot','multi_eot','first_eot_median','either_stop','prefix_hits','lost','gained','end_think_before_stop','eot_no_im_end','hit_without_think_end','prefix_mean_length'])
for path in sorted((root/'paired').glob('*.jsonl')):
    rows=[json.loads(s) for s in path.open()]
    assert len(rows)==1024
    keys=[]
    for x in rows:
        ids=x['token_ids']
        assert (151645 in ids)==x['terminated']
        n=ids.count(151643)
        cut=ids.index(151643) if n else len(ids)
        text=tok.decode(ids[:cut],skip_special_tokens=True)
        prefix=x['reward']
        if n:
            prefix=custom_accuracy_reward([[dict(role='assistant',content=text)]],[gold[x['prompt_id']].as_py()])[0]
        assert prefix in (0,1)
        keys.append((n>0,n>1,cut+1 if n else None,bool(n or x['terminated']),prefix,
                     prefix<x['reward'],prefix>x['reward'], '</think>' in text,
                     bool(n and not x['terminated']),bool(prefix and '</think>' not in text),cut+int(n>0)))
    result=[path.stem,len(rows)]
    for i,c in enumerate(zip(*keys)):
        if i==2:
            v=[z for z in c if z is not None]
            result.append(statistics.median(v) if v else '')
        elif i==10:
            result.append(round(statistics.mean(c),3))
        else:
            result.append(sum(c))
    writer.writerow(result)
    sys.stdout.flush()
