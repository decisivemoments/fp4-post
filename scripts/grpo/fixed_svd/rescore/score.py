"""Rescore stored PPU tokens, preserving the original prompt and G8 order."""
import json
import os
import time
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from panel import root, custom_accuracy_reward

pro = root.parent.parent/'q06-pro-import-1215'
names = ['raw','trl','pro']


def labels(s):
    return [s,s if s in ('Yes','No','True','False') else '$'+s+'$',r'$\boxed{'+s+'}$']


def prepare(size):
    tok=AutoTokenizer.from_pretrained(Path(os.environ['WORK'])/f'Qwen3-{size}B',local_files_only=True)
    matched=os.environ.get('MATCHED')=='1' and size=='0.6'
    if size=='1.7' or matched:
        rows=sum([json.loads((root/f'panel-{i}.json').read_text()) for i in range(8)],[])
        data=pq.read_table(root.parent/'train-data/train.parquet',columns=['solution'])
        for row in rows:
            row['gold']=data['solution'][row['idx']].as_py()
        if matched:
            expected=json.loads((root/'1.7.json').read_text())
            assert [r['idx'] for r in rows]==[r['idx'] for g in expected for r in g]
            assert [r['prompt'] for r in rows]==[r['prompt'] for g in expected for r in g]
        original=0
    else:
        rows=[]
        data=pq.read_table(pro/'data/train-00003-of-00010.parquet',columns=['prompt','solution'])
        for line in (pro/'paired/450-D-qdq.jsonl').read_text().splitlines():
            rec=json.loads(line)
            idx=rec['prompt_id']
            prompt=tok.apply_chat_template(data['prompt'][idx].as_py(),tokenize=True,add_generation_prompt=True)
            if not isinstance(prompt,list): prompt=prompt['input_ids']
            if isinstance(prompt[0],list): prompt=prompt[0]
            sol=data['solution'][idx].as_py()
            assert labels(sol[8:-2])[2]==sol and rec['generation']==len(rows)%8
            rows.append(dict(idx=idx,prompt=prompt,tokens=rec['token_ids'],reward=rec['reward'],gold=sol[8:-2]))
        original=2
    assert len(rows)==(512 if size=='1.7' or matched else 1024)
    texts=tok.batch_decode([r['tokens'] for r in rows],skip_special_tokens=True)
    cache={}
    for r,text in zip(rows,texts):
        r['scores']=[]
        for sol in labels(r['gold']):
            key=(text,sol)
            if key not in cache:
                cache[key]=custom_accuracy_reward([[dict(role='assistant',content=text)]],[sol])[0]
            r['scores'].append(cache[key])
    groups=[rows[j:j+8] for j in range(0,len(rows),8)]
    assert all(len({r['idx'] for r in g})==1 for g in groups)
    assert len({g[0]['idx'] for g in groups})==len(groups)
    print(size,'original mismatch',sum(r['scores'][original]!=r['reward'] for r in rows),flush=True)
    def active(g,i):return 0<sum(r['scores'][i] for r in g)<8
    for i,name in enumerate(names):
        print(size,name,'hits,mixed,new,lost,plus,minus',
              sum(r['scores'][i] for r in rows),sum(active(g,i) for g in groups),
              sum(active(g,i) and not active(g,0) for g in groups),
              sum(active(g,0) and not active(g,i) for g in groups),
              sum(r['scores'][i]>r['scores'][0] for r in rows),
              sum(r['scores'][i]<r['scores'][0] for r in rows),flush=True)
    tmp=root/f'{size}.tmp'
    tmp.write_text(json.dumps(groups))
    tmp.replace(root/f'{size}.json')
    print(time.strftime('%FT%T'),size,'done',flush=True)


if __name__=='__main__':
    for size in ('1.7','0.6'):
        prepare(size)
