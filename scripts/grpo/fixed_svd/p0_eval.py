"""Dual EOS evaluation. Samples are resumable at batch boundaries."""
import sys
import json
import time
import csv
from pathlib import Path
from statistics import mean

jobs = [(t,a,m) for a in ('B450','D450','D1000','B1000','A450','C450','base')
        for m in (['bf16'] if a=='base' else ['native','bf16']) for t in ('thinking','nonthinking')]


def batches(items):
    for task,g in [('deepmath',4),('math_500',1),('amc',1)]:
        group=[r for r in items if r['task']==task]
        for start in range(0,len(group),128//g):
            yield [(r,j) for r in group[start:start+128//g] for j in range(g)]


def run(base,t,a,m,part):
    import torch
    from native_pair import Native,panel
    from qwen_protocol import STOPS,check_tokens,first_completion
    out=Path('raw')/'-'.join([t,a,m])
    out.mkdir(parents=True,exist_ok=True)
    tok=panel.AutoTokenizer.from_pretrained(base,local_files_only=True,padding_side='left')
    check_tokens(tok)
    if a=='base':
        model=panel.AutoModelForCausalLM.from_pretrained(base,local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    else:
        if m=='native':
            panel.Projection=Native
        model=panel.load(base,Path.cwd(),a[0],int(a[1:]),m)
    start=time.monotonic()
    todo=list(enumerate(batches(items)))[part::2]
    with torch.no_grad():
        for jbatch,(b,batch) in enumerate(todo):
            dest=out/f'{b:02d}.jsonl'
            if dest.exists():
                continue
            task=batch[0][0]['task']
            sample=task=='deepmath'
            kw={'temperature':1.,'top_p':1.,'top_k':0} if sample else {}
            cfg=panel.GenerationConfig(pad_token_id=tok.pad_token_id,eos_token_id=list(STOPS),
                                       max_new_tokens=1024,do_sample=sample,use_cache=True,**kw)
            prompts=[r['prompt'] for r,_ in batch]
            inputs=tok.apply_chat_template(prompts,tokenize=True,padding=True,return_dict=True,
                return_tensors='pt',add_generation_prompt=True,**({'enable_thinking':False} if t=='nonthinking' else {})).to('cuda')
            suffix='<|im_start|>assistant\n'+('<think>\n\n</think>\n\n' if t=='nonthinking' else '')
            assert all(x.endswith(suffix) for x in tok.batch_decode(inputs.input_ids))
            prep=model.prepare_inputs_for_generation(inputs.input_ids,attention_mask=inputs.attention_mask,
                cache_position=torch.arange(inputs.input_ids.size(1),device='cuda'))
            mask=inputs.attention_mask.bool()
            assert torch.equal(prep['position_ids'][mask],(mask.long().cumsum(-1)-1)[mask])
            torch.manual_seed(1218+b)
            seq=panel.generate_with_cuda_graph(model,model.generate,**inputs,generation_config=cfg,use_model_defaults=False)
            rows=[first_completion(z) for z in seq[:,inputs.input_ids.size(1):].tolist()]
            with dest.with_suffix('.tmp').open('w') as f:
                for (r,j),tokens in zip(batch,rows,strict=True):
                    text=tok.decode(tokens,skip_special_tokens=True)
                    before,sep,after=text.partition('</think>')
                    final=after if t=='thinking' else text
                    def score(s):
                        return int(panel.custom_accuracy_reward([[dict(role='assistant',content=s)]],[r['solution']])[0]) if s.strip() else 0
                    hit=score(text)
                    fh=score(final) if t=='thinking' else hit
                    end=tokens[-1] in STOPS
                    assert end or len(tokens)==1024
                    f.write(json.dumps(dict(uid=r['uid'],task=task,generation=j,hit=hit,final_hit=fh,
                        ended_final_hit=int(end and fh),opened=int('<think>' in before),closed=int(bool(sep)),
                        truncated=int(not end),eot=int(tokens[-1]==151643),im_end=int(tokens[-1]==151645),
                        repeated=int(panel.loop_start(tokens) is not None),length=len(tokens),tokens=tokens))+'\n')
            dest.with_suffix('.tmp').replace(dest)
            elapsed=time.monotonic()-start
            print(time.strftime('%FT%T'),t,a,m,task,len(rows),f'{jbatch+1}/{len(todo)}',round(elapsed,1),
                  'ETA',round(elapsed*(len(todo)-1-jbatch)/(jbatch+1)),flush=True)


def summary():
    fields='hit final_hit ended_final_hit opened closed truncated eot im_end repeated length'.split()
    with Path('summary.tmp').open('w') as f:
        w=csv.writer(f)
        w.writerow(['template','weights','precision','task','n',*fields,'hits_per_million','ended_final_hits_per_million'])
        for t,a,m in jobs:
            rows=[]
            for b,batch in enumerate(batches(items)):
                p=Path('raw')/'-'.join([t,a,m])/f'{b:02d}.jsonl'
                data=[json.loads(x) for x in p.open()]
                assert [(x['uid'],x['generation']) for x in data]==[(r['uid'],j) for r,j in batch]
                rows.extend(data)
            for task,n in [('deepmath',2048),('math_500',500),('amc',134)]:
                z=[x for x in rows if x['task']==task]
                assert len(z)==n
                w.writerow([t,a,m,task,n,*[mean(x[k] for x in z) for k in fields],
                            *[1e6*sum(x[k] for x in z)/sum(x['length'] for x in z) for k in ('hit','ended_final_hit')]])
    Path('summary.tmp').replace('summary.csv')


if __name__=='__main__':
    items=json.loads(Path('panel.json').read_text())
    if sys.argv[1]=='summary':
        summary()
    else:
        run(sys.argv[1],*jobs[int(sys.argv[2])//2],int(sys.argv[2])%2)
