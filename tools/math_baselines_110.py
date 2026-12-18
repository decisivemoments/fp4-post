"""Run from ~/czdata on 110. Emit disjoint 25-step windows, retaining event boundaries."""
import csv, hashlib, json, statistics as st, sys
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

out = csv.writer(sys.stdout, lineterminator='\n')
out.writerow('model method event sha first last n reward cap grad_median grad_max entropy lr_end batch G limit seed resume top_k'.split())
for f in sorted(Path('fp4_post/grpo').glob('qwen2_5_math*base/*/**/events.out*')):
    method = f.parts[3]
    if not method.startswith(('bf16','direct','hadamard','moving_mean')):
        continue
    a = EventAccumulator(str(f), size_guidance={'scalars':0}, purge_orphaned_data=False).Reload()
    meta = [f.parts[2].split('math_')[1].replace('_base',''),method,f.name.split('.')[3],hashlib.sha256(f.read_bytes()).hexdigest()[:16]]
    if 'train/reward' not in a.Tags()['scalars']:
        out.writerow(meta+['','',0]+['']*12)
        continue
    args = json.loads(a.Tensors('args/text_summary')[0].tensor_proto.string_val[0]) if 'args/text_summary' in a.Tags()['tensors'] else {}
    tags = ['reward','completions/clipped_ratio','grad_norm','entropy','learning_rate']
    d = [{x.step:x.value for x in a.Scalars('train/'+k)} for k in tags]
    assert len(d[0])==len(a.Scalars('train/reward'))
    steps = sorted(d[0])
    for i in range(0,len(steps),25):
        w = steps[i:i+25]
        assert w[-1]-w[0]+1==len(w)
        vals = [[col[k] for k in w] for col in d]
        out.writerow(meta+[w[0],w[-1],len(w),*[round(x,8) for x in (st.mean(vals[0]),st.mean(vals[1]),st.median(vals[2]),max(vals[2]),st.mean(vals[3]))],vals[4][-1]]+[args.get(k) for k in ('generation_batch_size','num_generations','max_completion_length','seed','resume_from_checkpoint','top_k')])

