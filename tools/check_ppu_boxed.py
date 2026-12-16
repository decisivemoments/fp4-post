"""Validate boxed data and prepare data-size checks for new, isolated exports only."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from prepare_ppu_boxed import PRO_SUFFIX, SUFFIX, digest, read, text, holdouts, question_id, OLD, PRO

root = Path.cwd()
data = root/'train-data'
manifest = read(data/'manifest.json')
sha = digest(data/'train.parquet')
assert sha == manifest['train_sha256'] and manifest['format']=='pro-boxed-v1'
t = pq.read_table(data/'train.parquet')
assert len(t) == manifest['train_prompts']
dev, panel = holdouts()
keys = [question_id(text(p).removesuffix(SUFFIX)) for p in t['prompt'].to_pylist()]
assert len(set(keys)) == len(t) and not set(keys).intersection(dev | set(panel))
cal = read(PRO/'manifest.json')['calibration']
pr = pq.read_table(PRO/'data/train-00001-of-00010.parquet',columns=['prompt'])
old06 = {question_id(text(pr['prompt'][i].as_py()).removesuffix(PRO_SUFFIX)) for i in cal}
old = pq.read_table(OLD/'train-data/train.parquet',columns=['prompt'])
old17 = {question_id(text(old['prompt'][i].as_py()).removesuffix(SUFFIX))
         for i in read(OLD/'q17-nothink-fixed-post2-1215/manifest.json')['calibration']}
for name, sample in [('0.6',old06),('1.7',old17)]:
    print('historical calibration',name,len(sample),'PPU overlap',len(sample&dev),'Pro overlap',len(sample&set(panel)))
ids = random.Random(42).sample(range(len(t)),256)
assert len(set(ids))==256
out = root/'preflight'
out.mkdir()
(out/'calibration.json').write_text(json.dumps(dict(calibration=ids,seed=42,train_sha256=sha,
                                                prompt_ids=[t['id'][i].as_py() for i in ids]),indent=2))
batch = [t['prompt'][i].as_py() for i in ids]
for model in ['Qwen3-0.6B','Qwen3-1.7B']:
    tok = AutoTokenizer.from_pretrained(Path(sys.argv[1])/model,local_files_only=True,padding_side='left')
    for thinking in [False,True]:
        kw = {} if thinking else dict(enable_thinking=False)
        xs = tok.apply_chat_template(batch,add_generation_prompt=True,tokenize=True,
                                     return_dict=True,**kw)['input_ids']
        suffix = '<|im_start|>assistant\n' + ('' if thinking else '<think>\n\n</think>\n\n')
        assert len(xs)==256 and all(s.endswith(suffix) for s in tok.batch_decode([x[-16:] for x in xs]))
        print(model,'default' if thinking else 'off',len(xs),max(map(len,xs)))
# Prepare only the data guards, without selecting a training recipe or scheduling a job.
launcher = root/'templates/scripts/grpo/run_ppu_qwen06_grpo.sh'
calibrate = root/'templates/scripts/grpo/fixed_svd/q17_calibrate.py'
for src,needle,replacement in [
    (launcher,'    test "$prompts" = 100818',
     f'    test "$prompts" = {len(t)}\n    echo "{sha}  $data/train.parquet" | sha256sum -c -'),
    (calibrate,'    assert len(data) == 100818',
     f"    import hashlib\n    assert len(data) == {len(t)}\n"
     f"    assert hashlib.sha256((root.parent/'train-data/train.parquet').read_bytes()).hexdigest() == '{sha}'")]:
    raw=src.read_text()
    assert raw.count(needle)==1
    dest=out/src.name
    dest.write_text(raw.replace(needle,replacement))
    if dest.suffix=='.py':
        compile(dest.read_text(),str(dest),'exec')
    else:
        subprocess.run(['bash','-n',dest],check=True)
print('OK',len(t),sha)
