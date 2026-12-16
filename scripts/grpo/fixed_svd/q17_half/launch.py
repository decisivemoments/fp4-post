"""Derive the fork from the actual post2 launch, checking the permitted differences."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from q17_checkpoint import verify
from half_lr import validate_source

root = Path.cwd()
src = root.parent/'q17-nothink-fixed-post2-1215'
step = int(sys.argv[1])
assert step in (200,300)
ck = src/f'batch-16/train/checkpoint-{step}'
dest = root/('trial' if step == 200 else 'batch-16')
dest.mkdir()
ready = json.loads((ck/'resume-ready.json').read_text())
assert ready['step'] == step and ready['files'] == verify(ck,step)
assert ready['fixed_sha256'] == hashlib.sha256((root/'kall.pt').read_bytes()).hexdigest()
assert (ck/'kall.pt').read_bytes() == (root/'kall.pt').read_bytes()
assert (ck/'inputs.sha256').read_bytes() == (root/'inputs.sha256').read_bytes()
validate_source(ck,step)
line = (src/'batch-16/resume-checkpoint-200-1797388404.command.sh').read_text()
env,*cmd = shlex.split(line)
assert env == 'Q17_ROOT='+str(src)
cmd = [arg.replace(str(src/'resume-81b2a2e'),str(root/'code')) for arg in cmd]
def set_arg(name, old, new):
    assert cmd.count(name)==1
    i=cmd.index(name)+1
    assert cmd[i]==str(old), (name,cmd[i],old)
    cmd[i]=str(new)
set_arg('--output_dir',src/'batch-16/train',dest/'train')
set_arg('--metis_native_calibration',src/'kall.pt',root/'kall.pt')
set_arg('--resume_from_checkpoint',src/'batch-16/train/checkpoint-200',ck)
set_arg('--learning_rate','1e-6','5e-7')
for k,v in [('lr_scheduler_type','constant'),('max_steps',1000),('save_steps',100),
            ('per_device_train_batch_size',16),('gradient_accumulation_steps',4)]:
    set_arg('--'+k,v,v)
launch = dest/'command.sh'
os.environ.update(Q17_ROOT=str(root), Q17_LAUNCH=str(launch), FORK_FROM=str(step))
launch.write_text(' '.join(k+'='+shlex.quote(os.environ[k]) for k in ('Q17_ROOT','Q17_LAUNCH','FORK_FROM'))
                  +' '+shlex.join(cmd)+'\n')
with (dest/'train.log').open('x') as f:
    subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
