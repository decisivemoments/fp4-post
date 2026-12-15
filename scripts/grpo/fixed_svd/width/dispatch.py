"""Release jobs only after both original sessions for their GPU pair have exited."""
import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
widths = ('0','16','32','64','all')
gpus = {6:'amax', 7:'amax', 1:'mean64', 2:'mean64'}
pending = [(w,t) for t in ['deep0','deep64','deep128','deep192','math_500','amc'] for w in widths]
if (root/'step0').exists():
    assert (root/'calibrated').exists() and not (root/'checkpoint-200').exists()
    gpus = {int(i):'step0' for i in os.environ['WIDTH_GPUS'].split(',')}
    arms = ['bf16'] + [b+'_k'+w for w in widths for b in ('svd','direct')]
    tasks = [f'{t}{i}' for t in ('plain','deep') for i in range(0,256,64)]
    # Exercise all three loaders first, then schedule long jobs before the short tail.
    tasks.insert(1, 'math_500')
    pending = [(a,t) for t in tasks+['amc'] for a in arms]
    if (root/'budget1024').exists():
        pending = [(f'{step}-{arm}', task)
                   for step, choices in [(0, arms), (200, arms[1:]), (450, ['svd_k0','svd_k64'])]
                   for task in ('math_500','amc') for arm in choices]
        assert len(set(pending)) == 46
active, failed = {}, []
begin = time.monotonic()


def log(*args):
    print(time.strftime('%FT%T'), f'elapsed={time.monotonic()-begin:.0f}s', *args, flush=True)


def available():
    sessions = sp.check_output(['tmux','list-sessions','-F','#{session_name}'], text=True).splitlines()
    info = sp.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'], text=True)
    mem = dict(tuple(map(int,row.split(','))) for row in info.splitlines())
    return [i for i,a in gpus.items() if i not in active and mem[i]<1000 and
            all(f'fixed450-{a}-{s}' not in sessions for s in ('train','heldout'))]


def launch(gpu, job, attempt):
    w,task = job
    path = root/f'k{w}-{task}'/f'try{attempt}'
    if path.exists():
        path = path.with_name(f'try{attempt}-{time.time_ns()}')
    path.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable,'-u',str(root/'measure.py'),str(root)]
    cmd += ['calibrate'] if task=='calibrate' else [w,task,str(path),str(64 if attempt==1 else 32)]
    with (path/'run.log').open('a') as handle:
        p = sp.Popen(cmd, env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=handle,stderr=sp.STDOUT)
    active[gpu] = (p,job,attempt,path)
    log('start',gpu,job,attempt,p.pid)


cal = ('shared','calibrate')
jobs = [(cal,1)] if not (root/'calibrated').exists() else []
jobs += [(j,1) for j in pending if not (root/f'k{j[0]}-{j[1]}'/'done').exists()]
log('queued',len(jobs),'devices',gpus)
last = -100
while jobs or active:
    for gpu,(proc,job,n,path) in list(active.items()):
        code = proc.poll()
        if code is None:
            continue
        del active[gpu]
        log('exit',gpu,job,code)
        if code==0:
            (path.parent/'done').write_text(path.name)
            if job==cal:
                (root/'calibrated').touch()
        elif n==1:
            jobs.insert(0,(job,2))
        elif job==cal:
            raise RuntimeError('Calibration failed twice')
        else:
            failed.append(job)
    try:
        free = available()
    except (sp.CalledProcessError,ValueError,KeyError) as exc:
        log('retry device check',exc)
        time.sleep(30)
        continue
    for gpu in free:
        if not jobs or (jobs[0][0]!=cal and not (root/'calibrated').exists()):
            break
        launch(gpu,*jobs.pop(0))
    if time.monotonic()-last>=90:
        last=time.monotonic()
        log('waiting',len(jobs),'running',list(active),'failed',failed)
    if jobs or active:
        time.sleep(15)
log('finished',failed)
(root/'finished.json').write_text(json.dumps(dict(failed=failed)))
if failed:
    sys.exit(1)
