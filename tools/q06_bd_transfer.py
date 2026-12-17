"""Stream only B/D continuation files over a restricted SSH channel."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

STEPS = (1000, 500, 600, 700, 800, 900)
EVAL = ('model.safetensors', 'config.json', 'generation_config.json', 'trainer_state.json')
CHUNK = 1024 * 1024


def folder(a):
    return Path(a)/'batch-16-rollout-128/train'


def source(root):
    files = {}
    for step in STEPS:
        for full in (False, True):
            for a in 'BD':
                base = root/f'qwen06-{a}-resume450-1000-2026-12-16'
                t = folder(a)
                c = t/f'checkpoint-{step}'
                if not full:
                    paths = [c/n for n in EVAL] + [t/f'activation_stats/step-{step}-rank{i}.pt' for i in range(2)]
                elif step in (500, 1000):
                    paths = sorted(f.relative_to(base) for f in (base/c).rglob('*')
                                   if f.is_file() and f.relative_to(base/c).as_posix() not in EVAL)
                else:
                    continue
                for rel in paths:
                    f = base/rel
                    if not f.is_file() or f.resolve()!=f or not f.stat().st_size:
                        raise ValueError(f)
                    files[str(rel)] = f
    return files


def send():
    root = (Path.home()/'pro/fp4-post/outputs/grpo').resolve()
    files = source(root)
    sizes = {k:v.stat().st_size for k,v in files.items()}
    cmd = os.environ['SSH_ORIGINAL_COMMAND'].split()
    if cmd==['manifest']:
        print(json.dumps(sizes))
        return
    action, start, end, offset = cmd
    start, end, offset = int(start), int(end), int(offset)
    if action!='read' or not 0<=start<end<=len(files) or not 0<=offset<=list(sizes.values())[start]:
        raise ValueError('invalid range')
    out = sys.stdout.buffer
    for name in list(files)[start:end]:
        digest = hashlib.sha256()
        with files[name].open('rb') as fp:
            remain = sizes[name]
            while remain:
                buf = fp.read(min(remain,CHUNK))
                if not buf:
                    raise EOFError(name)
                digest.update(buf)
                if offset<len(buf):
                    out.write(buf[offset:])
                offset = max(0,offset-len(buf))
                remain -= len(buf)
        out.write(digest.digest())
        out.flush()


def log(*args):
    print(time.strftime('%FT%T'),*args,flush=True)


def check(step):
    for a in 'BD':
        p = folder(a)/f'checkpoint-{step}'
        if json.loads((p/'trainer_state.json').read_text())['global_step']!=step:
            raise ValueError(p)
        with (p/'model.safetensors').open('rb') as fp:
            length = int.from_bytes(fp.read(8),'little')
            meta = json.loads(fp.read(length))
            if max(v['data_offsets'][1] for k,v in meta.items() if k!='__metadata__')+length+8!=os.fstat(fp.fileno()).st_size:
                raise ValueError('invalid weight extent')
        if step in (500,1000):
            tag = f'global_step{step}'
            if (p/'latest').read_text().strip()!=tag:
                raise ValueError(tag)
            required = [p/'scheduler.pt',p/tag/'mp_rank_00_model_states.pt']
            for i in range(2):
                required += [p/f'rng_state_{i}.pth',p/tag/f'bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt']
            if not all(t.stat().st_size>0 for t in required):
                raise ValueError('missing resume state')


def receive(key, host, port):
    ssh = ['ssh','-T','-oBatchMode=yes','-oIdentitiesOnly=yes','-oStrictHostKeyChecking=yes',
           '-oUserKnownHostsFile='+str(key/'known_hosts'),'-oConnectTimeout=20',
           '-oServerAliveInterval=20','-oServerAliveCountMax=3','-i',str(key/'pull'),'-p',port,host]
    control = Path('control/bd-1217')
    control.mkdir(exist_ok=True)
    index = control/'sizes.json'
    if not index.exists():
        data = subprocess.check_output(ssh+['manifest'])
        json.loads(data)
        index.write_bytes(data)
    sizes = json.loads(index.read_text())
    total = sum(sizes.values())
    names = list(sizes)
    for f in names:
        if not any(Path(f).is_relative_to(folder(a)) for a in 'BD') or '..' in Path(f).parts:
            raise ValueError(f)
    log('START',len(sizes),total)
    started = last = time.monotonic()
    count = 0
    def stepof(name):
        return next(i for i in STEPS if f'checkpoint-{i}/' in name or f'step-{i}-rank' in name)
    for step in STEPS:
        entries = [name for name in names if stepof(name)==step]
        end = names.index(entries[-1])+1
        dest = Path('control')/f'{step}.sha256'
        if dest.exists():
            continue
        partial = control/f'{step}.pending'
        checks = partial.read_text().splitlines() if partial.exists() else []
        for attempt in range(25):
            if len(checks)==len(entries):
                break
            first = names.index(entries[len(checks)])
            tmp = Path(names[first]+'.part')
            offset = tmp.stat().st_size if tmp.exists() else 0
            try:
                with subprocess.Popen(ssh+[f'read {first} {end} {offset}'],stdout=subprocess.PIPE) as pr:
                    for name in names[first:end]:
                        f = Path(name)
                        f.parent.mkdir(parents=True,exist_ok=True)
                        tmp = Path(name+'.part')
                        if f.exists():
                            raise FileExistsError(f)
                        n = sizes[name]
                        with tmp.open('ab') as out:
                            pos = out.tell()
                            while pos<n:
                                b = pr.stdout.read(min(n-pos,CHUNK))
                                if not b:
                                    raise EOFError(name)
                                out.write(b)
                                count += len(b)
                                pos += len(b)
                                now = time.monotonic()
                                if now-last>30:
                                    log('PROGRESS',step,name,pos,n,'MB/s',round(count/(now-started)/1e6,2))
                                    last = now
                        expected = pr.stdout.read(32)
                        if len(expected)!=32:
                            raise EOFError(name)
                        h = hashlib.sha256()
                        with tmp.open('rb') as src:
                            for block in iter(lambda:src.read(4*CHUNK),b''):
                                h.update(block)
                        if h.digest()!=expected or tmp.stat().st_size!=n:
                            tmp.rename(str(tmp)+'.bad-'+str(time.time_ns()))
                            raise EOFError('retry checksum '+name)
                        tmp.rename(f)
                        checks.append(h.hexdigest()+'  '+name)
                        partial.write_text('\n'.join(checks)+'\n')
                        if n>100_000_000:
                            log('VERIFIED',name,n)
                    if pr.wait()!=0:
                        raise EOFError('ssh')
                break
            except EOFError as e:
                log('retry',attempt,str(e))
                time.sleep(10)
        if len(checks)!=len(entries):
            raise RuntimeError('incomplete')
        check(step)
        partial.rename(dest)
        log('OK',step,len(entries),sum(sizes[f] for f in entries))
    for step in STEPS:
        check(step)
        subprocess.run(['sha256sum','--quiet','-c',f'control/{step}.sha256'],check=True)
        log('RECHECK',step)
    (control/'COMPLETE').write_text(str(total)+'\n')
    (key/'pull').unlink()
    log('DONE',total)


if __name__=='__main__':
    if 'SSH_ORIGINAL_COMMAND' in os.environ:
        send()
    elif len(sys.argv)==4:
        receive(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
