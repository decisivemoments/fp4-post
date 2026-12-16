"""Stop exactly the previous launcher for this instance, retaining its latest full save."""
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from guard_grpo_checkpoints import signature

cfg = json.loads(Path('config.json').read_text())
role = cfg['role']
assert os.environ['TMUX'] and socket.gethostname().startswith(role+'--')
old = Path(cfg['old'])
out = old/f"batch-{cfg['mb']}/train"
script = old/('resume-81b2a2e' if role=='post2' else 'code')/'src/grpo/grpo.py'


def matches():
    pids=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=p.read_bytes().decode(errors='replace').split('\0')
        except OSError:
            continue
        if 'accelerate.commands.launch' in args and str(script) in args and '--output_dir' in args and args[args.index('--output_dir')+1]==str(out):
            pids.append(int(p.parent.name))
    return pids


pid, = matches()
for attempt in range(30):
    step = max(int(p.name.split('-')[-1]) for p in out.glob('checkpoint-[0-9]*') if p.is_dir())
    ck = out/f'checkpoint-{step}'
    sig = signature(ck,step,8)
    if sig and step>=100:
        time.sleep(2)
        if signature(ck,step,8)==sig:
            break
    time.sleep(5)
else:
    raise RuntimeError('No stable complete checkpoint')
assert matches()==[pid]
print(time.strftime('%FT%T'),role,pid,ck,flush=True)
if sys.argv[1]=='switch':
    os.kill(pid,signal.SIGTERM)
    for _ in range(90):
        if not matches():
            print(time.strftime('%FT%T'),'previous launcher exited',flush=True)
            break
        time.sleep(2)
    else:
        raise RuntimeError('Previous launcher is still active')
