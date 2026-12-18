"""Try a full update on eight cards, discarding all probe state before production."""
import ast
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

root = Path.cwd()
args = shlex.split(Path('command.sh').read_text())


def get(key):
    return int(args[args.index('--'+key)+1])


for mb in (8, 4, 2, 1):
    probe = root / f'probe-{mb}'
    probe.mkdir()
    for key, value in [('per_device_train_batch_size', mb), ('gradient_accumulation_steps', 64//mb),
                       ('steps_per_generation', 64//mb)]:
        args[args.index('--'+key)+1] = str(value)
    assert get('max_steps') == 1569 and get('num_generations') == 8 and get('max_completion_length') == 1024
    assert get('num_processes') * mb * get('gradient_accumulation_steps') == 512
    assert get('steps_per_generation') == get('gradient_accumulation_steps')
    test = args.copy()
    test[test.index('--output_dir')+1] = str(probe/'train')
    (probe/'command.sh').write_text(shlex.join(test)+'\n')
    print(time.strftime('%FT%T'), 'probe', mb, 'accumulation', 64//mb, flush=True)
    assert 'No running processes found' in subprocess.check_output(['ppu-smi'], text=True)
    with (probe/'run.log').open('w') as log:
        rc = subprocess.call(test, cwd=sys.argv[1], env=dict(os.environ, MATH7_BATCH_PROBE='1'),
                             stdout=log, stderr=subprocess.STDOUT)
    text = (probe/'run.log').read_text()
    if rc:
        if not re.search('out of memory|OutOfMemoryError', text, re.I):
            raise RuntimeError(f'Check {probe}/run.log')
    else:
        data = [list(map(int, (probe/f'train/peak-{i}').read_text().split())) for i in range(8)]
        metrics = [ast.literal_eval(m) for m in re.findall(r"{'loss': [^{}\n]+}", text) if 'grad_norm' in m]
        assert metrics and all(math.isfinite(metrics[-1][k]) for k in ('loss', 'grad_norm', 'reward'))
        assert 'POSITION_ALIGNED' in text and 'NONTHINK_PROMPT_OK' in text
        print('max allocated/reserved GiB', *[round(max(row[j] for row in data)/2**30, 2) for j in (0, 1)])
        if all(0 < used <= reserved <= total and total-used >= 10*2**30 for used, reserved, total in data):
            print(time.strftime('%FT%T'), 'selected', mb, 'accumulation', 64//mb, flush=True)
            Path('command.sh').write_text(shlex.join(args)+'\n')
            break
    print(time.strftime('%FT%T'), 'insufficient memory', mb, flush=True)
    time.sleep(10)
else:
    raise RuntimeError('No safe batch size')
