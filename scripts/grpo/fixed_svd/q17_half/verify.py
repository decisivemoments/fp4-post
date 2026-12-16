"""Consolidate first-step evidence from all eight ranks, independently of Trainer."""
import json
from pathlib import Path
import sys
import time


def verify(dest, step):
    target = 5e-7
    config = json.loads((dest/'train/training_arguments.json').read_text())
    assert config['learning_rate'] == target and config['lr_scheduler_type'] == 'constant'
    assert config['resume_from_checkpoint'].endswith(f'/checkpoint-{step-1}')
    assert config['max_steps'] == 1000 and config['save_steps'] == 100
    rows = []
    for rank in range(8):
        row = json.loads((dest/f'applied-lr-{rank}.jsonl').read_text().splitlines()[0])
        if row['step'] != step or row['rank'] != rank:
            raise ValueError(row)
        if (row['lr'] != target or row['scheduler'] != [target,target]
                or sorted(row['applied']) != [[0,target],[1,target]]):
            raise ValueError(row)
        rows.append(row)
    path = dest/f'verified-{step}.json'
    path.with_suffix('.tmp').write_text(json.dumps(rows,indent=2))
    path.with_suffix('.tmp').replace(path)
    print(time.strftime('%FT%T'), 'VERIFIED', step, '8 ranks, two optimizer groups per rank at',target,flush=True)


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    step = int(sys.argv[2])
    if '--wait' in sys.argv:
        print(time.strftime('%FT%T'),'waiting for actual update',step,flush=True)
        for _ in range(2160):
            if all((dest/f'applied-lr-{i}.jsonl').exists() and
                   '\n' in (dest/f'applied-lr-{i}.jsonl').read_text() for i in range(8)):
                break
            if Path('queue.log').exists() and ' exit ' in Path('queue.log').read_text():
                raise RuntimeError('Training wrapper exited before verified update')
            time.sleep(10)
    verify(dest,step)
