"""Pick the fastest validated microbatch for each arm with 16 GiB free."""
import json
import re
import sys
from pathlib import Path

from check import check


def choose(root):
    hashes = None
    selected = {}
    for arm, free in [('B', [97247,86218,97250,97250]), ('D',[96688,97247,97247,97247])]:
        candidates = []
        log = (root/arm/'probe.log').read_text()
        assert 'PROBES_DONE' in log
        for m in (8,16,32):
            folder = f'probe-{m}'
            path = root/arm/folder/f'batch-{m}-rollout-64'
            if not (path.parent/'working-size').exists():
                assert re.search('OutOfMemoryError|CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED',
                                 (path/'train.log').read_text(), re.I)
                continue
            result = check(root,arm,folder,m)
            print(json.dumps(result),flush=True)
            if hashes is None:
                hashes = result['hashes']
            assert hashes == result['hashes']
            if min(result['min_free_mib'],min(free)-result['peak_mib']) >= 16*1024:
                candidates.append(result)
        assert candidates, arm
        selected[arm] = min(candidates,key=lambda r:r['seconds'])
    with (root/'selected.json').open('x') as f:
        json.dump(selected, f, indent=2)
    print('SELECTED', {a:r['micro'] for a,r in selected.items()})


if __name__ == '__main__':
    choose(Path(sys.argv[1]))
