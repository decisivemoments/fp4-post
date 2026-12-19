"""Rescore the existing P0 raw logs. Require full-text correctness and either EOS."""
import csv
import json
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv)>1 else '.')
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['template','weights','precision','task','n','hit','hit_and_eos','truncated','final_hit_and_eos'])
reference = {}
count = 0
for folder in sorted((root/'raw').iterdir()):
    if not folder.is_dir():
        continue
    template,weights,precision = folder.name.split('-')
    tasks = {}
    for filename in sorted(folder.glob('*.jsonl')):
        for line in filename.open():
            r = json.loads(line)
            k = (r['uid'],r['generation'])
            task = tasks.setdefault(r['task'],{})
            assert k not in task
            end = r['tokens'][-1] in (151643,151645)
            assert end == (not r['truncated']) == bool(r['im_end'] or r['eot'])
            task[k] = (r['hit'],int(end and r['hit']),r['truncated'],r['ended_final_hit'])
    assert {k:len(v) for k,v in tasks.items()} == dict(deepmath=2048,math_500=500,amc=134)
    for name in ('deepmath','math_500','amc'):
        task = tasks[name]
        assert reference.setdefault(name,set(task)) == set(task)
        writer.writerow([template,weights,precision,name,len(task),*[sum(col) for col in zip(*task.values())]])
        count += len(task)
print('checked',count,file=sys.stderr)
