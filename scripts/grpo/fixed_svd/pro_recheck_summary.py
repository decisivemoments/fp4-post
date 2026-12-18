"""Verify all six Pro weight sets and summarize the matched diagnostic panel."""
import csv
from pathlib import Path
from statistics import mean
import sys

from free_summary import metrics, read

writer = csv.writer(sys.stdout)
writer.writerow(['step', 'arm', 'mode', 'samples', *metrics, 'terminated_hit', 'hits_per_million_tokens'])
for step, arms in [(450, 'ABCD'), (1000, 'BD')]:
    for arm in arms:
        for mode in ('bf16', 'native', 'rounded'):
            _, rows = read(Path.cwd(), mode, arm, step)
            values = [mean(map(fn, rows)) for fn in metrics.values()]
            ended = mean(x['reward'] * x['terminated'] for x in rows)
            efficiency = 1e6 * sum(x['reward'] for x in rows) / sum(x['length'] for x in rows)
            writer.writerow([step, arm, mode, len(rows), *values, ended, efficiency])
