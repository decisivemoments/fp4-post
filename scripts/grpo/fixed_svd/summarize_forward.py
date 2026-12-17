"""Reduce per-projection errors with equal weight for each projection."""
import csv
import statistics
import sys
from collections import defaultdict

writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['stage','operand','variant','count','median_scale_diff','median_code_diff','median_relative_l2','max_relative_l2'])
groups = defaultdict(list)
with open(sys.argv[1]) as f:
    for row in list(csv.reader(f))[1:]:
        stage, name, operand, mode, *values = row
        groups[stage,operand,mode].append(values)
for key, vals in groups.items():
    assert len(vals) == 196
    med = [statistics.median(map(float,x)) if x[0] else '' for x in zip(*vals)]
    writer.writerow([*key,len(vals),*med,max(float(v[-1]) for v in vals)])
