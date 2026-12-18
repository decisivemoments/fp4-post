"""Post-hoc diagnostic on default thinking: score only the text after the first closing tag."""
import csv
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from grpo import custom_accuracy_reward

tok = AutoTokenizer.from_pretrained('/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B',local_files_only=True)
gold = pq.read_table('data/train-00003-of-00010.parquet',columns=['solution'])['solution']
out = csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['panel','n','closed','nonempty','final_hit','ended_final_hit','ended_final_hit_with_open'])
for file in sorted(Path('paired').glob('*-native.jsonl')):
    counts = []
    for line in file.open():
        row = json.loads(line)
        text = tok.decode(row['token_ids'],skip_special_tokens=True)
        before,sep,final = text.partition('</think>')
        hit = bool(final.strip()) and bool(custom_accuracy_reward(
            [[dict(role='assistant',content=final)]],[gold[row['prompt_id']].as_py()])[0])
        ended = hit and row['terminated']
        counts.append([bool(sep),bool(final.strip()),hit,ended,ended and '<think>' in before])
    assert len(counts)==1024
    out.writerow([file.stem,len(counts),*map(sum,zip(*counts))])
    sys.stdout.flush()
