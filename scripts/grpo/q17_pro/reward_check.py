"""CPU checks on the actual snapshot reward function and seven training shards."""
import ast
from pathlib import Path

import pyarrow.parquet as pq
from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify

source = Path('src/grpo/grpo.py')
func, = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)
         and n.name == 'custom_accuracy_reward']
exec(compile(ast.Module(body=[func],type_ignores=[]), str(source), 'exec'))
data = Path('outputs/grpo/native-fixed-mean16-2026-12-06/initial/train')
shards = sorted(data.glob('*.parquet'))
assert len(shards) == 7
n = 0
for shard in shards:
    table = pq.read_table(shard,columns=['solution'])
    n += len(table)
    gold = table['solution'][0].as_py()
    assert gold.strip() and isinstance(gold,str)
    print(shard.name, len(table), repr(gold[:60]))
assert n == 72115
examples = [[dict(content=s)] for s in (r'\boxed{42}', r'\boxed{43}', '')]
scores = custom_accuracy_reward(examples, [r'\boxed{42}']*3)
assert scores == [1.,0.,0.]
print('REWARD_OK',scores,n)
