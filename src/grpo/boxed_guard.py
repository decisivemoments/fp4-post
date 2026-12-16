"""Fail closed for the pinned DeepMath GRPO split, even under python -O."""
import hashlib
import json
from pathlib import Path
import sys

ROWS = 100435
DATA = 'b335ed131d84906786b75e4cec83b00c3b436221841616845921cef50936082e'
META = '5822ff1e8ea2969ace10e636432da579190c7c9b5e1160ac3866c103226f490e'
CAL = '9a6d412fd8696700cdaac380692a0b027991b83b6831d5c398788789e3aa25bd'


def check_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Wrong DeepMath version or file changed: {path}')


def validate(folder):
    folder = Path(folder)
    if {p.name for p in folder.iterdir() if not p.name.startswith('.')} != {'train.parquet','manifest.json'}:
        raise ValueError(f'Unexpected DeepMath training directory: {folder}')
    check_file(folder/'manifest.json', META)
    check_file(folder/'train.parquet', DATA)
    m = json.loads((folder/'manifest.json').read_text())
    if (m['train_prompts'],m['format'],m['train_sha256']) != (ROWS,'pro-boxed-v1',DATA):
        raise ValueError('Unexpected training data metadata')
    return ROWS


def check_reward(reward):
    def wrap(x):
        return r'$\boxed{'+x+'}$'
    pairs = [('Yes','Yes'),('Yes','No'),('False','False'),('False','True'),
             (r'2\sqrt{2}',r'2\sqrt{2}'),(r'2\sqrt{2}','2'),(r'12\pi','12'),('3','4')]
    predicted = [[dict(role='assistant',content=wrap(y))] for _,y in pairs]
    actual = reward(completions=predicted,solution=[wrap(x) for x,_ in pairs])
    if actual != [1,0,1,0,1,0,0,0]:
        raise ValueError(f'DeepMath reward sanity check failed: {actual}')


def check_loaded(dataset, reward):
    if len(dataset) != ROWS:
        raise ValueError('Wrong number of DeepMath rows')
    check_reward(reward)
    print('BOXED_REWARD_OK',ROWS,DATA,flush=True)


if __name__ == '__main__':
    print(validate(sys.argv[1]))
