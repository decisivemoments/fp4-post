"""Sample once from test D at 100 using exactly the stored 1.7B question IDs."""
import sys
import os
from pathlib import Path
import panel
from grad import load
from score import prepare

if __name__=='__main__':
    assert os.environ['MATCHED']=='1'
    if sys.argv[1]=='score':
        prepare('0.6')
    else:
        panel.base=Path(os.environ['WORK'])/'Qwen3-0.6B'
        panel.load=lambda step: load('0.6','cuda').eval()
        panel.generate(int(sys.argv[1]))
