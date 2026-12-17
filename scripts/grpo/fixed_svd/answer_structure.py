"""Locate completed boxed spans relative to the end of thinking in generated text."""
import csv
import json
import statistics
import sys
from pathlib import Path
from tokenizers import Tokenizer


def end_box(s):
    pos=s.rfind(r'\boxed{')
    while pos>=0:
        depth=1
        for j in range(pos+7,len(s)):
            if s[j-1]=='\\':
                continue
            depth+=(s[j]=='{')-(s[j]=='}')
            if not depth:
                return j+1
        pos=s.rfind(r'\boxed{',0,pos)
    return None


def main(root,model):
    tok=Tokenizer.from_file(str(model/'tokenizer.json'))
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['group','n','end_think','box','box_after_think','reward_trunc','reward_trunc_end_think','reward_trunc_box','reward_trunc_box_after_think','median_suffix_tokens_reward_trunc_box'])
    for path in sorted((root/'paired').glob('*.jsonl')):
        rows=[]
        for line in path.open():
            x=json.loads(line)
            ids=x['token_ids']
            text=tok.decode(ids,skip_special_tokens=False)
            before,sep,after=text.partition('</think>')
            box=end_box(text)
            later=end_box(after)
            hit=bool(x['reward'] and not x['terminated'])
            suffix=len(tok.encode(text[box:],add_special_tokens=False).ids) if hit and box else None
            rows.append([bool(sep),bool(box),bool(later),hit,hit and bool(sep),hit and bool(box),hit and bool(later),suffix])
        assert len(rows)==1024
        suffixes=[r[-1] for r in rows if r[-1] is not None]
        writer.writerow([path.stem,len(rows),*[sum(a) for a in list(zip(*rows))[:-1]],statistics.median(suffixes) if suffixes else ''])


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
