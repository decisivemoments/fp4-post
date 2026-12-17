"""Collect compact D450 predictions on a shared Native prefix."""
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from aligned_pair import panel, Aligned, Native


@torch.no_grad()
def run(root, base):
    path = root/'D450.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == '92a349585159a5d01b7bba7d7dcfd8e39ad81cb575499485bd502b3464ece88d'
    inputs = torch.load(path,map_location='cpu',weights_only=True)
    valid, mask, seq = [inputs[k].cuda() for k in ('valid','mask','seq')]
    pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
    target = seq[:,-valid.size(1):][valid]
    modes = [('old',panel.Projection),('rounded',Aligned)]
    if len(sys.argv)>3:
        modes.insert(0,('native', Native))
    for name, cls in modes:
        print(time.strftime('%FT%T'),name,flush=True)
        panel.Projection = cls
        model = panel.load(base,root,'D',450,'native')
        out = model(input_ids=seq[:,:-1], attention_mask=mask, position_ids=pos,
                    logits_to_keep=valid.size(1), use_cache=False)
        lp = out.logits[valid].float().log_softmax(-1)
        assert torch.isfinite(lp).all() and len(lp)==1013
        (root/f'{name}.json').write_text(json.dumps(dict(top=lp.argmax(-1).tolist(),
            lp=lp.gather(1,target[:,None]).flatten().tolist())))
        del model, out, lp
    print(time.strftime('%FT%T'),'done',flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2])
