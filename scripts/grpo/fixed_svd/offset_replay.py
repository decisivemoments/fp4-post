"""D450 teacher forcing: on PPU substitute only the fixed Pro offset vectors."""
import csv
from hashlib import sha256
from pathlib import Path
import sys
import time
import torch
from matched_prefix import Matched, panel, Native, emulate


def digest(x):
    return sha256(x.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.no_grad()
def run(root,base,pro):
    path = root/'D450.pt'
    assert sha256(path.read_bytes()).hexdigest()=='92a349585159a5d01b7bba7d7dcfd8e39ad81cb575499485bd502b3464ece88d'
    inp = torch.load(path,weights_only=True,map_location='cpu')
    valid,mask,seq = [inp[k].cuda() for k in ('valid','mask','seq')]
    pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
    target = seq[:,-valid.size(1):][valid]
    panel.Projection = Native if pro else Matched
    model = panel.load(base,root,'D',450,'native')
    data = {} if pro else torch.load(root/'offsets.pt',weights_only=True,map_location='cpu')
    branches = {}
    print(time.strftime('%FT%T'),'loaded',flush=True)
    for name,m in model.named_modules():
        if not isinstance(m,panel.Projection):
            continue
        for label,attr,weight in [('W','rpack',m.weight),('V','vpack',m.v)]:
            key = name+'.'+label
            pack = getattr(m,attr)
            if pro:
                data[key] = (pack[-1].cpu(),digest(emulate(weight,'sa')[-1]),digest(m.center))
            else:
                saved,dh,ch = data[key]
                assert ch==digest(m.center)
                branches[key] = (m,attr,pack,saved.cuda(),dh==digest(emulate(weight,'sa')[-1]))

    def predict():
        lp = model(input_ids=seq[:,:-1],attention_mask=mask,position_ids=pos,
                   logits_to_keep=valid.size(1),use_cache=False).logits[valid].float().log_softmax(-1)
        assert torch.isfinite(lp).all()
        return lp.argmax(-1),lp.gather(1,target[:,None]).flatten()

    if pro:
        assert len(data)==392
        data['ref'] = tuple(t.cpu() for t in predict())
        torch.save(data,root/'offsets.pt')
        print('saved',sha256((root/'offsets.pt').read_bytes()).hexdigest(),flush=True)
        return
    assert len(branches)==392
    ref,lp = [v.cuda() for v in data['ref']]
    with (root/'offset-diffs.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['branch','equal_decoded','n','changed','err2','ref2','max_abs'])
        for name,(_,_,p,v,eq) in branches.items():
            delta = (v-p[-1]).abs()
            w.writerow([name,int(eq),v.numel(),int((delta!=0).sum()),float(delta.square().sum()),
                        float(v.square().sum()),float(delta.max())])
    with (root/'offset-replay.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['mode','tokens','top1_match','mean_abs_logp_gap','top1_changes_vs_local','improved','worsened'])
        for mode in ['local','W','V','first','all','restore']:
            for k,(m,attr,pack,v,_) in branches.items():
                use = mode=='all' or mode==k[-1] or (mode=='first' and '.layers.0.' in k)
                setattr(m,attr,(*pack[:-1],v) if use else pack)
            top,actual = predict()
            if mode=='local':
                before,initial = top,actual
            if mode=='restore':
                assert torch.equal(top,before) and torch.equal(actual,initial)
            w.writerow([mode,len(ref),float((top==ref).float().mean()),float((actual-lp).abs().mean()),
                        int((top!=before).sum()),int(((before!=ref)&(top==ref)).sum()),
                        int(((before==ref)&(top!=ref)).sum())])
            print(time.strftime('%FT%T'),mode,flush=True)
            f.flush()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],len(sys.argv)==5)
