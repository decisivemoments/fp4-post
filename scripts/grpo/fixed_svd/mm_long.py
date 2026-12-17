"""Length stress from real D450 dW operands. Shuffle 64-token blocks independently."""
import sys
from pathlib import Path
import torch
from mm_check import test


def indices():
    gen = torch.Generator().manual_seed(178)
    return [torch.cat([torch.randperm(15,generator=gen) for _ in range(16)]) for _ in range(2)]


def capture(root,base):
    import grad_trace as gt
    from mm_check import export
    original = gt.Trace.backward

    def save(self,ctx,g):
        out = original(self,ctx,g)
        if self.mode=='native' and self.i==3:
            assert ctx.tag.endswith('27.mlp.up_proj') and len(self.packs)==4
            def expand(pack,idx):
                _,data,scale,_ = pack
                n = len(data)
                assert data.shape[1]==480
                raw = data.reshape(n,15,32).index_select(1,idx.cuda()).reshape(n,-1)
                s = scale.reshape(n,15,4).index_select(1,idx.cuda()).reshape(n,-1)
                return raw.view(torch.float4_e2m1fn_x2),gt.native._swizzle_scales(s,n,15360)
            a,sa = expand(self.packs[-1],indices()[0])
            b,sb = expand(self.packs[-2],indices()[1])
            y = gt.scaled_mm(a,b.T,sa,sb,out_dtype=torch.bfloat16)
            torch.save(y.cpu(),root/'long.pt')
        return out

    gt.Trace.backward = save
    export(root,base)


if __name__=='__main__':
    root = Path(sys.argv[1])
    pro = len(sys.argv)==5
    if pro:
        capture(root,sys.argv[2])
    x,y,_ = torch.load(root/'mm.pt',map_location='cpu',weights_only=True)['up_proj_W_dw']
    ref = torch.load(root/'long.pt',map_location='cpu',weights_only=True)
    def extend(t,idx):
        t = torch.nn.functional.pad(t,(0,56))
        return t.reshape(len(t),15,64).index_select(1,idx).reshape(len(t),-1)
    a,b = [extend(t,i) for t,i in zip((x,y),indices())]
    sub = root/'stress'
    sub.mkdir()
    torch.save({'long_dw':(a,b,ref)},sub/'mm.pt')
    test(sub,'pro' if pro else 'ppu')
