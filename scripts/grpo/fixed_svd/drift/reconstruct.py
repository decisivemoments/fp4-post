"""Compare local activation reconstruction on exactly the same BF16 inputs."""
import json
import torch
from Metis.Metis.native_fp4 import condition_fp4_input, pack_fp4_operand


def measure(root,job,teacher,test,old,fresh,keys,hidden):
    values = {}
    def capture(layer,args):
        k = layer.drift_name
        x = args[0][valid]
        energy = x.float().square().sum()
        for w in old:
            for source,profile in [('static',old),('refresh',fresh)]:
                mu,_,peak = profile[w][k]
                packed = pack_fp4_operand(condition_fp4_input(x-mu,peak),decode=True)
                y = packed[3][:len(x),:x.shape[1]] + mu.float()
                metrics = torch.stack([(y-x.float()).square().sum(),energy]).double()
                idx = (w,source,k)
                values[idx] = values.get(idx,0)+metrics
    handles = []
    for name in keys:
        layer = teacher.get_submodule(name)
        layer.drift_name=name
        handles.append(layer.register_forward_pre_hook(capture))
    for ids,mask,_ in test:
        valid = mask.bool()
        hidden(teacher,ids,mask)
    for h in handles:
        h.remove()
    result = [dict(job=job,width=w,source=s,layer=k,sse=v[0].item(),energy=v[1].item())
              for (w,s,k),v in values.items()]
    assert len(result)==672
    (root/f'{job}-local.json').write_text(json.dumps(result,allow_nan=False))
