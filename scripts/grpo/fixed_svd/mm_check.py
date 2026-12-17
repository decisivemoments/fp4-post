"""Replay real pre-global-scale products against Pro Native and CPU FP64."""
import csv
import hashlib
import sys
from pathlib import Path
import torch


def export(root, base):
    import grad_trace as gt
    gm = gt.gm
    saved = {}

    class Capture(gt.Trace):
        def sim_mm(self,left,right,mean=None):
            tag,_,_,_,_,products = self.ref[self.i-1]
            op = 'dx' if mean is None else 'dw'
            if self.mode=='reset_dx' and (self.i-1,op) in [(0,'dx'),(2,'dx'),(2,'dw'),(6,'dx')]:
                a,b = left[0],right[0]
                ref = products[int(mean is not None)][:len(a),:len(b)]
                key = tag.split('.')[-1]+'_'+op
                saved[key] = tuple(t.contiguous().cpu() for t in (a,b,ref))
            return super().sim_mm(left,right,mean)

        def finish(self):
            super().finish()
            if self.mode=='reset_dx':
                assert len(saved)==4
                torch.save(saved,root/'mm.pt')
                raise Done

    class Done(Exception):
        pass

    with (root/'trace.csv').open('w') as f:
        trace = Capture(f)
        gm.Replay.backward = staticmethod(trace.backward)
        gm.sim.multiply = trace.sim_mm
        try:
            gm.run(root,base,trace)
        except Done:
            return
        raise RuntimeError('Missing capture')


def test(root,device):
    path = root/'mm.pt'
    print(device,torch.__version__,torch.cuda.get_device_name(),hashlib.sha256(path.read_bytes()).hexdigest())
    data = torch.load(path,map_location='cpu',weights_only=True)
    backend = torch.backends.cuda.matmul
    flag = 'allow_bf16_reduced_precision_reduction'
    old = getattr(backend,flag,None)
    print('default reduction',old)
    if hasattr(backend,'allow_tf32'):
        backend.allow_tf32 = False
    with (root/'mm.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('device case m n k mode total vs_native rel_l2 vs_default vs_fp32 native_vs_fp64 vs_fp64'.split())
        for key,(x,y,ref) in data.items():
            a,b = x.cuda(),y.cuda()
            # One rounding to BF16 after FP64 summation of the exact BF16 inputs.
            exact = (x.double() @ y.double().T).bfloat16()
            default = a @ b.T
            fp = (a.float() @ b.float().T).bfloat16()
            out = {'default':default,'fp32':fp}
            if old is not None:
                try:
                    for val in (False,True):
                        setattr(backend,flag,val)
                        print(key,flag,getattr(backend,flag))
                        out['strict' if not val else 'allow'] = a @ b.T
                except (RuntimeError,AttributeError,NotImplementedError) as e:
                    print('unsupported',e)
                finally:
                    setattr(backend,flag,old)
            # Shorten K without changing the rounding point of the final product.
            for block in (64,256,1024):
                z = torch.zeros_like(fp,dtype=torch.float32)
                for i in range(0,a.size(1),block):
                    z.add_(a[:,i:i+block].float() @ b[:,i:i+block].float().T)
                out['split'+str(block)] = z.bfloat16()
            for mode,v in out.items():
                z = v.cpu()
                assert z.isfinite().all()
                err = (z.float()-ref.float()).norm()/ref.float().norm()
                w.writerow([device,key,len(x),len(y),x.size(1),mode,z.numel(),
                            (z!=ref).sum().item(),err.item(),(v!=default).sum().item(),
                            (v!=fp).sum().item(),(ref!=exact).sum().item(),(z!=exact).sum().item()])
            print(key,'done',flush=True)
            f.flush()


if __name__=='__main__':
    root = Path(sys.argv[1])
    pro = len(sys.argv)==5
    if pro:
        export(root,sys.argv[2])
    test(root,'pro' if pro else 'ppu')
