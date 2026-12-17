"""Replay real W/V upstream gradients through the training modules on either device."""
import csv
import sys
from pathlib import Path
import torch
from grad_match import Native, Real, WgradInputCache, score, panel, condition_fp4_input
from grpo import MetisArgs
from Metis.Metis import native_fp4 as native, aligned_backward as sim
from Metis.Metis.bitlinear import BitLinear, LinearLowbit
from offset_replay import digest


def reference(x, m, mu, peak, grads, tape):
    a = condition_fp4_input((x.detach()-mu).flatten(0, 1), peak)
    shared = (a[:-1], native.pack_fp4_operand(a), WgradInputCache())
    def branch(w, p):
        return Real.apply(x, w.requires_grad_(), None, mu, False, shared, p[0], False, peak, p[1])
    outputs = branch(m.v, m.vpack), branch(m.weight, m.rpack)
    pack = native.pack_fp4_operand
    def record(t, *, stochastic=False, decode=False):
        if not stochastic or tape is None:
            return pack(t, stochastic=stochastic, decode=decode)
        data, scales, g, d = pack(t, stochastic=True, decode=True)
        z = d[:len(t), :t.shape[1]]
        tape.append(((z/g).bfloat16().cpu(), g.cpu(), z.cpu() if decode else None))
        return (data, scales, g, d) if decode else (data, scales, g)
    native.pack_fp4_operand = record
    try:
        return torch.autograd.grad(outputs, (x, m.weight, m.v), grads)
    finally:
        native.pack_fp4_operand = pack


def replay(x, m, mu, peak, grads, aligned, tape=None):
    args = MetisArgs(enable_activation_svd=False, enable_backward_svd=False, te_backward_sr=aligned)
    dtype = x.dtype
    out, width = m.weight.shape
    layer = BitLinear(width, out, args=args, bias=False, dtype=dtype)
    layer.is_svd_quant = True
    layer.qdq_center, layer.qdq_peak = mu, peak
    layer.aligned_backward = aligned
    outputs = []
    def branch(w):
        b = LinearLowbit(width, len(w), bias=False, args=args, storage_dtype=dtype, compute_dtype=dtype)
        b.weight = torch.nn.Parameter(w)
        b.register_forward_hook(lambda mod, inp, y: outputs.append(y))
        return b
    layer.warmup_linear, layer.vlinear = branch(m.weight), branch(m.v)
    layer.s = torch.nn.Parameter(m.s)
    layer.ulinear = torch.nn.Linear(64, out, bias=False, device=x.device, dtype=dtype)
    layer.ulinear.weight = torch.nn.Parameter(m.u)
    y = layer(x)
    orig = sim.operand
    def playback(t, stochastic, decode=False):
        if not stochastic:
            return orig(t, False)
        u, g, d = tape.pop(0)
        assert u.shape == t.shape and decode == (d is not None)
        return u.cuda(), g.cuda(), None if d is None else d.cuda()
    if tape is not None:
        sim.operand = playback
    try:
        result = torch.autograd.grad(outputs, (x, layer.warmup_linear.weight, layer.vlinear.weight), grads)
        assert not tape
        return y.detach(), result
    finally:
        sim.operand = orig


def run(root, base, pro):
    device = 'pro' if pro else 'ppu'
    def read(name):
        return torch.load(root/name, map_location='cpu', weights_only=True)
    fixtures, profile = read('fixtures.pt'), read('kall.pt')
    refs = {} if pro else read('reference.pt')
    if pro:
        panel.Projection = Native
    model = panel.load(base, root, 'D', 450, 'native' if pro else 'bf16')
    with (root/'layer.csv').open('w') as fp:
        writer = csv.writer(fp, lineterminator='\n')
        writer.writerow(['device','layer','path','seed','grad','cos','norm_ratio','rel_l2','ref_norm','norm'])
        for suffix in ['self_attn.o_proj','mlp.down_proj']:
            key = suffix.split('.')[-1]
            name = 'model.layers.14.' + suffix
            m = model.get_submodule(name)
            mu, _, peak = profile[name]
            mu, peak = mu.bfloat16().cuda(), peak.bfloat16().reshape(()).cuda()
            raw, gw = fixtures[key+'_W']
            raw2, gv = fixtures[key+'_V']
            assert torch.equal(raw, raw2)
            x = raw.cuda()[None].requires_grad_()
            grads = gv.cuda()[None], gw.cuda()[None]
            hashes = [digest(t) for t in (m.weight, m.v, mu, peak.reshape(1))]
            if pro:
                torch.manual_seed(42)
                tape = []
                ref = reference(x, m, mu, peak, grads, tape)
                assert len(tape) == 5
                refs[key] = hashes, [t.cpu() for t in ref], tape
            hashes2, tensors, tape = refs[key]
            assert hashes == hashes2
            ref = [t.cuda() for t in tensors]
            for mode in (['native'] if pro else []) + ['old','aligned','shared_sr']:
                for seed in ([42] if mode=='shared_sr' else range(43,51)):
                    torch.manual_seed(seed)
                    if mode == 'native':
                        result = reference(x, m, mu, peak, grads, None)
                    else:
                        y, result = replay(x, m, mu, peak, grads, mode!='old',
                                           tape.copy() if mode=='shared_sr' else None)
                        if mode == 'old':
                            original = y
                        assert torch.equal(y, original)
                    for label, a, b in zip(['dX','dW','dV'], ref, result):
                        writer.writerow([device,key,mode,seed,label,*score([a],[b])])
                print(key,mode,flush=True)
                fp.flush()
    if pro:
        torch.save(refs, root/'reference.pt')


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2], len(sys.argv)==5)
