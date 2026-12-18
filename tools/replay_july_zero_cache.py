"""Pipe --emit output into Python on a torch host. Run only with trusted Git revisions."""
import subprocess
import sys
from pathlib import Path

if __name__ == '__main__' and '--emit' in sys.argv:
    source = {}
    for rev in ['5f0d846', 'b483af1', '053f31b', '0aced10']:
        source[rev] = {name: subprocess.check_output(
            ['git', 'show', f'{rev}:src/Metis/Metis/{name}.py'], text=True)
            for name in ('quant', 'bitlinear')}
    print('source =', repr(source))
    print(Path(__file__).read_text().split('# Begin probe\n', 1)[1])
    sys.exit()

# Begin probe
import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import torch

torch.set_num_threads(1)
print('torch', torch.__version__)
try:
    from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
    from importlib.metadata import version
    print('DeepSpeed', version('deepspeed'))
    update = DeepSpeedZeroOptimizer._update_model_bit16_weights
except ImportError:
    print('DeepSpeed unavailable, emulating parameter storage reassignment')
    def update(group, i):
        group.bit16_groups[i][0].data = group.bit16_groups_flat[i].view_as(group.bit16_groups[i][0])


@torch.no_grad()
def probe(mod, arm):
    torch.manual_seed(42)
    fn = mod.LinearLowbitFunction
    fn.enable_nv_recipe = arm == 'Hadamard'
    fn.hadamard_backend = 'torch_gemm'
    fn.compute_dtype = torch.bfloat16
    fn.q_forward_weight = mod.quant_func['nvfp4e2m1bnosr']
    args = SimpleNamespace(device='cpu', cache_quantized_weight=True)
    # Construct the post-split topology directly; historical split() requires CUDA.
    layer = mod.BitLinear.__new__(mod.BitLinear)
    torch.nn.Module.__init__(layer)
    layer.mean_cache, layer.layer_name = {}, 'probe'
    layer.is_svd_quant = arm.startswith('Full')
    layer.args = args
    args.forward_svd_rank = 64
    mod.BitLinear.rollout_merge_active = False
    fn.q_forward_input = fn.q_forward_weight
    fn.enable_activation_svd = False
    def low(width):
        return mod.LinearLowbit(128, width, bias=False, args=args,
                                storage_dtype=torch.bfloat16, compute_dtype=torch.bfloat16)
    layer.warmup_linear = low(128)
    if layer.is_svd_quant:
        layer.vlinear = low(64)
        layer.s = torch.nn.Parameter(torch.ones(64, dtype=torch.bfloat16))
        layer.ulinear = torch.nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)
    target = layer.vlinear if arm == 'Full-V' else layer.warmup_linear
    p = target.weight
    flat = p.detach().clone().flatten()
    group = SimpleNamespace(bit16_groups_flat=[flat], round_robin_bit16_meta=[[p]],
                            round_robin_bit16_groups=[[p]], bit16_groups=[[p]],
                            round_robin_bit16_indices=[[0]], unflatten=torch._utils._unflatten_dense_tensors)
    update(group, 0)
    x = torch.randn(2, 4, 128).bfloat16()
    def forward():
        return layer(x)
    before = forward()
    initial = p.clone()
    v = p._version
    flat.data.copy_(-flat.float())
    update(group, 0)
    cached = forward()
    assert not torch.equal(p, initial) and p._version == v
    assert torch.equal(cached, before)
    target.cache_quantized_weight = False
    fresh = forward()
    assert not torch.equal(fresh, cached)
    target.cache_quantized_weight = True
    torch.autograd.graph.increment_version(p)
    assert torch.equal(forward(), fresh)
    if layer.is_svd_quant:
        # Leave W and V cached. Demonstrate that the other factors are still live.
        layer.ulinear.weight.data.neg_()
        changed = forward()
        assert not torch.equal(changed, fresh)
        layer.s.data.zero_()
        assert not torch.equal(changed, forward())
    print(rev, arm, 'unchanged version, stale output, refresh matches uncached')


if 'source' not in globals():
    raise SystemExit('Use python3 tools/replay_july_zero_cache.py --emit | python3')
with TemporaryDirectory() as tmp:
    sys.path.insert(0, tmp)
    for rev, files in source.items():
        pkg = Path(tmp) / ('rev_' + rev)
        pkg.mkdir()
        (pkg / '__init__.py').touch()
        for name, contents in files.items():
            (pkg / (name + '.py')).write_text(contents)
        mod = importlib.import_module(pkg.name + '.bitlinear')
        for arm in ['Direct', 'Full-W', 'Full-V'] + (['Hadamard'] if rev in ('053f31b','0aced10') else []):
            probe(mod, arm)
