"""Offline cache test (set METIS_NATIVE_FP4_QUANTIZER=te on a CUDA host for Native): python check_snapshot_weight_refresh.py RUN_ROOT [...]"""
import ast
import json
import os
from pathlib import Path
import sys
import torch
import transformers
from transformers.trainer_callback import CallbackHandler, DefaultFlowCallback, TrainerCallback, TrainerControl, TrainerState

torch.set_num_threads(1)
print('torch', torch.__version__, 'transformers', transformers.__version__)
device = os.environ.get('PROBE_DEVICE', 'cuda' if os.environ.get('METIS_NATIVE_FP4_QUANTIZER') == 'te' else 'cpu')
print('device',device)
for path in sys.argv[1:]:
    root = Path(path)
    src = root/'code/src'
    for key in list(sys.modules):
        if key == 'Metis' or key.startswith('Metis.'):
            del sys.modules[key]
    sys.path.insert(0, str(src.resolve()))
    from Metis.Metis.bitlinear import LinearLowbit, LinearLowbitFunction
    from Metis.Metis.quant import Cast2NVFp4e2m1BlockNOSR
    sys.path.pop(0)
    # Load only the two callback definitions, never the training entry point.
    text = (src/'grpo/grpo.py').read_text()
    cb = [node for node in ast.parse(text).body if getattr(node,'name','') in
          ('refresh_metis_weight_versions','_DeepSpeedMetisWeightVersions')]
    scope = dict(torch=torch, TrainerCallback=TrainerCallback)
    exec(compile(ast.Module(cb, type_ignores=[]), str(src/'grpo/grpo.py'), 'exec'), scope)
    assert 'trainer.add_callback(_DeepSpeedMetisWeightVersions())' in text
    runs = sorted(root.glob('**/batch-*/train/script_arguments.json'))
    assert runs
    for f in runs:
        a = json.loads(f.read_text())
        train = json.loads((f.parent/'training_arguments.json').read_text())
        assert a['use_metis'] and train['deepspeed']
        native = a['metis_native_fp4']
        aligned = a.get('metis_aligned_forward',False)
        assert native or a['metis_cache_quantized_weight']
        LinearLowbitFunction.q_forward_weight = Cast2NVFp4e2m1BlockNOSR
        LinearLowbitFunction.enable_nv_recipe = False
        torch.manual_seed(42)
        for width in ([128,64] if a['metis_enable_forward_svd'] else [128]):
            layer = LinearLowbit(128,width,bias=False,device=device,storage_dtype=torch.bfloat16,
                                 compute_dtype=torch.bfloat16)
            layer.cache_quantized_weight = a['metis_cache_quantized_weight']
            handler = CallbackHandler([DefaultFlowCallback,scope['_DeepSpeedMetisWeightVersions']],
                                      layer,None,None,None)
            mean = torch.ones(128,dtype=torch.bfloat16,device=device)
            def read():
                if native:
                    packed, corr = layer._get_packed_fp4_weight(decode=False,fixed_mean=mean,fixed=True)
                    return packed[0].view(torch.uint8), corr
                if aligned:
                    u,_,corr = layer._aligned_weight(layer.weight,mean)
                    return u,corr
                return (layer._get_quantized_weight(layer.weight),)
            def equal(x,y):
                return all(torch.equal(a,b) for a,b in zip(x,y))
            w = layer.weight
            old = read()
            version = w._version
            w.data.neg_()
            assert version == w._version and equal(old,read())
            handler.on_optimizer_step(None,TrainerState(),TrainerControl())
            assert w._version > version
            refreshed = read()
            layer._packed_fp4_weight_cache = layer._quantized_weight_cache = None
            fresh = read()
            assert equal(refreshed,fresh) and all(not torch.equal(x,y) for x,y in zip(old,refreshed))
            print('PASS',root.name,f.relative_to(root).parts[0],width,
                  'packed' if native else 'aligned' if aligned else 'qdq',version,w._version,flush=True)
