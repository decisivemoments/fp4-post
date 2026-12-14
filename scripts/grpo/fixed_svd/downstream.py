"""Use a common dense BF16 inference path for the archived W-SVD branches."""
import json
import sys
import time

sys.path.append("/tmp/fp4-evalscope-1.15.1")
import torch
from safetensors.torch import load_file
from convert_bitlinear_to_standard import convert_state_dict
import eval_native_downstream as panel

load_original = panel.load_eval_model
graph = panel.generate_with_cuda_graph
start = time.monotonic()
done = 0


@torch.no_grad()
def load(model_path, checkpoint, mode, calibration):
    assert mode == "bf16" and calibration is None
    assert json.loads((checkpoint/"trainer_state.json").read_text())["global_step"] == 400
    model, tokenizer = load_original(model_path, None, "bf16", None)
    state = load_file(checkpoint/"model.safetensors", device="cuda:0")
    assert sum(k.endswith(".ulinear.weight") for k in state) == 196
    torch.backends.cuda.matmul.allow_tf32 = False
    dense = convert_state_dict(state, target_dtype=torch.bfloat16, verbose=False)
    model.load_state_dict(dense, strict=True)
    assert all(t.dtype == torch.bfloat16 for t in model.parameters())
    print("Strict BF16 load OK", checkpoint, len(dense), flush=True)
    return model.eval(), tokenizer


def timed_graph(model, generate, *args, **kwargs):
    global done
    begin = time.monotonic()
    out = graph(model, generate, *args, **kwargs)
    seq = out.sequences
    inputs = kwargs.get("input_ids", kwargs.get("inputs", args[0] if args else None))
    generated = seq[:, inputs.shape[1]:]
    eos = torch.as_tensor(model.generation_config.eos_token_id, device=seq.device)
    ended = torch.isin(generated, eos).any(1)
    done += len(seq)
    elapsed = time.monotonic() - start
    print(time.strftime("%FT%T"), f"{done}/634 elapsed={elapsed:.1f}s "
          f"batch={len(seq)} batch_s={time.monotonic()-begin:.1f} "
          f"no_eos={int((~ended).sum())} width={generated.shape[1]} "
          f"eta={elapsed*(634-done)/done:.1f}s", flush=True)
    return out


panel.load_eval_model = load
panel.generate_with_cuda_graph = timed_graph
panel.main()
