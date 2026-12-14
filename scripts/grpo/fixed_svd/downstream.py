"""EvalScope adapter for the two archived native W-SVD branches."""
import os
import sys
import time

sys.path.append("/tmp/fp4-evalscope-1.15.1")
import eval_native_downstream as panel
from fixed_svd import install
from qwen06_step0_panel import BitLinear, phase

load_original = panel.load_eval_model
graph = panel.generate_with_cuda_graph
recipe = os.environ["FIXED_SVD_RECIPE"]
start = time.monotonic()
done = 0


def load(model_path, checkpoint, mode, calibration):
    assert mode == "fixed_svd_" + recipe
    model, tokenizer = load_original(model_path, checkpoint, "moving_mean_64_w_svd", None)
    install(model, BitLinear, recipe, calibration)
    return model, tokenizer


def timed_graph(model, generate, *args, **kwargs):
    global done
    begin = time.monotonic()
    tokens = graph(model, generate, *args, set_mean_phase=phase, **kwargs)
    done += len(tokens)
    elapsed = time.monotonic() - start
    print(time.strftime("%FT%T"), recipe, f"{done}/634 elapsed={elapsed:.1f}s "
          f"batch={len(tokens)} batch_s={time.monotonic()-begin:.1f} "
          f"eta={elapsed*(634-done)/done:.1f}s", flush=True)
    return tokens


panel.load_eval_model = load
panel.generate_with_cuda_graph = timed_graph
panel.main(choices=("fixed_svd_" + recipe,))
