import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from grpo import MetisArgs, replace_model_with_metis
from Metis.Metis.bitlinear import BitLinear
from rollout_cuda_graph import generate_with_cuda_graph

name = "outputs/assets/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
model = replace_model_with_metis(model, MetisArgs(native_fp4=True, enable_forward_svd=True, forward_svd_rank=64,
                                                 enable_activation_svd=False, enable_backward_svd=False)).eval()
for layer in model.modules():
    if isinstance(layer, BitLinear):
        layer.native_moving_mean_width = 64

tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True, padding_side="left")
inputs = tokenizer(["Find the value of 7 x 8.", "Solve for x if 3x + 7 = 22."],
                   padding=True, return_tensors="pt").to("cuda")
kwargs = dict(**inputs, do_sample=False, max_new_tokens=8, min_new_tokens=8,
              use_cache=True, return_dict_in_generate=True, output_logits=True,
              pad_token_id=tokenizer.pad_token_id)

def set_phase(phase):
    BitLinear.rollout_mean_phase = phase

with torch.no_grad():
    def eager_hook(module, args, kwargs):
        set_phase("decode" if kwargs["input_ids"].shape[-1] == 1 else "prefill")
    hook = model.register_forward_pre_hook(eager_hook, with_kwargs=True)
    eager = model.generate(**kwargs)
    hook.remove()
    set_phase(None)
    stats = {"replays": 0}
    graph = generate_with_cuda_graph(model, model.generate, **kwargs, set_mean_phase=set_phase, graph_stats=stats)
    torch.testing.assert_close(graph.sequences, eager.sequences, atol=0, rtol=0)
    for t, (left, right) in enumerate(zip(graph.logits, eager.logits, strict=True)):
        print("step", t, "max_delta", float((left-right).abs().max()), flush=True)
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert stats["replays"] == 7, stats
    print("GRAPH_PARITY_OK", stats, flush=True)

model.train()
output = model(**inputs, use_cache=False, logits_to_keep=1)
loss = output.logits.float().logsumexp(-1).mean() - output.logits[..., 23].float().mean()
loss.backward()
layer = next(layer for layer in model.modules() if isinstance(layer, BitLinear))
for branch in (layer.vlinear, layer.warmup_linear, layer.ulinear):
    grad = branch.weight.grad
    assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0
print("SVD_G4_GRAD_OK", float(loss.detach()), flush=True)
