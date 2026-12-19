"""Exercise the aligned PPU centered arms on the actual Qwen weights before launching GRPO."""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from matched_prefix import emulate
from qwen_protocol import DualStopMixin, STOPS, check_tokens, first_completion, align_positions
from boxed_guard import check_reward
from grpo import custom_accuracy_reward, refresh_metis_weight_versions
from Metis.Metis.native_fp4 import condition_fp4_input

from grpo import MetisArgs, replace_model_with_metis, install_centered_qdq
from Metis.Metis.bitlinear import BitLinear
from rollout_cuda_graph import generate_with_cuda_graph


@torch.no_grad()
def check_dual_generation(model):
    # Stop different rows at different lengths, leaving one row at the token cap.
    end, pad = STOPS
    ids = torch.tensor([[pad,7,8],[9,10,11],[12,13,14]],device="cuda")
    plan = [[end,15,16],[17,pad,18],[19,20,21]]
    def force(tokens,scores):
        scores.fill_(-torch.inf)
        for i,tok in enumerate(plan[tokens.size(1)-3]):
            scores[i,tok] = 0
        return scores
    out = model.generate(input_ids=ids,attention_mask=ids.ne(pad).long(),use_cache=True,
                         do_sample=False,max_new_tokens=3,logits_processor=[force],
                         eos_token_id=list(STOPS),pad_token_id=pad)
    assert out[:,3:].tolist()==[[end,pad,pad],[15,pad,pad],[16,18,21]]

    class Batch:
        def _generate_single_turn(self,probs):
            return ids.tolist(),out[:,3:].tolist(),probs,{}
    class Trim(DualStopMixin,Batch):
        pass
    for probs in (None,[[1,2,3]]*3):
        prompts,rows,lp,_ = Trim()._generate_single_turn(probs)
        assert prompts == ids.tolist() and rows == [[end],[15,pad],[16,18,21]]
        assert lp == (None if probs is None else [[1],[1,2],[1,2,3]])
    print("PASS mixed EOS, left pad, logprob lengths, max length",flush=True)


def main(model_path, calibration, mode="svd"):
    assert mode in ("svd","mean-only")
    split = mode=="svd"
    torch.manual_seed(42)
    print("Loading original weights", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    args = MetisArgs(enable_forward_svd=split, forward_svd_rank=64,
                     enable_activation_svd=False, enable_backward_svd=False, cache_quantized_weight=True, te_backward_sr=True)
    model = replace_model_with_metis(model, args).to(device="cuda", dtype=torch.bfloat16)
    install_centered_qdq(model, Path(calibration), split=split, aligned_backward=True, aligned_forward=True)
    layers = [m for m in model.modules() if isinstance(m, BitLinear)]
    layer = layers[0]
    mu, peak = layer.qdq_center, layer.qdq_peak
    x = (torch.randn(2, 16, mu.numel(), device="cuda") * 0.05 * peak).bfloat16() + mu
    check_reward(custom_accuracy_reward)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if not split:
        from Metis.Metis.bitlinear import operand
        assert tokenizer.eos_token_id == 151643 and len(layers)==196
        assert all(not m.is_svd_quant and m.vlinear is None and m.ulinear is None for m in layers)
        with torch.no_grad():
            down = model.model.layers[0].mlp.down_proj
            for m in (layer, down):
                width = m.qdq_center.numel()
                data = torch.randn(33554432//width+17,width,device="cuda",dtype=torch.bfloat16)
                ref = operand(condition_fp4_input(data-m.qdq_center,m.qdq_peak),False)[0][:-1]
                assert torch.equal(ref,m._quantize_shared_activation(data,None,None))
                print("CHUNK_EQUAL",data.shape,flush=True)
            del data,ref
            torch.cuda.reset_peak_memory_stats()
            out = down(torch.randn(64,1280,18944,dtype=torch.bfloat16,device="cuda"))
            assert torch.isfinite(out).all()
            print("LONG_DOWN_OK",out.shape,torch.cuda.max_memory_allocated(),flush=True)
            del out
    else:
        check_tokens(tokenizer)
        for stop in STOPS:
            assert first_completion([7,stop,9]) == [7,stop]
        prompt = tokenizer.apply_chat_template([dict(role="user",content="2+2?")],
                enable_thinking=False, tokenize=False, add_generation_prompt=True)
        assert prompt.endswith("<think>\n\n</think>\n\n")
    x[0, 0, :2] = mu[:2] + peak * torch.tensor([2., -2.], device="cuda")
    x.requires_grad_()

    @torch.no_grad()
    def reference():
        data = condition_fp4_input((x-mu).flatten(0,1),peak)
        a,g,_ = emulate(data,None)
        def mul(linear):
            b,h,d = emulate(linear.weight,"sa")
            main = ((a[:-1] @ b.T).float()*(g*h)).bfloat16()
            return (main.float()+d @ mu.float()).bfloat16().view(2,16,-1)
        main = mul(layer.warmup_linear)
        if not split:
            bias = layer.warmup_linear.bias
            return main if bias is None else main+bias
        return main+layer.ulinear(layer.s*mul(layer.vlinear))

    expected = reference()
    with torch.no_grad():
        assert torch.equal(layer(x),expected)
    actual = layer(x)
    assert torch.equal(actual,expected)
    actual.float().square().mean().backward()
    assert x.grad.isfinite().all() and x.grad[0,0,:2].count_nonzero()==0 and x.grad.norm()>0
    with torch.no_grad():
        weight = layer.warmup_linear.weight
        saved = weight.clone()
        weight.mul_(0.5)
        refresh_metis_weight_versions(model)
        assert torch.equal(layer(x),reference()) and not torch.equal(layer(x),expected)
        weight.copy_(saved)
        refresh_metis_weight_versions(model)
        assert torch.equal(layer(x),expected)
    model.zero_grad(set_to_none=True)
    print("PASS matched sa, backward, clipping, cache refresh, reward and stops",flush=True)

    ids = torch.randint(10, 10000, (2, 16), device="cuda")
    mask = torch.ones_like(ids)
    mask[0,:7] = 0
    expected_pos = (mask.cumsum(-1)-1).masked_fill(mask.eq(0),1)
    model.eval()
    if split:
        check_dual_generation(model)
    model.register_forward_pre_hook(align_positions,with_kwargs=True)
    observed = []
    def record(module,args,kwargs):
        observed.append(kwargs["position_ids"].clone())
    handle = model.register_forward_pre_hook(record,with_kwargs=True)
    model.eval()
    stats = {"replays": 0}
    with torch.no_grad():
        out = generate_with_cuda_graph(
            model, model.generate, input_ids=ids, attention_mask=mask,
            graph_stats=stats, eos_token_id=list(STOPS) if split else 151643, do_sample=False, min_new_tokens=5, max_new_tokens=5, use_cache=True,
        )
    assert stats["replays"] >= 4 and out.shape == (2, 21)
    print("PASS graph", stats, flush=True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loss = model(input_ids=ids, attention_mask=mask, labels=ids, use_cache=False).loss
    handle.remove()
    assert len(observed)==6 and torch.equal(observed[0],expected_pos) and torch.equal(observed[-1],expected_pos)
    for i,pos in enumerate(observed[1:-1],1):
        assert torch.equal(pos,expected_pos[:,-1:]+i)
    print("PASS prefill, decode, train positions",flush=True)
    assert torch.isfinite(loss)
    loss.backward()
    names = ("s", "ulinear.weight", "vlinear.weight") if split else ()
    for name in (*names,"warmup_linear.weight"):
        norms = torch.stack([m.get_parameter(name).grad.float().norm() for m in layers])
        assert torch.isfinite(norms).all() and norms.min() > 0, name
        print("PASS", name, len(norms), norms.min().item(), norms.max().item(), flush=True)
    print("SMOKE_OK", loss.item(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
