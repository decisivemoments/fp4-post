"""Observe each loss forward once, never rollout or checkpoint recomputation."""
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import TrainerCallback


class ActivationRecorder(TrainerCallback):
    def __init__(self, trainer):
        a = trainer.args
        assert (a.world_size,a.per_device_train_batch_size,a.gradient_accumulation_steps,
                a.generation_batch_size,a.num_generations,a.steps_per_generation,
                a.num_iterations,a.max_steps)==(2,16,8,256,8,8,1,450)
        assert not a.mask_truncated_completions and not a.use_liger_kernel
        self.root = Path(a.output_dir)/'activation_stats'
        self.root.mkdir(exist_ok=True, parents=True)
        self.rank = a.process_index
        self.profile = torch.load(os.environ['ALL_PROFILE'],map_location='cpu',weights_only=True)
        self.keys = sorted(self.profile)
        self.enabled = False
        self.last = None
        self.start = time.monotonic()
        self.reset()
        for name in self.keys:
            layer = trainer.model.get_submodule(name)
            layer.register_forward_pre_hook(self.hook(name))
        original = trainer.compute_loss

        def observe(model, inputs, *args, **kwargs):
            prompt = inputs['prompt_ids']
            pm,cm = inputs['prompt_mask'],inputs['completion_mask']
            self.mask = torch.cat((pm,cm),1).bool()
            self.lengths.append(torch.stack((pm.sum(1),cm.sum(1)),1))
            self.prompts.extend(hashlib.sha256(bytestr.numpy().tobytes()).hexdigest()
                                for bytestr in prompt.detach().cpu())
            self.enabled = True
            try:
                return original(model,inputs,*args,**kwargs)
            finally:
                self.enabled = False
        trainer.compute_loss = observe

    def reset(self):
        self.rows = {k:[] for k in self.keys}
        self.totals = {}
        self.lengths = []
        self.prompts = []

    def hook(self,name):
        @torch.no_grad()
        def collect(layer,args):
            if not self.enabled:
                return
            x = args[0].detach()
            assert x.shape[:2] == self.mask.shape
            z = x.masked_fill(~self.mask[...,None],0)
            self.rows[name].append(z.sum(1,dtype=torch.float32))
            live = x[self.mask]
            lo,hi = live.aminmax(dim=0)
            energy = live.float().square().sum()
            if layer.native_fixed_mean is not None:
                live = live-layer.native_fixed_mean
            clipped = (live.abs()>layer.native_fixed_amax).sum()
            if name in self.totals:
                low,high,sq,n = self.totals[name]
                lo,hi = torch.minimum(lo,low),torch.maximum(hi,high)
                energy += sq
                clipped += n
            self.totals[name] = lo,hi,energy,clipped
        return collect

    @torch.no_grad()
    def on_step_end(self,args,state,control,**kwargs):
        step = state.global_step
        assert len(self.prompts)==128 and all(len(v)==8 for v in self.rows.values())
        sizes = torch.cat(self.lengths)
        lengths = sizes.sum(1)
        assert lengths.numel()==128 and lengths.min()>0
        totals = sizes.sum(0)
        dist.all_reduce(totals)
        count = totals.sum()
        low,high,sq,clips = zip(*(self.totals[k] for k in self.keys))
        low,high = torch.cat(low),torch.cat(high)
        sums = torch.cat([torch.cat(v).sum(0) for v in self.rows.values()])
        extra = torch.stack((torch.stack(sq),torch.stack(clips).float()))
        for t,op in [(low,dist.ReduceOp.MIN),(high,dist.ReduceOp.MAX),
                     (sums,dist.ReduceOp.SUM),(extra,dist.ReduceOp.SUM)]:
            dist.all_reduce(t,op)
        assert torch.isfinite(sums).all() and torch.isfinite(extra).all()
        prompts = [None,None]
        dist.all_gather_object(prompts,self.prompts)
        groups = Counter(prompts[0]+prompts[1])
        assert sum(groups.values())==256 and all(n%8==0 for n in groups.values())
        # Each rank holds complete G8 groups. Keep per-channel within-rank
        # sums by question so later analyses can weight prompts independently.
        ids = sorted(set(self.prompts))
        assignment = torch.tensor([[float(p==q) for p in self.prompts] for q in ids],device=sums.device)
        assert (assignment.sum(1)%8==0).all()
        seq = torch.cat([torch.cat(v) for v in self.rows.values()],1)
        by_prompt = assignment @ seq
        seq_norm = (seq/lengths[:,None]).square().sum(0)
        payload = dict(prompt_ids=ids,counts=assignment.sum(1).cpu(),
                       tokens=(assignment @ lengths.float()).cpu(),
                       prompt_sums=by_prompt.cpu(),sequence_mean_squares=seq_norm.cpu())
        if not self.rank:
            mu = (sums/count).cpu()
            lo,hi = low.cpu(),high.cpu()
            ref = torch.cat([self.profile[k][0].float() for k in self.keys])
            payload.update(keys=self.keys,dims=[self.profile[k][0].numel() for k in self.keys],
                           mean=mu,low=lo,high=hi,energy=extra[0].cpu(),clipped=extra[1].cpu(),
                           token_counts=totals.cpu())
            metrics = dict(step=step,weight_step=step-1,questions=len(groups),sequences=256,
                prompt_tokens=int(totals[0]),answer_tokens=int(totals[1]),clipped=int(extra[1].sum()),
                mean_drift=float((mu-ref).norm()/ref.norm()),
                change=float((mu-self.last).norm()/self.last.norm()) if self.last is not None else None,
                retained=float(1-(mu-ref).square().sum()/mu.square().sum()),
                prompt_hash=hashlib.sha256(''.join(sorted(groups.elements())).encode()).hexdigest())
            self.last = mu
        path = self.root/f'step-{step:03d}-rank{self.rank}.pt'
        torch.save(payload,path.with_suffix('.partial'))
        path.with_suffix('.partial').replace(path)
        mem = torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),
                            torch.cuda.mem_get_info()[0]],device=sums.device)
        both = [torch.empty_like(mem) for _ in range(2)]
        dist.all_gather(both,mem)
        if not self.rank:
            elapsed = time.monotonic()-self.start
            metrics.update(memory_mib=(torch.stack(both)//2**20).tolist(),
                           elapsed=elapsed,eta=(450-step)*elapsed/step)
            with (self.root/'steps.jsonl').open('a') as f:
                f.write(json.dumps(metrics,allow_nan=False)+'\n')
            print(time.strftime('%FT%T'),'observed',metrics,flush=True)
        self.reset()
        if step==3:
            control.should_save=True
        return control

    def on_log(self,args,state,control,logs=None,**kwargs):
        if not logs or 'loss' not in logs:
            return
        for key in ('loss','grad_norm','reward','learning_rate','completions/mean_length'):
            if not math.isfinite(float(logs[key])):
                raise RuntimeError(f'nonfinite {key}')
        if state.global_step==3:
            assert len([r for r in state.log_history if 'loss' in r])==3
            assert any(r['grad_norm']>0 for r in state.log_history if 'loss' in r)
            if not self.rank:
                print(time.strftime('%FT%T'),'PASS first 3 updates; continuing to 450',flush=True)
