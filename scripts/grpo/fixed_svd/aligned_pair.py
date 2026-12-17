"""Diagnostic only. Compare fixed-prefix distributions, holding attention and weights fixed."""
import csv
import json
import sys
import time
from pathlib import Path

import torch
from native_pair import Native, panel, condition_fp4_input
from qwen_protocol import STOPS, check_tokens, first_completion


def rounded(x):
    b = x.float().reshape(-1, 16)
    raw = b.abs().amax(-1, keepdim=True)/6
    unit = (raw.amax()/448).clamp_min(1e-30)
    scale = (raw/unit).to(torch.float8_e4m3fn).float()*unit
    z = (b.abs()/(scale.clamp_min(1e-30)/2)).clamp_max(12)
    z = (z-(torch.relu(z-4)/2+torch.relu(z-8)/4)).round()
    z = (z+(torch.relu(z-4)+torch.relu(z-6)*2))*b.sign()/2
    return (z*scale).view_as(x)


class Aligned(panel.Projection):
    def __init__(self, state, name, split, calibration):
        super().__init__(state, name, split, None)
        self.center, self.peak = calibration
        self.weight = rounded(self.weight)
        self.bias = self.weight @ self.center.float()
        if split:
            self.v = rounded(self.v)
            self.vbias = self.v @ self.center.float()

    def forward(self, x):
        a = condition_fp4_input((x.bfloat16()-self.center).flatten(0,-2),self.peak)
        left = rounded(a)[:-1].reshape_as(x)

        def mul(w, bias):
            return ((left @ w.T).bfloat16().float()+bias).bfloat16()

        y = mul(self.weight, self.bias)
        if self.split:
            y += (mul(self.v, self.vbias)*self.s) @ self.u.T
        return y


@torch.no_grad()
def run(root, base, arm, step):
    tok = panel.AutoTokenizer.from_pretrained(base, padding_side='left', local_files_only=True)
    check_tokens(tok)
    ids = json.loads((root/'manifest.json').read_text())['panel'][:16]
    data = panel.pq.read_table(root/'data/train-00003-of-00010.parquet',columns=['prompt'])
    inputs = tok.apply_chat_template([data['prompt'][i].as_py() for i in ids], tokenize=True,
        return_dict=True, return_tensors='pt', padding=True, enable_thinking=False,
        add_generation_prompt=True).to('cuda')
    assert all(t.endswith('<think>\n\n</think>\n\n') for t in tok.batch_decode(inputs.input_ids))
    results = []
    for name, cls in [('native',Native),('old',panel.Projection),('rounded',Aligned)]:
        print(time.strftime('%FT%T'),arm,step,name,flush=True)
        panel.Projection = cls
        model = panel.load(base, root, arm, step, 'native')
        if name == 'native':
            seq = model.generate(**inputs, max_new_tokens=64, do_sample=False,
                                 eos_token_id=list(STOPS), pad_token_id=STOPS[1])
            target = seq[:,inputs.input_ids.size(1):]
            lengths = [len(first_completion(row)) for row in target.tolist()]
            valid = torch.arange(target.size(1), device='cuda')[None,:] < target.new_tensor(lengths)[:,None]
            mask = torch.cat([inputs.attention_mask,valid],1)[:,:-1]
            pos = (mask.cumsum(-1)-1).masked_fill(mask==0,1)
            torch.save(dict(seq=seq.cpu(),mask=mask.cpu(),valid=valid.cpu(),ids=ids), root/f'{arm}{step}.pt')
        out = model(input_ids=seq[:,:-1], attention_mask=mask, position_ids=pos, use_cache=False,
                    logits_to_keep=target.size(1),output_hidden_states=True)
        lp = out.logits[valid].float().log_softmax(-1)
        states = [h[:,-target.size(1):][valid].float() for h in out.hidden_states]
        del model, out
        if name == 'native':
            ref, hidden = lp, states
            continue
        err = [float((x-y).norm()/y.norm()) for x,y in zip(states,hidden)]
        top = (ref.argmax(-1)==lp.argmax(-1)).float().mean()
        kl = (ref.exp()*(ref-lp)).sum(-1).mean()
        gap = (ref-lp).gather(1,target[valid][:,None]).abs().mean()
        results.append([arm,step,name,len(lp),float(kl),float(top),float(gap),*err])
        print(results[-1][:7],flush=True)
    with (root/f'{arm}{step}-logits.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['arm','step','mode','tokens','kl','top1_match','mean_abs_logp_gap',
                    *[f'h{i}' for i in range(len(hidden))]])
        w.writerows(results)


if __name__ == '__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))
