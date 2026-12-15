"""Offline validation and summaries of the matched four-arm activation logs."""
import argparse
import csv
import json
import math
import runpy
from pathlib import Path

import torch


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def records(root, arm, end):
    folder = root/arm/'batch-16-rollout-128/train'
    stats = folder/'activation_stats'
    steps = [json.loads(s) for s in (stats/'steps.jsonl').read_text().splitlines()[:end]]
    assert [r['step'] for r in steps] == list(range(1,end+1))
    profile = load(root/'kall.pt')
    keys = sorted(profile)
    ref = torch.cat([profile[k][0].float() for k in keys])
    dims = [profile[k][0].numel() for k in keys]
    origin = torch.stack([profile[k][2 if arm in 'BD' else 1].float() for k in keys])
    center = ref if arm in 'BD' else torch.zeros_like(ref)
    previous = None
    for row in steps:
        step = row['step']
        ranks = [load(stats/f'step-{step:03d}-rank{rank}.pt') for rank in range(2)]
        r = ranks[0]
        assert r['keys']==keys and len(keys)==112 and r['dims']==dims
        assert row['weight_step']==step-1
        assert sum(int(v['counts'].sum()) for v in ranks)==row['sequences']==256
        assert all((v['counts']%8==0).all() and v['counts'].sum()==128 for v in ranks)
        assert len(set(ranks[0]['prompt_ids']+ranks[1]['prompt_ids']))==row['questions']
        n = int(r['token_counts'].sum())
        assert n==sum(int(v['tokens'].sum()) for v in ranks)==row['prompt_tokens']+row['answer_tokens']
        mu = r['mean']
        sums = torch.cat([v['prompt_sums'] for v in ranks]).double()
        tokens = torch.cat([v['tokens'] for v in ranks]).double()
        torch.testing.assert_close(mu.double(),sums.sum(0)/n,atol=1e-5,rtol=1e-4)
        for v in ranks:
            assert all(torch.isfinite(t).all() for t in v.values() if isinstance(t,torch.Tensor))
        assert (r['energy']>=0).all() and int(r['clipped'].sum())==row['clipped']
        lo,hi = r['low'].float(),r['high'].float()
        assert (lo<=hi).all()
        peak = torch.stack([x.max() for x in torch.maximum((lo-center).abs(),(hi-center).abs()).split(dims)])
        # Weighted within-step dispersion between G8 prompt means, not an iid variance estimate.
        dispersion = ((sums/tokens[:,None]-mu).square().sum(1)*tokens).sum()/n
        result = dict(arm=arm,step=step,weight_step=step-1,prompt_hash=row['prompt_hash'],
            questions=row['questions'],samples=256,tokens=n,answer_tokens=row['answer_tokens'],
            fixed_error_sq=float((mu-ref).square().sum()),
            previous_error_sq='' if previous is None else float((mu-previous).square().sum()),
            prompt_dispersion=float(dispersion),retained=row['retained'],
            amax_ratio_median=float((peak/origin).median()),clip_ppm=1e6*row['clipped']/(n*sum(dims)),
            peak_reserved_mib=max(v[1] for v in row['memory_mib']),elapsed=row['elapsed'])
        assert math.isclose(result['fixed_error_sq'],(1-row['retained'])*float(mu.square().sum()),rel_tol=1e-4)
        yield result
        previous=mu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--end',type=int,default=3)
    parser.add_argument('--csv',type=Path)
    parser.add_argument('--verify-pilot',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    rows=[]
    for arm in 'ABCD':
        results=list(records(args.root,arm,args.end))
        print(arm,results[-1],flush=True)
        rows.extend(results)
        if args.verify_pilot:
            batch=args.root/arm/'batch-16-rollout-128'
            ck=batch/'train/checkpoint-3'
            assert runpy.run_path(str(args.root/'checkpoint-guard.py'))['signature'](ck,3,2)
            h=json.loads((ck/'trainer_state.json').read_text())
            history=[r for r in h['log_history'] if 'loss' in r]
            assert len(history)==3 and h['max_steps']==450
            assert 'PASS first 3 updates' in (batch/'train.log').read_text()
            for r,s in zip(history,results):
                assert r['step']==s['step']
                assert abs(r['completions/mean_length']*256-s['answer_tokens'])<1
            assert history[-1]['num_tokens']==sum(s['tokens'] for s in results[:3])
            print(arm,'pilot checkpoint OK',[(h['step'],h['reward'],h['grad_norm']) for h in history])
    for step in range(1,args.end+1):
        assert len({v['prompt_hash'] for v in rows if v['step']==step})==1,step
    if args.csv:
        with args.csv.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print('PASS',len(rows),'updates, prompts match across arms')


if __name__=='__main__':
    main()
