"""State validation and optional evaluation break at a complete ZeRO-2 checkpoint."""
import json
import math
import shutil
from hashlib import sha256
from pathlib import Path

import torch
from transformers import TrainerCallback


def verify(path, step):
    state = json.loads((path/'trainer_state.json').read_text())
    assert state['global_step'] == step
    zero = path/f'global_step{step}'
    assert (path/'latest').read_text().strip() == zero.name
    files = [path/'model.safetensors', path/'scheduler.pt', zero/'mp_rank_00_model_states.pt',
             *(zero/f'bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt' for i in range(8)),
             *(path/f'rng_state_{i}.pth' for i in range(8))]
    assert all(p.stat().st_size > 0 for p in files)
    return {str(p.relative_to(path)): p.stat().st_size for p in files}


class Q17State(TrainerCallback):
    def __init__(self, trainer, root, warm):
        self.root = root
        self.paired = root.parent.parent/'q06-pro-import-1215'
        self.warm = warm
        self.pause = False
        self.validated = set()
        self.chat = trainer.chat_template_kwargs
        self.digest = sha256((root/'kall.pt').read_bytes()).hexdigest()
        if warm:
            path = Path(warm)
            self.step = int(path.name.split('-')[-1])
            verify(path, self.step)
            assert (path/'resume-ready.json').exists()
            assert sha256((path/'kall.pt').read_bytes()).hexdigest() == self.digest
        else:
            self.step = 0

    def on_train_begin(self, args, state, control, **kwargs):
        assert state.global_step == self.step and state.max_steps == 1000
        assert args.world_size == 8 and args.num_generations == 8
        assert args.per_device_train_batch_size * args.gradient_accumulation_steps == 64
        assert self.chat['enable_thinking'] is False
        print('Q17_BEGIN', self.step, 'G8 512 sequences per update', self.digest, flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or 'loss' not in logs:
            return
        for k in ('loss', 'grad_norm', 'reward', 'completions/clipped_ratio', 'completions/mean_length'):
            if not math.isfinite(float(logs[k])):
                raise ValueError(f'Nonfinite {k} at {state.global_step}')
        assert 0 < logs['completions/mean_length'] <= 1024 and 0 <= logs['reward'] <= 1
        if state.global_step <= self.step+3:
            self.validated.add(state.global_step)
        if state.global_step <= self.step+3 and state.is_world_process_zero:
            print('Q17_VALID', state.global_step, logs['grad_norm'], logs['reward'], flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step + 4 and len(self.validated) < 3:
            raise RuntimeError("Expected three valid optimizer step logs")
        if state.global_step == 3:
            control.should_save = True
        if state.global_step % 100 == 0 and state.global_step < state.max_steps:
            ready = (not self.warm and state.is_world_process_zero
                     and all((self.paired/'control'/f'{s}.sha256').is_file() for s in (300, 400, 450))
                     and not (self.root/'diagnostics.done').exists())
            flag = torch.tensor(int(ready), device=args.device)
            torch.distributed.broadcast(flag, 0)
            self.pause = bool(flag.item())
            if self.pause:
                control.should_save = True
                control.should_training_stop = True

    def on_save(self, args, state, control, **kwargs):
        torch.distributed.barrier()
        if state.is_world_process_zero:
            step = state.global_step
            path = Path(args.output_dir)/f'checkpoint-{step}'
            files = verify(path, step)
            for name in ['kall.pt', 'inputs.sha256', 'source-commit.txt', 'manifest.json']:
                shutil.copy2(self.root/name, path/name)
            shutil.copy2(path.parent.parent/'command.sh', path/'launch.sh')
            record = dict(step=step, fixed_sha256=self.digest, files=files, pause=self.pause)
            tmp = path/'resume-ready.tmp'
            tmp.write_text(json.dumps(record, indent=2))
            tmp.replace(path/'resume-ready.json')
            print('Q17_READY', step, 'pause', self.pause, flush=True)
            if self.pause:
                (self.root/'pause.path').write_text(str(path.resolve()))
        torch.distributed.barrier()
