"""Single-factor fork after DeepSpeed restores both optimizer groups."""
import json
import os
import pickle
from pathlib import Path
import zipfile

from transformers import TrainerCallback

TARGET = 5e-7


def constant_state(step, rate):
    return dict(base_lrs=[rate, rate], last_epoch=step, verbose=False, _step_count=step+1,
                _get_lr_called_within_step=False, _last_lr=[rate, rate], lr_lambdas=[None, None])


def validate_source(path, step):
    # Compare plain bytes against a known constant schedule. Never unpickle external state.
    with zipfile.ZipFile(path/'scheduler.pt') as z:
        data, = [key for key in z.namelist() if key.endswith('/data.pkl')]
        assert z.read(data) == pickle.dumps(constant_state(step, 1e-6), protocol=2)
    state = json.loads((path/'trainer_state.json').read_text())
    assert state['global_step'] == step and state['max_steps'] == 1000
    assert state['log_history'][-1]['learning_rate'] == 1e-6


class TrialComplete(Exception):
    pass


class VerifyRate(TrainerCallback):
    def __init__(self, trainer, step):
        self.trainer, self.start = trainer, step
        self.rank = trainer.args.process_index
        self.records = Path(trainer.args.output_dir).parent/f'applied-lr-{self.rank}.jsonl'
        self.calls = []
        self.base = trainer.model_wrapped.optimizer.optimizer
        self.groups = list(self.base.param_groups)
        self.base.register_step_pre_hook(self.before_update)

    def before_update(self, opt, args, kwargs):
        for g in opt.param_groups:
            i, = [i for i, group in enumerate(self.groups) if group is g]
            assert g['lr'] == TARGET and g['initial_lr'] == TARGET
            self.calls.append((i,g['lr']))

    def check(self, n):
        assert [g['lr'] for g in self.base.param_groups] == [TARGET]*2
        assert [g['lr'] for g in self.trainer.optimizer.param_groups] == [TARGET]*2
        assert self.trainer.lr_scheduler.state_dict() == constant_state(n,TARGET)

    def on_train_begin(self, args, state, control, **kwargs):
        assert state.global_step == self.start and state.max_steps == 1000
        self.check(self.start)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or 'loss' not in logs:
            return
        n = state.global_step
        self.check(n)
        assert sorted(self.calls) == [(0,TARGET),(1,TARGET)], self.calls
        assert logs['learning_rate'] == TARGET
        record = dict(rank=self.rank,step=n,lr=logs['learning_rate'],applied=self.calls,
                      scheduler=self.trainer.lr_scheduler.get_last_lr(),grad_norm=logs['grad_norm'],
                      reward=logs['reward'],clipped=logs['completions/clipped_ratio'])
        with self.records.open('a') as f:
            print(json.dumps(record, allow_nan=False),file=f)
        if n <= self.start + 3 or n % 100 == 0:
            print('APPLIED_LR_OK', record, flush=True)
        self.calls = []
        if self.start == 200:
            assert n == 201
            raise TrialComplete


def restore(trainer, checkpoint):
    path = Path(checkpoint)
    step = int(os.environ['FORK_FROM'])
    assert step in (200,300) and path.name == f'checkpoint-{step}'
    assert trainer.is_deepspeed_enabled and trainer.args.lr_scheduler_type.value == 'constant'
    assert trainer.args.learning_rate == TARGET
    validate_source(path,step)
    opt = trainer.model_wrapped.optimizer.optimizer
    old = [g['lr'] for g in opt.param_groups]
    assert len(old) == 2 and all(v in (1e-6,TARGET) for v in old)
    assert len(opt.state) > 0
    for group in opt.param_groups:
        group['initial_lr'] = group['lr'] = TARGET
    trainer.lr_scheduler.load_state_dict(constant_state(step,TARGET))
    guard = VerifyRate(trainer,step)
    guard.check(step)
    trainer.add_callback(guard)
    print('HALF_LR_RESTORED', guard.rank, step, type(opt).__name__, old,
          trainer.lr_scheduler.state_dict(), flush=True)
