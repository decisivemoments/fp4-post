"""Adapt a private copy of ad68e2f's actual Pro factorial training snapshot."""
from pathlib import Path


def patch(name, pairs):
    path = Path(name)
    text = path.read_text()
    for old, new in pairs:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path.write_text(text)


patch('src/grpo/observe.py', [
    ('a = trainer.args', '''a = trainer.args
        m = int(os.environ["GRPO_BATCH_SIZE"])
        assert m in (4,8,16,32)
        self.parts = 64//m
        assert any(type(cb).__name__ == "_DeepSpeedMetisWeightVersions" for cb in trainer.callback_handler.callbacks)'''),
    ('(2,16,8,256,8,8,1,450)', '(4,m,self.parts,256,8,self.parts,1,int(os.environ["GRPO_MAX_STEPS"]))'),
    ('==128 and all(len(v)==8', '==64 and all(len(v)==self.parts'),
    ('numel()==128', 'numel()==64'),
    ('[None,None]', '[None]*4'), ('prompts[0]+prompts[1]', 'sum(prompts,[])'),
    ('range(2)', 'range(4)'), ('450-step', 'args.max_steps-step'),
    ('if step==3:', 'if step==3 and args.max_steps>3:'),
    ('continuing to 450', 'verified'),
    ('    def reset(self):', '''    def on_step_begin(self,args,state,control,**kwargs):
        torch.cuda.synchronize()
        self.begin = time.monotonic()

    def reset(self):'''),
    ('metrics.update(memory_mib=', 'metrics.update(step_seconds=time.monotonic()-self.begin, memory_mib='),
])
patch('src/grpo/grpo.py', [
    ('torch.autograd.graph.increment_version(parameter)', '''old_version = parameter._version
                torch.autograd.graph.increment_version(parameter)
                assert parameter._version > old_version
        if state.global_step < 3:
            print("VERSION_BUMP", state.global_step, flush=True)'''),
    ('return generate_with_cuda_graph(', '''import time as timer
                    start = timer.monotonic()
                    result = generate_with_cuda_graph('''),
    ('                return original_generate(*generate_args', '''                    if trainer.state.global_step < 3:
                        torch.cuda.synchronize()
                        print("GENERATION_SECONDS", timer.monotonic()-start, flush=True)
                    return result
                return original_generate(*generate_args'''),
    ('    # Log training complete', '''    if training_args.max_steps == 3:
        return
    # Log training complete'''),
])
patch('scripts/grpo/run_native_fixed_study.sh', [
    ('save_strategy=steps', 'save_strategy=steps\nif [[ $max_steps == 3 ]]; then save_strategy=no; fi'),
])
patch('scripts/grpo/run_native_small_fast.sh', [
    ('399,449 GRPO_SEED', '399,449,499,549,599,649,699,749,799,849,899,949,999 GRPO_SEED'),
])
patch('src/grpo/observe.py', [
    ('        original = trainer.compute_loss', '''        def check_positions(module, args, kwargs):
            if self.enabled and trainer.state.global_step < 3:
                mask = self.mask
                expected = (mask.long().cumsum(-1)-1).masked_fill(~mask, 1)
                assert torch.equal(kwargs["position_ids"], expected)
                self.checked += 1
        trainer.model.model.register_forward_pre_hook(check_positions, with_kwargs=True)
        original = trainer.compute_loss'''),
    ('        self.prompts = []', '''        self.checked = 0
        self.prompts = []'''),
    ('        sizes = torch.cat', '''        if step <= 3:
            assert self.checked == self.parts
            print(f"POSITION_OK rank={self.rank} step={step} batches={self.checked}", flush=True)
        sizes = torch.cat'''),
])
patch('src/grpo/grpo.py', [
    ('    if script_args.print_args:', '''    training_args.chat_template_kwargs = {"enable_thinking": False}
    if script_args.print_args:'''),
    ('        was_gradient_checkpointing =', r'''        prompts = kwargs["input_ids"]
        assert prompts.shape[0] == 64
        suffix = trainer.processing_class.batch_decode(prompts[:, -10:])
        assert all(s.endswith("<think>\n\n</think>\n\n") for s in suffix)
        if trainer.state.global_step < 3:
            print(f"NONTHINKING_OK rank={training_args.process_index} step={trainer.state.global_step} rows=64", flush=True)
        was_gradient_checkpointing ='''),
])
