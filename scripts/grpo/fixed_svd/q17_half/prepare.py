from pathlib import Path
import shutil

path = Path('code/src/grpo/grpo.py')
text = path.read_text()
start = text.index('    class Resume200(GRPOTrainer):')
end = text.index('    repair_kwargs = {}',start)
text = text[:start] + '''    from half_lr import restore, TrialComplete
    class HalfRate(GRPOTrainer):
        def _load_optimizer_and_scheduler(self, checkpoint):
            restore(self, checkpoint)
    trainer_class = HalfRate
''' + text[end:]
call = '    trainer.train(resume_from_checkpoint=resume_checkpoint)'
assert text.count(call) == 1
path.write_text(text.replace(call, '''    assert type(trainer) is HalfRate
    try:
        trainer.train(resume_from_checkpoint=resume_checkpoint)
    except TrialComplete:
        print("TRIAL_COMPLETE_201",flush=True)
        return'''))
shutil.copy2(Path(__file__).with_name('half_lr.py'),path.with_name('half_lr.py'))
