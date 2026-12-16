"""Build new independent PPU training snapshots. Never modify an old run."""
from pathlib import Path
import json
import sys
import shutil
import hashlib
import subprocess
import ast

base = Path(sys.argv[1]).resolve()
role = sys.argv[2]
rev = sys.argv[3]
original = base.parent/'ppu-32way-direct-and-grpo-2026-12-13'
big = role=='post2'
arm = dict(post1='B-off',test='D-off',post3='D-default',kvcache4='B-default',post2='D-off')[role]
old = original/('q17-nothink-fixed-post2-1215' if big else f'plan2-{role}-{arm}-1216')
size = '1.7' if big else '0.6'
cal = base/f'cal-{size}'
root = base/role
src = root/'code'
scripts = src/'scripts/grpo'
p = scripts/'fixed_svd'
g = src/'src/grpo'
sys.path.insert(0,str(Path('src/grpo').resolve()))
from boxed_guard import validate, check_file, CAL

validate(base/'train-data')
check_file(base/'preflight/calibration.json',CAL)
subprocess.run(['sha256sum','-c','kall.sha256'],cwd=cal,check=True)
assert json.loads((cal/'manifest.json').read_text())['calibration']==json.loads((base/'preflight/calibration.json').read_text())['calibration']
root.mkdir()
shutil.copytree(old/'code',src,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for f in ['manifest.json','kall.pt']:
    shutil.copy2(cal/f,root/f)
shutil.copy2('tools/guard_grpo_checkpoints.py',root)
shutil.copy2('src/grpo/boxed_guard.py',g)
for f in ['launch.sh','switch.py']:
    shutil.copy2(Path(__file__).with_name(f),root)
(root/'source-commit.txt').write_text((old/'source-commit.txt').read_text().rstrip()+'\n'+rev+'\n')
(root/'config.json').write_text(json.dumps(dict(role=role,size=size,arm=arm,old=str(old),mb=16 if big else 64)))
def replace(path,a,b):
    t=path.read_text()
    assert t.count(a)==1,(path,a)
    path.write_text(t.replace(a,b))

if big:
    # Apply the same position and calibration validation as the aligned runs.
    shutil.copy2('scripts/grpo/fixed_svd/align_q06_snapshot.py',p)
    subprocess.run([sys.executable,str(p/'align_q06_snapshot.py'),str(src)],check=True)
    replace(g/'q06_positions.py','Q06_ALIGNED','POSITION_ALIGNED')
    text=(g/'grpo.py').read_text()
    replace(g/'grpo.py',text[text.index('        def relative_positions('):text.index('    trainer = trainer_class(')],'')
    replace(g/'q17_checkpoint.py','state.max_steps == 1000','state.max_steps == 1569')
    replace(g/'q17_checkpoint.py','if state.global_step % 100 == 0 and state.global_step < state.max_steps:', 'if False:  # no mid-run paired evaluation in this experiment')
train=g/'grpo.py'
replace(train,'    model = AutoModelForCausalLM.from_pretrained(','''    from boxed_guard import check_loaded, validate
    validate(script_args.dataset_name)
    check_loaded(dataset[script_args.dataset_train_split], reward_funcs_registry["accuracy_reward"])
    model = AutoModelForCausalLM.from_pretrained(''')
assert 'POSITION_ALIGNED' in (g/'q06_positions.py').read_text()
assert '"accuracy_reward": custom_accuracy_reward' in train.read_text()
for path in (train,g/'boxed_guard.py',p/'ppu_smoke.py',root/'switch.py'):
    ast.parse(path.read_text())
subprocess.run(['bash','-n',str(root/'launch.sh')],check=True)
paths = [x for x in root.rglob('*') if x.is_file() and '__pycache__' not in x.parts]
with (root/'inputs.sha256').open('x') as out:
    for x in sorted(paths):
        print(hashlib.sha256(x.read_bytes()).hexdigest(),x.relative_to(root),sep='  ',file=out)
print(role,arm,'ready',flush=True)
