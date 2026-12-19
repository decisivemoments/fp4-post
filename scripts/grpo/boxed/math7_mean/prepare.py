"""Rebuild the shared Base calibration, verify all values and derive the control command."""
import json
from pathlib import Path
import shlex
import shutil
import torch
from boxed_guard import CAL, check_file, check_reward, validate
from grpo import custom_accuracy_reward
from q17_calibrate import prompts, combine
from qwen_protocol import align_positions

d = Path.cwd()
old = d.parent / 'ppu-math7-base-1218'
base = d.parent / 'ppu-deepmath-boxed-1216'
model = d.parents[3] / 'Qwen2.5-Math-7B'
assert validate(base/'train-data') == 100435
check_file(old/'manifest.json', CAL)
check_file(old/'kall.pt','7919ab1ba42d8412f7a70cc67c638b41bf7c30ef222c4ec1bdc492e5dcfa19f6')
check_reward(custom_accuracy_reward)
kw = dict(attention_mask=torch.tensor([[0,0,1,1],[0,1,1,1]]))
align_positions(torch.nn.Identity(), (), kw)
assert kw['position_ids'].tolist() == [[1,1,0,1],[1,0,1,2]]
cfg = json.loads((model/'config.json').read_text())
assert (cfg['hidden_size'], cfg['num_hidden_layers'], cfg['eos_token_id']) == (3584,28,151643)
cal = d/'cal'
cal.mkdir()
(d/'train-data').symlink_to(base/'train-data')
shutil.copy2(old/'manifest.json',cal/'manifest.json')
prompts(cal, str(model))
for i in range(8):
    name = f'profile-{i}.pt'
    (cal/name).symlink_to(old/'cal'/name)
combine(cal)
a,b = [torch.load(folder/'kall.pt', map_location='cpu', weights_only=True) for folder in (cal,old)]
assert len(a)==112 and a.keys()==b.keys()
for k in a:
    assert len(a[k])==len(b[k])==3 and all(torch.equal(x,y) for x,y in zip(a[k],b[k]))
for name in ('kall.pt','manifest.json'):
    shutil.copy2(old/name,d/name)
for name in ('zero2-fp32-communication.json','configs/grpo/multi_gpu_ds.yaml'):
    shutil.copy2(old/'code'/name,d/'code'/name)
args = shlex.split((old/'batch-64/command.sh').read_text())
assert args == shlex.split((old/'command.sh').read_text())
args = [s.replace(str(old)+'/',str(d)+'/') for s in args]
def get(key):
    return args[args.index('--'+key)+1]
for key,val in dict(model_name_or_path=model, dataset_name=base/'train-data', output_dir=d/'batch-64/train',
                    max_steps=1569, num_processes=8, per_device_train_batch_size=8,
                    gradient_accumulation_steps=8, steps_per_generation=8, num_generations=8,
                    save_steps=10, max_completion_length=1024, metis_aligned_forward='true',
                    metis_aligned_backward='true', metis_enable_forward_svd='true',
                    metis_native_fixed_mode='fixed_all_w_svd_qdq', metis_native_calibration=d/'kall.pt').items():
    assert get(key)==str(val), (key,get(key),val)
args[args.index('--metis_enable_forward_svd')+1]='false'
args[args.index('--metis_native_fixed_mode')+1]='fixed_mean_qdq'
(d/'command.sh').write_text(shlex.join(args)+'\n')
print('MEAN_PREPARED 112 groups matched, 256 prompts, reward and positions OK')
