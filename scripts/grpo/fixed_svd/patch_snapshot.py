"""Apply only to a fresh copy of the 3201a3c code-panel snapshot."""
from pathlib import Path


def change(path, changes):
    p = Path(path)
    s = p.read_text()
    for old, new in changes:
        if s.count(old) != 1:
            raise ValueError(f'Unexpected snapshot: {path} {old}')
        s = s.replace(old, new)
    p.write_text(s)


change('src/Metis/Metis/bitlinear.py', [
    ('if self.native_fixed_amax is not None or (mean_width and not self.is_svd_quant):',
     'if (self.native_fixed_amax is not None or mean_width) and not self.is_svd_quant:'),
    ('low_rank = self.vlinear(x, native_mean=mean, native_shared_input=shared_input,',
     'low_rank = self.vlinear(x, native_mean=mean, native_shared_input=shared_input, native_fixed_amax=self.native_fixed_amax,'),
    ('residual = self.warmup_linear(x, native_mean=mean, native_shared_input=shared_input,',
     'residual = self.warmup_linear(x, native_mean=mean, native_shared_input=shared_input, native_fixed_amax=self.native_fixed_amax,'),
])
change('src/grpo/grpo.py', [
    ('        if fixed_mode:\n            calibration = Path(script_args.metis_native_calibration)',
     '''        if native_moving_svd:
            from fixed_svd import install
            install(model, BitLinear, os.environ["FIXED_SVD_RECIPE"], os.environ["FIXED_SVD_PROFILE"])
        if fixed_mode:
            calibration = Path(script_args.metis_native_calibration)'''),
])
change('scripts/grpo/run_native_small_fast.sh', [
    ('GRPO_TIM_STEPS=0,19', 'GRPO_TIM_STEPS=200,250,300,350,400,449'),
])
