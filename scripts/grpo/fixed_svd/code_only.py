"""Change only the divisor for FP4 code selection in baseline BF16 QDQ."""
from pathlib import Path
import sys

import torch
import ppu_paired as panel


def code_only(x):
    b = x.reshape(-1, 16)
    raw = b.abs().amax(-1, keepdim=True)/6 + 1e-9
    unit = raw.amax()/448
    scale = (raw/unit).to(torch.float8_e4m3fn).to(b.dtype)*unit
    # FP8 underflow has zero contribution. Guard division and saturate E2M1.
    divisor = torch.where(scale == 0, raw, scale)
    z = (b.abs()/(divisor/2)).clamp_max(12)
    z = (z-(torch.relu(z-4)/2+torch.relu(z-8)/4)).round()
    z = z+(torch.relu(z-4)+torch.relu(z-6)*2)
    return (z*b.sign()/2*scale).reshape_as(x)


if __name__ == '__main__':
    root, base, start, end = sys.argv[1:]
    panel.qdq = code_only
    panel.main(Path(root),base,'D',450,'code',16,start_question=int(start),stop_question=int(end))
