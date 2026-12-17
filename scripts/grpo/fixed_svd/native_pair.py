"""CUDA paired generation on the same checkpoints as the PPU-style QDQ."""
from pathlib import Path
import sys
import torch
import ppu_paired as panel
from Metis.Metis.native_fp4 import pack_fp4_operand, fp4_linear, condition_fp4_input


class Native(panel.Projection):
    def __init__(self,state,name,split,calibration):
        # Load BF16 master weights and pack each branch once with TE.
        super().__init__(state,name,split,None)
        self.center,self.peak=calibration
        def pack(w):
            data,scales,global_scale,decoded=pack_fp4_operand(w,decode=True)
            return (data,scales,global_scale),decoded[:w.shape[0],:w.shape[1]] @ self.center.float()
        self.rpack=pack(self.weight)
        if split:
            self.vpack=pack(self.v)

    def forward(self,x):
        residual=(x.bfloat16()-self.center).flatten(0,-2)
        anchored=condition_fp4_input(residual,self.peak)
        packed=pack_fp4_operand(anchored)
        def mul(w,p):
            return fp4_linear(anchored[:-1],w,None,x.shape[:-1],packed_input=packed,
                              packed_weight=p[0],fixed_correction=p[1])
        y=mul(self.weight,self.rpack)
        if self.split:
            y=y+((mul(self.v,self.vpack)*self.s) @ self.u.T)
        return y


if __name__=='__main__':
    root,base,arm,step,mode=sys.argv[1:]
    if mode=='native':
        panel.Projection=Native
    panel.main(Path(root),base,arm,int(step),mode,16)
