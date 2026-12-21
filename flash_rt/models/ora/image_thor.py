"""Ora camera preprocessing on Jetson AGX Thor: each camera's frame -> its vision-tower patches in one kernel
(frt_hy_camera_patches, csrc/hybrid_sm110/camera_patches.cu), the values of image_rtx.CameraPrep.run (bitwise:
tests/test_ora_thor_image.py), which runs as ~10 PyTorch kernels per camera. Reads and writes CameraPrep's buffers."""
from __future__ import annotations

import torch

from flash_rt.models.ora.image_rtx import CameraPrep


class CameraPatchesThor:
    def __init__(self, prep: CameraPrep):
        self.prep = prep
        i32 = lambda t: t.to(torch.int32).contiguous() if t is not None else None
        self.cams = []
        o = 0
        for c, n in zip(prep.cams, prep.rows):
            hw = c.w != c.W
            hh = c.h != c.H
            self.cams.append(dict(
                H=c.H, W=c.W, h=c.h, w=c.w, o=o,
                ix_w=i32(c.ix_w) if hw else None, wt_w=i32(c.wt_w) if hw else None, tw=c.ix_w.shape[1], pw=c.pw,
                ix_h=i32(c.ix_h) if hh else None, wt_h=i32(c.wt_h) if hh else None, th=c.ix_h.shape[1], ph=c.ph))
            o += n

    def run(self) -> torch.Tensor:
        from flash_rt.hardware.blackwell import hybrid_sm120 as hy
        p = self.prep
        s = torch.cuda.current_stream().cuda_stream
        cols = p.patches.shape[1]
        ptr = lambda t: t.data_ptr() if t is not None else None
        for c, f in zip(self.cams, p.frames):
            hy.call("frt_hy_camera_patches", f.data_ptr(), c["H"], c["W"], c["h"], c["w"], ptr(c["ix_w"]),
                    ptr(c["wt_w"]), c["tw"], c["pw"], ptr(c["ix_h"]), ptr(c["wt_h"]), c["th"], c["ph"],
                    p.lut.data_ptr(), p.patches.data_ptr() + c["o"] * cols * 2, p.p, p.m, s, 0)
        return p.patches
