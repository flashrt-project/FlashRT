"""Ora camera preprocessing on the device: uint8 HWC frames -> vision-tower patches, as the official processor.

* Resize: Qwen2-VL smart_resize (factor patch * merge = 32) with torch's CPU uint8 bicubic antialias kernel
  (PIL-style fixed point: horizontal pass then vertical, int16 Keys taps, a = -0.5, round half up, saturate),
  ported to gathers on the device. Integer sums do not depend on order, so the result is the CPU result.
* Normalise: BF16 ``(x / 255 - 0.5) / 0.5`` (each op rounded), a 256-entry table.
* Patchify: each frame duplicated to the temporal patch (2); rows in merge-window order
  ``((bh * W + bw) * 2 + mh) * 2 + mw``, columns ``((c * 2 + t) * 16 + py) * 16 + px`` (Conv3d weight order).

Everything has fixed shapes per camera geometry, so the whole step can sit in a CUDA graph.
"""
from __future__ import annotations

import math

import torch

_A = -0.5


def _keys(x: float) -> float:
    x = abs(x)
    if x < 1.0:
        return ((_A + 2) * x - (_A + 3)) * x * x + 1
    if x < 2.0:
        return ((_A * x - 5 * _A) * x + 8 * _A) * x - 4 * _A
    return 0.0


def _taps(n_in: int, n_out: int):
    """Source indices [out, taps], int16-valued weights, fixed-point precision (ATen's antialias arithmetic)."""
    scale = n_in / n_out
    support = 2.0 * scale if scale >= 1.0 else 2.0
    taps = int(math.ceil(support)) * 2 + 1
    inv = 1.0 / scale if scale >= 1.0 else 1.0
    starts, rows, wmax = [], [], 0.0
    for o in range(n_out):
        c = scale * (o + 0.5)
        s = max(int(c - support + 0.5), 0)
        cnt = min(int(c + support + 0.5), n_in) - s
        w = [_keys((t + s - c + 0.5) * inv) for t in range(cnt)]
        tot = 0.0
        for v in w:
            tot += v
        if tot != 0.0:
            w = [v / tot for v in w]
        w += [0.0] * (taps - cnt)
        wmax = max(wmax, max(w))
        starts.append(s)
        rows.append(w)
    prec = 0
    while prec < 22 and int(0.5 + wmax * (1 << (prec + 1))) < (1 << 15):
        prec += 1
    q = [[int(-0.5 + v * (1 << prec)) if v < 0 else int(0.5 + v * (1 << prec)) for v in r] for r in rows]
    idx = [[min(s + t, n_in - 1) for t in range(taps)] for s in starts]
    return torch.tensor(idx, dtype=torch.long), torch.tensor(q, dtype=torch.int32), prec


def smart_resize(h: int, w: int, factor: int = 32, min_pixels: int = 65536, max_pixels: int = 2097152) -> tuple:
    """Qwen2-VL target size (multiple of factor, pixel budget kept)."""
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = math.floor(h / beta / factor) * factor
        wb = math.floor(w / beta / factor) * factor
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


class CameraPrep:
    """n_cam frames [n_cam, H, W, 3] uint8 (device) -> patches [n_cam * gh * gw, 3 * tp * p * p] BF16."""

    def __init__(self, n_cam: int, height: int, width: int, patch: int = 16, merge: int = 2, tpatch: int = 2,
                 device="cuda"):
        self.n, self.H, self.W, self.p, self.m, self.tp = n_cam, height, width, patch, merge, tpatch
        self.h, self.w = smart_resize(height, width, patch * merge)
        self.gh, self.gw = self.h // patch, self.w // patch
        dev = torch.device(device)
        self.dev = dev
        self.ix_w, self.wt_w, self.pw = [t.to(dev) if torch.is_tensor(t) else t for t in _taps(width, self.w)]
        self.ix_h, self.wt_h, self.ph = [t.to(dev) if torch.is_tensor(t) else t for t in _taps(height, self.h)]
        v = torch.arange(256, device=dev).to(torch.bfloat16)
        self.lut = ((v / 255) - 0.5) / 0.5                     # BF16 ops, each rounded
        self.frames = torch.zeros(n_cam, height, width, 3, dtype=torch.uint8, device=dev)
        self.patches = torch.zeros(n_cam * self.gh * self.gw, 3 * tpatch * patch * patch, dtype=torch.bfloat16,
                                   device=dev)

    @property
    def tokens_per_camera(self) -> int:
        return self.gh * self.gw // (self.m * self.m)

    def _resample(self, planes: torch.Tensor, dim: int) -> torch.Tensor:
        if dim == 2:
            idx, wt, prec = self.ix_w, self.wt_w, self.pw
            tot = (planes[:, :, idx] * wt).sum(-1)
        else:
            idx, wt, prec = self.ix_h, self.wt_h, self.ph
            tot = (planes[:, idx, :] * wt[None, :, :, None]).sum(2)
        return ((tot + (1 << (prec - 1))) >> prec).clamp_(0, 255)

    def run(self) -> torch.Tensor:
        """self.frames -> self.patches (call inside a graph or eagerly)."""
        x = self.frames.permute(0, 3, 1, 2).reshape(self.n * 3, self.H, self.W).to(torch.int32)
        if self.w != self.W:
            x = self._resample(x, 2)
        if self.h != self.H:
            x = self._resample(x, 1)
        x = self.lut[x.long()]                                 # [n*3, h, w] BF16
        p, m, tp = self.p, self.m, self.tp
        bh, bw = self.gh // m, self.gw // m
        x = x.view(self.n, 3, bh, m, p, bw, m, p)              # cam, c, bh, mh, py, bw, mw, px
        x = x.permute(0, 2, 5, 3, 6, 1, 4, 7)                  # cam, bh, bw, mh, mw, c, py, px
        x = x.unsqueeze(6).expand(self.n, bh, bw, m, m, 3, tp, p, p)
        self.patches.copy_(x.reshape(self.patches.shape))
        return self.patches
