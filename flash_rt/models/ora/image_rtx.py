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

import numpy as np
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


class _Camera:
    def __init__(self, height, width, patch, merge, dev):
        self.H, self.W = height, width
        self.h, self.w = smart_resize(height, width, patch * merge)
        self.gh, self.gw = self.h // patch, self.w // patch
        self.ix_w, self.wt_w, self.pw = [t.to(dev) if torch.is_tensor(t) else t for t in _taps(width, self.w)]
        self.ix_h, self.wt_h, self.ph = [t.to(dev) if torch.is_tensor(t) else t for t in _taps(height, self.h)]


class CameraPrep:
    """Frames (one uint8 HWC device buffer per camera) -> patches [sum_i gh_i * gw_i, 3 * tp * p * p] BF16, cameras
    in order. Cameras may differ in size (robots: a scene camera and wrist cameras)."""

    def __init__(self, shapes, patch: int = 16, merge: int = 2, tpatch: int = 2, device="cuda"):
        dev = torch.device(device)
        self.dev, self.p, self.m, self.tp = dev, patch, merge, tpatch
        self.cams = [_Camera(h, w, patch, merge, dev) for h, w in shapes]
        v = torch.arange(256, device=dev).to(torch.bfloat16)
        self.lut = ((v / 255) - 0.5) / 0.5                     # BF16 ops, each rounded
        self.frames = [torch.zeros(c.H, c.W, 3, dtype=torch.uint8, device=dev) for c in self.cams]
        self.rows = [c.gh * c.gw for c in self.cams]
        self.patches = torch.zeros(sum(self.rows), 3 * tpatch * patch * patch, dtype=torch.bfloat16, device=dev)

    def check(self, images) -> list:
        """The frames of one observation, checked before any is written: one per camera, in order, each HWC uint8 of
        its camera's (height, width), a tensor or an array numpy can view. The tower reads every camera's buffer, so a
        missing frame would leave that camera's previous frame in place, and a frame of another shape could be
        broadcast into its buffer: ValueError instead. Returns the frames (array-likes as numpy arrays)."""
        images = list(images)
        if len(images) != len(self.frames):
            raise ValueError(f"{len(self.frames)} camera frames expected, got {len(images)}")
        out = []
        for i, (im, buf) in enumerate(zip(images, self.frames)):
            a = im if torch.is_tensor(im) else np.asarray(im)
            uint8 = a.dtype == (torch.uint8 if torch.is_tensor(a) else np.uint8)
            if not uint8 or tuple(a.shape) != tuple(buf.shape):
                raise ValueError(f"camera frame {i}: HWC uint8 of shape {tuple(buf.shape)} expected, got {a.dtype} "
                                 f"{tuple(a.shape)}")
            out.append(a)
        return out

    @property
    def grids(self) -> list:
        """Patch grids (gh, gw) per camera."""
        return [(c.gh, c.gw) for c in self.cams]

    @property
    def merged_grids(self) -> list:
        return [(c.gh // self.m, c.gw // self.m) for c in self.cams]

    @staticmethod
    def _resample(planes: torch.Tensor, idx, wt, prec, dim: int) -> torch.Tensor:
        if dim == 2:
            tot = (planes[:, :, idx] * wt).sum(-1)
        else:
            tot = (planes[:, idx, :] * wt[None, :, :, None]).sum(2)
        return ((tot + (1 << (prec - 1))) >> prec).clamp_(0, 255)

    def run(self) -> torch.Tensor:
        """self.frames -> self.patches (call inside a graph or eagerly)."""
        o = 0
        p, m, tp = self.p, self.m, self.tp
        for c, f, n in zip(self.cams, self.frames, self.rows):
            x = f.permute(2, 0, 1).to(torch.int32)                 # [3, H, W]
            if c.w != c.W:
                x = self._resample(x, c.ix_w, c.wt_w, c.pw, 2)
            if c.h != c.H:
                x = self._resample(x, c.ix_h, c.wt_h, c.ph, 1)
            x = self.lut[x.long()]                                 # [3, h, w] BF16
            bh, bw = c.gh // m, c.gw // m
            x = x.view(3, bh, m, p, bw, m, p).permute(1, 4, 2, 5, 0, 3, 6)      # bh, bw, mh, mw, c, py, px
            x = x.unsqueeze(5).expand(bh, bw, m, m, 3, tp, p, p)
            self.patches[o:o + n].copy_(x.reshape(n, -1))
            o += n
        return self.patches
