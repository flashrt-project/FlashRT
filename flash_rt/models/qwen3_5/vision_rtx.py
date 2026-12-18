"""Qwen3.5 vision tower (Qwen3-VL family ViT, no deepstack) for a fixed set of equal camera grids, RTX SM120.

Numerics follow the official Ora runtime (TRT-LLM ``Qwen3VisionModel`` with Ora's fusions):
  patch embed = linear over the flattened Conv3d patch (+ bias); + bilinear-interpolated learned positions
  (48 x 48 table, align-corners style, computed once per grid, merge order); per block: LayerNorm (FP32 math, BF16
  out) -> qkv (+ bias) -> 2D RoPE (theta 1e4, 18 frequencies per axis, NeoX over the 72 channels, every product and
  sum rounded to BF16) -> bidirectional attention within each image (scale 72^-1/2) -> proj (+ bias) -> residual
  add + LayerNorm on the unrounded FP32 sum -> fc1 (+ bias) -> GELU (tanh) -> fc2 (+ bias) -> residual add;
  merger: LayerNorm(1152) per patch, 2 x 2 merge (4 consecutive rows), fc1 (+ bias), GELU (erf), fc2 (+ bias).

Images may differ in grid (robot scene and wrist cameras); linears run over all patches at once, attention runs
one dense batched SDPA per group of images with the same grid ([images, heads, P, 72]). Grid-dependent tensors
are built once; ``forward`` can be captured in a CUDA graph.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

BF16, F32 = torch.bfloat16, torch.float32
# experiment: block GEMMs through MXFP8 quantize-dequantize of weights and activations (E4M3, power-of-two scale per
# 32 inputs along K), BF16 matmul -- the numerics of a W8A8 MXFP8 GEMM up to the FP32 summation order
FAKE_MX8 = int(os.environ.get("FRT_VISION_FAKE_MX8", "0"))


def mx8(t: torch.Tensor) -> torch.Tensor:
    K = t.shape[-1]
    Kp = (K + 31) // 32 * 32   # zero padding to whole blocks (fc2: K 4304)
    x = F.pad(t.float().reshape(-1, K), (0, Kp - K)).reshape(-1, Kp // 32, 32)
    am = x.abs().amax(-1, keepdim=True)
    e = torch.ceil(torch.log2(am / 448.0))
    e = torch.where(torch.exp2(e - 1) * 448.0 >= am, e - 1, e)
    e = torch.where(torch.exp2(e) * 448.0 < am, e + 1, e)
    e = torch.where(am > 0, e, torch.zeros_like(e)).clamp(-127, 127)
    sc = torch.exp2(e)
    q = (x / sc).to(torch.float8_e4m3fn).float() * sc
    return q.reshape(-1, Kp)[:, :K].reshape(t.shape).to(t.dtype)


def _lin(x, w, b):
    if FAKE_MX8:
        return F.linear(mx8(x), mx8(w), b)
    return F.linear(x, w, b)


class VisionTowerRtx:
    def __init__(self, ckpt_dir, grids: list, device="cuda", prefix="model.visual."):
        from safetensors import safe_open
        cfg = json.loads((Path(ckpt_dir) / "config.json").read_text())["vision_config"]
        self.cfg = cfg
        self.dev = torch.device(device)
        self.H = cfg["hidden_size"]
        self.heads = cfg["num_heads"]
        self.hd = self.H // self.heads
        self.depth = cfg["depth"]
        self.merge = cfg["spatial_merge_size"]
        self.out = cfg["out_hidden_size"]
        self.side = int(cfg["num_position_embeddings"] ** 0.5)
        if cfg.get("deepstack_visual_indexes"):
            raise ValueError("deepstack vision towers not supported")
        if cfg["hidden_act"] != "gelu_pytorch_tanh":
            raise ValueError(f"vision act {cfg['hidden_act']} not supported")
        self.grids = [tuple(g) for g in grids]
        self.rows = [gh * gw for gh, gw in self.grids]
        self.N = sum(self.rows)
        # groups of consecutive equal grids: (first row, images, P)
        self.groups, o, i = [], 0, 0
        while i < len(self.grids):
            j = i
            while j < len(self.grids) and self.grids[j] == self.grids[i]:
                j += 1
            self.groups.append((o, j - i, self.rows[i]))
            o += (j - i) * self.rows[i]
            i = j
        path = Path(ckpt_dir) / "model.safetensors"
        with safe_open(str(path), "pt", device=str(self.dev)) as f:
            t = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
        self.patch_w = t["patch_embed.proj.weight"].reshape(self.H, -1).contiguous()
        self.patch_b = t["patch_embed.proj.bias"]
        self.blocks = []
        for i in range(self.depth):
            g = lambda n: t[f"blocks.{i}.{n}"]
            self.blocks.append(dict(n1w=g("norm1.weight"), n1b=g("norm1.bias"), n2w=g("norm2.weight"),
                                    n2b=g("norm2.bias"), qkv_w=g("attn.qkv.weight"), qkv_b=g("attn.qkv.bias"),
                                    proj_w=g("attn.proj.weight"), proj_b=g("attn.proj.bias"),
                                    fc1_w=g("mlp.linear_fc1.weight"), fc1_b=g("mlp.linear_fc1.bias"),
                                    fc2_w=g("mlp.linear_fc2.weight"), fc2_b=g("mlp.linear_fc2.bias")))
        self.m_nw, self.m_nb = t["merger.norm.weight"], t["merger.norm.bias"]
        self.m_fc1_w, self.m_fc1_b = t["merger.linear_fc1.weight"], t["merger.linear_fc1.bias"]
        self.m_fc2_w, self.m_fc2_b = t["merger.linear_fc2.weight"], t["merger.linear_fc2.bias"]
        tab = t["pos_embed.weight"]
        self.pos = torch.cat([self._pos_embed(tab, gh, gw) for gh, gw in self.grids])          # [N, H] BF16
        cs = [self._rope(gh, gw) for gh, gw in self.grids]
        self.cos = torch.cat([c for c, _ in cs]).contiguous()                                    # [N, hd/2] FP32
        self.sin = torch.cat([s_ for _, s_ in cs]).contiguous()
        self.inp = torch.zeros(self.N, self.patch_w.shape[1], dtype=BF16, device=self.dev)
        self.result = torch.zeros(self.N // self.merge ** 2, self.out, dtype=BF16, device=self.dev)

    # ------------------------------------------------------------------------------------------ grid tensors
    def _merge_order(self, a: torch.Tensor) -> torch.Tensor:
        """[gh, gw, ...] row-major -> [gh * gw, ...] in merge-window order."""
        m, gh, gw = self.merge, a.shape[0], a.shape[1]
        x = a.view(gh // m, m, gw // m, m, *a.shape[2:])
        return x.permute(0, 2, 1, 3, *range(4, x.dim())).reshape(gh * gw, *a.shape[2:])

    def _pos_embed(self, table: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        s = self.side
        hi = torch.linspace(0, s - 1, gh, dtype=F32, device=self.dev)
        wi = torch.linspace(0, s - 1, gw, dtype=F32, device=self.dev)
        h0, w0 = hi.long(), wi.long()
        h1, w1 = (h0 + 1).clamp(max=s - 1), (w0 + 1).clamp(max=s - 1)
        dh, dw = hi - h0, wi - w0
        tab = table.float().view(s, s, -1)
        wts = [((1 - dh)[:, None] * (1 - dw)[None]), ((1 - dh)[:, None] * dw[None]),
               (dh[:, None] * (1 - dw)[None]), (dh[:, None] * dw[None])]
        idx = [(h0, w0), (h0, w1), (h1, w0), (h1, w1)]
        acc = torch.zeros(gh, gw, tab.shape[-1], dtype=F32, device=self.dev)
        for (hh, ww), wt in zip(idx, wts):
            acc += tab[hh][:, ww] * wt.to(BF16).float()[..., None]
        return self._merge_order(acc.to(BF16)).contiguous()

    def _rope(self, gh: int, gw: int):
        half = self.hd // 2                                  # 36: 18 frequencies per axis
        inv = 1.0 / (10000.0 ** (torch.arange(0, half, 2, dtype=F32, device=self.dev) / half))
        r = torch.arange(gh, device=self.dev, dtype=F32)[:, None].expand(gh, gw)
        c = torch.arange(gw, device=self.dev, dtype=F32)[None, :].expand(gh, gw)
        ang = torch.cat([r[..., None] * inv, c[..., None] * inv], -1)    # [gh, gw, 36]
        ang = self._merge_order(ang)
        return ang.cos().contiguous(), ang.sin().contiguous()

    # ------------------------------------------------------------------------------------------ forward
    @staticmethod
    def _ln(x32: torch.Tensor, w, b) -> torch.Tensor:
        return F.layer_norm(x32, (x32.shape[-1],), w.float(), b.float(), 1e-6).to(BF16)

    def _rope_apply(self, x: torch.Tensor) -> torch.Tensor:
        """x [N, heads, hd] BF16; NeoX halves, every op rounded to BF16."""
        h = self.hd // 2
        cos, sin = self.cos, self.sin
        x1, x2 = x[..., :h].float(), x[..., h:].float()
        a = (x1 * cos).to(BF16).float() - (x2 * sin).to(BF16).float()
        b = (x2 * cos).to(BF16).float() + (x1 * sin).to(BF16).float()
        return torch.cat([a.to(BF16), b.to(BF16)], -1)

    def forward(self) -> torch.Tensor:
        """self.inp [N, 3 * 2 * 16 * 16] -> self.result [N / 4, out]."""
        from flash_rt import hybrid_sm120 as hy
        N, Hh, hd, H = self.N, self.heads, self.hd, self.H
        sh = torch.cuda.current_stream().cuda_stream
        x = F.linear(self.inp, self.patch_w, self.patch_b)
        x.add_(self.pos)
        y = torch.empty_like(x)
        for blk in self.blocks:
            hy.call("frt_hy_layernorm", x.data_ptr(), H, None, 0, blk["n1w"].data_ptr(), blk["n1b"].data_ptr(),
                    y.data_ptr(), H, N, H, 1e-6, sh, 0)
            qkv = _lin(y, blk["qkv_w"], blk["qkv_b"])
            hy.call("frt_hy_rope2d_qk", qkv.data_ptr(), N, Hh, hd, self.cos.data_ptr(), self.sin.data_ptr(), sh, 0)
            qkv = qkv.view(N, 3, Hh, hd)
            outs = []
            for o0, n_img, P in self.groups:
                f = lambda i: qkv[o0:o0 + n_img * P, i].view(n_img, P, Hh, hd).transpose(1, 2)
                outs.append(F.scaled_dot_product_attention(f(0), f(1), f(2), scale=hd ** -0.5)
                            .transpose(1, 2).reshape(n_img * P, Hh * hd))
            o = outs[0] if len(outs) == 1 else torch.cat(outs)
            a = _lin(o, blk["proj_w"], blk["proj_b"])
            hy.call("frt_hy_layernorm", x.data_ptr(), H, a.data_ptr(), H, blk["n2w"].data_ptr(),
                    blk["n2b"].data_ptr(), y.data_ptr(), H, N, H, 1e-6, sh, 0)
            m = F.gelu(_lin(y, blk["fc1_w"], blk["fc1_b"]), approximate="tanh")
            x.add_(_lin(m, blk["fc2_w"], blk["fc2_b"]))
        hy.call("frt_hy_layernorm", x.data_ptr(), H, None, 0, self.m_nw.data_ptr(), self.m_nb.data_ptr(), y.data_ptr(),
                H, N, H, 1e-6, sh, 0)
        z = F.gelu(F.linear(y.view(-1, H * self.merge ** 2), self.m_fc1_w, self.m_fc1_b))
        self.result.copy_(F.linear(z, self.m_fc2_w, self.m_fc2_b))
        return self.result
