"""Qwen3.5 vision tower (Qwen3-VL family ViT, no deepstack) for a fixed set of equal camera grids, RTX SM120.

Numerics follow the official Ora runtime (TRT-LLM ``Qwen3VisionModel`` with Ora's fusions):
  patch embed = linear over the flattened Conv3d patch (+ bias); + bilinear-interpolated learned positions
  (48 x 48 table, align-corners style, computed once per grid, merge order); per block: LayerNorm (FP32 math, BF16
  out) -> qkv (+ bias) -> 2D RoPE (theta 1e4, 18 frequencies per axis, NeoX over the 72 channels, every product and
  sum rounded to BF16) -> bidirectional attention within each image (scale 72^-1/2) -> proj (+ bias) -> residual
  add + LayerNorm on the unrounded FP32 sum -> fc1 (+ bias) -> GELU (tanh) -> fc2 (+ bias) -> residual add;
  merger: LayerNorm(1152) per patch, 2 x 2 merge (4 consecutive rows), fc1 (+ bias), GELU (erf), fc2 (+ bias).

All images share one grid (the robot cameras), so attention is a dense batched SDPA over [images, heads, P, 72].
Grid-dependent tensors are built once; ``forward`` allocates nothing and can be captured in a CUDA graph.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

BF16, F32 = torch.bfloat16, torch.float32


class VisionTowerRtx:
    def __init__(self, ckpt_dir, n_images: int, grid_hw: tuple, device="cuda", prefix="model.visual."):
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
        self.n, (self.gh, self.gw) = n_images, grid_hw
        self.P = self.gh * self.gw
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
        self.pos = self._pos_embed(t["pos_embed.weight"])          # [P, H] BF16, merge order
        self.cos, self.sin = self._rope()                          # [P, hd/2] FP32, merge order
        self.inp = torch.zeros(self.n * self.P, self.patch_w.shape[1], dtype=BF16, device=self.dev)
        self.result = torch.zeros(self.n * self.P // self.merge ** 2, self.out, dtype=BF16, device=self.dev)

    # ------------------------------------------------------------------------------------------ grid tensors
    def _merge_order(self, a: torch.Tensor) -> torch.Tensor:
        """[gh, gw, ...] row-major -> [P, ...] in merge-window order."""
        m = self.merge
        x = a.view(self.gh // m, m, self.gw // m, m, *a.shape[2:])
        return x.permute(0, 2, 1, 3, *range(4, x.dim())).reshape(self.P, *a.shape[2:])

    def _pos_embed(self, table: torch.Tensor) -> torch.Tensor:
        s = self.side
        hi = torch.linspace(0, s - 1, self.gh, dtype=F32, device=self.dev)
        wi = torch.linspace(0, s - 1, self.gw, dtype=F32, device=self.dev)
        h0, w0 = hi.long(), wi.long()
        h1, w1 = (h0 + 1).clamp(max=s - 1), (w0 + 1).clamp(max=s - 1)
        dh, dw = hi - h0, wi - w0
        tab = table.float().view(s, s, -1)
        wts = [((1 - dh)[:, None] * (1 - dw)[None]), ((1 - dh)[:, None] * dw[None]),
               (dh[:, None] * (1 - dw)[None]), (dh[:, None] * dw[None])]
        idx = [(h0, w0), (h0, w1), (h1, w0), (h1, w1)]
        acc = torch.zeros(self.gh, self.gw, tab.shape[-1], dtype=F32, device=self.dev)
        for (hh, ww), wt in zip(idx, wts):
            acc += tab[hh][:, ww] * wt.to(BF16).float()[..., None]
        return self._merge_order(acc.to(BF16)).contiguous()

    def _rope(self):
        half = self.hd // 2                                  # 36: 18 frequencies per axis
        inv = 1.0 / (10000.0 ** (torch.arange(0, half, 2, dtype=F32, device=self.dev) / half))
        r = torch.arange(self.gh, device=self.dev, dtype=F32)[:, None].expand(self.gh, self.gw)
        c = torch.arange(self.gw, device=self.dev, dtype=F32)[None, :].expand(self.gh, self.gw)
        ang = torch.cat([r[..., None] * inv, c[..., None] * inv], -1)    # [gh, gw, 36]
        ang = self._merge_order(ang)
        return ang.cos().contiguous(), ang.sin().contiguous()

    # ------------------------------------------------------------------------------------------ forward
    @staticmethod
    def _ln(x32: torch.Tensor, w, b) -> torch.Tensor:
        return F.layer_norm(x32, (x32.shape[-1],), w.float(), b.float(), 1e-6).to(BF16)

    def _rope_apply(self, x: torch.Tensor) -> torch.Tensor:
        """x [n, P, heads, hd] BF16; NeoX halves, every op rounded to BF16."""
        h = self.hd // 2
        cos = self.cos[None, :, None, :]
        sin = self.sin[None, :, None, :]
        x1, x2 = x[..., :h].float(), x[..., h:].float()
        a = (x1 * cos).to(BF16).float() - (x2 * sin).to(BF16).float()
        b = (x2 * cos).to(BF16).float() + (x1 * sin).to(BF16).float()
        return torch.cat([a.to(BF16), b.to(BF16)], -1)

    def forward(self) -> torch.Tensor:
        """self.inp [n * P, 3 * 2 * 16 * 16] -> self.result [n * P / 4, out]."""
        n, P, Hh, hd = self.n, self.P, self.heads, self.hd
        x = F.linear(self.inp, self.patch_w, self.patch_b)
        x = (x.float() + self.pos.repeat(n, 1).float()).to(BF16)
        for blk in self.blocks:
            y = self._ln(x.float(), blk["n1w"], blk["n1b"])
            qkv = F.linear(y, blk["qkv_w"], blk["qkv_b"]).view(n, P, 3, Hh, hd)
            q = self._rope_apply(qkv[:, :, 0])
            k = self._rope_apply(qkv[:, :, 1])
            v = qkv[:, :, 2]
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                               scale=hd ** -0.5)
            o = o.transpose(1, 2).reshape(n * P, Hh * hd)
            a = F.linear(o, blk["proj_w"], blk["proj_b"])
            s32 = x.float() + a.float()
            x = s32.to(BF16)
            y = self._ln(s32, blk["n2w"], blk["n2b"])
            m = F.gelu(F.linear(y, blk["fc1_w"], blk["fc1_b"]), approximate="tanh")
            m = F.linear(m, blk["fc2_w"], blk["fc2_b"])
            x = (x.float() + m.float()).to(BF16)
        y = self._ln(x.float(), self.m_nw, self.m_nb).view(-1, self.H * self.merge ** 2)
        y = F.gelu(F.linear(y, self.m_fc1_w, self.m_fc1_b))
        self.result.copy_(F.linear(y, self.m_fc2_w, self.m_fc2_b))
        return self.result
