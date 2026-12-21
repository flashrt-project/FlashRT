"""Ora's vision tower for media of any size (an operator's uploaded image, the temporal patches of a video): the
tower of models/ora/vision_rtx.py as plain PyTorch on its BF16 weights.

The camera tower is built for the cameras' grids and captured in a CUDA graph (per-card kernels, quantized GEMMs).
Uploaded media has no fixed size and no deadline, so it runs here: the same arithmetic in the order of the official
runtime's tower (LayerNorm in FP32 with a BF16 result, the post-attention LayerNorm on the unrounded FP32 sum, 2D
RoPE with every product and sum rounded to BF16, tanh GELU in the blocks and erf GELU in the merger), with BF16
linears and scaled-dot-product attention, on any card PyTorch runs on. The weights are the camera tower's own BF16
tensors when it keeps them (no second copy), else they are read from the checkpoint on first use.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

BF16, F32 = torch.bfloat16, torch.float32
_BLOCK = ("n1w", "n1b", "n2w", "n2b", "qkv_w", "qkv_b", "proj_w", "proj_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")
_NAMES = ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "attn.qkv.weight", "attn.qkv.bias",
          "attn.proj.weight", "attn.proj.bias", "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
          "mlp.linear_fc2.weight", "mlp.linear_fc2.bias")


class VisionAny:
    def __init__(self, ckpt_dir, tower=None, device="cuda", prefix="model.visual.", max_rows: int = 8192):
        """tower: the program's camera tower (its BF16 weights are shared when present). max_rows: patch rows one
        pass holds (media is encoded image by image, images of one grid together up to this many rows)."""
        cfg = json.loads((Path(ckpt_dir) / "config.json").read_text())["vision_config"]
        self.dir, self.prefix, self.dev = Path(ckpt_dir), prefix, torch.device(device)
        self.H, self.heads, self.depth = cfg["hidden_size"], cfg["num_heads"], cfg["depth"]
        self.hd = self.H // self.heads
        self.merge = cfg["spatial_merge_size"]
        self.side = int(cfg["num_position_embeddings"] ** 0.5)
        self.max_rows = max_rows
        self._tower, self._w, self._grid = tower, None, {}
        if cfg.get("deepstack_visual_indexes") or cfg["hidden_act"] != "gelu_pytorch_tanh":
            raise ValueError("this vision tower is not Ora's")

    # ------------------------------------------------------------------------------------------ weights
    def _weights(self) -> dict:
        if self._w is not None:
            return self._w
        t = self._tower
        blocks = getattr(t, "blocks", None)
        shared = (blocks is not None and len(blocks) == self.depth
                  and all(k in b and torch.is_tensor(b[k]) and b[k].dtype == BF16 for b in blocks for k in _BLOCK)
                  and all(torch.is_tensor(getattr(t, k, None)) for k in
                          ("patch_w", "patch_b", "m_nw", "m_nb", "m_fc1_w", "m_fc1_b", "m_fc2_w", "m_fc2_b")))
        from safetensors import safe_open
        with safe_open(str(self.dir / "model.safetensors"), "pt", device=str(self.dev)) as f:
            g = lambda k: f.get_tensor(self.prefix + k)
            w = dict(tab=g("pos_embed.weight"))
            if shared:
                w.update(blocks=blocks, patch_w=t.patch_w, patch_b=t.patch_b, m_nw=t.m_nw, m_nb=t.m_nb,
                         m_fc1_w=t.m_fc1_w, m_fc1_b=t.m_fc1_b, m_fc2_w=t.m_fc2_w, m_fc2_b=t.m_fc2_b)
            else:
                w.update(blocks=[{k: g(f"blocks.{i}.{n}") for k, n in zip(_BLOCK, _NAMES)} for i in range(self.depth)],
                         patch_w=g("patch_embed.proj.weight").reshape(self.H, -1).contiguous(),
                         patch_b=g("patch_embed.proj.bias"), m_nw=g("merger.norm.weight"), m_nb=g("merger.norm.bias"),
                         m_fc1_w=g("merger.linear_fc1.weight"), m_fc1_b=g("merger.linear_fc1.bias"),
                         m_fc2_w=g("merger.linear_fc2.weight"), m_fc2_b=g("merger.linear_fc2.bias"))
        self._w = w
        return w

    # ------------------------------------------------------------------------------------------ grid tensors
    def _merge_order(self, a: torch.Tensor) -> torch.Tensor:
        m, gh, gw = self.merge, a.shape[0], a.shape[1]
        x = a.view(gh // m, m, gw // m, m, *a.shape[2:])
        return x.permute(0, 2, 1, 3, *range(4, x.dim())).reshape(gh * gw, *a.shape[2:])

    def _grid_tensors(self, gh: int, gw: int):
        """(learned positions [P, H] BF16, RoPE cos, sin [P, hd / 2] FP32) of one grid, in merge order."""
        got = self._grid.get((gh, gw))
        if got is not None:
            return got
        s, dev = self.side, self.dev
        hi = torch.linspace(0, s - 1, gh, dtype=F32, device=dev)
        wi = torch.linspace(0, s - 1, gw, dtype=F32, device=dev)
        h0, w0 = hi.long(), wi.long()
        h1, w1 = (h0 + 1).clamp(max=s - 1), (w0 + 1).clamp(max=s - 1)
        dh, dw = hi - h0, wi - w0
        tab = self._weights()["tab"].float().view(s, s, -1)
        acc = torch.zeros(gh, gw, tab.shape[-1], dtype=F32, device=dev)
        for (hh, ww), wt in zip(((h0, w0), (h0, w1), (h1, w0), (h1, w1)),
                                ((1 - dh)[:, None] * (1 - dw)[None], (1 - dh)[:, None] * dw[None],
                                 dh[:, None] * (1 - dw)[None], dh[:, None] * dw[None])):
            acc += tab[hh][:, ww] * wt.to(BF16).float()[..., None]
        pos = self._merge_order(acc.to(BF16)).contiguous()
        half = self.hd // 2
        inv = 1.0 / (10000.0 ** (torch.arange(0, half, 2, dtype=F32, device=dev) / half))
        r = torch.arange(gh, device=dev, dtype=F32)[:, None].expand(gh, gw)
        c = torch.arange(gw, device=dev, dtype=F32)[None, :].expand(gh, gw)
        ang = self._merge_order(torch.cat([r[..., None] * inv, c[..., None] * inv], -1))
        if len(self._grid) > 64:
            self._grid.clear()
        got = self._grid[(gh, gw)] = (pos, ang.cos().contiguous(), ang.sin().contiguous())
        return got

    # ------------------------------------------------------------------------------------------ forward
    @staticmethod
    def _ln(x32: torch.Tensor, w, b) -> torch.Tensor:
        return F.layer_norm(x32, (x32.shape[-1],), w.float(), b.float(), 1e-6).to(BF16)

    def _rope(self, x: torch.Tensor, cos, sin) -> torch.Tensor:
        """x [n, P, heads, hd] BF16; cos / sin [P, hd / 2]: NeoX halves, every product and sum rounded to BF16."""
        h = self.hd // 2
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        x1, x2 = x[..., :h].float(), x[..., h:].float()
        a = (x1 * cos).to(BF16).float() - (x2 * sin).to(BF16).float()
        b = (x2 * cos).to(BF16).float() + (x1 * sin).to(BF16).float()
        return torch.cat([a.to(BF16), b.to(BF16)], -1)

    def _images(self, patches: torch.Tensor, n: int, gh: int, gw: int) -> torch.Tensor:
        """n images of one grid: patches [n * gh * gw, C] -> [n * gh * gw / merge^2, out]."""
        w, H, Hh, hd, P = self._weights(), self.H, self.heads, self.hd, gh * gw
        pos, cos, sin = self._grid_tensors(gh, gw)
        x = F.linear(patches, w["patch_w"], w["patch_b"]).view(n, P, H)
        x = x + pos[None]
        for b in w["blocks"]:
            y = self._ln(x.float(), b["n1w"], b["n1b"])
            qkv = F.linear(y, b["qkv_w"], b["qkv_b"]).view(n, P, 3, Hh, hd)
            q, k = self._rope(qkv[:, :, 0], cos, sin), self._rope(qkv[:, :, 1], cos, sin)
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), qkv[:, :, 2].transpose(1, 2),
                                               scale=hd ** -0.5).transpose(1, 2).reshape(n, P, H)
            a = F.linear(o, b["proj_w"], b["proj_b"])
            s32 = x.float() + a.float()                      # the residual sum: FP32 for the norm, BF16 kept
            x = s32.to(BF16)
            y = self._ln(s32, b["n2w"], b["n2b"])
            m = F.gelu(F.linear(y, b["fc1_w"], b["fc1_b"]), approximate="tanh")
            x = x + F.linear(m, b["fc2_w"], b["fc2_b"])
        y = self._ln(x.float(), w["m_nw"], w["m_nb"]).reshape(-1, H * self.merge ** 2)
        z = F.gelu(F.linear(y, w["m_fc1_w"], w["m_fc1_b"]))
        return F.linear(z, w["m_fc2_w"], w["m_fc2_b"])

    @torch.no_grad()
    def encode(self, patches: torch.Tensor, grids) -> torch.Tensor:
        """patches [sum gh * gw, 3 * tp * p * p] (normalized, rows in merge-window order: the processor's
        pixel_values) of images with patch grids (gh, gw), in order -> [sum gh * gw / merge^2, out] BF16. A video is
        its temporal patches as images of one grid."""
        grids = [(int(g[-2]), int(g[-1])) for g in grids]
        if any(gh % self.merge or gw % self.merge for gh, gw in grids):
            raise ValueError(f"patch grids must be multiples of {self.merge}: {grids}")
        if patches.shape[0] != sum(gh * gw for gh, gw in grids):
            raise ValueError(f"{patches.shape[0]} patch rows for grids {grids}")
        patches = patches.to(self.dev, BF16)
        out, row, i = [], 0, 0
        while i < len(grids):
            gh, gw = grids[i]
            P = gh * gw
            n = 1
            while i + n < len(grids) and grids[i + n] == (gh, gw) and (n + 1) * P <= self.max_rows:
                n += 1
            out.append(self._images(patches[row:row + n * P], n, gh, gw))
            row += n * P
            i += n
        return torch.cat(out) if len(out) != 1 else out[0]
