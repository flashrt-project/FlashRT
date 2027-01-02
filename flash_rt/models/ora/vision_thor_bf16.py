"""Ora's vision tower in BF16 on the tcgen05 cards (the unquantized release).

The BF16 forward of the RTX tower (models/ora/vision_rtx.py with ``fp8=False``: the same linears, LayerNorms, RoPE and
merger -- the official arithmetic, nothing quantized) with the attention on the Thor backend (``site="vision"``: FA4 on
tcgen05; the RTX tower's attention kernel is built on mma.sync, a quarter of the tensor-core rate on these cards) and
every buffer of the forward allocated once, so the captured graph reads and writes fixed memory only.

``fused`` (FRT_ORA_BF16_TOWER_FUSED, off by default): the same forward on the library's kernels alone, bit for bit --
the linears on CUTLASS GEMMs that take the elementwise step after them into their epilogue
(csrc/hybrid_sm110/gemm_bf16_fused.cu: qkv + RoPE, fc1 + GELU, fc2 + residual, the patch embedding + positions), the
LayerNorms by rows. 7 kernels a block instead of 11, and no matrix product of PyTorch's in the captured graph: those
run on cuBLAS with a workspace that PyTorch owns, one per stream, whose address a graph keeps.
"""
from __future__ import annotations

import json
import os

import torch

from flash_rt.models.ora.vision_rtx import VisionTowerRtx

BF16 = torch.bfloat16
FUSED = bool(int(os.environ.get("FRT_ORA_BF16_TOWER_FUSED", "0")))
# the LayerNorms by rows (frt_hy_layernorm_res_rows, the same values) in the forward with PyTorch's products: on a B200
# 12.0 -> 6.9 us and 14.0 -> 8.6 us each at 3800 patches, where the fused GEMMs are slower than cuBLAS and the step after
NORM_ROWS = bool(int(os.environ.get("FRT_ORA_BF16_TOWER_NORM_ROWS", "0")))
# output columns of a GEMM tile (128, 192 or 256), by product: the same values, a choice of speed. 192 divides the
# tower's width of 1152 (four blocks at 3192 patches on SM 11.0: 5.41 ms, 5.95 with 128, 6.22 with 256);
# FRT_ORA_BF16_TOWER_TILES (JSON) overrides some
TILES = {**dict.fromkeys(("patch", "qkv", "proj", "fc1", "fc2", "merger"), 192),
         **json.loads(os.environ.get("FRT_ORA_BF16_TOWER_TILES", "{}"))}


class VisionTowerThorBf16(VisionTowerRtx):
    def __init__(self, ckpt_dir, grids: list, device="cuda", prefix="model.visual.", attn=None, fused=None,
                 norm_rows=None):
        if attn is None:
            raise ValueError("VisionTowerThorBf16 needs the Thor attention backend (attn=ThorAttnBackendOra)")
        super().__init__(ckpt_dir, grids, device, prefix, fp8=False)
        dev, N, H = self.dev, self.N, self.H
        I = self.blocks[0]["fc1_w"].shape[0]
        z = lambda *s: torch.zeros(*s, dtype=BF16, device=dev)
        self.x, self.y = z(N, H), z(N, H)                  # residual stream, LayerNorm output
        self.qkv, self.a, self.m, self.t = z(N, 3 * H), z(N, H), z(N, I), z(N, H)
        self.mz = z(N // self.merge ** 2, self.m_fc1_w.shape[0])
        self.attn = attn
        attn.bind_vision(self.qkv, self.attn_out)
        self.fused = FUSED if fused is None else bool(fused)
        self.norm_fn = "frt_hy_layernorm_res" + ("_rows" if (NORM_ROWS if norm_rows is None else norm_rows) else "")
        if self.fused:
            self._prepare_fused()

    def _prepare_fused(self):
        """The weights as the fused GEMMs read them: contiguous rows, qkv's in the RoPE epilogue's order."""
        from flash_rt.hardware.thor import hybrid_sm110
        if self.hd % 8 or self.H % 32:
            raise ValueError(f"the fused BF16 tower covers head dims that are multiples of 8, got {self.hd}")
        perm = hybrid_sm110.bias_rope_perm(2 * self.heads, self.hd, 3 * self.H).to(self.dev)
        for blk in self.blocks:
            blk["qkv_w"], blk["qkv_b"] = blk["qkv_w"][perm].contiguous(), blk["qkv_b"][perm].contiguous()
        torch.cuda.synchronize()

    def _forward_fused(self) -> torch.Tensor:
        from flash_rt.hardware.blackwell import hybrid_sm120 as hy
        N, Hh, hd, H = self.N, self.heads, self.hd, self.H
        sh = torch.cuda.current_stream().cuda_stream
        x, y, qkv, a, m = self.x, self.y, self.qkv, self.a, self.m
        p = lambda t: t.data_ptr()

        def gemm(kind, name, inp, w, b, out, *mid):
            """out = step(inp . w^T + b); mid: the step's own arguments, between the bias and the output."""
            if inp.stride(0) != inp.shape[1] or not w.is_contiguous():
                raise RuntimeError(f"the fused BF16 tower reads contiguous rows ({name})")
            hy.call("frt_hy_gemm_bf16_bias_" + kind, p(inp), p(w), p(b), *mid, p(out), out.stride(0), inp.shape[0],
                    out.shape[1], inp.shape[1], *((2 * Hh * hd, hd) if kind == "rope" else ()), TILES[name], sh, 0)

        def norm(w, b, res=None):   # y = LayerNorm(x), or of x + res with x updated
            hy.call("frt_hy_layernorm_res_rows", p(x), H, p(res) if res is not None else None, H, p(w), p(b), p(y), H, N,
                    H, 1e-6, sh, 0)

        gemm("res", "patch", self.inp, self.patch_w, self.patch_b, x, p(self.pos), self.pos.stride(0))
        for bi, blk in enumerate(self.blocks):
            norm(blk["n1w"], blk["n1b"])
            gemm("rope", "qkv", y, blk["qkv_w"], blk["qkv_b"], qkv, p(self.cos), p(self.sin))
            self.attn.run("vision", bi, N, stream=sh)
            gemm("tile", "proj", self.attn_out, blk["proj_w"], blk["proj_b"], a)
            norm(blk["n2w"], blk["n2b"], a)
            gemm("gelu", "fc1", y, blk["fc1_w"], blk["fc1_b"], m)
            gemm("res", "fc2", m, blk["fc2_w"], blk["fc2_b"], x, p(x), H)
        norm(self.m_nw, self.m_nb)
        gemm("tile", "merger", y.view(-1, H * self.merge ** 2), self.m_fc1_w, self.m_fc1_b, self.mz)
        torch.ops.aten.gelu.out(self.mz, approximate="none", out=self.mz)   # (erf: torch's own values)
        gemm("tile", "merger", self.mz, self.m_fc2_w, self.m_fc2_b, self.result)
        return self.result

    def forward(self) -> torch.Tensor:
        """self.inp [N, 3 * 2 * 16 * 16] -> self.result [N / 4, out]."""
        if self.fused:
            return self._forward_fused()
        from flash_rt.hardware.blackwell import hybrid_sm120 as hy
        N, Hh, hd, H = self.N, self.heads, self.hd, self.H
        sh = torch.cuda.current_stream().cuda_stream
        x, y, qkv, a, m, t = self.x, self.y, self.qkv, self.a, self.m, self.t
        torch.addmm(self.patch_b, self.inp, self.patch_w.t(), out=x)       # = F.linear(inp, w, b)
        x.add_(self.pos)
        for bi, blk in enumerate(self.blocks):
            hy.call(self.norm_fn, x.data_ptr(), H, None, 0, blk["n1w"].data_ptr(), blk["n1b"].data_ptr(),
                    y.data_ptr(), H, N, H, 1e-6, sh, 0)
            torch.addmm(blk["qkv_b"], y, blk["qkv_w"].t(), out=qkv)
            hy.call("frt_hy_rope2d_qk_rows" if hd % 4 == 0 else "frt_hy_rope2d_qk", qkv.data_ptr(), N, Hh, hd,
                    self.cos.data_ptr(), self.sin.data_ptr(), sh, 0)
            self.attn.run("vision", bi, N, stream=sh)
            torch.addmm(blk["proj_b"], self.attn_out, blk["proj_w"].t(), out=a)
            hy.call(self.norm_fn, x.data_ptr(), H, a.data_ptr(), H, blk["n2w"].data_ptr(),
                    blk["n2b"].data_ptr(), y.data_ptr(), H, N, H, 1e-6, sh, 0)
            torch.addmm(blk["fc1_b"], y, blk["fc1_w"].t(), out=m)
            torch.ops.aten.gelu.out(m, approximate="tanh", out=m)
            torch.addmm(blk["fc2_b"], m, blk["fc2_w"].t(), out=t)
            x.add_(t)
        hy.call(self.norm_fn, x.data_ptr(), H, None, 0, self.m_nw.data_ptr(), self.m_nb.data_ptr(),
                y.data_ptr(), H, N, H, 1e-6, sh, 0)
        torch.addmm(self.m_fc1_b, y.view(-1, H * self.merge ** 2), self.m_fc1_w.t(), out=self.mz)
        torch.ops.aten.gelu.out(self.mz, approximate="none", out=self.mz)   # = F.gelu (erf)
        torch.addmm(self.m_fc2_b, self.mz, self.m_fc2_w.t(), out=self.result)
        return self.result
