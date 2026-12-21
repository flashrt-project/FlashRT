"""Ora's vision tower on SM 8.0 (A100 / A800): the BF16 tower on the SM80 GEMM.

The tower, its grid tensors and its numerics are models/ora/vision_rtx.py's BF16 tower (SM 8.0 has no FP8 tensor
cores, so no MXFP8 block GEMMs): every linear multiplies the checkpoint's BF16 weights by BF16 activations with FP32
accumulation. Here the linears run on the SM80 GEMM (csrc/hybrid_sm80/gemm.cu) with the bias and the residual add in
its epilogue, the GELUs on the hybrid library's activation kernel -- the values of the parent's torch forms (linear
-> BF16, GELU of that value -> BF16, x + that -> BF16) up to FP32 summation order and the GELU's last place. The MLP width is padded to a multiple of 64
with zero weights (the kernel's K granularity). LayerNorm / RoPE are the hybrid library's kernels, attention is
torch SDPA (faster on this card than the library's kernel).
FRT_SM80_VISION_GEMM=0: the parent's torch linears.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.hardware.rtx import hybrid_sm80
from flash_rt.models.ora.vision_rtx import VisionTowerRtx

BF16 = torch.bfloat16
GEMM = int(os.environ.get("FRT_SM80_VISION_GEMM", "1"))
# attention of 16 heads of 72: torch SDPA per group of equal grids (A800, 3 x 1064 patches: 142-150 us per layer);
# 1: the hybrid library's stream-K kernel frt_hy_vit_attn72, laid out for the SM counts of SM 12 cards (207 us here)
ATTN72 = int(os.environ.get("FRT_SM80_VISION_ATTN72", "0"))


class VisionTowerRtxSm80(VisionTowerRtx):
    gemm = staticmethod(hybrid_sm80.gemm_bf16)   # the BF16 linear (weights, x, y, rows, N, K, stream=, bias=, epilogue=)

    def prepare_fp8(self):
        """No MXFP8 copies on this target: ``forward`` takes the BF16 path of every block."""
        self.fp8 = None

    def _prepare_gemm(self):
        """Padded MLP weights and the buffers of the GEMM path (once)."""
        H, N = self.H, self.N
        I = self.blocks[0]["fc1_w"].shape[0]
        Ip = (I + 63) // 64 * 64
        for blk in self.blocks:
            fc1_w = torch.zeros(Ip, H, dtype=BF16, device=self.dev); fc1_w[:I] = blk["fc1_w"]
            fc1_b = torch.zeros(Ip, dtype=BF16, device=self.dev); fc1_b[:I] = blk["fc1_b"]
            fc2_w = torch.zeros(H, Ip, dtype=BF16, device=self.dev); fc2_w[:, :I] = blk["fc2_w"]
            blk["g_fc1"], blk["g_fc1_b"], blk["g_fc2"] = fc1_w, fc1_b, fc2_w
        z = lambda *shape: torch.zeros(*shape, dtype=BF16, device=self.dev)
        Nm = N // self.merge ** 2
        self.gb = dict(Ip=Ip, x=z(N, H), y=z(N, H), qkv=z(N, 3 * H), a=z(N, H), m=z(N, Ip),
                       z=z(Nm, self.m_fc1_w.shape[0]))

    def forward(self) -> torch.Tensor:
        """self.inp [N, 3 * 2 * 16 * 16] -> self.result [N / 4, out]."""
        if not GEMM:
            return super().forward()
        if getattr(self, "gb", None) is None:
            self._prepare_gemm()
        N, Hh, hd, H = self.N, self.heads, self.hd, self.H
        gb = self.gb
        Ip = gb["Ip"]
        s = torch.cuda.current_stream()
        sh = s.cuda_stream
        lin = self.gemm
        x, y, qkv, a, m = gb["x"], gb["y"], gb["qkv"], gb["a"], gb["m"]
        lin(self.patch_w, self.inp, x, N, H, self.patch_w.shape[1], stream=s, bias=self.patch_b)
        x.add_(self.pos)
        for blk in self.blocks:
            hy.call("frt_hy_layernorm_res", x.data_ptr(), H, None, 0, blk["n1w"].data_ptr(), blk["n1b"].data_ptr(),
                    y.data_ptr(), H, N, H, 1e-6, sh, 0)
            lin(blk["qkv_w"], y, qkv, N, 3 * H, H, stream=s, bias=blk["qkv_b"])
            hy.call("frt_hy_rope2d_qk_rows" if hd % 4 == 0 else "frt_hy_rope2d_qk", qkv.data_ptr(), N, Hh, hd,
                    self.cos.data_ptr(), self.sin.data_ptr(), sh, 0)
            if ATTN72 and Hh == 16 and hd == 72:
                o = self.attn_out
                sk = self._sk_scratch()
                for o0, n_img, P in self.groups:
                    hy.call("frt_hy_vit_attn72", qkv.data_ptr() + o0 * qkv.stride(0) * 2, qkv.stride(0),
                            o.data_ptr() + o0 * o.stride(0) * 2, o.stride(0), n_img, P, hd ** -0.5,
                            sk[0].data_ptr(), sk[1].data_ptr(), sk[2].data_ptr(), 0, sh, 0)
            else:
                q4 = qkv.view(N, 3, Hh, hd)
                outs = []
                for o0, n_img, P in self.groups:
                    f = lambda i: q4[o0:o0 + n_img * P, i].view(n_img, P, Hh, hd).transpose(1, 2)
                    outs.append(F.scaled_dot_product_attention(f(0), f(1), f(2), scale=hd ** -0.5)
                                .transpose(1, 2).reshape(n_img * P, Hh * hd))
                o = (outs[0] if len(outs) == 1 else torch.cat(outs)).contiguous()
            lin(blk["proj_w"], o, a, N, H, H, stream=s, bias=blk["proj_b"])
            hy.call("frt_hy_layernorm_res", x.data_ptr(), H, a.data_ptr(), H, blk["n2w"].data_ptr(),
                    blk["n2b"].data_ptr(), y.data_ptr(), H, N, H, 1e-6, sh, 0)
            lin(blk["g_fc1"], y, m, N, Ip, H, stream=s, bias=blk["g_fc1_b"])
            hy.call("frt_hy_act_quant", m.data_ptr(), Ip, N, Ip, 1, 1, None, None, sh, 0)      # GELU (tanh), in place
            lin(blk["g_fc2"], m, x, N, H, Ip, epilogue=hy.EPI_ADD, stream=s, bias=blk["fc2_b"])
        hy.call("frt_hy_layernorm_res", x.data_ptr(), H, None, 0, self.m_nw.data_ptr(), self.m_nb.data_ptr(), y.data_ptr(),
                H, N, H, 1e-6, sh, 0)
        Nm, Km = N // self.merge ** 2, H * self.merge ** 2
        ym = y.view(Nm, Km)
        zm = gb["z"]
        lin(self.m_fc1_w, ym, zm, Nm, zm.shape[1], Km, stream=s, bias=self.m_fc1_b)
        hy.call("frt_hy_act_quant", zm.data_ptr(), zm.shape[1], Nm, zm.shape[1], 2, 1, None, None, sh, 0)   # GELU (erf)
        lin(self.m_fc2_w, zm, self.result, Nm, self.out, self.m_fc2_w.shape[1], stream=s, bias=self.m_fc2_b)
        return self.result
