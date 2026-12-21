"""Ora's vision tower on Jetson AGX Thor (SM 11.0).

Same weights, numerics and block structure as the RTX tower (models/ora/vision_rtx.py: MXFP8 W8A8 block GEMMs on
cuBLASLt with bias / GELU-bias / residual epilogues, LayerNorm straight into the MXFP8 operand, BF16-rounded 2D RoPE),
with the attention on the Thor backend (``site="vision"``: FA4 on tcgen05), fc1's epilogue writing fc2's MXFP8 operand
(``FRT_ORA_VISION_MX8_FC1``), and every buffer of the forward allocated once, so the captured graph reads and writes
fixed memory only.
"""
from __future__ import annotations

import os

import torch

from flash_rt.models.ora import vision_rtx
from flash_rt.models.ora.vision_rtx import VisionTowerRtx

BF16 = torch.bfloat16
# fc1's GELU-bias epilogue writes fc2's MXFP8 operand directly (cuBLASLt D block scaling: the GELU output quantized
# from FP32 instead of from its BF16 rounding, cuBLASLt's UE8M0 rule; error vs FP32 0.04706 vs 0.04715 for the BF16
# path at the tower's fc1 shape, 338 -> 132 us per layer). 0: BF16 output + frt_hy_quant_mx8 (the RTX tower's values)
MX8_FC1 = int(os.environ.get("FRT_ORA_VISION_MX8_FC1", "1"))
# the qkv projection with the 2D RoPE in its epilogue (frt_hy_gemm_mx8_bias_rope: CUTLASS, q / k weight rows
# permuted into whole pairs; the values of cuBLASLt's bias GEMM + frt_hy_rope2d_qk_rows). 0: those two kernels
QKV_ROPE = int(os.environ.get("FRT_ORA_VISION_QKV_ROPE", "1"))
# fc2 into the residual on the same CUTLASS kernel (frt_hy_gemm_mx8_bias_res: cuBLASLt's bias + beta = 1 values on a
# fixed kernel; cuBLASLt picks the kernel variant of its algorithm at launch, 122 or 139 us per layer by process).
# 0: cuBLASLt
FC2_RES = int(os.environ.get("FRT_ORA_VISION_FC2_RES", "1"))
# the merger's two BF16 linears on CUTLASS 2-SM 256 x 256 tiles (frt_hy_gemm_bf16_bias: torch.addmm's values; its cuBLAS
# takes 384 x 160 tiles at 798 rows). 0: torch.addmm
MERGER_GEMM = int(os.environ.get("FRT_ORA_VISION_MERGER_GEMM", "1"))


class VisionTowerThor(VisionTowerRtx):
    def __init__(self, ckpt_dir, grids: list, device="cuda", prefix="model.visual.", attn=None):
        if not vision_rtx.FP8:
            raise ValueError("VisionTowerThor runs the MXFP8 block GEMMs (FRT_VISION_FP8=1)")
        if attn is None:
            raise ValueError("VisionTowerThor needs the Thor attention backend (attn=ThorAttnBackendOra)")
        super().__init__(ckpt_dir, grids, device, prefix)
        self.prepare_fp8()
        dev, N, H = self.dev, self.N, self.H
        self.attn = attn
        attn.bind_vision(self.fp8["qkv"], self.attn_out)
        self.x = torch.zeros(N, H, dtype=BF16, device=dev)                 # residual stream
        self.y = torch.zeros(N, H, dtype=BF16, device=dev)                 # merger LayerNorm output
        m2 = self.merge ** 2
        self.mz = torch.zeros(N // m2, self.m_fc1_w.shape[0], dtype=BF16, device=dev)
        # fc1 -> fc2 in MXFP8 (frt_hy_lt_gemm_mx8out): fc1's epilogue writes fc2's operand (values + UE8M0 scales);
        # its own input operand stays in fp8["xq"] / ["xsf"], so the output pair is separate
        Ip = self.fp8["Ip"]
        self.mx8_fc1 = MX8_FC1
        if MX8_FC1:
            self.xq2 = torch.empty(N * Ip, dtype=torch.uint8, device=dev)
            self.xsf2 = torch.zeros((N + 127) // 128 * 128 * ((Ip // 32 + 3) // 4 * 4), dtype=torch.uint8, device=dev)
        if MERGER_GEMM:
            self.m_fc1_w, self.m_fc2_w = self.m_fc1_w.contiguous(), self.m_fc2_w.contiguous()
        self.qkv_rope = QKV_ROPE and self.hd % 8 == 0
        if self.qkv_rope:   # the MXFP8 qkv weights (and biases) in the epilogue's row order
            from flash_rt.hardware.thor import hybrid_sm110
            perm = hybrid_sm110.bias_rope_perm(2 * self.heads, self.hd, 3 * H).to(dev)
            for blk, b8 in zip(self.blocks, self.fp8["blocks"]):
                b8["qkv"] = self._q8(blk["qkv_w"][perm].contiguous())
                b8["qkv_b"] = blk["qkv_b"][perm].contiguous()
            torch.cuda.synchronize()

    def _ln8(self, x: torch.Tensor, w, b, res=None):
        """As the RTX tower's (frt_hy_layernorm_mx8's values), one warp per row with 16-byte accesses
        (frt_hy_layernorm_mx8_rows): the block kernel quantizes a row with 36 of its 256 threads behind three barriers."""
        from flash_rt.hardware.blackwell import hybrid_sm120 as hy
        f = self.fp8
        hy.call("frt_hy_layernorm_mx8_rows", x.data_ptr(), x.stride(0), res.data_ptr() if res is not None else None,
                res.stride(0) if res is not None else 0, w.data_ptr(), b.data_ptr(), x.shape[0], x.shape[1], 1e-6,
                f["xq"].data_ptr(), f["xsf"].data_ptr(), torch.cuda.current_stream().cuda_stream, 0)

    def _args8(self, R, K, w8, bias, xq, xsf, gelu=0):
        from flash_rt.hardware.blackwell import hybrid_sm120 as hy
        wq, wsf = w8
        a = hy.LtGemmArgs()
        a.format, a.w, a.w_sf = hy.FP8, wq.data_ptr(), wsf.data_ptr()
        a.x, a.ldx, a.x_sf, a.alpha = xq.data_ptr(), K, xsf.data_ptr(), self.fp8["ones"].data_ptr()
        a.M, a.N, a.K = R, wq.shape[0], K
        a.bias, a.gelu = bias.data_ptr(), gelu
        a.split_k = 2
        return a

    def _gemm8(self, x: torch.Tensor, w8, bias, y: torch.Tensor, gelu=0, accumulate=0, pre=False, src=None):
        """As the RTX tower's, with Thor's choice for narrow outputs (cuBLASLt's second heuristic result: fc2 at 3192
        rows 138.9 -> 116.0 us; the RTX rule takes a split-K algorithm, which SM 11.0's heuristic does not offer).
        src: the operand pair (values, scales) when it is not fp8["xq"] / ["xsf"]."""
        from flash_rt.hardware.blackwell import hybrid_sm120 as hy
        f = self.fp8
        R, K = x.shape
        s = torch.cuda.current_stream()
        if not pre:
            hy.call("frt_hy_quant_mx8", x.data_ptr(), x.stride(0), R, K, f["xq"].data_ptr(), f["xsf"].data_ptr(),
                    s.cuda_stream, 0)
        xq, xsf = src if src is not None else (f["xq"], f["xsf"])
        a = self._args8(R, K, w8, bias, xq, xsf, gelu)
        a.y, a.ldy, a.out_f32, a.accumulate = y.data_ptr(), y.stride(0), 0, accumulate
        hy._lt(a, s)

    def _gemm8_mx8out(self, R, K, w8, bias, gelu):
        """fc1: MXFP8 operand in fp8["xq"] / ["xsf"] -> epi(...) as fc2's MXFP8 operand in xq2 / xsf2."""
        import ctypes
        from flash_rt.hardware.blackwell import hybrid_sm120 as hy
        a = self._args8(R, K, w8, bias, self.fp8["xq"], self.fp8["xsf"], gelu)
        a.y, a.ldy = self.xq2.data_ptr(), w8[0].shape[0]
        rc = hy.lib().frt_hy_lt_gemm_mx8out(ctypes.byref(a), self.xsf2.data_ptr(), self.fp8["m"].data_ptr(),
                                            torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"frt_hy_lt_gemm_mx8out failed ({rc})")

    def forward(self) -> torch.Tensor:
        """self.inp [N, 3 * 2 * 16 * 16] -> self.result [N / 4, out]."""
        from flash_rt.hardware.blackwell import hybrid_sm120 as hy
        N, Hh, hd, H = self.N, self.heads, self.hd, self.H
        sh = torch.cuda.current_stream().cuda_stream
        f8 = self.fp8
        x, y = self.x, self.y
        torch.addmm(self.patch_b, self.inp, self.patch_w.t(), out=x)       # = F.linear(inp, w, b)
        x.add_(self.pos)
        for bi, blk in enumerate(self.blocks):
            b8 = f8["blocks"][bi]
            self._ln8(x, blk["n1w"], blk["n1b"])
            qkv = f8["qkv"]
            if self.qkv_rope:
                wq, wsf = b8["qkv"]
                hy.call("frt_hy_gemm_mx8_bias_rope", f8["xq"].data_ptr(), f8["xsf"].data_ptr(), wq.data_ptr(),
                        wsf.data_ptr(), b8["qkv_b"].data_ptr(), self.cos.data_ptr(), self.sin.data_ptr(),
                        qkv.data_ptr(), qkv.stride(0), N, qkv.shape[1], H, 2 * Hh * hd, hd, 192, sh, 0)
            else:
                self._gemm8(y, b8["qkv"], b8["qkv_b"], qkv, pre=True)
                hy.call("frt_hy_rope2d_qk_rows" if hd % 4 == 0 else "frt_hy_rope2d_qk", qkv.data_ptr(), N, Hh, hd,
                        self.cos.data_ptr(), self.sin.data_ptr(), sh, 0)
            self.attn.run("vision", bi, N, stream=sh)
            a = f8["a"]
            self._gemm8(self.attn_out, b8["proj"], b8["proj_b"], a)
            self._ln8(x, blk["n2w"], blk["n2b"], res=a)
            m = f8["m"]
            if self.mx8_fc1:
                self._gemm8_mx8out(N, H, b8["fc1"], b8["fc1_b"], gelu=1)
                if FC2_RES:
                    wq, wsf = b8["fc2"]
                    hy.call("frt_hy_gemm_mx8_bias_res", self.xq2.data_ptr(), self.xsf2.data_ptr(), wq.data_ptr(),
                            wsf.data_ptr(), b8["fc2_b"].data_ptr(), x.data_ptr(), x.stride(0), N, H, m.shape[1], 192,
                            sh, 0)
                else:
                    self._gemm8(m, b8["fc2"], b8["fc2_b"], x, accumulate=1, pre=True, src=(self.xq2, self.xsf2))
            else:
                self._gemm8(y, b8["fc1"], b8["fc1_b"], m, gelu=1, pre=True)
                self._gemm8(m, b8["fc2"], b8["fc2_b"], x, accumulate=1)
        hy.call("frt_hy_layernorm_res", x.data_ptr(), H, None, 0, self.m_nw.data_ptr(), self.m_nb.data_ptr(),
                y.data_ptr(), H, N, H, 1e-6, sh, 0)
        ym = y.view(-1, H * self.merge ** 2)
        if MERGER_GEMM:
            hy.call("frt_hy_gemm_bf16_bias", ym.data_ptr(), self.m_fc1_w.data_ptr(), self.m_fc1_b.data_ptr(),
                    self.mz.data_ptr(), ym.shape[0], self.mz.shape[1], ym.shape[1], sh, 0)
        else:
            torch.addmm(self.m_fc1_b, ym, self.m_fc1_w.t(), out=self.mz)
        torch.ops.aten.gelu.out(self.mz, approximate="none", out=self.mz)   # = F.gelu (erf)
        if MERGER_GEMM:
            hy.call("frt_hy_gemm_bf16_bias", self.mz.data_ptr(), self.m_fc2_w.data_ptr(), self.m_fc2_b.data_ptr(),
                    self.result.data_ptr(), self.mz.shape[0], self.result.shape[1], self.mz.shape[1], sh, 0)
        else:
            torch.addmm(self.m_fc2_b, self.mz, self.m_fc2_w.t(), out=self.result)
        return self.result
