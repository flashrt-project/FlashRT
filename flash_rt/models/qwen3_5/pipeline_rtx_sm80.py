"""Qwen3.5-family hybrid decoder (gated DeltaNet + gated attention) on SM 8.0 (A100 / A800).

The decoder program is the RTX one (models/qwen3_5/pipeline_rtx.py: ``rows(R, mode)``, COMMIT / PEEK / fold, the
same state layout and the same hybrid-library kernels, built for sm_80 by :mod:`flash_rt.hardware.rtx.hybrid_sm80`).
SM 8.0 has BF16 tensor cores only, so:

* activations are BF16 on every path; every weight is the checkpoint's, read exactly: rows of 16 or fewer through the
  rows GEMM (the codes dequantized in registers), longer rows through the weight's exact BF16 image on the SM80 GEMM
  (``hybrid_sm80.Linear``: one FP32 accumulator per output, scales and rounding as the rows GEMM's; the images are
  made at load);
* 9..16 NVFP4 rows (verification) run on the rows GEMM like the shorter ones (no rows FP4 kernel);
* the long-row steps that write a quantized operand (``norm_quant``, ``mlp_fused_quant``, ``fp4_fused_ops``) are off;
* long-row attention is the hybrid library's ``frt_hy_attn_prefill`` (mma.sync on BF16).
"""
from __future__ import annotations

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.hardware.rtx import hybrid_sm80
from flash_rt.models.qwen3_5.pipeline_rtx import DecoderOptions, HybridDecoderRtx, _p
from flash_rt.models.qwen3_5.weights_rtx import DecoderWeights


def check_options(opt: DecoderOptions):
    """Raise unless `opt` keeps to the paths SM 8.0 has."""
    lin = opt.linear
    bad = []
    if lin.fp4_rows:
        bad.append("linear.fp4_rows (no rows FP4 kernel)")
    if lin.fp8_long != "w8a16" or lin.nvfp4_long != "w4a16":
        bad.append('linear.fp8_long / nvfp4_long (must be "w8a16" / "w4a16")')
    if lin.lt_nvfp4_from <= hy.Linear.ROWS_MAX:
        bad.append("linear.lt_nvfp4_from (rows of 16 or fewer run on the rows GEMM)")
    if lin.gemm_pdl_rows:
        bad.append("linear.gemm_pdl_rows (no programmatic dependent launch)")
    if opt.norm_quant or opt.mlp_fused_quant or opt.fp4_fused_ops:
        bad.append("norm_quant / mlp_fused_quant / fp4_fused_ops (quantized operands)")
    if bad:
        raise ValueError("SM 8.0 decoder options: " + "; ".join(bad))


class HybridDecoderRtxSm80(HybridDecoderRtx):
    linear_cls = hybrid_sm80.Linear   # long rows on the SM80 GEMM
    hw = hybrid_sm80                  # the binding module
    check = staticmethod(check_options)

    def __init__(self, w: DecoderWeights, max_seq: int, prefill_chunk: int = 1024, taps=(), device="cuda",
                 opt: DecoderOptions | None = None):
        if opt is None:
            raise ValueError("HybridDecoderRtxSm80 needs the model's SM 8.0 options")
        self.check(opt)
        self.hw.bind(device)
        if opt.linear.rows_gu:   # the decode gate|up kernel reads the block scales in the units layout
            for L in w.layers:
                for pw in L.gu:
                    hybrid_sm80.unit_scales(pw)
        super().__init__(w, max_seq, prefill_chunk=prefill_chunk, taps=taps, device=device, opt=opt)
        g = self.g
        if opt.prefill_attn and not (g.heads == 4 * g.kv_heads and g.head_dim == 256):
            raise ValueError("the long-row attention kernel covers heads == 4 kv_heads, head_dim 256")
        for d in self.gemms:   # the long-row images, now rather than inside the first prefill
            for lin in d.values():
                self.hw.prepare_long(lin)

    def _prefill_attn(self, j, R, T, sh):
        """Long-row attention on the SM80 kernel (32 query rows per block: half the K / V copies and per-tile work
        of the library's kernel per product, which matters once the cached prefix is long). FRT_SM80_ATTN=0: the
        library's."""
        if not hybrid_sm80.ATTN:
            return super()._prefill_attn(j, R, T, sh)
        g = self.g
        if getattr(self, "pf_o", None) is None:
            sms = torch.cuda.get_device_properties(self.dev).multi_processor_count
            items = max(4 * self.Rm * g.heads, 2 * sms * 128)
            self.pf_o = torch.empty(items * g.head_dim, dtype=torch.float32, device=self.dev)
            self.pf_ml = torch.empty(items * 2, dtype=torch.float32, device=self.dev)
            self.pf_ctr = torch.zeros(((self.Rm + 15) // 16) * g.kv_heads, dtype=torch.int32, device=self.dev)
        hy.call("frt_hy_attn_prefill_sm80", _p(self.q), g.heads * g.head_dim, _p(self.k_cache[j]), _p(self.v_cache[j]),
                _p(self.mix), self.mix.stride(0), _p(self.pf_o), _p(self.pf_ml), _p(self.pf_ctr), R, T, g.heads,
                g.kv_heads, g.head_dim, 0, self.scale, sh, 0)
