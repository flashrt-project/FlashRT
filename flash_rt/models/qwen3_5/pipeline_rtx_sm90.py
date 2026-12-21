"""Qwen3.5-family hybrid decoder (gated DeltaNet + gated attention) on SM 9.0 (H100 / H200).

The decoder is the SM 8.0 one (models/qwen3_5/pipeline_rtx_sm80.py: the RTX decoder program with BF16 activations
on the short rows and the "s8" / "bf16" long-row modes) on the hybrid library built for sm_90a
(:mod:`flash_rt.hardware.rtx.hybrid_sm90`):

* long rows on the SM90 GEMM (warpgroup MMA, operands by TMA): the same values bit for bit;
* programmatic dependent launch on the short rows (decode, verification: a kernel's weight prologue runs under its
  predecessor's tail), off on the long rows, where an early dependent only takes SMs from the kernel it waits for
  (H100, in-process A / B: a prefill of 917 rows 27.4 ms without, 28.6 ms with).
"""
from __future__ import annotations

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.hardware.rtx import hybrid_sm90
from flash_rt.models.qwen3_5.pipeline_rtx import DecoderOptions
from flash_rt.models.qwen3_5.pipeline_rtx_sm80 import HybridDecoderRtxSm80
from flash_rt.models.qwen3_5.pipeline_rtx_sm80 import check_options as _check_sm80


def check_options(opt: DecoderOptions):
    """Raise unless `opt` keeps to the paths SM 9.0 has: SM 8.0's, with programmatic dependent launch allowed."""
    import dataclasses
    _check_sm80(dataclasses.replace(opt, linear=dataclasses.replace(opt.linear, gemm_pdl_rows=0)))


class HybridDecoderRtxSm90(HybridDecoderRtxSm80):
    linear_cls = hybrid_sm90.Linear   # long rows on the SM90 GEMM
    hw = hybrid_sm90
    check = staticmethod(check_options)

    def rows(self, R: int, mode: int, *args, **kw):
        calls = super().rows(R, mode, *args, **kw)
        if R <= hy.Linear.ROWS_MAX or hybrid_sm90.PDL_LONG:
            return calls

        def plainly(call):       # the long rows' kernels are launched without programmatic dependent launch
            def run():
                was, hy.PDL = hy.PDL, 0
                try:
                    call()
                finally:
                    hy.PDL = was
            return run
        return [plainly(c) for c in calls]
