"""Ora robot policy on SM 9.0 (H100 / H200): one resident episode, the official streaming semantics, native FlashRT
kernels.

The step program is the RTX one (models/ora/program_rtx.py, ``OraRtx``) with the SM 8.0 program's numerics
(models/ora/pipeline_rtx_sm80.py: rows of 16 or fewer read the checkpoint's weights exactly with BF16 activations,
long rows run in the ``"s8"`` mode -- INT8 x INT8, two activation groups -- or on the exact BF16 image); this module
supplies the SM 9.0 hardware parts: the hybrid library built for sm_90a (:mod:`flash_rt.hardware.rtx.hybrid_sm90`),
``HybridDecoderRtxSm90`` and ``VisionTowerRtxSm90``. See docs/ora_rtx_sm90.md.
"""
from __future__ import annotations

import dataclasses
import os

from flash_rt.hardware.rtx import hybrid_sm90
from flash_rt.models.ora.pipeline_rtx_sm80 import OraRtxSm80, TurnResult, ora_sm80_options  # noqa: F401
from flash_rt.models.ora.vision_rtx_sm90 import VisionTowerRtxSm90
from flash_rt.models.qwen3_5.pipeline_rtx import DecoderOptions
from flash_rt.models.qwen3_5.pipeline_rtx_sm90 import HybridDecoderRtxSm90


def ora_sm90_options() -> DecoderOptions:
    """The SM 8.0 options (ora_sm80_options). Programmatic dependent launch is on for the short rows' kernels
    (hybrid_sm90.PDL) except the rows GEMMs themselves: started under their predecessor's tail they take its SMs
    (H100: an action turn 12.6 ms without, 14.0 ms with; FRT_SM90_GEMM_PDL_ROWS=1 to try)."""
    o = ora_sm80_options()
    lin = dataclasses.replace(o.linear, gemm_pdl_rows=int(os.environ.get("FRT_SM90_GEMM_PDL_ROWS", "0")))
    return dataclasses.replace(o, linear=lin)


class OraRtxSm90(OraRtxSm80):
    """long_rows: "fp8" (default: FP8 weights against FP8 activations per row on the FP8 tensor cores, the other
    weights on INT8), "s8" (INT8 for every weight) or "bf16" (the exact images). One mode per process."""
    options = staticmethod(ora_sm90_options)
    hw = hybrid_sm90
    backend = hybrid_sm90.BACKEND

    def _make_decoder(self, w, max_seq: int, device):
        return HybridDecoderRtxSm90(w, max_seq=max_seq, prefill_chunk=self.turn_rows_max, taps=self.taps, device=device,
                                    opt=self.opt)

    def _make_vision(self, policy_dir, device):
        return VisionTowerRtxSm90(policy_dir, self.prep.grids, device)
