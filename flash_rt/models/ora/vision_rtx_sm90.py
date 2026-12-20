"""Ora's vision tower on SM 9.0 (H100 / H200): the BF16 tower of models/ora/vision_rtx_sm80.py with its linears on
the SM90 GEMM (warpgroup MMA; the same values bit for bit)."""
from __future__ import annotations

from flash_rt.hardware.rtx import hybrid_sm90
from flash_rt.models.ora.vision_rtx_sm80 import VisionTowerRtxSm80


class VisionTowerRtxSm90(VisionTowerRtxSm80):
    gemm = staticmethod(hybrid_sm90.gemm_bf16)
