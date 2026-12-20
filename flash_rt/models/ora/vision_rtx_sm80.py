"""Ora's vision tower on SM 8.0 (A100 / A800): the BF16 tower.

The tower, its grid tensors and its numerics are models/ora/vision_rtx.py's with the MXFP8 block GEMMs off (SM 8.0
has no FP8 tensor cores): every linear multiplies the checkpoint's BF16 weights by BF16 activations, the LayerNorm /
RoPE / attention kernels are the hybrid library's (built for sm_80).
"""
from __future__ import annotations

from flash_rt.models.ora.vision_rtx import VisionTowerRtx


class VisionTowerRtxSm80(VisionTowerRtx):
    def prepare_fp8(self):
        """No MXFP8 copies on this target: ``forward`` then takes the BF16 path of every block."""
        self.fp8 = None
