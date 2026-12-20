"""Ora robot policy on SM 8.0 (A100 / A800): one resident episode, the official streaming semantics, native FlashRT
kernels.

The step program is the RTX one (models/ora/program_rtx.py, ``OraRtx``: observe -> route -> act / think / think_spec,
the official sampler, repeat guard, eviction and DFlash 2 verification, sessions, CUDA graphs over fixed buffers);
this module supplies the SM 8.0 hardware parts:

* kernels: the hybrid library built for sm_80 (:mod:`flash_rt.hardware.rtx.hybrid_sm80`, bound before anything else
  is constructed);
* the decoder and the tower: ``HybridDecoderRtxSm80``, ``VisionTowerRtxSm80``;
* options: Ora's RTX choices (``ora_options``) without the FP8 / FP4 activation paths. The checkpoint is the mixed
  NVFP4 / FP8 one. Rows of 16 or fewer read its weights exactly and keep BF16 activations (W4A16 / W8A16); long
  rows (prefill) run on the INT8 tensor cores by default (``long_rows="s8"``) or on the exact BF16 image
  (``long_rows="bf16"``), see docs/ora_rtx_sm80.md.
"""
from __future__ import annotations

import dataclasses

from flash_rt.hardware.rtx import hybrid_sm80
from flash_rt.models.ora.program_rtx import OraRtx, TurnResult, ora_options  # noqa: F401  (TurnResult re-exported)
from flash_rt.models.ora.vision_rtx_sm80 import VisionTowerRtxSm80
from flash_rt.models.qwen3_5.pipeline_rtx import DecoderOptions
from flash_rt.models.qwen3_5.pipeline_rtx_sm80 import HybridDecoderRtxSm80


def ora_sm80_options() -> DecoderOptions:
    """Ora's options with SM 8.0's paths: BF16 activations everywhere (rows GEMM up to 16 rows, exact BF16 weight
    images beyond), no programmatic dependent launch, the hybrid library's long-row attention. cuBLASLt never
    splits K (lt_split_k -1: one FP32 accumulator per output; its default for narrow outputs over a long K adds
    partial sums rounded to BF16)."""
    o = ora_options()
    lin = dataclasses.replace(o.linear, fp4_rows=0, lt_nvfp4_from=17, fp8_long="w8a16", nvfp4_long="w4a16",
                              lt_split_k=-1, gemm_pdl_rows=0)
    return dataclasses.replace(o, linear=lin, prefill_attn=True, norm_quant=False, mlp_fused_quant=False,
                               fp4_fused_ops=False)


class OraRtxSm80(OraRtx):
    options = staticmethod(ora_sm80_options)
    hw = hybrid_sm80                    # the binding module (the SM 9.0 program names its own)
    backend = hybrid_sm80.BACKEND

    def __init__(self, policy_dir, drafter_dir=None, max_seq: int = 16384, camera_shapes=((450, 600),) * 3,
                 action_temperature: float = 0.05, action_top_k: int = 25, max_text_tokens: int = 2048,
                 embed_on_host: bool = True, device="cuda", long_rows: str | None = None,
                 max_turn_rows: int | None = None):
        """long_rows: "s8" (default; env FRT_SM80_LONG) or "bf16" -- the operands of the prefill GEMMs. One mode per
        process."""
        self.hw.bind(device)
        self.hw.set_long_rows(long_rows)
        self.long_rows = self.hw.long_mode()
        super().__init__(policy_dir, drafter_dir, max_seq=max_seq, camera_shapes=camera_shapes,
                         action_temperature=action_temperature, action_top_k=action_top_k,
                         max_text_tokens=max_text_tokens, embed_on_host=embed_on_host, device=device,
                         max_turn_rows=max_turn_rows)
        if self.drafter is not None:   # the drafter's long-row (context) weights
            for lin in _linears(self.drafter):
                self.hw.prepare_long(lin)

    def _make_decoder(self, w, max_seq: int, device):
        return HybridDecoderRtxSm80(w, max_seq=max_seq, prefill_chunk=self.turn_rows_max, taps=self.taps, device=device,
                                    opt=self.opt)

    def _make_vision(self, policy_dir, device):
        return VisionTowerRtxSm80(policy_dir, self.prep.grids, device)


def _linears(obj) -> list:
    """The Linear objects a drafter holds (attributes and per-layer dictionaries)."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    out = [v for v in vars(obj).values() if isinstance(v, hy.Linear)]
    for L in getattr(obj, "layers", []):
        out += [v for v in L.values() if isinstance(v, hy.Linear)]
    return out
