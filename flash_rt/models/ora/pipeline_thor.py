"""Ora robot policy on Jetson AGX Thor (SM 11.0): one resident episode, the official streaming semantics, native
FlashRT kernels.

The step program is the RTX one (models/ora/program_rtx.py, ``OraRtx``: observe -> route -> act / think / think_spec,
the official sampler, repeat guard, eviction and DFlash 2 verification, as CUDA graphs over fixed buffers); this
module supplies Thor's hardware parts:

* kernels: the hybrid library built for sm_110a (:mod:`flash_rt.hardware.thor.hybrid_sm110`, bound before anything
  else is constructed);
* attention: the Thor backend (:mod:`flash_rt.hardware.thor.attn_backend_ora`) for the vision tower and long-row
  decoder attention (FA4 on tcgen05), the hybrid rows kernel for decode / verification rows;
* the decoder, the tower and the camera preprocessing: ``HybridDecoderThor``, ``VisionTowerThor``,
  ``CameraPatchesThor`` (one kernel per camera, the values of ``CameraPrep``);
* options: Ora's RTX choices (``ora_options``) with the 9..16-row NVFP4 calls on cuBLASLt W4A4 (no warp-level
  block-scaled MMA on SM 11.0) and the long-row attention on the backend.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.hardware.thor import hybrid_sm110
from flash_rt.hardware.thor.attn_backend_ora import ThorAttnBackendOra, make_ora_attention_spec
from flash_rt.models.ora.image_rtx import CameraPrep, smart_resize
from flash_rt.models.ora.image_thor import CameraPatchesThor
from flash_rt.models.ora.program_rtx import OraRtx, TurnResult, ora_options  # noqa: F401  (TurnResult re-exported)
from flash_rt.models.ora.vision_rtx import VisionTowerRtx
from flash_rt.models.ora.vision_thor import VisionTowerThor
from flash_rt.models.qwen3_5.pipeline_rtx import DecoderOptions
from flash_rt.models.qwen3_5.pipeline_thor import HybridDecoderThor

# FA4 tiles of the two attention sites. FA4 takes 128 x 128 on SM 11.0 whatever the head dim; narrower key tiles are
# faster here: vision (16 x 72, 3 x 1064 patches) 406 -> 389 us per layer with 128 x 64, prefill (16 / 4 x 256, 920
# rows over 2000 keys) 239 -> 190 us per layer with 128 x 96 (128 x 64: 212; 128 x 80 and 128 x 48 hang on SM 11.0).
# A different tile changes the summation order: the values move by rounding (checked on the teacher-forced probes
# against a minimal-perturbation self-control, docs/ora_thor_sm110.md). 0: FA4's defaults (the bitwise reference).
FA4_TILES = int(os.environ.get("FRT_ORA_FA4_TILES", "1"))
# Vision also takes two Q tiles per CTA (q_stage 2, FA4's choice on SM 10.0; it keeps 1 on SM 11.0): each row's
# arithmetic is unchanged (the same values), 388 -> 272 us per layer. hd 256 (prefill) does not fit two Q tiles.
VISION_FA4 = {"q_stage": 2, **({"tile_mn": (128, 64)} if FA4_TILES else {})}
PREFILL_FA4 = {"tile_mn": (128, 96)} if FA4_TILES else {}


# decode post-attention RMSNorm inside the gate|up rows GEMM (the strided norm's values); 0: the norm kernel
GU_ROWS_NORM = int(os.environ.get("FRT_ORA_GU_ROWS_NORM", "1"))
# prefill gated norms: the FP32 SiLU of a BF16 z by table lookup (the expression's values); 0: the expression
SILU_TABLE = int(os.environ.get("FRT_ORA_SILU_TABLE", "1"))
# VALUE-CHANGING, on by default: the action passes stream NVFP4 images of the per-row-scaled FP8 projections (input
# projections qkvz / qkv, output projections out / o; ~0.9 GB fewer bytes per decode pass) -- 1: all four kinds; or a
# comma list of kinds; 0: FP8 everywhere (the exact build). The prefill keeps FP8. Checked as an S-class change
# (tools/batch_sgate.sh: teacher-forced probes against the exact build and a minimal-perturbation self-control)
_DF4 = os.environ.get("FRT_ORA_DECODE_FP4", "1").strip()
DECODE_FP4 = (("qkvz", "qkv", "out", "o") if _DF4 == "1" else
              tuple(k for k in _DF4.split(",") if k in ("qkvz", "qkv", "out", "o")) if _DF4 not in ("", "0") else ())
# rows calls of at most this many rows take the NVFP4 images: 4 (default) = the action passes of one session (1 row)
# or of a shared action turn (2..4 sessions, each row the bits of a 1-row call), which is where the images are taken
# under the default scope; 16 with scope "all" also takes the verification rounds of the reasoning text (KL 0.029
# against the self-control's 0.021: above the noise floor, a separate opt-in)
DECODE_FP4_ROWS = int(os.environ.get("FRT_ORA_DECODE_FP4_ROWS", "4"))
# where the images are streamed: "action" (default) = only inside the action program (slots 1..4, graph or eager), so
# every reasoning-text row keeps FP8; "all" = every rows call within DECODE_FP4_ROWS
DECODE_FP4_SCOPE = os.environ.get("FRT_ORA_DECODE_FP4_SCOPE", "action")


def ora_thor_options() -> DecoderOptions:
    """Ora's options with Thor's paths: no rows FP4 (cuBLASLt W4A4 at 9..16 NVFP4 rows); long-row attention on the
    backend; decode gate|up on the rows GEMM with tiles per block by the kernel's rule (both choices measured on SM 12:
    on Thor 1 tile per block streams gate|up at 234 GB/s, the rule's 4 at 246, and the persistent gate|up + SiLU
    kernel is slower than rows GEMM + SiLU: action turn 91.5 vs 86.3 ms); narrow long-row outputs on cuBLASLt's second
    heuristic result (no split-K algorithm is offered on SM 11.0; the second is 15-19% faster at 920 rows); long-row
    GEMMs with their next step in the epilogue (same values; at 920 rows per layer gate|up + SwiGLU + down operand
    338 vs 611 us, output projection + residual + post norm 199 vs 348 us)."""
    o = ora_options()
    return dataclasses.replace(o, linear=dataclasses.replace(o.linear, fp4_rows=0, tpb_short=False, rows_gu=False,
                                                          lt_split_k=2, rows_copy_max_rows=DECODE_FP4_ROWS),
                               gu_norm=False, prefill_attn=True,
                               fused_epilogues=True, gu_rows_norm=GU_ROWS_NORM, decode_fp4=DECODE_FP4,
                               silu_table=bool(SILU_TABLE))


def image_groups(grids) -> list:
    """Consecutive cameras with equal patch grids -> [(first patch row, images, patches per image)] (the tower's
    attention groups)."""
    out, o, i = [], 0, 0
    while i < len(grids):
        j = i
        while j < len(grids) and grids[j] == grids[i]:
            j += 1
        P = grids[i][0] * grids[i][1]
        out.append((o, j - i, P))
        o += (j - i) * P
        i = j
    return out


class OraThor(OraRtx):
    options = staticmethod(ora_thor_options)
    backend = hybrid_sm110.BACKEND   # the sm_110a hybrid library, bound in __init__ before anything else
    vision_fa4 = VISION_FA4          # FA4 forward options of the two attention sites (a subclass: its card's)
    prefill_fa4 = PREFILL_FA4
    decoder_cls = HybridDecoderThor
    # the BF16 tower of the unquantized release with its attention on FA4 (models/ora/vision_thor_bf16.py); False:
    # the RTX tower's own attention kernel
    bf16_tower_fa4 = False
    # ... its LayerNorms by rows (the same values); None: FRT_ORA_BF16_TOWER_NORM_ROWS, off
    bf16_tower_norm_rows = None

    def __init__(self, policy_dir, drafter_dir=None, max_seq: int = 16384, camera_shapes=((450, 600),) * 3,
                 action_temperature: float = 0.05, action_top_k: int = 25, max_text_tokens: int = 2048,
                 embed_on_host: bool = True, device="cuda", max_turn_rows: int | None = None):
        hybrid_sm110.bind(device)
        self._camera_shapes = tuple(tuple(s) for s in camera_shapes)
        super().__init__(policy_dir, drafter_dir, max_seq=max_seq, camera_shapes=camera_shapes,
                         action_temperature=action_temperature, action_top_k=action_top_k,
                         max_text_tokens=max_text_tokens, embed_on_host=embed_on_host, device=device,
                         max_turn_rows=max_turn_rows)
        self._fp4_action_only = bool(DECODE_FP4) and DECODE_FP4_SCOPE == "action"
        if self._fp4_action_only:
            hy.set_rows_copy(False)   # on only inside the action program (_action_slots)

    def _action_slots(self):
        if not getattr(self, "_fp4_action_only", False):
            return super()._action_slots()
        with hy.rows_copy_scope(True):
            return super()._action_slots()

    def _act_batch_slots(self, sessions):
        if not getattr(self, "_fp4_action_only", False):
            return super()._act_batch_slots(sessions)
        with hy.rows_copy_scope(True):   # the shared action turn takes the images a 1-row turn takes
            return super()._act_batch_slots(sessions)

    def _make_decoder(self, w, max_seq: int, device):
        L, g = self.L, w.geo
        vcfg = json.loads((Path(self.dir) / "config.json").read_text())["vision_config"]
        f = L.patch * L.merge
        grids = []
        for h, w_ in self._camera_shapes:
            rh, rw = smart_resize(h, w_, f)
            grids.append((rh // L.patch, rw // L.patch))
        self._grids = grids
        heads = vcfg["num_heads"]
        spec = make_ora_attention_spec(
            vision_groups=image_groups(grids), vision_heads=heads, vision_head_dim=vcfg["hidden_size"] // heads,
            vision_layers=vcfg["depth"], heads=g.heads, kv_heads=g.kv_heads, head_dim=g.head_dim,
            attn_layers=len(g.attn_layers), max_rows=self.turn_rows_max, max_seq=max_seq, vision_fa4=self.vision_fa4,
            prefill_fa4=self.prefill_fa4)
        self.attn = ThorAttnBackendOra(spec)
        self._spec_kw = dict(vision_heads=heads, vision_head_dim=vcfg["hidden_size"] // heads,
                             vision_layers=vcfg["depth"], heads=g.heads, kv_heads=g.kv_heads, head_dim=g.head_dim,
                             attn_layers=len(g.attn_layers), max_rows=self.turn_rows_max, max_seq=max_seq,
                             vision_fa4=self.vision_fa4, prefill_fa4=self.prefill_fa4)
        return self.decoder_cls(w, max_seq=max_seq, prefill_chunk=self.turn_rows_max, taps=self.taps, device=device,
                                opt=self.opt, attn=self.attn)

    def _make_vision_batch(self, sessions: int):
        """OraRtx._make_vision_batch with this target's patches kernel and tower (an attention backend of its own
        for the images of `sessions` observations)."""
        L = self.L
        prep = CameraPrep(list(self._camera_shapes) * sessions, L.patch, L.merge, L.tpatch, self.dev)
        patches = CameraPatchesThor(prep)
        if type(self.vision) is VisionTowerRtx:      # the BF16 tower (_make_vision)
            tower = VisionTowerRtx(self.dir, prep.grids, self.dev, fp8=False)
        elif not self.vision.use_fp8:                # ... with its attention on this target's backend
            attn = ThorAttnBackendOra(make_ora_attention_spec(vision_groups=image_groups(prep.grids),
                                                              **self._spec_kw))
            kw = {"norm_rows": self.vision.norm_fn.endswith("_rows")} if hasattr(self.vision, "norm_fn") else {}
            tower = type(self.vision)(self.dir, prep.grids, self.dev, attn=attn, **kw)
        else:
            attn = ThorAttnBackendOra(make_ora_attention_spec(vision_groups=image_groups(prep.grids),
                                                              **self._spec_kw))
            tower = VisionTowerThor(self.dir, prep.grids, self.dev, attn=attn)
        tower.inp = prep.patches

        def run():
            patches.run()
            return tower.forward()
        return prep, tower, run

    def _vision(self):
        self.patches.run()
        return self.vision.forward()

    def _make_vision(self, policy_dir, device):
        if [tuple(x) for x in self.prep.grids] != [tuple(x) for x in self._grids]:
            raise RuntimeError(f"camera grids {self.prep.grids} != attention spec grids {self._grids}")
        self.patches = CameraPatchesThor(self.prep)   # frames -> patches in one kernel per camera
        if self._bf16_tower(policy_dir):
            # the unquantized release: the RTX tower in BF16 (this target's tower is the MXFP8 one). Its passes over
            # several sessions' cameras have not been measured to give a session its own bits: a pass per session
            self.batch_vision = False
            if self.bf16_tower_fa4:   # the tower's attention on this target's backend (FA4)
                from flash_rt.models.ora.vision_thor_bf16 import VisionTowerThorBf16
                return VisionTowerThorBf16(policy_dir, self.prep.grids, device, attn=self.attn,
                                           norm_rows=self.bf16_tower_norm_rows)
            return VisionTowerRtx(policy_dir, self.prep.grids, device, fp8=False)
        v = VisionTowerThor(policy_dir, self.prep.grids, device, attn=self.attn)
        if [tuple(x) for x in v.groups] != [tuple(x) for x in image_groups(self._grids)]:
            raise RuntimeError("vision tower groups differ from the attention spec")
        return v
