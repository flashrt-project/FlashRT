"""GR00T N1.7 on RTX, FP8 backbone: several observations in one pass.

Each row is computed as the single-sample frontend computes it: the FP8
backbone with the FP16 image path (``groot_n17_rtx_fp8``), then the action
head of the frontend's tier -- the bf16 DiT with FP8 FFN and self-attention
QKV (:class:`GrootN17Fp8Batch`), or the DiT and the cross K/V on NVFP4
(``groot_n17_rtx_fp4``, :class:`GrootN17Nvfp4Batch`). The same weights, the
same calibrated scales, the same kernels, on more rows, with the GEMM
algorithms and the attention's key splits chosen to be the same for any
number of rows (below); :func:`for_frontend` picks the class.

Layout. A call's prompts share their image layout (where the image rows sit
and the views' grids, the views before the task text) and differ in the
length of their text tail. Each sample gets
``R`` prompt rows, ``R`` the longest prompt of the call; the rows past a
sample's length hold a pad token. No real row reads them, nor another
sample's rows:

  * the LLM is causal and the pad rows come after the real ones;
  * the VL self-attention reads each sample's valid rows (FA2 ``seqused_k``);
  * the DiT attends per sample: its 41 rows to themselves, to its 128 image
    rows, or to its text rows (each sample's rows past the images, the pad
    rows last; each sample's valid count from device memory).

So the prompt lengths are data: one CUDA graph per (samples, R), kept in a
small LRU.

Each row is computed in one arithmetic whatever the call (``row_invariant``,
the default): its result does not depend on the number of samples, on
``R`` or on the other rows. A GEMM's output bits are fixed by its algorithm
(how it splits the inner dimension and orders the terms), and the library
picks the algorithm from the rows; here every GEMM runs the algorithm the
frontend's runner picks for one row count (``GemmRunner.*_at``, run by the
fastest algorithm with the same bits): the image path's, the DiT's and the
action head's for a number of samples' fixed rows (``REFERENCE_SAMPLES``),
the LLM's and the VL self-attention's for ``PROMPT_SELECT_ROWS`` and the
text K/V's for ``TEXT_SELECT_ROWS`` (a prompt's rows vary). The LLM attention sums a row's
keys in one pass (no split-KV, whose split count would follow the launch's
size). On the NVFP4 tier the DiT's skinny GEMMs and their consumers compute
each row on its own in a fixed order, in one tile configuration
(``SKINNY_CFG_SAMPLES``) for any number of samples, the DiT attention runs
each sample as the single kernel does
(``nvfp4_skinny_partials_attention_batched``), and the cross K/V GEMM has
one tile shape and no K split.

That arithmetic is the frontend's but for the GEMM algorithms picked at
other row counts (the prompt rows', the FP8 GEMMs'), the LLM attention's
single pass and the NVFP4 DiT's tile configuration, so one sample's result
is close to the frontend's but not its bits. With
``row_invariant=False`` the GEMMs run the frontend's algorithms for the
call's rows, the LLM attention splits as the frontend's, and one sample (of
``R`` its length) is the frontend bit for bit; more samples then move a row
(other GEMM algorithms, another split count; through the FP8 steps on
LIBERO frames up to ~6e-4 of 1 - cosine of the used actions at 16 samples).

The batch reads a reference frontend: one of the prompt layout, prompted and
run once (its weights, its baked scales and the action head's quantized
weights; on NVFP4 also its cross K/V activation scales). It holds that
frontend, a prompted one, so its scales cannot change while the batch lives.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict

import torch

from flash_rt.models.groot_n17.pipeline_rtx_fp8 import VLSA_FC2_MIN_ROWS

PAD_TOKEN_ID = 151643          # <|endoftext|>: the rows past a prompt (no real row reads them)
GRAPHS_KEPT = 32
SA, HORIZON, WIDTH, D_DIT, FF_DIT = 41, 40, 132, 1536, 6144
# The row counts the algorithm of a GEMM over prompt rows is picked at (one
# number whatever the prompts' lengths): the LLM and the VL self-attention,
# and the cross blocks' text K/V.
PROMPT_SELECT_ROWS = 256
TEXT_SELECT_ROWS = 64
# The samples whose rows the algorithm of a GEMM over fixed rows is picked
# at, per kind. FP8: the library's FP8 kernels sum a tile's terms in an order
# that follows the tile shape, so the algorithm picked for one sample's rows
# (a small tile) runs many rows only in that tile shape, slowly; the one
# picked for sixteen samples' rows is about as fast on one sample's rows.
# FP16 / BF16: the bits follow only the split of the inner dimension, and
# one sample's split is what makes one sample fast (on LIBERO frames, the
# pass's GEMMs at 1 / 16 samples: 7.5 / 46.9 ms; all at one sample's rows
# 7.3 / 53.3, all at sixteen's 8.7 / 46.1).
REFERENCE_SAMPLES = {"fp16_nn": 1, "bf16_nn": 1, "fp8_nt_dev": 16, "fp8_descale_fp16": 16}
# At least that many rows: for a row or two the library picks algorithms
# that run no other row count (the state MLP's one row per sample).
SELECT_ROWS_MIN = 32

_F16, _BF16, _U8, _I32 = torch.float16, torch.bfloat16, torch.uint8, torch.int32


def _round128(x: int) -> int:
    return (int(x) + 127) // 128 * 128


def refusal(frontend, *, ran: bool = True, row_invariant: bool = True) -> "str | None":
    """Why ``frontend`` cannot be a batch's reference, or None. ``ran=False``
    leaves out that it must have run an inference (its action head is built
    then); ``row_invariant`` is the batch's mode."""
    try:
        import flash_rt.flash_rt_kernels as fvk
        from flash_rt import flash_rt_fa2 as fa2
    except ImportError as exc:
        return f"the build has no {exc.name}"
    for name in ("fwd_fp16", "fwd_fp16_seqused", "fwd_bf16", "fwd_bf16_seqused", "fwd_bf16_causal"):
        if not hasattr(fa2, name):
            return f"the FA2 module has no {name} (rebuild it)"
    if not hasattr(fvk, "fp8_residual_norm_quant"):
        return "the build has no fused FP8 backbone kernels"
    if row_invariant and not hasattr(fvk.GemmRunner, "fp8_descale_fp16_at"):
        return "the build's GEMM runner has no entries at a given row count (GemmRunner.*_at)"
    if getattr(frontend, "fp8_layout", "kn") == "nk" and not hasattr(fvk.GemmRunner, "fp8_nt_dev_fp16_at"):
        return "the build's GEMM runner has no FP8 entries for [N, K] weights with an FP16 output"
    if not getattr(frontend, "_own_image_embeds", False):
        return "the frontend takes image embeddings, not pixel values"
    if not hasattr(frontend, "_kbb_ids"):
        return "the frontend reads no token ids per frame"
    tier = _tier(frontend)
    if tier is None:
        return "the action head is neither the bf16 DiT with FP8 FFN and QKV nor the NVFP4 DiT"
    if getattr(frontend, "_BB_NVFP4_STAGES", ()):
        return "the frontend's backbone has NVFP4 stages"
    if tier == "nvfp4":
        if not hasattr(fvk, "nvfp4_skinny_partials_attention_batched"):
            return "the build has no batched skinny NVFP4 attention"
        if not frontend._needs_cross_kv_scales():
            return "the NVFP4 frontend's cross K/V is not on NVFP4"
        groups = getattr(frontend, "_ck_nvfp4", {}).get("groups", {})
        if len({int(g["N"]) for g in groups.values()}) > 1:
            return "the text and image cross K/V differ in width"
    if ran and (not hasattr(frontend, "_k_dit_graph")
                or ("dit_fp8" not in frontend._host if tier == "fp8" else not hasattr(frontend, "_ck_nvfp4"))):
        return "the frontend has not run an inference yet"
    return None


def _tier(frontend) -> "str | None":
    """The action head a batch reproduces: "fp8", "nvfp4" or None."""
    quant = getattr(frontend, "_DIT_QUANT", None)
    if quant == "nvfp4_skinny":
        return "nvfp4"
    if (quant == "fp8" and getattr(frontend, "_DIT_USE_FP8", False)
            and getattr(frontend, "_DIT_FP8_IMPL", None) == "sm120_safe"):
        return "fp8"
    return None


def for_frontend(frontend, capacity: int, rows_max: int = 256, *, row_invariant: bool = True
                 ) -> "GrootN17Fp8Batch":
    """The batch of ``frontend``'s tier (see :func:`refusal`)."""
    cls = GrootN17Nvfp4Batch if _tier(frontend) == "nvfp4" else GrootN17Fp8Batch
    return cls(frontend, capacity, rows_max, row_invariant=row_invariant)


class _OneAlgorithm:
    """A GEMM runner whose products each run one algorithm whatever the
    number of rows: the one the runner picks for ``REFERENCE_SAMPLES``
    samples' rows (one sample's ``M // samples``; at least
    ``SELECT_ROWS_MIN``), or for :attr:`rows` where a stage sets it (prompt
    rows, whose count is the prompts'), run by the fastest algorithm with
    the same output bits (``GemmRunner.*_at``). The algorithm fixes how an
    output's terms are summed, so a row's result is the same in a call of
    any number of rows. A call whose rows that algorithm cannot run is
    refused (``GemmRunner`` raises). :attr:`samples` is the pass's, set at
    each pass."""

    def __init__(self, gemm):
        self._g = gemm
        self.samples = 1
        self.rows = None

    def fp16_nn(self, A, B, D, M, N, K, stream=0):
        self._run("fp16_nn", A, B, D, M, N, K, (), stream)

    def bf16_nn(self, A, B, D, M, N, K, stream=0):
        self._run("bf16_nn", A, B, D, M, N, K, (), stream)

    def fp8_nt_dev(self, A, B, D, M, N, K, d_scale_a, d_scale_b, stream=0):
        self._run("fp8_nt_dev", A, B, D, M, N, K, (d_scale_a, d_scale_b), stream)

    def fp8_descale_fp16(self, A, B, D, M, N, K, act_descale, w_descale, stream=0):
        self._run("fp8_descale_fp16", A, B, D, M, N, K, (act_descale, w_descale), stream)

    def _run(self, kind, A, B, D, M, N, K, scales, stream):
        n = self.samples
        if M % n:
            raise ValueError(f"{M} rows are not {n} samples' rows")
        rows = self.rows
        if rows is None:
            rows = max(M // n * REFERENCE_SAMPLES[kind], SELECT_ROWS_MIN)
        getattr(self._g, kind + "_at")(A, B, D, M, N, K, *scales, rows, stream)


class _Rows:
    """Sets the GEMMs' select rows for a stage (nothing where they run as the frontend's)."""

    def __init__(self, gemms, rows):
        self._gemms = [g for g in gemms if isinstance(g, _OneAlgorithm)]
        self._rows = rows

    def __enter__(self):
        for g in self._gemms:
            g.rows = self._rows

    def __exit__(self, *exc):
        for g in self._gemms:
            g.rows = None


class _BackboneAttn:
    """The backbone's attention sites for ``n`` samples (the slot contract of
    ``RtxGrootN17BackboneAttn``): ``vit`` one FA2 batch entry per view and
    sample, ``vl_self_attn`` one per sample over its valid rows."""

    def __init__(self, fa2, *, capacity, vit_rows, views, rows_max, device, num_sms):
        self._fa2, self._num_sms = fa2, num_sms
        self._views, self._per_view = views, vit_rows // views

        def slot(rows, nh, hd):
            return torch.empty(rows, nh, hd, dtype=_F16, device=device)

        self.vit = [slot(capacity * vit_rows, 16, 64) for _ in range(4)]
        self.vlsa = [slot(capacity * rows_max, 32, 64) for _ in range(4)]
        self.vit_lse = torch.empty(capacity * views, 16, _round128(self._per_view), dtype=torch.float32,
                                   device=device)
        self.vlsa_lse = torch.empty(capacity, 32, _round128(rows_max), dtype=torch.float32, device=device)
        self.valid = torch.zeros(capacity, dtype=_I32, device=device)     # each sample's prompt length
        self.n = self.rows = 0

    def get_slot_ptrs(self, site: str, layer_idx: int = 0) -> dict:
        slots = self.vit if site == "vit" else self.vlsa
        return {k: t.data_ptr() for k, t in zip("QKVO", slots)}

    def run(self, site: str, layer_idx: int, q_seq: int, *, kv_seq=None, stream: int = 0) -> int:
        if site == "vit":
            S, nh, hd, slots = self._per_view, 16, 64, self.vit
            strides = (S * nh * hd, nh * hd, hd)
            self._fa2.fwd_fp16(Q=slots[0].data_ptr(), K=slots[1].data_ptr(), V=slots[2].data_ptr(),
                               O=slots[3].data_ptr(), softmax_lse=self.vit_lse.data_ptr(), softmax_lse_accum=0,
                               o_accum=0, batch=self.n * self._views, seqlen_q=S, seqlen_k=S, num_heads_q=nh,
                               num_heads_kv=nh, head_dim=hd, q_strides=strides, k_strides=strides,
                               v_strides=strides, o_strides=strides, softmax_scale=1.0 / math.sqrt(hd),
                               num_sms=self._num_sms, stream=int(stream))
            return slots[3].data_ptr()
        if site == "vl_self_attn":
            S, nh, hd, slots = self.rows, 32, 64, self.vlsa
            strides = (S * nh * hd, nh * hd, hd)
            self._fa2.fwd_fp16_seqused(Q=slots[0].data_ptr(), K=slots[1].data_ptr(), V=slots[2].data_ptr(),
                                       O=slots[3].data_ptr(), softmax_lse=self.vlsa_lse.data_ptr(),
                                       seqused_k=self.valid.data_ptr(), batch=self.n, seqlen_q=S, seqlen_k=S,
                                       num_heads_q=nh, num_heads_kv=nh, head_dim=hd, q_strides=strides,
                                       k_strides=strides, v_strides=strides, o_strides=strides,
                                       softmax_scale=1.0 / math.sqrt(hd), num_sms=self._num_sms, stream=int(stream))
            return slots[3].data_ptr()
        raise KeyError(f"unknown site {site!r}")


class _DitAttn:
    """The DiT's attention sites for ``n`` samples of 41 rows (the slot
    contract of ``RtxFlashAttnBackendGrootN17``): ``dit_self`` per sample;
    ``dit_cross`` per sample to its text rows (the even cross blocks, the
    valid count per sample) or to its image rows."""

    def __init__(self, fa2, *, capacity, text_max, image_rows, device, num_sms):
        self._fa2, self._num_sms = fa2, num_sms
        self.image_rows = image_rows

        def slot(rows):
            return torch.empty(rows, 32, 48, dtype=_BF16, device=device)

        self.self_slots = [slot(capacity * SA) for _ in range(4)]
        self.cross_q, self.cross_o = slot(capacity * SA), slot(capacity * SA)
        # cross block j attends text when its layer 2j is a multiple of 4
        rows = [capacity * (text_max if j % 2 == 0 else image_rows) for j in range(16)]
        self.cross_k = [torch.empty(r, D_DIT, dtype=_BF16, device=device) for r in rows]
        self.cross_v = [torch.empty(r, D_DIT, dtype=_BF16, device=device) for r in rows]
        self.lse = torch.empty(capacity, 32, _round128(SA), dtype=torch.float32, device=device)
        self.text_valid = torch.zeros(capacity, dtype=_I32, device=device)
        self.n = self.text_rows = 0

    def get_slot_ptrs(self, site: str, layer_idx: int = 0) -> dict:
        if site == "dit_self":
            return {k: t.data_ptr() for k, t in zip("QKVO", self.self_slots)}
        return {"Q": self.cross_q.data_ptr(), "K": self.cross_k[layer_idx].data_ptr(),
                "V": self.cross_v[layer_idx].data_ptr(), "O": self.cross_o.data_ptr()}

    def run(self, site: str, layer_idx: int, q_seq: int, *, kv_seq=None, stream: int = 0) -> int:
        q_strides = (SA * D_DIT, D_DIT, 48)
        common = dict(batch=self.n, seqlen_q=SA, num_heads_q=32, num_heads_kv=32, head_dim=48,
                      q_strides=q_strides, o_strides=q_strides, softmax_scale=1.0 / math.sqrt(48),
                      num_sms=self._num_sms, stream=int(stream))
        if site == "dit_self":
            Q, K, V, O_ptr = (t.data_ptr() for t in self.self_slots)
            self._fa2.fwd_bf16(Q=Q, K=K, V=V, O=O_ptr, softmax_lse=self.lse.data_ptr(), softmax_lse_accum=0,
                               o_accum=0, seqlen_k=SA, k_strides=q_strides, v_strides=q_strides, **common)
            return O_ptr
        j = int(layer_idx)
        K, V, O_ptr = self.cross_k[j].data_ptr(), self.cross_v[j].data_ptr(), self.cross_o.data_ptr()
        if j % 2 == 0:
            kv = (self.text_rows * D_DIT, D_DIT, 48)
            self._fa2.fwd_bf16_seqused(Q=self.cross_q.data_ptr(), K=K, V=V, O=O_ptr, softmax_lse=self.lse.data_ptr(),
                                       seqused_k=self.text_valid.data_ptr(), seqlen_k=self.text_rows,
                                       k_strides=kv, v_strides=kv, **common)
        else:
            kv = (self.image_rows * D_DIT, D_DIT, 48)
            self._fa2.fwd_bf16(Q=self.cross_q.data_ptr(), K=K, V=V, O=O_ptr, softmax_lse=self.lse.data_ptr(),
                               softmax_lse_accum=0, o_accum=0, seqlen_k=self.image_rows, k_strides=kv,
                               v_strides=kv, **common)
        return O_ptr


class GrootN17Fp8Batch:
    """Up to ``capacity`` observations of one image layout per pass, prompts
    of up to ``rows_max`` rows. See the module docstring."""

    def __init__(self, frontend, capacity: int, rows_max: int = 256, *, row_invariant: bool = True):
        import flash_rt.flash_rt_kernels as fvk
        from flash_rt import flash_rt_fa2 as fa2

        why = refusal(frontend, row_invariant=row_invariant)
        if why is not None:
            raise RuntimeError(f"no GR00T batch on this frontend: {why}")
        ref = self.ref = frontend
        self.capacity, self.rows_max = int(capacity), int(rows_max)
        self.row_invariant = bool(row_invariant)
        self.device = dev = torch.device(ref.device)
        self._fvk, self._fa2 = fvk, fa2
        if self.row_invariant:
            self._gemm, self._mlp = _OneAlgorithm(ref._gemm), _OneAlgorithm(ref._mlp_gemm)
        else:
            self._gemm, self._mlp = ref._gemm, ref._mlp_gemm      # the frontend's algorithms for the call's rows
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
        self._num_sms = num_sms
        contract = ref._backbone_graph_contract
        self.grid = contract["grid_thw"]["value"].clone()
        image = torch.nonzero(contract["visual_pos_masks"]["value"].reshape(-1)).flatten()
        self.image_pos = image.tolist()
        self.image_rows = len(self.image_pos)
        self.image_end = self.image_pos[-1] + 1
        if self.rows_max < self.image_end + 1:
            raise ValueError(f"rows_max={rows_max} leaves no text rows after the images ({self.image_end})")
        self.views, self.vit_rows = int(ref._num_vit_views), int(ref._S_vit)
        self.text_max = self.rows_max - self.image_rows
        self.stream = torch.cuda.Stream(device=dev)
        self._graphs: OrderedDict = OrderedDict()
        self._vis: dict = {}             # (n, R) -> the image rows of the n samples
        self._text: dict = {}            # (n, R) -> their other rows (the pad rows last in each sample)
        with torch.cuda.device(dev):
            self._allocate()

    # ── buffers ───────────────────────────────────────────────────────
    def _allocate(self) -> None:
        ref, dev, cap = self.ref, self.device, self.capacity
        Sv, R = self.vit_rows, self.rows_max
        keep = self._keep = []

        def buf(*shape, dtype=_F16):
            t = torch.empty(*shape, dtype=dtype, device=dev)
            keep.append(t)
            return t

        def wsc(val):
            t = torch.tensor([float(val)], dtype=torch.float32, device=dev)
            keep.append(t)
            return t.data_ptr()

        self.W = ref._fused_backbone_weights(wsc)
        # per-call inputs
        self.pixels = buf(cap * Sv, 1536)
        self.ids = torch.full((cap * R,), PAD_TOKEN_ID, dtype=torch.long, device=dev)
        self.rope_cos, self.rope_sin = buf(cap * R, 128).zero_(), buf(cap * R, 128).zero_()
        self.state = torch.zeros(cap, WIDTH, dtype=_BF16, device=dev)
        self.actions = torch.zeros(cap * HORIZON, WIDTH, dtype=_BF16, device=dev)
        # the layout's tables, once per sample slot
        self.vit_cos = ref._vit_cos.repeat(cap, 1).contiguous()
        self.vit_sin = ref._vit_sin.repeat(cap, 1).contiguous()
        self.pe_pos = ref._pe_pos.repeat(cap, 1).contiguous()
        # backbone
        self.attn = _BackboneAttn(self._fa2, capacity=cap, vit_rows=Sv, views=self.views, rows_max=R,
                                  device=dev, num_sms=self._num_sms)
        self.vit_h = buf(cap * Sv, 1024)
        self.vit_bufs = {"h": self.vit_h.data_ptr(), "xn_fp8": buf(cap * Sv, 4096, dtype=_U8).data_ptr(),
                         "qkv": buf(cap * Sv, 3072).data_ptr(), "o_out": buf(cap * Sv, 1024).data_ptr(),
                         "fc1_out": buf(cap * Sv, 4096).data_ptr(),
                         "fc1_fp8": buf(cap * Sv, 4096, dtype=_U8).data_ptr()}
        self.vit16_bufs = {"h": self.vit_h.data_ptr(), "xn": buf(cap * Sv, 1024).data_ptr(),
                           "o_proj_out": buf(cap * Sv, 1024).data_ptr(), "fc1_out": buf(cap * Sv, 4096).data_ptr()}
        Nimg = cap * Sv // 4
        self.ds_out = [buf(Nimg, 2048) for _ in range(3)]
        self.ds_bufs = {"fp8_scratch": buf(Nimg, 4096, dtype=_U8).data_ptr(), "fc1_out": buf(Nimg, 4096).data_ptr()}
        self.mg_norm, self.mg_fc1, self.mg_img = buf(cap * Sv, 1024), buf(Nimg, 4096), buf(Nimg, 2048)
        self.inject = [buf(cap * R, 2048).zero_() for _ in range(3)]
        self.llm_h = buf(cap * R, 2048)
        self.llm_bufs = {
            "h": self.llm_h.data_ptr(), "xn_fp8": buf(cap * R, 6144, dtype=_U8).data_ptr(),
            "qkv": buf(cap * R, 4096).data_ptr(),
            "Q": buf(cap * R, 16, 128, dtype=_BF16).data_ptr(), "K": buf(cap * R, 8, 128, dtype=_BF16).data_ptr(),
            "V": buf(cap * R, 8, 128, dtype=_BF16).data_ptr(), "O": buf(cap * R, 16, 128, dtype=_BF16).data_ptr(),
            "lse": buf(cap, 16, _round128(R), dtype=torch.float32).data_ptr(),
            "o_out": buf(cap * R, 2048).data_ptr(), "gate_out": buf(cap * R, 6144).data_ptr(),
            "up_out": buf(cap * R, 6144).data_ptr(), "gu_fp8": buf(cap * R, 6144, dtype=_U8).data_ptr()}
        if not self.row_invariant:
            # the split-KV scratch: the frontend's attention splits a row's keys as the launch's
            # size makes it (with one sample, as the frontend); without it every row is one sum
            splits = (R + 127) // 128
            self.llm_bufs["lse_accum"] = buf(splits, cap, 16, R, dtype=torch.float32).data_ptr()
            self.llm_bufs["o_accum"] = buf(splits, cap, 16, R, 128, dtype=torch.float32).data_ptr()
        self.vlsa_h = buf(cap * R, 2048)
        fc2_rows = max(cap * R, VLSA_FC2_MIN_ROWS)
        self.vlsa_bufs = {"h": self.vlsa_h.data_ptr(), "xn_fp8": buf(cap * R, 2048, dtype=_U8).data_ptr(),
                          "o_out": buf(fc2_rows, 2048).data_ptr(), "fc1_out": buf(cap * R, 8192).data_ptr(),
                          "fc1_fp8": buf(fc2_rows, 8192, dtype=_U8).zero_().data_ptr()}
        # action head
        self.ck_bb = buf(cap * R, 2048, dtype=_BF16)
        self.ck_text = buf(cap * self.text_max, 2048, dtype=_BF16)
        self.ck_image = buf(cap * self.image_rows, 2048, dtype=_BF16)
        self.st_h1, self.state_feat = buf(cap, 1024, dtype=_BF16), buf(cap, D_DIT, dtype=_BF16)
        rows = cap * HORIZON
        self.ae_aemb, self.ae_concat = buf(rows, D_DIT, dtype=_BF16), buf(rows, 2 * D_DIT, dtype=_BF16)
        self.ae_i2, self.ae_i2f = buf(rows, D_DIT, dtype=_BF16), buf(rows, D_DIT)
        self.ae_out = buf(rows, D_DIT, dtype=_BF16)
        self.tau = [t.repeat(cap, 1).contiguous() for t in ref._k_tau]
        self.pos = ref._k_pos.repeat(cap, 1).contiguous()
        self.dit_h = buf(cap * SA, D_DIT, dtype=_BF16)
        self.hmod, self.hout = buf(cap * SA, D_DIT, dtype=_BF16), buf(cap * SA, 1024, dtype=_BF16)
        self.dec_in, self.dec_h = buf(rows, 1024, dtype=_BF16), buf(rows, 1024, dtype=_BF16)
        self.vel = buf(rows, WIDTH, dtype=_BF16)
        self._allocate_dit(buf)

    def _allocate_dit(self, buf) -> None:
        """The DiT's attention sites, scratch and per-step weights: the bf16 DiT with FP8 FFN and QKV."""
        ref, cap = self.ref, self.capacity
        self.dit = _DitAttn(self._fa2, capacity=cap, text_max=self.text_max, image_rows=self.image_rows,
                            device=self.device, num_sms=self._num_sms)
        f8 = torch.float8_e4m3fn
        self.dit_bufs = {
            "h": self.dit_h.data_ptr(), "xn": buf(cap * SA, D_DIT, dtype=_BF16).data_ptr(),
            "o_proj_out": buf(cap * SA, D_DIT, dtype=_BF16).data_ptr(),
            "ff_proj_out": buf(cap * SA, FF_DIT, dtype=_BF16).data_ptr(),
            "xn_fp8": buf(cap * SA, D_DIT, dtype=f8).data_ptr(), "ff_fp16": buf(cap * SA, FF_DIT).data_ptr(),
            "ff_fp8": buf(cap * SA, FF_DIT, dtype=f8).data_ptr(),
            "qkv_buf": buf(cap * SA, 3 * D_DIT, dtype=_BF16).data_ptr(),
            "qkv_xn_fp8": buf(cap * SA, D_DIT, dtype=f8).data_ptr()}
        update = ref._host["dit_fp8"][2]
        self.step_weights = []
        for step in range(len(ref._k_tau)):
            d = {"scale_msa": [t.data_ptr() for t in ref._step_scales[step]],
                 "shift_msa": [t.data_ptr() for t in ref._step_shifts[step]]}
            for key, attr in (("q_w", "_dit_q_w"), ("q_b", "_dit_q_b"), ("k_w", "_dit_k_w"), ("k_b", "_dit_k_b"),
                              ("v_w", "_dit_v_w"), ("v_b", "_dit_v_b"), ("o_w", "_dit_o_w"), ("o_b", "_dit_o_b"),
                              ("ff_proj_w", "_dit_ff_proj_w"), ("ff_proj_b", "_dit_ff_proj_b"),
                              ("ff_down_w", "_dit_ff_down_w"), ("ff_down_b", "_dit_ff_down_b")):
                d[key] = [t.data_ptr() for t in getattr(ref, attr)]
            d.update(update)
            self.step_weights.append(d)

    # ── one pass ──────────────────────────────────────────────────────
    def _forward(self, n: int, R: int, s: int) -> None:
        """The pass over ``n`` samples of ``R`` prompt rows on stream ``s`` (pointer-only, capturable)."""
        self.attn.n, self.attn.rows = n, R
        self.dit.n, self.dit.text_rows = n, R - self.image_rows
        for g in (self._gemm, self._mlp):
            if isinstance(g, _OneAlgorithm):
                g.samples, g.rows = n, None
        self._backbone(n, R, s)
        self._kv_sources(n, R, s)
        self._cross_kv(n, R, s)
        self._denoise(n, R, s)

    def _backbone(self, n: int, R: int, s: int) -> None:
        """Pixels and token ids to the VL self-attention output (``vlsa_h``, fp16)."""
        from flash_rt.models.groot_n17 import pipeline_rtx_fp16 as P16
        from flash_rt.models.groot_n17 import pipeline_rtx_fp8_fused as P

        ref, fvk, gemm, W = self.ref, self._fvk, self._gemm, self.W
        Sv, nv = self.vit_rows, self.views
        rows_vit, rows = n * Sv, n * R
        vis = self._vis[(n, R)]
        # ═══ the image rows: patch embedding, the ViT (DeepStack taps on the way), the merger ═══
        gemm.fp16_nn(self.pixels.data_ptr(), ref._pe_w.data_ptr(), self.vit_h.data_ptr(), rows_vit, 1024, 1536, s)
        fvk.add_bias_fp16(self.vit_h.data_ptr(), ref._pe_b.data_ptr(), rows_vit, 1024, s)
        fvk.residual_add_fp16(self.vit_h.data_ptr(), self.pe_pos.data_ptr(), rows_vit * 1024, s)
        ds_dims = {"Nout": rows_vit // 4, "Dmid": 4096, "Dout": 2048}

        def tap(j, h_ptr):
            P.deepstack_merger_forward(gemm, fvk, self.ds_bufs, W["deepstack"], ds_dims, W["deepstack_scales"], j,
                                       h_ptr, self.ds_out[j].data_ptr(), stream=s)

        if W["vit16"]:
            vw16 = dict(W["vit16_w"], cos=self.vit_cos.data_ptr(), sin=self.vit_sin.data_ptr())
            P16.qwen3vl_vit_forward(gemm, fvk, self.vit16_bufs, vw16,
                                    {"S": rows_vit, "D": 1024, "NH": 16, "HD": 64, "ff_inner": 4096,
                                     "Sper_view": Sv // nv},
                                    attn=self.attn, stream=s, deepstack_taps=W["tap_layers"],
                                    deepstack_capture=[(lambda h, j=j: tap(j, h)) for j in range(3)])
        else:
            vw = dict(W["vit"], cos=self.vit_cos.data_ptr(), sin=self.vit_sin.data_ptr())
            P.qwen3vl_vit_forward(gemm, fvk, self.vit_bufs, vw,
                                  {"S": rows_vit, "D": 1024, "NH": 16, "HD": 64, "ff_inner": 4096,
                                   "Sper_view": Sv // nv},
                                  W["vit_scales"], attn=self.attn, stream=s, layers=W["vit_layers"],
                                  taps=W["tap_layers"], tap_hook=tap)
        Nimg = rows_vit // 4
        fvk.layer_norm_fp16(self.vit_h.data_ptr(), ref._merger_norm_w.data_ptr(), ref._merger_norm_b.data_ptr(),
                            self.mg_norm.data_ptr(), rows_vit, 1024, 1e-6, s)
        gemm.fp16_nn(self.mg_norm.data_ptr(), ref._mg_fc1_w.data_ptr(), self.mg_fc1.data_ptr(), Nimg, 4096, 4096, s)
        fvk.add_bias_fp16(self.mg_fc1.data_ptr(), ref._mg_fc1_b.data_ptr(), Nimg, 4096, s)
        fvk.gelu_inplace_fp16(self.mg_fc1.data_ptr(), Nimg * 4096, s)
        gemm.fp16_nn(self.mg_fc1.data_ptr(), ref._mg_fc2_w.data_ptr(), self.mg_img.data_ptr(), Nimg, 2048, 4096, s)
        fvk.add_bias_fp16(self.mg_img.data_ptr(), ref._mg_fc2_b.data_ptr(), Nimg, 2048, s)
        # ═══ the LLM input: the text rows from the token ids, the image rows the merger's ═══
        llm_h = self.llm_h[:rows]
        torch.index_select(ref._embed_tokens_w, 0, self.ids[:rows], out=llm_h)
        llm_h.index_copy_(0, vis, self.mg_img[:Nimg])
        for j in range(3):
            inj = self.inject[j][:rows]
            inj.zero_()                       # another (n, R) put its image rows elsewhere
            inj.index_copy_(0, vis, self.ds_out[j][:Nimg])
        lw = dict(W["llm"], cos=self.rope_cos.data_ptr(), sin=self.rope_sin.data_ptr(),
                  deepstack_inject=[t.data_ptr() for t in self.inject])
        with _Rows([gemm], PROMPT_SELECT_ROWS):
            delta = P.qwen3vl_llm_forward(gemm, fvk, self._fa2, self.llm_bufs, lw,
                                          {"S": R, "D": 2048, "NHQ": 16, "NHKV": 8, "HD": 128, "FF": 6144},
                                          W["llm_scales"], stream=s, num_sms=self._num_sms, batch=n)
            P.vlln_vl_self_attn_forward(gemm, fvk, self.vlsa_bufs, W["vlsa"],
                                        {"T": rows, "D": 2048, "NH": 32, "HD": 64, "ff_inner": 8192},
                                        W["vlsa_scales"], attn=self.attn, llm_h=self.llm_h.data_ptr(),
                                        llm_delta=delta, stream=s)

    def _kv_sources(self, n: int, R: int, s: int) -> None:
        """The cross K/V sources: each sample's text rows (gathered, the pad rows last) and image rows."""
        fvk, ni = self._fvk, self.image_rows
        nt = R - ni
        fvk.cast_fp16_to_bf16(self.vlsa_h.data_ptr(), self.ck_bb.data_ptr(), n * R * 2048, s)
        fvk.embedding_lookup_bf16(self._text[(n, R)].data_ptr(), self.ck_bb.data_ptr(), self.ck_text.data_ptr(),
                                  n * nt, 2048, s)
        fvk.embedding_lookup_bf16(self._vis[(n, R)].data_ptr(), self.ck_bb.data_ptr(), self.ck_image.data_ptr(),
                                  n * ni, 2048, s)

    def _cross_kv(self, n: int, R: int, s: int) -> None:
        """Each cross block's K and V (bf16)."""
        ref, fvk, mlp, ni = self.ref, self._fvk, self._mlp, self.image_rows
        nt = R - ni
        for j in range(16):
            li = 2 * j
            text = j % 2 == 0
            src, m = (self.ck_text, n * nt) if text else (self.ck_image, n * ni)
            with _Rows([mlp], TEXT_SELECT_ROWS if text else None):
                for w, b, out in ((ref._dit_k_w[li], ref._dit_k_b[li], self.dit.cross_k[j]),
                                  (ref._dit_v_w[li], ref._dit_v_b[li], self.dit.cross_v[j])):
                    mlp.bf16_nn(src.data_ptr(), w.data_ptr(), out.data_ptr(), m, D_DIT, 2048, s)
                    fvk.add_bias_bf16(out.data_ptr(), b.data_ptr(), m, D_DIT, s)

    def _denoise(self, n: int, R: int, s: int) -> None:
        """The state, then each denoising step: the action rows, the DiT, the decoder, the Euler step."""
        ref, fvk, mlp = self.ref, self._fvk, self._mlp
        kw = ref._kw
        mlp.bf16_nn(self.state.data_ptr(), kw["st_l1"].data_ptr(), self.st_h1.data_ptr(), n, 1024, WIDTH, s)
        fvk.add_bias_bf16(self.st_h1.data_ptr(), kw["st_l1b"].data_ptr(), n, 1024, s)
        fvk.relu_inplace_bf16(self.st_h1.data_ptr(), n * 1024, s)
        mlp.bf16_nn(self.st_h1.data_ptr(), kw["st_l2"].data_ptr(), self.state_feat.data_ptr(), n, D_DIT, 1024, s)
        fvk.add_bias_bf16(self.state_feat.data_ptr(), kw["st_l2b"].data_ptr(), n, D_DIT, s)
        T = n * HORIZON
        h3 = self.dit_h[:n * SA].view(n, SA, D_DIT)
        steps = len(self.tau)
        for step in range(steps):
            mlp.bf16_nn(self.actions.data_ptr(), kw["ae_W1"].data_ptr(), self.ae_aemb.data_ptr(), T, D_DIT, WIDTH, s)
            fvk.add_bias_bf16(self.ae_aemb.data_ptr(), kw["ae_b1"].data_ptr(), T, D_DIT, s)
            fvk.concat2_bf16(self.ae_aemb.data_ptr(), self.tau[step].data_ptr(), self.ae_concat.data_ptr(),
                             T, D_DIT, D_DIT, s)
            mlp.bf16_nn(self.ae_concat.data_ptr(), kw["ae_W2"].data_ptr(), self.ae_i2.data_ptr(), T, D_DIT,
                        2 * D_DIT, s)
            fvk.add_bias_bf16(self.ae_i2.data_ptr(), kw["ae_b2"].data_ptr(), T, D_DIT, s)
            fvk.cast_bf16_to_fp16(self.ae_i2.data_ptr(), self.ae_i2f.data_ptr(), T * D_DIT, s)
            fvk.silu_inplace_fp16(self.ae_i2f.data_ptr(), T * D_DIT, s)
            fvk.cast_fp16_to_bf16(self.ae_i2f.data_ptr(), self.ae_i2.data_ptr(), T * D_DIT, s)
            mlp.bf16_nn(self.ae_i2.data_ptr(), kw["ae_W3"].data_ptr(), self.ae_out.data_ptr(), T, D_DIT, D_DIT, s)
            fvk.add_bias_bf16(self.ae_out.data_ptr(), kw["ae_b3"].data_ptr(), T, D_DIT, s)
            fvk.residual_add(self.ae_out.data_ptr(), self.pos.data_ptr(), T * D_DIT, s)
            h3[:, 0].copy_(self.state_feat[:n])
            h3[:, 1:].copy_(self.ae_out[:T].view(n, HORIZON, D_DIT))
            self._dit(step, n, R, s)
            mlp.bf16_nn(self.hmod.data_ptr(), kw["po2"].data_ptr(), self.hout.data_ptr(), n * SA, 1024, D_DIT, s)
            fvk.add_bias_bf16(self.hout.data_ptr(), kw["po2b"].data_ptr(), n * SA, 1024, s)
            self.dec_in[:T].view(n, HORIZON, 1024).copy_(self.hout[:n * SA].view(n, SA, 1024)[:, 1:])
            mlp.bf16_nn(self.dec_in.data_ptr(), kw["dec_l1"].data_ptr(), self.dec_h.data_ptr(), T, 1024, 1024, s)
            fvk.add_bias_bf16(self.dec_h.data_ptr(), kw["dec_l1b"].data_ptr(), T, 1024, s)
            fvk.relu_inplace_bf16(self.dec_h.data_ptr(), T * 1024, s)
            mlp.bf16_nn(self.dec_h.data_ptr(), kw["dec_l2"].data_ptr(), self.vel.data_ptr(), T, WIDTH, 1024, s)
            fvk.add_bias_bf16(self.vel.data_ptr(), kw["dec_l2b"].data_ptr(), T, WIDTH, s)
            fvk.euler_step_bf16_out(self.actions.data_ptr(), self.vel.data_ptr(), self.actions.data_ptr(),
                                    1.0 / steps, T * WIDTH, s)

    def _dit(self, step: int, n: int, R: int, s: int) -> None:
        """One step of the DiT over ``dit_h``, then the output AdaLN into ``hmod``."""
        from flash_rt.models.groot_n17 import pipeline_thor

        ni = self.image_rows
        dims = {"Sa": n * SA, "D": D_DIT, "FF": FF_DIT, "Skv_text": n * (R - ni), "Skv_image": n * ni}
        pipeline_thor.dit_forward(gemm=self._gemm, fvk=self._fvk, bufs=self.dit_bufs,
                                  weights=self.step_weights[step], dims=dims, attn=self.dit, stream=s, fvk_fp4=None)
        self._fvk.ada_layer_norm_bf16(self.dit_h.data_ptr(), self.ref._k_oproj_scale[step].data_ptr(),
                                      self.ref._k_oproj_shift[step].data_ptr(), self.hmod.data_ptr(), n * SA, D_DIT,
                                      1e-5, s)

    def _graph(self, n: int, R: int):
        key = (n, R)
        graph = self._graphs.get(key)
        if graph is not None:
            self._graphs.move_to_end(key)
            return graph
        image = torch.tensor(self.image_pos, dtype=torch.long)
        text = torch.tensor([p for p in range(R) if p not in set(self.image_pos)], dtype=torch.long)
        base = torch.arange(n, dtype=torch.long)[:, None] * R
        self._vis[key] = (base + image[None]).reshape(-1).to(self.device)
        self._text[key] = (base + text[None]).reshape(-1).to(self.device)
        s = self.stream
        with torch.cuda.stream(s):
            for _ in range(2):                                        # GEMM algorithms chosen before capture
                self._forward(n, R, s.cuda_stream)
            s.synchronize()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._forward(n, R, s.cuda_stream)
            finally:
                graph.capture_end()
        s.synchronize()
        self._graphs[key] = graph
        while len(self._graphs) > GRAPHS_KEPT:
            old, _ = self._graphs.popitem(last=False)
            self._vis.pop(old, None)
            self._text.pop(old, None)
        return graph

    # ── inputs ────────────────────────────────────────────────────────
    def check(self, aux: dict) -> int:
        """The row's prompt length, refused with the reason where the row is not this batch's layout."""
        grid = torch.as_tensor(aux["grid_thw"]).cpu()
        if grid.shape != self.grid.shape or not torch.equal(grid, self.grid):
            raise ValueError(f"image grid {grid.tolist()}; this batch computes {self.grid.tolist()}")
        mask = torch.as_tensor(aux["visual_pos_masks"]).reshape(-1).cpu()
        L = int(mask.numel())
        if L > self.rows_max:
            raise ValueError(f"a prompt of {L} rows; this batch holds up to {self.rows_max}")
        if torch.nonzero(mask).flatten().tolist() != self.image_pos:
            raise ValueError("image rows at other positions than this batch's")
        if int(torch.as_tensor(aux["input_ids"]).numel()) != L:
            raise ValueError("input_ids and visual_pos_masks of different lengths")
        return L

    def run(self, samples, noise: torch.Tensor) -> torch.Tensor:
        """``samples``: ``(aux, state)`` per observation (``aux`` as the
        frontend's ``infer`` takes it, with ``input_ids``; ``state`` the
        normalized ``(1, 132)``); ``noise`` ``(n, 40, 132)``. Returns the
        normalized actions ``(n, 40, 132)`` float32."""
        n = len(samples)
        if not 1 <= n <= self.capacity:
            raise ValueError(f"{n} samples; this batch takes 1 to {self.capacity}")
        lengths = [self.check(aux) for aux, _ in samples]
        R = max(lengths)
        ni = self.image_rows
        dev, Sv = self.device, self.vit_rows
        caller = torch.cuda.current_stream(dev)
        s = self.stream
        s.wait_stream(caller)
        try:
            with torch.cuda.device(dev), torch.cuda.stream(s):
                self.attn.valid[:n].copy_(torch.tensor(lengths, dtype=_I32))
                self.dit.text_valid[:n].copy_(torch.tensor([L - ni for L in lengths], dtype=_I32))
                ids = self.ids[:n * R].view(n, R)
                ids.fill_(PAD_TOKEN_ID)
                cos, sin = self.rope_cos[:n * R].view(n, R, 128), self.rope_sin[:n * R].view(n, R, 128)
                for b, ((aux, state), L) in enumerate(zip(samples, lengths)):
                    ids[b, :L].copy_(torch.as_tensor(aux["input_ids"]).reshape(-1))
                    cos[b, :L].copy_(torch.as_tensor(aux["rope_cos"]).reshape(L, 128))
                    sin[b, :L].copy_(torch.as_tensor(aux["rope_sin"]).reshape(L, 128))
                    self.pixels[b * Sv:(b + 1) * Sv].copy_(torch.as_tensor(aux["pixel_values"]).reshape(Sv, 1536))
                    self.state[b].copy_(torch.as_tensor(state).reshape(WIDTH))
                graph = self._graph(n, R)     # a new one runs the pass eagerly first
                self.actions[:n * HORIZON].copy_(noise.reshape(n * HORIZON, WIDTH))
                graph.replay()
                out = self.actions[:n * HORIZON].float().view(n, HORIZON, WIDTH)
            caller.wait_stream(s)
        except BaseException:
            caller.wait_stream(s)
            raise
        return out


class _DitSlotsNvfp4:
    """The NVFP4 DiT's attention sites for ``n`` samples (``get_slot_ptrs`` as
    ``dit_forward_nvfp4`` reads them): one bf16 output for every block's
    attention; a cross block's K / V are column slices of its source's K|V
    GEMM output (set by the batch). The attention itself runs in
    ``dit_forward_nvfp4``, per sample."""

    def __init__(self, *, capacity, device):
        self.o = torch.empty(capacity * SA, D_DIT, dtype=_BF16, device=device)
        self.k, self.v = [0] * 16, [0] * 16
        self.text_valid = torch.zeros(capacity, dtype=_I32, device=device)
        self.n = self.text_rows = 0

    def get_slot_ptrs(self, site: str, layer_idx: int = 0) -> dict:
        if site == "dit_self":
            return {"O": self.o.data_ptr()}
        return {"K": self.k[layer_idx], "V": self.v[layer_idx], "O": self.o.data_ptr()}


class GrootN17Nvfp4Batch(GrootN17Fp8Batch):
    """The NVFP4 tier: the FP8 backbone of :class:`GrootN17Fp8Batch`, then the
    cross K/V and the DiT on NVFP4 as ``groot_n17_rtx_fp4`` runs them (the
    reference's quantized weights and its held cross K/V activation scales;
    the skinny GEMMs in ``SKINNY_CFG_SAMPLES``, or, with ``row_invariant``
    off, in the single pass's tile configurations for one sample).

    The DiT's attention reads the cross K/V and the valid text counts before
    its kernels' grid-dependency wait: both are written before the DiT's PDL
    chain starts (the counts by the host copy before the replay, the K/V by
    the cross K/V GEMM, the action encoder's kernels between), and nothing
    in that chain may write them."""

    def _allocate_dit(self, buf) -> None:
        from flash_rt.models.groot_n17 import pipeline_rtx_nvfp4 as P4

        ref, fvk, cap = self.ref, self._fvk, self.capacity
        rows = cap * SA
        self.dit = _DitSlotsNvfp4(capacity=cap, device=self.device)
        one = buf(1, dtype=torch.float32).fill_(1.0)
        self.dit_bufs = {"h": self.dit_h.data_ptr(), "hmod": self.hmod.data_ptr(), "one": one.data_ptr(),
                         "xn": buf(rows, D_DIT // 2, dtype=_U8).data_ptr(),
                         "xn_sf": buf(rows, D_DIT // 16, dtype=_U8).zero_().data_ptr(),
                         "hid": buf(rows, FF_DIT // 2, dtype=_U8).data_ptr(),
                         "hid_sf": buf(rows, FF_DIT // 16, dtype=_U8).zero_().data_ptr(),
                         "partials": buf(max(P4.partial_floats(fvk, rows),
                                             P4.partial_floats(fvk, rows, P4.SKINNY_CFG_SAMPLES)),
                                         dtype=torch.float32).data_ptr()}
        self.step_weights = [dict(ref._dit_nvfp4_sites,
                                  scale_msa=[t.data_ptr() for t in ref._step_scales[step]],
                                  shift_msa=[t.data_ptr() for t in ref._step_shifts[step]],
                                  out_scale=ref._k_oproj_scale[step].data_ptr(),
                                  out_shift=ref._k_oproj_shift[step].data_ptr())
                             for step in range(len(ref._k_tau))]
        # the cross K/V: per source (text, image) its NVFP4 operand and its K|V GEMM output
        groups = ref._ck_nvfp4["groups"]
        self.kv_ld = int(ref._ck_nvfp4["kv_ld"])        # both sources' width (refusal checks they agree)
        self.ck = {}
        for name, rows_max in (("text", cap * self.text_max), ("image", cap * self.image_rows)):
            g = groups[name]
            out = buf(rows_max, self.kv_ld, dtype=_BF16)
            self.ck[name] = {"a": buf(rows_max, 2048 // 2, dtype=_U8),
                             "sfa": buf(fvk.nvfp4_sf_bytes(rows_max, 2048), dtype=_U8).zero_(), "out": out}
            for t, j in enumerate(g["blocks"]):
                self.dit.k[j] = out.data_ptr() + 2 * t * D_DIT * out.element_size()
                self.dit.v[j] = out.data_ptr() + (2 * t + 1) * D_DIT * out.element_size()

    def _cross_kv(self, n: int, R: int, s: int) -> None:
        """Per source, the NVFP4 operand (the held activation scale) and one GEMM over its blocks' K|V."""
        fvk, groups, ni = self._fvk, self.ref._ck_nvfp4["groups"], self.image_rows
        for name, src, m in (("text", self.ck_text, n * (R - ni)), ("image", self.ck_image, n * ni)):
            g, mine = groups[name], self.ck[name]
            rc = fvk.nvfp4_quant(src.data_ptr(), 2048, mine["a"].data_ptr(), mine["sfa"].data_ptr(),
                                 g["a_gs"].data_ptr(), m, 2048, s)
            if rc == 0:
                rc = fvk.nvfp4_gemm_bias_res_bf16out(mine["a"].data_ptr(), g["w"].data_ptr(), mine["sfa"].data_ptr(),
                                                     g["sfb"].data_ptr(), g["b"].data_ptr(), 0,
                                                     mine["out"].data_ptr(), m, g["N"], 2048, g["alpha"].data_ptr(),
                                                     0.0, 0, s)
            if rc != 0:
                raise RuntimeError(f"N1.7 batched cross-KV NVFP4 {name} failed: status {rc}")

    def _dit(self, step: int, n: int, R: int, s: int) -> None:
        """One step of the DiT; its last consumer writes the output AdaLN into ``hmod``. The skinny GEMMs run
        the tile configurations for several samples' rows (fewer K splits), with one sample too where the batch
        is row-invariant (else one sample runs the single pass's)."""
        from flash_rt.models.groot_n17 import pipeline_rtx_nvfp4 as P4

        dims = {"Sa": n * SA, "Skv_text": R - self.image_rows, "Skv_image": self.image_rows, "kv_ld": self.kv_ld,
                "samples": n, "text_used": self.dit.text_valid.data_ptr()}
        single = n == 1 and not self.row_invariant
        P4.dit_forward_nvfp4(self._fvk, self.dit_bufs, self.step_weights[step], dims, attn=self.dit, stream=int(s),
                             pdl=os.environ.get("FLASHRT_GROOT_N17_DIT_PDL", "1") != "0",
                             cfg=P4.SKINNY_CFG if single else P4.SKINNY_CFG_SAMPLES)
