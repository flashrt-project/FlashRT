"""FlashRT -- Pi0.5 on RTX: several observations a call, in the calibrated FP8 arithmetic of the single pass.

The single-observation pipeline (``Pi05Pipeline``) serves one observation a graph replay. This pass serves up to
``batch`` observations, each with its own prompt and its own noise, in one replay, laid out as the batched
``train_isomorphic`` pass lays a batch out (``pipeline_rtx_iso_batch``): a sample's prefix is its views' image rows
and then ``text_tokens`` text slots, the prompt's tokens first, so every sample has the same rows and the prompts'
lengths are data, not shapes. A graph is captured for each (observations, prefix rows computed).

What a row computes is the single pass's FP8 arithmetic (``Pi05Pipeline`` with a calibration, the library decoder
GEMMs), the same kernels in the same order over the batch's rows:

* every GEMM is the single pass's: the frontend's FP8 weights and per-tensor weight scales, the calibration's static
  activation scales, the activation quantized by the same fused norm or static quantizer; the patch embedding and
  the two action projections stay BF16 as there;
* SigLIP attends per view; the prefix attends over its valid rows; the action rows attend over the valid prefix and
  their own chunk: FlashAttention-2 with a count of valid keys a sample (the single pass's fixed-shape kernels);
* a sample's keys and values live in a slab of ``prefix_rows + horizon`` rows, its action rows' right after its valid
  prefix (the iso batch's split + RoPE, the per-element arithmetic of the single pass's ``qkv_split_rope``); the
  rotary rows are the single pass's table: a prefix row's position is its index, an action row's the valid prefix's
  length plus its index;
* the action expert's adaptive norms read one chunk's styles for every sample (the periodic-style norms, the single
  pass's norms with the style row r % horizon);
* the denoising state is BF16, as in the single pass.

A row's result does not depend on what the other rows hold: the activation scales are static, the norms and
GEMMs work row by row, and the attentions are per sample. It can depend, in its last bits, on how many observations
share the pass and on the longest prompt among them: those set the GEMM shapes (the library's algorithm is chosen per
shape) and the action rows' attention split. At the single pass's shapes (one observation over every
text slot, ``run(..., prefix_rows=P)``) the result is the single fixed-shape pass's bit for bit, its GEMMs taking
the algorithms the frontend's runner holds for those shapes. At a batch's own shapes the GEMMs run the library's
algorithm for those shapes and the action rows' attention splits its keys for the batch's count, so a row is the
single pass's to within FP8 rounding, not its bits; nor is it the bits of a single pass on the skinny decoder
kernels, which this pass does not run.

The frontend owns the weights (the pointers of its pipelines, rewritten in place by a reload) and the calibration
(``frontend._calibration_state``, re-read when the frontend replaces it); this object owns the batch's buffers, its
graphs and its copies of what it derives from the weights (the position embedding over its views, the decoder
styles), which a reload of the whole model refreshes (``refresh_derived``).
"""

from __future__ import annotations

import math
import weakref
from collections import OrderedDict

import numpy as np
import torch

from flash_rt.hosts.lerobot._pi05_frontend import check_token_ids
from flash_rt.models.pi05.pipeline_rtx import (
    ACTION_DIM, BF16_NP, DEC_D, DEC_H, DEC_HD, DEC_L, DEC_NH, DEC_NKV,
    ENC_D, ENC_H, ENC_HD, ENC_L, ENC_NH, ENC_NKV,
    VIS_D, VIS_H, VIS_HD, VIS_NH, VIS_PATCH_FLAT, VIS_SEQ_PER_VIEW,
    Pi05Loops, Pi05Pipeline,
)

IMG_HW = 224
GRAPHS_KEPT = 32              # captured graphs a batch keeps, (observations, prefix rows) each; least recently used dropped
ENC_EPS = DEC_EPS = 1e-6
VIS_EPS = 1e-5

# Entry points of the build this pass needs beyond the single pass's.
KERNELS = ("ada_rms_norm_style_periodic", "ada_rms_norm_style_fp8_periodic", "gate_residual_ada_norm_fp8_periodic",
           "pi05_iso_qkv_split_rope_slab", "embedding_lookup_merge_bf16", "embedding_lookup_bf16")
FA2_ENTRIES = ("fwd_bf16", "fwd_bf16_seqused", "fwd_bf16_seqused_splitkv")


def missing_entries(fvk, fa2) -> list:
    """The entry points this pass needs that the build lacks (empty: it runs)."""
    return ([n for n in KERNELS if not hasattr(fvk, n)]
            + [f"flash_rt_fa2.{n}" for n in FA2_ENTRIES if fa2 is None or not hasattr(fa2, n)])


def check_frontend(frontend) -> None:
    """Refuse a frontend whose single pass this batch does not compute, naming what differs."""
    if getattr(frontend, "_pipeline_cls", None) is not Pi05Pipeline:
        raise ValueError(f"the FP8 batch computes Pi05Pipeline's arithmetic; this frontend runs "
                         f"{getattr(frontend, '_pipeline_cls', None)!r}")
    precision = frontend.effective_precision()
    if not precision.get("fp8") or precision.get("int8") or precision.get("prefix") != "fp8" \
            or precision.get("decoder") != "fp8":
        raise ValueError(f"the FP8 batch needs an FP8 prefix and decoder, the frontend computes {precision}")
    for flag, what in (("_sde", "the stochastic sampler"), ("_denoise_trace", "the denoise trace"),
                       ("_prefix_features", "prefix features"), ("_isomorphic", "train_isomorphic arithmetic")):
        if getattr(frontend, flag, False):
            raise ValueError(f"the FP8 batch does not compute {what}")
    sites = getattr(getattr(frontend, "attn_backend", None), "_fa2_sites", None)
    if sites is not None and not all(sites.values()):
        raise ValueError("the FP8 batch runs the vendored FlashAttention-2 at every site; the single pass here runs "
                         f"another attention at some ({sites}; FVK_RTX_FA2 / FVK_RTX_FA2_SITES)")
    if getattr(frontend, "_vision_pool_factor", 1) != 1:
        raise ValueError("the FP8 batch takes every vision token (vision_pool_factor=1)")
    if getattr(frontend, "_rl_config", None) is not None:
        raise ValueError("the FP8 batch does not compute classifier-free guidance")


def _rope_table(rows: int) -> np.ndarray:
    """The single pass's rotary table (``Pi05Pipeline._build_rope_table``) for positions [0, rows): interleaved
    (cos, sin) BF16 pairs, (rows, 256), as int16 bits."""
    inv_freq = 1.0 / (10000 ** (np.arange(0, 256, 2, dtype=np.float64) / 256))
    phase = np.arange(rows, dtype=np.float64)[:, None] * inv_freq[None, :]
    table = np.stack([np.cos(phase).astype(BF16_NP), np.sin(phase).astype(BF16_NP)], axis=-1).reshape(rows, 256)
    return np.ascontiguousarray(table).view(np.int16)


def _bf16_device(array: np.ndarray, device) -> torch.Tensor:
    """A host array of BF16 bits (any 2-byte dtype) as a device BF16 tensor."""
    return torch.from_numpy(np.ascontiguousarray(array).view(np.int16)).to(device).view(torch.bfloat16)


class Pi05Fp8Batch(Pi05Loops):
    """Up to `batch` observations a call through the frontend's calibrated FP8 arithmetic (see the module).

    `frontend`: an RTX Pi0.5 frontend computing FP8 (prefix and decoder) on ``Pi05Pipeline``.
    `text_tokens`: the text slots of a sample's prefix; a prompt takes at most that many tokens.
    """

    def __init__(self, frontend, batch: int, text_tokens: int):
        check_frontend(frontend)
        if batch < 1 or text_tokens < 1:
            raise ValueError("batch and text_tokens are positive")
        try:
            from flash_rt import flash_rt_fa2 as fa2
        except ImportError:
            fa2 = None
        missing = missing_entries(frontend.fvk, fa2)
        if missing:
            raise RuntimeError("the batched FP8 pass is not in this build: missing " + ", ".join(missing)
                               + " (FLASHRT_ENABLE_PERIODIC_STYLE_NORMS and FLASHRT_ENABLE_PI05_FUSED_BF16)")
        table = frontend.embedding_weight      # read by the graph's embedding kernel: in place across reloads
        if not (table.is_cuda and table.dtype == torch.bfloat16 and table.is_contiguous()):
            raise ValueError("the FP8 batch embeds the prompts from a contiguous BF16 embedding table on the device")
        # the frontend owns this batch; the batch reads the frontend's weights and calibration through a weak
        # reference, so the two make no reference cycle
        self.fe = weakref.proxy(frontend)
        self.fvk, self.gemm, self.fa2 = frontend.fvk, frontend.gemm, fa2
        self._nt = frontend.fp8_layout == "nk"
        self.B, self.V, self.H, self.S, self.T = batch, frontend.num_views, frontend.chunk_size, frontend._num_steps, text_tokens
        self.U = self.V * VIS_SEQ_PER_VIEW                       # image rows a sample
        self.P = self.U + text_tokens                            # prefix rows a sample
        self.slab = self.P + self.H                              # key / value rows a sample
        # what the shared loops read (Pi05Loops)
        self.vision_num_layers = frontend._vision_num_layers
        self.num_steps, self.chunk_size, self.encoder_seq_len = self.S, self.H, self.P
        self.W = frontend._build_pipeline_weights()
        self._num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        dev, bf, f32, i32 = torch.device("cuda"), torch.bfloat16, torch.float32, torch.int32
        B, V, H, P = self.B, self.V, self.H, self.P
        rv, rp, rh = B * self.U, B * P, B * H
        e = lambda *shape, dtype=bf: torch.empty(*shape, dtype=dtype, device=dev)   # noqa: E731
        dec_splits = min(128, (self.slab + 63) // 64)            # FA2's most splits at head_dim 256
        self.buf = {
            # vision
            "images": e(B * V, IMG_HW, IMG_HW, 3), "patches": e(rv, VIS_PATCH_FLAT),
            "vx": e(rv, VIS_D), "vxn": e(rv, VIS_D), "vqkv": e(rv, 3 * VIS_D), "vq": e(rv, VIS_D), "vk": e(rv, VIS_D),
            "vv": e(rv, VIS_D), "vo": e(rv, VIS_D), "vhid": e(rv, VIS_H),
            "vlse": e(B * V, VIS_NH, VIS_SEQ_PER_VIEW, dtype=f32), "proj": e(rv, ENC_D),
            # SigLIP's split-KV scratch, as the single pass's backend holds it (at most two splits of 256 keys)
            "vlse_accum": e(2, B * V, VIS_NH, VIS_SEQ_PER_VIEW, dtype=f32),
            "vo_accum": e(2, B * V, VIS_NH, VIS_SEQ_PER_VIEW, 96, dtype=f32),
            # prefix
            "ex": e(rp, ENC_D), "exn": e(rp, ENC_D), "eqkv": e(rp, (ENC_NH + 2 * ENC_NKV) * ENC_HD),
            "eq": e(rp, ENC_NH * ENC_HD), "eo": e(rp, ENC_NH * ENC_HD), "egu": e(rp, 2 * ENC_H), "erope": e(rp, ENC_HD),
            "else": e(B, ENC_NH, (P + 127) // 128 * 128, dtype=f32),
            "kcache": torch.zeros(ENC_L, B * self.slab, ENC_NKV * ENC_HD, dtype=bf, device=dev),
            "vcache": torch.zeros(ENC_L, B * self.slab, ENC_NKV * ENC_HD, dtype=bf, device=dev),
            "text": e(B, text_tokens, ENC_D), "ids": torch.zeros(B, text_tokens, dtype=torch.long, device=dev),
            # every text slot is a text row (the embedding kernel's -1: no image row in its place)
            "text_rows": torch.full((B * text_tokens,), -1, dtype=i32, device=dev),
            # action expert
            "noise_in": e(rh, ACTION_DIM), "state": e(rh, ACTION_DIM), "dact": e(rh, ACTION_DIM),
            "dx": e(rh, DEC_D), "dxn": e(rh, DEC_D), "dgate": e(rh, DEC_D),
            "dqkv": e(rh, (DEC_NH + 2 * DEC_NKV) * DEC_HD), "dq": e(rh, DEC_NH * DEC_HD), "do": e(rh, DEC_NH * DEC_HD),
            "dgu": e(rh, 2 * DEC_H), "drope": e(rh, DEC_HD),
            "dlse": e(B, DEC_NH, (H + 127) // 128 * 128, dtype=f32),
            "dlse_accum": e(dec_splits, B, DEC_NH, H, dtype=f32),
            "do_accum": e(dec_splits, B, DEC_NH, H, DEC_HD, dtype=f32),
            # counts a sample: valid prefix rows, valid prefix + chunk, the chunk's first key row
            "enc_counts": e(B, dtype=i32), "dec_counts": e(B, dtype=i32), "dec_offsets": e(B, dtype=i32),
            # an FP8 activation: the widest a GEMM of the pass takes
            "act": e(max(rv * VIS_H, rp * ENC_H, rh * DEC_H), dtype=torch.uint8),
            "ones_enc": torch.ones(ENC_D, dtype=bf, device=dev), "ones_dec": torch.ones(DEC_D, dtype=bf, device=dev),
        }
        self.rope_table = _bf16_device(_rope_table(self.slab), dev)
        self.index = {"prefix": e(rp, dtype=torch.long), "dec": e(rh, dtype=torch.long)}
        # host staging (page-locked) of a call's small inputs
        pin = lambda *shape, dtype: torch.empty(*shape, dtype=dtype, pin_memory=True)   # noqa: E731
        self.host = {"ids": pin(B, text_tokens, dtype=torch.long), "counts": pin(3, B, dtype=i32),
                     "prefix": pin(rp, dtype=torch.long), "dec": pin(rh, dtype=torch.long)}
        self._staged = torch.cuda.Event()
        self._staged.record()
        # the frontend's graph stream: the batch's work is ordered with the single pass's (they share the GEMM
        # runner's workspace)
        if getattr(frontend, "_graph_torch_stream", None) is None:
            frontend._graph_torch_stream = torch.cuda.Stream()
        self.stream = frontend._graph_torch_stream
        self._derive()
        self._scale_names = self._needed_scales()
        self.scales = torch.zeros(len(self._scale_names), dtype=f32, device=dev)
        self._scale_at = {name: i for i, name in enumerate(self._scale_names)}
        self._scales_from = None
        self.graphs = OrderedDict()   # (observations, prefix rows) -> the pass's graph, least recently used first
        self.calls = 0

    # ---- what the batch derives from the weights ------------------------------------------------------------------
    def _derive(self) -> None:
        """The batch's copies of what it derives from the weights: the position embedding over its views and the
        decoder styles (the frontend's, one chunk's rows a step and norm)."""
        dev = self.buf["vx"].device
        with torch.no_grad():
            pos = self.fe._ckpt_bf16["vision_position_embedding"].reshape(VIS_SEQ_PER_VIEW, VIS_D)
            pos = pos.repeat(self.B * self.V, 1).contiguous()
            styles = {k: _bf16_device(self.fe._precomputed_styles[k], dev)
                      for k in ("style_attn", "style_ffn", "style_final")}
        if getattr(self, "pos", None) is None:
            self.pos, self.styles = pos, styles
        else:
            self.pos.copy_(pos)
            for k, t in styles.items():
                self.styles[k].copy_(t)
        torch.cuda.synchronize()

    def refresh_derived(self) -> None:
        """After a reload of the whole model (inside the frontend's reload guard): the position embedding and the
        decoder styles taken again, in place (the graphs read the same addresses)."""
        if getattr(self, "stream", None) is not None:
            self.stream.synchronize()
        self._derive()

    def _style(self, name: str, step: int, layer: int = 0) -> int:
        """Pointer to the styles of `step` (and `layer`): (steps, layers, horizon, 3 * DEC_D) for the attention and FFN
        norms, (steps, horizon, 3 * DEC_D) for the final norm."""
        t = self.styles[name]
        per = self.H * 3 * DEC_D * 2
        if name == "style_final":
            return t.data_ptr() + step * per
        return t.data_ptr() + (step * DEC_L + layer) * per

    # ---- the calibration's activation scales ----------------------------------------------------------------------
    def _needed_scales(self) -> list:
        names = []
        for i in range(self.vision_num_layers):
            names += [f"vision_attn_qkv_w_{i}", f"vision_attn_o_w_{i}", f"vision_ffn_up_w_{i}", f"vision_ffn_down_w_{i}"]
        names.append("vision_projector_w")
        for i in range(ENC_L):
            names.append(f"encoder_attn_qkv_w_{i}")
            if i < ENC_L - 1:                   # the last layer's output is its keys and values
                names += [f"encoder_attn_o_w_{i}", f"encoder_ffn_gate_up_w_{i}", f"encoder_ffn_down_w_{i}"]
        for step in range(self.S):
            for i in range(DEC_L):
                for base in ("decoder_attn_qkv_w", "decoder_attn_o_w", "decoder_ffn_gate_up_w", "decoder_ffn_down_w"):
                    names.append(f"{base}_{i}__step_{step}")
        return names

    def _take_scales(self) -> None:
        """The frontend's calibration into this batch's scale buffer when the frontend holds a new one (a decoder
        scale is its step's, else its layer's, as the single pass reads it). Runs on the batch's stream."""
        held = getattr(self.fe, "_calibration_state", None)
        if held is None:
            raise RuntimeError("the FP8 batch computes with a calibration; the frontend holds none")
        if held is self._scales_from:
            return
        scales = held["scales"]
        values = []
        for name in self._scale_names:
            if name not in scales:
                layer_name = name.split("__step_")[0]
                if layer_name not in scales:
                    raise ValueError(f"the calibration has no scale for {layer_name}")
                name = layer_name
            values.append(float(scales[name]))
        self.scales.copy_(torch.tensor(values, dtype=torch.float32), non_blocking=False)
        self._scales_from = held

    def _s(self, name: str, step: int | None = None) -> int:
        if step is not None:
            name = f"{name}__step_{step}"
        return self.scales.data_ptr() + 4 * self._scale_at[name]

    # ---- GEMMs: the single pass's FP8 GEMMs over the batch's rows ------------------------------------------------
    def _mm(self, act: int, name: str, out: int, M: int, N: int, K: int, scale: int, stream: int) -> None:
        w, w_scale = self.W["fp8"][name]
        if self._nt:
            self.gemm.fp8_nt_dev(act, w, out, M, N, K, scale, w_scale, stream=stream)
        else:
            self.gemm.fp8_nn_dev(act, w, out, M, N, K, scale, w_scale, stream=stream)

    def _quant_mm(self, x: int, name: str, out: int, M: int, N: int, K: int, scale: int, stream: int) -> None:
        """A BF16 activation quantized with its static scale, then the FP8 GEMM (``Pi05Pipeline._fp8_gemm``)."""
        act = self.buf["act"].data_ptr()
        self.fvk.quantize_fp8_static(x, act, scale, M * K, stream=stream)
        self._mm(act, name, out, M, N, K, scale, stream)

    @staticmethod
    def _check(rc, what):
        if rc != 0:
            raise RuntimeError(f"batched FP8 pass: {what} failed with status {rc}")

    # ---- the pass: the shared loops (Pi05Loops) over this batch's pieces ----------------------------------------
    def _run(self, stream: int, nb: int, R: int) -> None:
        """The pass over the first `nb` samples of the buffers, the first `R` rows of each sample's prefix computed (its
        image rows and the text slots up to the batch's longest prompt; the rows behind are padding, which no real row
        reads)."""
        self._nb, self._R = nb, R
        self._p = {k: v.data_ptr() for k, v in self.buf.items()}
        rv = nb * self.U
        self._stage(stream)
        self._vision_begin(stream)
        self._vision_layers(rv, True, stream)
        self._prefix_begin(stream)
        self._encoder_layers(nb * R, True, stream)
        self.transformer_decoder(stream)

    def _stage(self, stream: int) -> None:
        """What the pass derives from a call's staged ids and positions, in the graph: the text rows as the single
        pass embeds a prompt (``Pi05Pipeline.set_language_tokens``' kernel) and each row's rotary row."""
        fvk, b, nb, R = self.fvk, self._p, self._nb, self._R
        table = self.fe.embedding_weight
        fvk.embedding_lookup_merge_bf16(b["ids"], b["text_rows"], table.data_ptr(), table.data_ptr(), b["text"],
                                        nb * self.T, ENC_D, float(table.shape[1] ** 0.5), stream)
        rope, width = self.rope_table.data_ptr(), self.rope_table.shape[1]
        fvk.embedding_lookup_bf16(self.index["prefix"].data_ptr(), rope, b["erope"], nb * R, width, stream)
        fvk.embedding_lookup_bf16(self.index["dec"].data_ptr(), rope, b["drope"], nb * self.H, width, stream)

    # SigLIP: patches, the patch embedding, layer 0's norm; the layers
    def _vision_begin(self, stream: int) -> None:
        fvk, W, b = self.fvk, self.W, self._p
        nv, rv = self._nb * self.V, self._nb * self.U
        fvk.patch_im2col(b["images"], b["patches"], nv, stream)
        self.gemm.bf16_nn(b["patches"], W["vision_patch_embedding_w"], b["vx"], rv, VIS_D, VIS_PATCH_FLAT, stream=stream)
        fvk.bias_residual(b["vx"], self.pos.data_ptr(), W["vision_patch_embedding_b"], rv, VIS_D, stream=stream)
        fvk.layer_norm(b["vx"], W["vision_pre_attn_norm_w"][0], W["vision_pre_attn_norm_b"][0], b["vxn"], rv, VIS_D,
                       VIS_EPS, stream=stream)

    def _vision_layer(self, i: int, seq: int, use_fp8: bool, stream: int, is_last: bool = False) -> None:
        fvk, W, b = self.fvk, self.W, self._p
        rv, nv = seq, self._nb * self.V
        self._quant_mm(b["vxn"], f"vision_attn_qkv_w_{i}", b["vqkv"], rv, 3 * VIS_D, VIS_D,
                       self._s(f"vision_attn_qkv_w_{i}"), stream)
        fvk.add_bias_bf16(b["vqkv"], W["vision_attn_qkv_b"][i], rv, 3 * VIS_D, stream=stream)
        fvk.qkv_split(b["vqkv"], b["vq"], b["vk"], b["vv"], rv, VIS_D, VIS_D, VIS_D, stream=stream)
        st = (VIS_SEQ_PER_VIEW * VIS_D, VIS_D, VIS_HD)
        self.fa2.fwd_bf16(Q=b["vq"], K=b["vk"], V=b["vv"], O=b["vo"], softmax_lse=b["vlse"],
                          softmax_lse_accum=b["vlse_accum"], o_accum=b["vo_accum"], batch=nv, seqlen_q=VIS_SEQ_PER_VIEW, seqlen_k=VIS_SEQ_PER_VIEW,
                          num_heads_q=VIS_NH, num_heads_kv=VIS_NH, head_dim=VIS_HD,
                          q_strides=st, k_strides=st, v_strides=st, o_strides=st,
                          softmax_scale=1.0 / math.sqrt(VIS_HD), num_sms=self._num_sms, stream=stream)
        self._quant_mm(b["vo"], f"vision_attn_o_w_{i}", b["vxn"], rv, VIS_D, VIS_D, self._s(f"vision_attn_o_w_{i}"),
                       stream)
        fvk.bias_residual(b["vx"], b["vxn"], W["vision_attn_o_b"][i], rv, VIS_D, stream=stream)
        fvk.layer_norm(b["vx"], W["vision_pre_ffn_norm_w"][i], W["vision_pre_ffn_norm_b"][i], b["vxn"], rv, VIS_D,
                       VIS_EPS, stream=stream)
        self._quant_mm(b["vxn"], f"vision_ffn_up_w_{i}", b["vhid"], rv, VIS_H, VIS_D, self._s(f"vision_ffn_up_w_{i}"),
                       stream)
        fvk.add_bias_bf16(b["vhid"], W["vision_ffn_up_b"][i], rv, VIS_H, stream=stream)
        fvk.gelu_inplace(b["vhid"], rv * VIS_H, stream=stream)
        self._quant_mm(b["vhid"], f"vision_ffn_down_w_{i}", b["vxn"], rv, VIS_D, VIS_H,
                       self._s(f"vision_ffn_down_w_{i}"), stream)
        fvk.bias_residual(b["vx"], b["vxn"], W["vision_ffn_down_b"][i], rv, VIS_D, stream=stream)
        if not is_last:
            fvk.layer_norm(b["vx"], W["vision_pre_attn_norm_w"][i + 1], W["vision_pre_attn_norm_b"][i + 1], b["vxn"],
                           rv, VIS_D, VIS_EPS, stream=stream)

    # SigLIP's final norm and the projector; a sample's prefix: its image rows, then its text slots
    def _prefix_begin(self, stream: int) -> None:
        fvk, W, b = self.fvk, self.W, self._p
        nb, R, U = self._nb, self._R, self.U
        rv = nb * U
        fvk.layer_norm(b["vx"], W["vision_final_norm_w"], W["vision_final_norm_b"], b["vxn"], rv, VIS_D, VIS_EPS,
                       stream=stream)
        self._quant_mm(b["vxn"], "vision_projector_w", b["proj"], rv, ENC_D, VIS_D, self._s("vision_projector_w"), stream)
        fvk.add_bias_bf16(b["proj"], W["encoder_multi_modal_projector_b"], rv, ENC_D, stream=stream)
        prefix = self.buf["ex"][:nb * R].view(nb, R, ENC_D)
        prefix[:, :U].copy_(self.buf["proj"][:rv].view(nb, U, ENC_D))
        prefix[:, U:].copy_(self.buf["text"][:nb, :R - U])

    def _kv_layer(self, i: int):
        layer = self.B * self.slab * ENC_NKV * ENC_HD * 2
        return self._p["kcache"] + i * layer, self._p["vcache"] + i * layer

    def _encoder_layer(self, i: int, seq: int, fuse_b1: bool, stream: int) -> None:
        fvk, b = self.fvk, self._p
        nb, R, rp = self._nb, self._R, seq
        qkv = f"encoder_attn_qkv_w_{i}"
        s_qkv = self._s(qkv)
        if i == 0:
            fvk.rms_norm_fp8(b["ex"], b["ones_enc"], b["act"], rp, ENC_D, ENC_EPS, s_qkv, stream=stream)
        else:
            # the layer before's FFN output into the residual, then this layer's norm
            fvk.residual_add_rms_norm_fp8(b["ex"], b["exn"], b["ones_enc"], b["act"], rp, ENC_D, ENC_EPS, s_qkv,
                                          stream=stream)
        self._mm(b["act"], qkv, b["eqkv"], rp, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D, s_qkv, stream)
        k_l, v_l = self._kv_layer(i)
        self._check(fvk.pi05_iso_qkv_split_rope_slab(b["eqkv"], b["erope"], b["eq"], k_l, v_l, 0, nb, R, self.slab,
                                                     ENC_NH, ENC_HD, stream), "prefix QKV split")
        if i == ENC_L - 1:
            return                                         # the last layer's output is its keys and values
        q_st = (R * ENC_NH * ENC_HD, ENC_NH * ENC_HD, ENC_HD)
        kv_st = (self.slab * ENC_HD, ENC_HD, ENC_HD)
        self.fa2.fwd_bf16_seqused(Q=b["eq"], K=k_l, V=v_l, O=b["eo"], softmax_lse=b["else"],
                                  seqused_k=b["enc_counts"], batch=nb, seqlen_q=R, seqlen_k=R,
                                  num_heads_q=ENC_NH, num_heads_kv=ENC_NKV, head_dim=ENC_HD,
                                  q_strides=q_st, k_strides=kv_st, v_strides=kv_st, o_strides=q_st,
                                  softmax_scale=1.0 / math.sqrt(ENC_HD), num_sms=self._num_sms, stream=stream)
        self._quant_mm(b["eo"], f"encoder_attn_o_w_{i}", b["exn"], rp, ENC_D, ENC_D,
                       self._s(f"encoder_attn_o_w_{i}"), stream)
        gu, down = f"encoder_ffn_gate_up_w_{i}", f"encoder_ffn_down_w_{i}"
        s_gu, s_down = self._s(gu), self._s(down)
        fvk.residual_add_rms_norm_fp8(b["ex"], b["exn"], b["ones_enc"], b["act"], rp, ENC_D, ENC_EPS, s_gu,
                                      stream=stream)
        self._mm(b["act"], gu, b["egu"], rp, 2 * ENC_H, ENC_D, s_gu, stream)
        fvk.gate_geglu_merged_fp8(b["egu"], b["act"], rp, ENC_H, s_down, stream=stream)
        self._mm(b["act"], down, b["exn"], rp, ENC_D, ENC_H, s_down, stream)

    # The action expert: the shared denoising loop (Pi05Loops.transformer_decoder) over nb * horizon action rows (the
    # loop's ds, the horizon, is a sample's)
    def _decoder_begin(self, rtc_prefix_len: int, stream: int) -> None:
        self._copy_rtc_prefix(rtc_prefix_len, stream)          # refuses one
        rh = self._nb * self.H
        self.fvk.gpu_copy(self._p["state"], self._p["noise_in"], rh * ACTION_DIM * 2, stream)

    def _decoder_step_in(self, step: int, ds: int, stream: int):
        b, rh = self._p, self._nb * self.H
        self.gemm.bf16_nn(b["state"], self.W["decoder_action_in_proj_w"], b["dx"], rh, DEC_D, ACTION_DIM, stream=stream)
        self.fvk.add_bias_bf16(b["dx"], self.W["decoder_action_in_proj_b"], rh, DEC_D, stream=stream)
        return lambda i: i > 0             # every later layer's attention norm closes the layer before it

    def _decoder_layer(self, i: int, step: int, enc_seq: int, ds: int, skip_c1: bool, stream: int) -> None:
        fvk, b = self.fvk, self._p
        nb, H, R = self._nb, self.H, self._R
        rh = nb * H
        qkv = "decoder_attn_qkv_w"
        s_qkv = self._s(f"{qkv}_{i}", step)
        if not skip_c1:
            self._check(fvk.ada_rms_norm_style_fp8_periodic(b["dx"], b["ones_dec"], self._style("style_attn", step, i),
                                                            b["act"], b["dgate"], rh, DEC_D, H, DEC_EPS, s_qkv,
                                                            stream), "attention norm")
        self._mm(b["act"], f"{qkv}_{i}", b["dqkv"], rh, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D, s_qkv, stream)
        k_l, v_l = self._kv_layer(i)
        self._check(fvk.pi05_iso_qkv_split_rope_slab(b["dqkv"], b["drope"], b["dq"], k_l, v_l, b["dec_offsets"], nb,
                                                     H, self.slab, DEC_NH, DEC_HD, stream), "action QKV split")
        # split-KV over the action rows (FA2's heuristic, fixed at capture); an empty split keeps -inf
        self.buf["dlse_accum"].fill_(float("-inf"))
        q_st = (H * DEC_NH * DEC_HD, DEC_NH * DEC_HD, DEC_HD)
        kv_st = (self.slab * DEC_HD, DEC_HD, DEC_HD)
        self.fa2.fwd_bf16_seqused_splitkv(Q=b["dq"], K=k_l, V=v_l, O=b["do"], softmax_lse=b["dlse"],
                                          seqused_k=b["dec_counts"], softmax_lse_accum=b["dlse_accum"],
                                          o_accum=b["do_accum"], batch=nb, seqlen_q=H, seqlen_k=R + H,
                                          num_heads_q=DEC_NH, num_heads_kv=DEC_NKV, head_dim=DEC_HD,
                                          q_strides=q_st, k_strides=kv_st, v_strides=kv_st, o_strides=q_st,
                                          softmax_scale=1.0 / math.sqrt(DEC_HD), num_sms=self._num_sms, stream=stream)
        self._quant_mm(b["do"], f"decoder_attn_o_w_{i}", b["dxn"], rh, DEC_D, DEC_NH * DEC_HD,
                       self._s(f"decoder_attn_o_w_{i}", step), stream)
        gu, down = f"decoder_ffn_gate_up_w_{i}", f"decoder_ffn_down_w_{i}"
        s_gu, s_down = self._s(gu, step), self._s(down, step)
        self._check(fvk.gate_residual_ada_norm_fp8_periodic(b["dx"], b["dxn"], b["dgate"], b["ones_dec"],
                                                            self._style("style_ffn", step, i), b["act"], b["dgate"],
                                                            rh, DEC_D, H, DEC_EPS, s_gu, stream), "FFN norm")
        self._mm(b["act"], gu, b["dgu"], rh, 2 * DEC_H, DEC_D, s_gu, stream)
        fvk.gate_geglu_merged_fp8(b["dgu"], b["act"], rh, DEC_H, s_down, stream=stream)
        self._mm(b["act"], down, b["dxn"], rh, DEC_D, DEC_H, s_down, stream)
        if i < DEC_L - 1:
            # the gated residual and the next layer's attention norm
            self._check(fvk.gate_residual_ada_norm_fp8_periodic(
                b["dx"], b["dxn"], b["dgate"], b["ones_dec"], self._style("style_attn", step, i + 1), b["act"],
                b["dgate"], rh, DEC_D, H, DEC_EPS, self._s(f"{qkv}_{i + 1}", step), stream), "attention norm")
        else:
            fvk.gate_mul_residual(b["dx"], b["dxn"], b["dgate"], rh * DEC_D, stream=stream)

    def _decoder_step_out(self, step: int, ds: int, stream: int) -> None:
        fvk, b, rh = self.fvk, self._p, self._nb * self.H
        self._check(fvk.ada_rms_norm_style_periodic(b["dx"], b["ones_dec"], self._style("style_final", step), b["dxn"],
                                                    b["dgate"], rh, DEC_D, self.H, DEC_EPS, stream), "final norm")
        self.gemm.bf16_nn(b["dxn"], self.W["decoder_action_out_proj_w"], b["dact"], rh, ACTION_DIM, DEC_D, stream=stream)
        fvk.add_bias_bf16(b["dact"], self.W["decoder_action_out_proj_b"], rh, ACTION_DIM, stream=stream)
        # state += the step (the output projection carries -1 / steps)
        fvk.residual_add(b["state"], b["dact"], rh * ACTION_DIM, stream=stream)

    # ---- a call ---------------------------------------------------------------------------------------------------
    def release(self) -> None:
        """Give the batch's device and page-locked memory back. The batch serves no call after it."""
        if getattr(self, "stream", None) is not None:
            self.stream.synchronize()
        self.graphs, self.buf, self.host, self.index, self.styles = {}, {}, {}, {}, {}
        self.rope_table = self.pos = self.scales = None

    def run(self, image_tensors: torch.Tensor, prompt_tokens, noise: torch.Tensor, *,
            prefix_rows: int | None = None) -> torch.Tensor:
        """The actions of `n` observations (n at most the batch), normalised, on the device: a new (n, horizon, 32)
        BF16 tensor, ordered on the caller's current stream.

        `image_tensors`: (n, views, 224, 224, 3) in [-1, 1] (cast to BF16 once, as the single pass casts a view);
        `prompt_tokens`: n lists of token ids, each 1 to `text_tokens` of them; `noise`: (n, horizon, 32) (cast to
        BF16 as the single pass casts it). Device inputs are read after the work already queued on the caller's
        stream. `prefix_rows`: the prefix rows a sample computes, by default its image rows and the text slots up to
        the longest prompt (a multiple of 8); the prefix's every row (``P``) gives the shapes of the single pass's
        fixed-shape pipeline."""
        n = len(prompt_tokens)
        V, H, U, T = self.V, self.H, self.U, self.T
        if not 1 <= n <= self.B:
            raise ValueError(f"1 to {self.B} observations a call, got {n}")
        if tuple(image_tensors.shape) != (n, V, IMG_HW, IMG_HW, 3):
            raise ValueError(f"image_tensors must be {(n, V, IMG_HW, IMG_HW, 3)}, got {tuple(image_tensors.shape)}")
        if tuple(noise.shape) != (n, H, ACTION_DIM):
            raise ValueError(f"noise must be {(n, H, ACTION_DIM)}, got {tuple(noise.shape)}")
        lengths = [len(ids) for ids in prompt_tokens]
        if min(lengths) < 1 or max(lengths) > T:
            raise ValueError(f"a prompt takes 1 to {T} tokens, got lengths {lengths}")
        for t in prompt_tokens:
            check_token_ids(t, self.fe.embedding_weight)
        valid = np.asarray(lengths, dtype=np.int32) + U
        if prefix_rows is None:
            R = min(self.P, int(-(-int(valid.max()) // 8) * 8))   # image rows, text slots up to the longest prompt
        elif int(valid.max()) <= prefix_rows <= self.P:
            R = int(prefix_rows)
        else:
            raise ValueError(f"prefix_rows must hold the longest prompt and fit the prefix: "
                             f"{int(valid.max())} to {self.P}, got {prefix_rows}")
        rh = n * H
        caller = torch.cuda.current_stream()
        self._staged.synchronize()                           # the last call's copies have left the staging buffers
        hs = self.host
        ids = hs["ids"].numpy()
        ids[:n] = 0
        for j, t in enumerate(prompt_tokens):
            ids[j, :lengths[j]] = t
        counts = hs["counts"].numpy()
        counts[0, :n], counts[1, :n], counts[2, :n] = valid, valid + H, valid
        hs["prefix"].numpy()[:n * R] = np.tile(np.arange(R), n)
        hs["dec"].numpy()[:rh] = (valid[:, None] + np.arange(H)[None, :]).reshape(-1)
        self.stream.wait_stream(caller)
        try:
            out = self._replay(image_tensors, noise, n, R)
        finally:
            # the caller's inputs are read on the batch's stream: nothing the caller queues next (freeing them
            # included) runs before that
            caller.wait_stream(self.stream)
        out.record_stream(caller)
        self.calls += 1
        return out

    def _replay(self, image_tensors, noise, n: int, R: int) -> torch.Tensor:
        V, H = self.V, self.H
        rh = n * H
        hs = self.host
        with torch.cuda.stream(self.stream), torch.no_grad():
            self._take_scales()
            buf = self.buf
            buf["ids"][:n].copy_(hs["ids"][:n], non_blocking=True)
            for k, key in enumerate(("enc_counts", "dec_counts", "dec_offsets")):
                buf[key][:n].copy_(hs["counts"][k, :n], non_blocking=True)
            self.index["prefix"][:n * R].copy_(hs["prefix"][:n * R], non_blocking=True)
            self.index["dec"][:rh].copy_(hs["dec"][:rh], non_blocking=True)
            self._staged.record()
            buf["images"][:n * V].copy_(image_tensors.reshape(n * V, IMG_HW, IMG_HW, 3).to(dtype=torch.bfloat16))
            buf["noise_in"][:rh].copy_(noise.reshape(rh, ACTION_DIM).to(dtype=torch.bfloat16))
            graph = self.graphs.get((n, R))
            if graph is None:
                self._run(self.stream.cuda_stream, n, R)   # eager once: the kernels' lazy state exists before capture
                self.stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                # thread-local: another thread of the host using CUDA meanwhile does not break the capture
                with torch.cuda.graph(graph, stream=self.stream, capture_error_mode="thread_local"):
                    self._run(self.stream.cuda_stream, n, R)
                self.graphs[(n, R)] = graph
                while len(self.graphs) > GRAPHS_KEPT:
                    self.graphs.popitem(last=False)
            else:
                self.graphs.move_to_end((n, R))
            graph.replay()
            return buf["state"][:rh].view(n, H, ACTION_DIM).clone()
