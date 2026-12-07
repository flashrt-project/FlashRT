"""FlashRT -- Pi0.5 ``train_isomorphic`` over a batch of observations, in a training engine's prefix layout.

The fused bindings' ``train_isomorphic`` arithmetic (``pipeline_rtx_fused``) serves one observation a call. This
pass serves ``batch`` observations, each with its own prompt, in one graph replay, with the arithmetic of the
single-observation pass sample by sample and the layout a training engine keeps a batch in (FlashRT-Train's policy
schedule): a sample's prefix is its views' image rows and then ``text_tokens`` text slots, the prompt's tokens and
then padding (token 0, masked), so every sample has the same rows and the prompts' lengths are data, not shapes.

What the layout asks of the arithmetic, and how it keeps a sample's bits those of the single pass:

* every GEMM runs the algorithm the library ranks first for ``ISO_GEMM_SAMPLES`` times its rows per sample (the
  trainer's rule: a linear over r rows per sample is pinned at r * 8 rows, whatever the batch), as the trainer
  issues it (the projections of Q, K and V, and of gate and up, as separate GEMMs over column ranges); a row's
  result does not depend on the other rows;
* the attentions are one group a sample, each with its own count of keys (the valid prefix rows, then the action
  rows): a sample's keys and values live in a slab of ``prefix_rows + horizon`` rows, its action rows' keys right
  after its valid prefix rows;
* the rotary table is one row a row of the projection: a valid row's position is its index, a padded slot's the
  last valid one's (positions are the running count of valid tokens, less one), an action row's the valid prefix's
  length plus its index;
* the denoising state, the schedule and the time conditioning are the frontend's mode's: FP32 state, one schedule
  for the batch, step noise a sample.

The layers and the denoising steps are the model's loops (``Pi05Loops``, the ones every pipeline runs); this pass
supplies their pieces, its layout and launches around them. The frontend owns the weights (the pointers of its
pipelines, rewritten in place by a reload) and the two ends' FP32 tensors; this object owns the batch's buffers, its
graph and its copies of two weights (the position embedding over its views, the prompts' text rows), which a reload
of the whole model refreshes (``refresh_derived``).
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from flash_rt.models.pi05.pipeline_rtx import (
    ACTION_DIM, DEC_D, DEC_H, DEC_HD, DEC_L, DEC_NH, DEC_NKV,
    ENC_D, ENC_H, ENC_HD, ENC_L, ENC_NH, ENC_NKV,
    VIS_D, VIS_H, VIS_HD, VIS_NH, VIS_SEQ_PER_VIEW,
    Pi05Loops,
)
from flash_rt.models.pi05.pipeline_rtx_fused import _bf16_bits_rounded_once

VIS_PATCH_FLAT = 588          # 14 x 14 x 3: a patch, flattened
IMG_HW = 224
EPS = 1e-6
ISO_GEMM_SAMPLES = 8          # the trainer's reference width (FlashRT-Train's kGemmReferenceWidth, both targets)


TEXT_ROWS_KEPT = 64           # prompts whose text rows a batch keeps (least recently used dropped first)


@functools.lru_cache(maxsize=256)
def prompt_token_ids(prompt: str) -> tuple:
    """A prompt's token ids (host side), as the batch lays them in its text slots."""
    from flash_rt.frontends.torch.pi05_rtx import _prompt_token_ids
    return tuple(_prompt_token_ids(prompt))


def check_batch_inputs(images, prompts, noise, step_noise, *, views: int, horizon: int, steps: int, text_tokens: int,
                       max_observations=None):
    """A batched call's inputs refused on the host, before a batch is chosen or built: `images` a list of `views`
    uint8 (224, 224, 3) frames per observation, one prompt each, at most `text_tokens` tokens; `noise` (n, horizon,
    32) and `step_noise` (steps, n, horizon, 32), taken as FP32 here. Returns (n, noise, step_noise), the two as
    contiguous FP32 arrays: what the call uses, so nothing the call takes is converted after a batch exists."""
    if isinstance(text_tokens, bool) or int(text_tokens) != text_tokens or text_tokens < 1:
        raise ValueError(f"text_tokens is a positive number of text slots, got {text_tokens!r}")
    n = len(images)
    if n < 1 or len(prompts) != n:
        raise ValueError(f"one or more observations, one prompt each (got {n} observations, {len(prompts)} prompts)")
    if max_observations is not None and n > max_observations:
        raise ValueError(f"1 to {max_observations} observations a pass, got {n}")
    for j in range(n):
        frames = images[j]
        if len(frames) != views:
            raise ValueError(f"{views} views a sample")
        for f in frames:
            if not isinstance(f, np.ndarray) or f.dtype != np.uint8 or f.shape != (IMG_HW, IMG_HW, 3):
                raise ValueError("uint8 frames of 224 x 224 x 3")
    noise = _fp32(noise, "noise", (n, horizon, ACTION_DIM))
    step_noise = _fp32(step_noise, "step_noise", (steps, n, horizon, ACTION_DIM))
    for prompt in prompts:
        length = len(prompt_token_ids(prompt))
        if length > text_tokens:
            raise ValueError(f"the prompt takes {length} tokens; the prefix has {text_tokens} text slots")
    return n, noise, step_noise


def _fp32(value, name: str, shape: tuple) -> np.ndarray:
    """`value` as a contiguous FP32 array of `shape`, finite (NumPy takes None as NaN), or a ValueError naming it."""
    try:
        array = np.ascontiguousarray(value, dtype=np.float32)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be FP32 numbers of shape {shape}: {e}") from None
    if array.shape != shape:
        raise ValueError(f"{name} is {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite FP32 numbers")
    return array


class Pi05IsoBatch(Pi05Loops):
    """`batch` observations a call through the frontend's `train_isomorphic` arithmetic (see the module).

    `frontend`: a fused binding built with ``arithmetic="train_isomorphic", sde=True`` (the schedule sampler).
    `text_tokens`: the text slots of a sample's prefix (the trainer's); a prompt takes at most that many tokens.
    """

    def __init__(self, frontend, batch: int, text_tokens: int):
        if not getattr(frontend, "_isomorphic", False) or not getattr(frontend, "_iso_sde", False):
            raise ValueError("a batch runs the train_isomorphic schedule sampler: build the frontend with "
                             "arithmetic='train_isomorphic', sde=True")
        if batch < 1 or text_tokens < 1:
            raise ValueError("batch and text_tokens are positive")
        fvk = frontend.fvk
        missing = [n for n in ("pi05_iso_qkv_split_rope_slab", "pi05_iso_keys_model_order", "shared_attention", "shared_vision_attention",
                               "shared_linear_ordered", "shared_affine_step") if not hasattr(fvk, n)]
        if missing or not hasattr(frontend.gemm, "bf16_nn_selected"):
            raise RuntimeError("the batched train_isomorphic pass is not in this build: missing "
                               + ", ".join(missing + ([] if hasattr(frontend.gemm, "bf16_nn_selected")
                                                      else ["GemmRunner.bf16_nn_selected"])))
        self.fe, self.fvk, self.runner = frontend, fvk, frontend.gemm
        # the selected algorithm itself: at a batch's rows it is the fast one already, and a match a shape would be
        # made again for every count of observations and prefix rows a rollout brings
        self._gemm_call = self.runner.bf16_nn_selected
        self.B, self.V, self.H, self.S, self.T = batch, frontend.num_views, frontend.chunk_size, frontend._num_steps, text_tokens
        self.vision_num_layers = getattr(frontend.pipeline, "vision_num_layers", 27) if frontend.pipeline is not None else 27
        self.P = self.V * VIS_SEQ_PER_VIEW + text_tokens        # prefix rows a sample
        self.slab = self.P + self.H                               # key / value rows a sample
        # what the shared loops read (Pi05Loops)
        self.num_steps, self.chunk_size, self.encoder_seq_len = self.S, self.H, self.P
        self.W = frontend._build_pipeline_weights()
        dev, bf, f32, i32 = torch.device("cuda"), torch.bfloat16, torch.float32, torch.int32
        B, V, H, S, P = self.B, self.V, self.H, self.S, self.P
        rv, rp, rh = B * V * VIS_SEQ_PER_VIEW, B * P, B * H
        e = lambda *shape, dtype=bf: torch.empty(*shape, dtype=dtype, device=dev)   # noqa: E731
        self.buf = {
            # vision
            "frames": e(B * V, IMG_HW, IMG_HW, 3, dtype=torch.uint8), "frame_index": e(B * V * IMG_HW * IMG_HW * 3, dtype=i32),
            "images": e(B * V, IMG_HW, IMG_HW, 3), "patches": e(rv, VIS_PATCH_FLAT),
            "vx": e(rv, VIS_D), "vxn": e(rv, VIS_D), "vqkv": e(rv, 3 * VIS_D), "vq": e(rv, VIS_D), "vk": e(rv, VIS_D),
            "vv": e(rv, VIS_D), "vo": e(rv, VIS_D), "vhid": e(rv, VIS_H), "vstats": e(2, B * V * VIS_NH * VIS_SEQ_PER_VIEW, dtype=f32),
            "proj": e(rv, ENC_D),
            # prefix
            "ex": e(rp, ENC_D), "exn": e(rp, ENC_D), "eqkv": e(rp, (ENC_NH + 2 * ENC_NKV) * ENC_HD), "eq": e(rp, ENC_NH * ENC_HD),
            "eo": e(rp, ENC_NH * ENC_HD), "egate": e(rp, ENC_H), "ehid": e(rp, ENC_H), "erope": e(rp, ENC_HD),
            "kcache": e(ENC_L, B * self.slab, ENC_NKV * ENC_HD), "vcache": e(ENC_L, B * self.slab, ENC_NKV * ENC_HD),
            "kmodel": e(ENC_L, B * self.slab, ENC_NKV * ENC_HD),
            "text": e(B, self.T, ENC_D), "prefix_counts": e(B, dtype=i32),
            # action expert
            "dx": e(rh, DEC_D), "dxn": e(rh, DEC_D), "dgate": e(rh, DEC_D), "dqkv": e(rh, (DEC_NH + 2 * DEC_NKV) * DEC_HD),
            "dq": e(rh, DEC_NH * DEC_HD), "do": e(rh, DEC_NH * DEC_HD), "dmerged": e(rh, 2 * DEC_H), "dhid": e(rh, DEC_H),
            "drope": e(rh, DEC_HD), "dec_counts": e(B, dtype=i32), "dec_offsets": e(B, dtype=i32),
            "noise_bf16": e(rh, ACTION_DIM), "noise": e(rh, ACTION_DIM, dtype=f32), "state": e(rh, ACTION_DIM, dtype=f32),
            "velocity": e(rh, ACTION_DIM, dtype=f32), "step_noise": e(S, rh, ACTION_DIM, dtype=f32),
            "trace_x": e(S, rh, ACTION_DIM, dtype=f32), "trace_v": e(S, rh, ACTION_DIM, dtype=f32),
        }
        with torch.no_grad():
            pos = frontend._ckpt_bf16["vision_position_embedding"].reshape(VIS_SEQ_PER_VIEW, VIS_D)
            self.buf["pos"] = pos.repeat(B * V, 1).contiguous()
            # the rotary table of every position a sample can hold, float64 rounded once to BF16 (the mode's)
            inv = 1.0 / (10000 ** (np.arange(0, ENC_HD, 2, dtype=np.float64) / ENC_HD))
            phase = np.arange(self.slab, dtype=np.float64)[:, None] * inv[None, :]
            table = np.stack([_bf16_bits_rounded_once(np.cos(phase)), _bf16_bits_rounded_once(np.sin(phase))], axis=-1)
            self.rope_table = torch.from_numpy(table.reshape(self.slab, ENC_HD).view(np.int16).copy()).to(dev).view(bf)
            self.frame_table = frontend._frame_value_table_device()
        # host staging (page-locked) of a call's inputs and outputs
        pin = lambda *shape, dtype=f32: torch.empty(*shape, dtype=dtype, pin_memory=True)   # noqa: E731
        self.host = {
            "frames": pin(B * V, IMG_HW, IMG_HW, 3, dtype=torch.uint8), "noise": pin(rh, ACTION_DIM),
            "step_noise": pin(S, rh, ACTION_DIM), "prefix_index": pin(rp, dtype=torch.int64), "dec_index": pin(rh, dtype=torch.int64),
            "prefix_counts": pin(B, dtype=i32), "dec_counts": pin(B, dtype=i32), "dec_offsets": pin(B, dtype=i32),
            "state": pin(rh, ACTION_DIM), "trace_x": pin(S, rh, ACTION_DIM), "trace_v": pin(S, rh, ACTION_DIM),
        }
        self.dev_index = {"prefix": e(rp, dtype=torch.int64), "dec": e(rh, dtype=torch.int64)}
        self._text_cache = OrderedDict()   # prompt -> (device [text_tokens, ENC_D] slot rows, valid tokens), bounded
        self.stream = torch.cuda.Stream()
        self.graphs = {}          # (observations, prefix rows) -> the pass's graph
        self.calls = self.served = 0
        self.rows = self.P

    # ---- GEMMs: the trainer's linears, at its selection --------------------------------------------------------
    def _gemm(self, A, Bw, D, M, parts, K, unit, stream):
        """D (M, sum(parts)) = A @ Bw as one GEMM per column range `parts` (the trainer's linears), each with the
        algorithm ranked first for ISO_GEMM_SAMPLES * unit rows."""
        N, col = sum(parts), 0
        for n in parts:
            self._gemm_call(A, Bw + 2 * col, D + 2 * col, M, n, K, N, N, ISO_GEMM_SAMPLES * unit, stream)
            col += n

    @staticmethod
    def _check(rc, what):
        if rc != 0:
            raise RuntimeError(f"batched train_isomorphic: {what} failed with status {rc}")

    # ---- the pass: the shared loops (Pi05Loops) over this batch's pieces ------------------------------------------
    def _run(self, stream: int, nb: int, R: int) -> None:
        """The pass over the first `nb` samples of the buffers, the first `R` rows of each sample's prefix computed (its
        image rows and the text slots up to the batch's longest prompt; the rows behind are padding, which no real row
        reads): a graph a (count, rows). The GEMMs' algorithms are the whole layout's (P rows a sample) whatever R.
        The layers and the steps are the shared loops' (Pi05Loops); what is here is the batch's layout around them."""
        self._nb, self._R = nb, R
        self._ptr = {k: v.data_ptr() for k, v in self.buf.items()}
        self._iso_ptr = {k: t.data_ptr() for k, t in self.fe._iso.items()}
        self._vision_begin(stream)
        self._vision_layers(nb * self.V * VIS_SEQ_PER_VIEW, False, stream)
        self._vision_end(stream)
        self._prefix_begin(stream)
        self._encoder_layers(nb * R, False, stream)
        self.transformer_decoder(stream)
        # the prefix's keys in the model's column order, for a training engine's kept prefix (the values as they are)
        b = self._ptr
        self._check(self.fvk.pi05_iso_keys_model_order(b["kcache"], b["kmodel"], ENC_L * self.B * self.slab, ENC_NKV,
                                                        ENC_HD, stream), "keys")

    # SigLIP: frames -> images, the patch embedding and layer 0's norm; the layers; the final norm and the projector
    def _vision_begin(self, stream: int) -> None:
        fvk, W, b = self.fvk, self.W, self._ptr
        B, V = self._nb, self.V
        rv, uv = B * V * VIS_SEQ_PER_VIEW, V * VIS_SEQ_PER_VIEW
        pixels = B * V * IMG_HW * IMG_HW * 3
        torch.index_select(self.frame_table, 0, self.buf["frame_index"][:pixels], out=self.buf["images"].view(-1)[:pixels])
        fvk.patch_im2col(b["images"], b["patches"], B * V, stream)
        self._gemm(b["patches"], W["vision_patch_embedding_w"], b["vx"], rv, (VIS_D,), VIS_PATCH_FLAT, uv, stream)
        fvk.bias_residual(b["vx"], b["pos"], W["vision_patch_embedding_b"], rv, VIS_D, stream=stream)
        fvk.layer_norm(b["vx"], W["vision_pre_attn_norm_w"][0], W["vision_pre_attn_norm_b"][0], b["vxn"], rv, VIS_D, EPS,
                       stream=stream)

    def _vision_layer(self, i: int, seq: int, use_fp8: bool, stream: int, is_last: bool = False) -> None:
        fvk, W, b = self.fvk, self.W, self._ptr
        B, V = self._nb, self.V
        rv, uv = seq, V * VIS_SEQ_PER_VIEW
        self._gemm(b["vxn"], W["vision_attn_qkv_w"][i], b["vqkv"], rv, (VIS_D, VIS_D, VIS_D), VIS_D, uv, stream)
        rc = fvk.pi05_fused_bias_qkv_split(b["vqkv"], W["vision_attn_qkv_b"][i], b["vq"], b["vk"], b["vv"], rv, VIS_D, stream)
        if rc != 0:
            self._check(rc, "SigLIP QKV split")
        self._check(fvk.shared_vision_attention(
            b["vq"], b["vk"], b["vv"], b["vo"], b["vstats"], b["vstats"] + self.B * V * VIS_NH * VIS_SEQ_PER_VIEW * 4,
            1.0 / math.sqrt(VIS_HD), B * V, VIS_SEQ_PER_VIEW, VIS_NH, VIS_HD, stream), "SigLIP attention")
        self._gemm(b["vo"], W["vision_attn_o_w"][i], b["vxn"], rv, (VIS_D,), VIS_D, uv, stream)
        fvk.bias_residual_layer_norm_bf16(b["vx"], b["vxn"], W["vision_attn_o_b"][i], W["vision_pre_ffn_norm_w"][i],
                                          W["vision_pre_ffn_norm_b"][i], b["vxn"], rv, VIS_D, EPS, stream=stream)
        self._gemm(b["vxn"], W["vision_ffn_up_w"][i], b["vhid"], rv, (VIS_H,), VIS_D, uv, stream)
        fvk.bias_gelu_bf16_strict(b["vhid"], W["vision_ffn_up_b"][i], rv, VIS_H, stream=stream)
        self._gemm(b["vhid"], W["vision_ffn_down_w"][i], b["vxn"], rv, (VIS_D,), VIS_H, uv, stream)
        if is_last:
            fvk.bias_residual(b["vx"], b["vxn"], W["vision_ffn_down_b"][i], rv, VIS_D, stream=stream)
        else:
            fvk.bias_residual_layer_norm_bf16(b["vx"], b["vxn"], W["vision_ffn_down_b"][i], W["vision_pre_attn_norm_w"][i + 1],
                                              W["vision_pre_attn_norm_b"][i + 1], b["vxn"], rv, VIS_D, EPS, stream=stream)

    def _vision_end(self, stream: int) -> None:
        fvk, W, b = self.fvk, self.W, self._ptr
        rv, uv = self._nb * self.V * VIS_SEQ_PER_VIEW, self.V * VIS_SEQ_PER_VIEW
        fvk.layer_norm(b["vx"], W["vision_final_norm_w"], W["vision_final_norm_b"], b["vxn"], rv, VIS_D, EPS, stream=stream)
        self._gemm(b["vxn"], W["encoder_multi_modal_projector_w"], b["proj"], rv, (ENC_D,), VIS_D, uv, stream)
        fvk.add_bias_bf16(b["proj"], W["encoder_multi_modal_projector_b"], rv, ENC_D, stream=stream)

    # The prefix: a sample's image rows, then its text slots; layer 0's attention norm; the layers (a layer's keys and
    # values: the buffers' whole batch of slabs)
    def _prefix_begin(self, stream: int) -> None:
        B, R, uv = self._nb, self._R, self.V * VIS_SEQ_PER_VIEW
        rv, rp = B * uv, B * R
        prefix = self.buf["ex"][:rp].view(B, R, ENC_D)
        prefix[:, :uv].copy_(self.buf["proj"][:rv].view(B, uv, ENC_D))
        prefix[:, uv:].copy_(self.buf["text"][:B, :R - uv])
        b = self._ptr
        self._check(self.fvk.pi05_fused_rms_norm_f32w(b["ex"], self.W["enc_norm_attn_f32"][0], b["exn"], rp, ENC_D, EPS,
                                                      stream), "prefix attention norm")

    def _kv_layer(self, i: int):
        kv_layer = self.B * self.slab * ENC_HD * 2
        return self._ptr["kcache"] + i * kv_layer, self._ptr["vcache"] + i * kv_layer

    def _encoder_layer(self, i: int, seq: int, fuse_b1: bool, stream: int) -> None:
        fvk, W, b = self.fvk, self.W, self._ptr
        B, R, P, rp = self._nb, self._R, self.P, seq
        self._gemm(b["exn"], W["encoder_attn_qkv_w"][i], b["eqkv"], rp, (ENC_NH * ENC_HD, ENC_HD, ENC_HD), ENC_D, P, stream)
        k_l, v_l = self._kv_layer(i)
        self._check(fvk.pi05_iso_qkv_split_rope_slab(b["eqkv"], b["erope"], b["eq"], k_l, v_l, 0, B, R, self.slab,
                                                     ENC_NH, ENC_HD, stream), "prefix QKV split")
        if i == ENC_L - 1:
            return                                         # the last layer's output is its keys and values
        self._check(fvk.shared_attention(b["eq"], k_l, v_l, b["eo"], b["prefix_counts"], R, 1.0 / math.sqrt(ENC_HD), B, 1,
                                         R * ENC_NH, ENC_HD, R * ENC_NH * ENC_HD, self.slab * ENC_HD, True, stream),
                    "prefix attention")
        self._gemm(b["eo"], W["encoder_attn_o_w"][i], b["exn"], rp, (ENC_D,), ENC_D, P, stream)
        self._check(fvk.pi05_fused_residual_rms_norm_f32w(b["exn"], b["ex"], W["enc_norm_ffn_f32"][i], b["exn"], rp, ENC_D,
                                                           EPS, stream), "prefix FFN norm")
        self._gemm(b["exn"], W["encoder_ffn_gate_w"][i], b["egate"], rp, (ENC_H,), ENC_D, P, stream)
        self._gemm(b["exn"], W["encoder_ffn_up_w"][i], b["ehid"], rp, (ENC_H,), ENC_D, P, stream)
        rc = fvk.pi05_fused_geglu(b["egate"], b["ehid"], b["ehid"], rp * ENC_H, stream)
        if rc != 0:
            self._check(rc, "prefix GeGLU")
        self._gemm(b["ehid"], W["encoder_ffn_down_w"][i], b["exn"], rp, (ENC_D,), ENC_H, P, stream)
        # residual += FFN; the next layer's attention norm (the last layer's keys and values are read from it)
        self._check(fvk.pi05_fused_residual_rms_norm_f32w(b["exn"], b["ex"], W["enc_norm_attn_f32"][i + 1], b["exn"], rp,
                                                           ENC_D, EPS, stream), "prefix attention norm")

    # The action expert: the shared denoising loop (Pi05Loops.transformer_decoder) over the batch's action rows, nb *
    # horizon of them (the loop's ds, the horizon, is a sample's)
    def _modulation(self, step: int, norm: int) -> int:
        return self._iso_ptr["modulation"] + ((step * (2 * DEC_L + 1) + norm) * 3 * DEC_D) * 4

    def _decoder_begin(self, rtc_prefix_len: int, stream: int) -> None:
        self._copy_rtc_prefix(rtc_prefix_len, stream)          # refuses one
        b, rh = self._ptr, self._nb * self.H
        # the state's start: the FP32 noise, and its BF16 rounding (the steps rewrite both, so both are set here)
        self.fvk.gpu_copy(b["state"], b["noise"], rh * ACTION_DIM * 4, stream)
        self.buf["noise_bf16"].copy_(self.buf["noise"])

    def _decoder_step_in(self, step: int, ds: int, stream: int):
        b, iso, rh = self._ptr, self._iso_ptr, self._nb * self.H
        self._check(self.fvk.pi05_dec_fused_action_in_norm_f32(b["noise_bf16"], iso["action_in_w"], iso["action_in_b"], b["dx"],
                                                                self._modulation(step, 0), b["dxn"], b["dgate"], rh, EPS, stream),
                    "action_in")
        return lambda i: True              # every layer's attention norm comes from the launch before it

    def _decoder_layer(self, i: int, step: int, enc_seq: int, ds: int, skip_c1: bool, stream: int) -> None:
        fvk, W, b = self.fvk, self.W, self._ptr
        B, H = self._nb, self.H
        rh = B * H
        self._gemm(b["dxn"], W["decoder_attn_qkv_w"][i], b["dqkv"], rh, (DEC_NH * DEC_HD, DEC_HD, DEC_HD), DEC_D, H, stream)
        k_l, v_l = self._kv_layer(i)
        self._check(fvk.pi05_iso_qkv_split_rope_slab(b["dqkv"], b["drope"], b["dq"], k_l, v_l, b["dec_offsets"], B, H,
                                                     self.slab, DEC_NH, DEC_HD, stream), "action QKV split")
        self._check(fvk.shared_attention(b["dq"], k_l, v_l, b["do"], b["dec_counts"], self.slab, 1.0 / math.sqrt(DEC_HD), B, 1,
                                         H * DEC_NH, DEC_HD, H * DEC_NH * DEC_HD, self.slab * DEC_HD, True, stream),
                    "attention")
        self._gemm(b["do"], W["decoder_attn_o_w"][i], b["dxn"], rh, (DEC_D,), DEC_NH * DEC_HD, H, stream)
        self._check(fvk.pi05_dec_fused_residual_ada_norm_f32m(b["dxn"], b["dx"], b["dgate"], self._modulation(step, 2 * i + 1),
                                                               b["dxn"], b["dgate"], rh, DEC_D, EPS, stream), "o norm")
        self._gemm(b["dxn"], W["dec_gate_up"][i], b["dmerged"], rh, (DEC_H, DEC_H), DEC_D, H, stream)
        fvk.gate_geglu_merged(b["dmerged"], b["dhid"], rh, DEC_H, stream=stream)
        self._gemm(b["dhid"], W["decoder_ffn_down_w"][i], b["dxn"], rh, (DEC_D,), DEC_H, H, stream)
        self._check(fvk.pi05_dec_fused_residual_ada_norm_f32m(b["dxn"], b["dx"], b["dgate"], self._modulation(step, 2 * (i + 1)),
                                                               b["dxn"], b["dgate"], rh, DEC_D, EPS, stream), "down norm")

    def _decoder_step_out(self, step: int, ds: int, stream: int) -> None:
        fvk, b, iso = self.fvk, self._ptr, self._iso_ptr
        rh = self._nb * self.H
        state_bytes = rh * ACTION_DIM * 4
        self._check(fvk.shared_linear_ordered(b["dxn"], iso["action_out_w"], iso["action_out_b"], b["velocity"], rh, DEC_D,
                                              ACTION_DIM, 32, True, stream), "action_out")
        fvk.gpu_copy(b["trace_x"] + step * state_bytes, b["state"], state_bytes, stream)
        fvk.gpu_copy(b["trace_v"] + step * state_bytes, b["velocity"], state_bytes, stream)
        coef = iso["schedule"] + step * 3 * 4
        self._check(fvk.shared_affine_step(b["state"], b["velocity"], b["step_noise"] + step * state_bytes, coef, coef + 4, coef + 8,
                                           b["state"], b["noise_bf16"], rh * ACTION_DIM, stream), "step")

    def refresh_derived(self) -> None:
        """After a reload of the whole model (inside the frontend's reload guard): the batch's own copies of the
        frontend's weights, the vision position embedding repeated over the batch's views and the prompts' text rows
        (from the embedding table), taken again. The weights' pointers are the frontend's, rewritten in place."""
        with torch.no_grad():
            pos = self.fe._ckpt_bf16["vision_position_embedding"].reshape(VIS_SEQ_PER_VIEW, VIS_D)
            self.buf["pos"].copy_(pos.repeat(self.B * self.V, 1))
        self._text_cache.clear()
        if self.buf["pos"].is_cuda:
            torch.cuda.synchronize()

    def prefix(self) -> dict:
        """The last call's prefix, for a training engine's kept prefix (FlashRT-Train's policy_prefix_given), valid
        until the next call: device pointers to every layer's keys (the model's column order) and values, bf16
        [batch, prefix_rows + horizon, 256] a layer at `layer_stride` bytes (a sample's prefix rows are its keys; the
        rest is scratch), and to the last layer's input, bf16 [batch, hidden_rows, 2048] (the prefix's first rows, every
        real token among them)."""
        return {"keys": self.buf["kmodel"].data_ptr(), "values": self.buf["vcache"].data_ptr(),
                "layer_stride": self.B * self.slab * ENC_NKV * ENC_HD * 2, "hidden": self.buf["ex"].data_ptr(),
                "hidden_rows": self.rows, "prefix_rows": self.P, "rows_per_sample": self.slab}

    # ---- a call ---------------------------------------------------------------------------------------------------
    def _text_rows(self, prompt: str):
        hit = self._text_cache.get(prompt)
        if hit is not None:
            self._text_cache.move_to_end(prompt)
            return hit
        ids = list(prompt_token_ids(prompt))
        if len(ids) > self.T:
            raise ValueError(f"the prompt takes {len(ids)} tokens; the prefix has {self.T} text slots")
        table = self.fe.embedding_weight
        token_ids = torch.tensor(ids + [0] * (self.T - len(ids)), dtype=torch.long, device=table.device)
        with torch.no_grad():
            rows = F.embedding(token_ids, table)
            rows = (rows * float(rows.shape[-1] ** 0.5)).contiguous()
        torch.cuda.current_stream().synchronize()   # computed on this stream; a call's copies run on its own
        hit = self._text_cache[prompt] = (rows, len(ids))
        while len(self._text_cache) > TEXT_ROWS_KEPT:
            self._text_cache.popitem(last=False)
        return hit

    def release(self) -> None:
        """Give the batch's device and page-locked memory back (its graphs, buffers and copies): the frontend drops a
        batch it no longer keeps. The batch serves no call after it."""
        if getattr(self, "stream", None) is not None:
            self.stream.synchronize()
        self.graphs, self.buf, self.host, self.dev_index = {}, {}, {}, {}
        self._text_cache.clear()
        self.rope_table = self.frame_table = None

    def run(self, images, prompts, noise, step_noise):
        """One graph replay of `n` observations (n at most the batch; a graph is captured for each count on its first
        call). `images`: per sample a list of `num_views` uint8 frames (224, 224, 3); `prompts`: per sample; `noise`
        (n, horizon, 32) and `step_noise` (steps, n, horizon, 32) FP32. The schedule is the frontend's
        (set_sampler_schedule). Returns (actions (n, horizon, 32), trace x, trace v (steps, n, horizon, 32)), FP32 host
        arrays of the caller's own."""
        n, noise, step_noise = check_batch_inputs(images, prompts, noise, step_noise, views=self.V, horizon=self.H,
                                                  steps=self.S, text_tokens=self.T, max_observations=self.B)
        V, H, S, P = self.V, self.H, self.S, self.P
        hs = self.host
        frames = hs["frames"].numpy()
        valid = np.empty(n, np.int32)
        texts = []
        for j in range(n):
            for v_i, f in enumerate(images[j]):
                frames[j * V + v_i] = f
            rows, length = self._text_rows(prompts[j])
            texts.append(rows)
            valid[j] = V * VIS_SEQ_PER_VIEW + length
        # the prefix rows computed: the image rows and the text slots up to the longest prompt, a multiple of 8
        R = min(P, int(-(-(int(valid.max())) // 8) * 8))
        rh = n * H
        hs["noise"].numpy()[:rh] = noise.reshape(rh, ACTION_DIM)
        hs["step_noise"].numpy().reshape(-1)[:S * rh * ACTION_DIM] = step_noise.reshape(-1)
        idx_p = hs["prefix_index"].numpy()[:n * R].reshape(n, R)
        idx_d = hs["dec_index"].numpy()[:rh].reshape(n, H)
        np.minimum(np.arange(R)[None, :], valid[:, None] - 1, out=idx_p)
        np.add(valid[:, None], np.arange(H)[None, :], out=idx_d)
        hs["prefix_counts"].numpy()[:n] = valid
        hs["dec_counts"].numpy()[:n] = valid + H
        hs["dec_offsets"].numpy()[:n] = valid
        pixels = n * V * IMG_HW * IMG_HW * 3
        with torch.cuda.stream(self.stream), torch.no_grad():
            buf = self.buf
            buf["frames"].view(-1)[:pixels].copy_(hs["frames"].view(-1)[:pixels], non_blocking=True)
            buf["frame_index"][:pixels].copy_(buf["frames"].view(-1)[:pixels])
            for j in range(n):
                buf["text"][j].copy_(texts[j])
            buf["noise"][:rh].copy_(hs["noise"][:rh], non_blocking=True)
            buf["step_noise"].view(-1)[:S * rh * ACTION_DIM].copy_(hs["step_noise"].view(-1)[:S * rh * ACTION_DIM], non_blocking=True)
            for key in ("prefix_counts", "dec_counts", "dec_offsets"):
                buf[key][:n].copy_(hs[key][:n], non_blocking=True)
            self.dev_index["prefix"][:n * R].copy_(hs["prefix_index"][:n * R], non_blocking=True)
            self.dev_index["dec"][:rh].copy_(hs["dec_index"][:rh], non_blocking=True)
            torch.index_select(self.rope_table, 0, self.dev_index["prefix"][:n * R], out=buf["erope"][:n * R])
            torch.index_select(self.rope_table, 0, self.dev_index["dec"][:rh], out=buf["drope"][:rh])
            graph = self.graphs.get((n, R))
            if graph is None:
                self._run(self.stream.cuda_stream, n, R)   # eager once: the kernels' lazy state (attention scratch) exists
                self.stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.stream):
                    self._run(self.stream.cuda_stream, n, R)
                self.graphs[(n, R)] = graph
            graph.replay()
            hs["state"][:rh].copy_(buf["state"][:rh], non_blocking=True)
            hs["trace_x"].view(-1)[:S * rh * ACTION_DIM].copy_(buf["trace_x"].view(-1)[:S * rh * ACTION_DIM], non_blocking=True)
            hs["trace_v"].view(-1)[:S * rh * ACTION_DIM].copy_(buf["trace_v"].view(-1)[:S * rh * ACTION_DIM], non_blocking=True)
        self.stream.synchronize()
        self.calls += 1
        self.served, self.rows = n, R
        # copies: the staging buffers are the next call's, and a caller keeps its result past the frontend's lock
        return (hs["state"].numpy()[:rh].reshape(n, H, ACTION_DIM).copy(),
                hs["trace_x"].numpy().reshape(-1)[:S * rh * ACTION_DIM].reshape(S, n, H, ACTION_DIM).copy(),
                hs["trace_v"].numpy().reshape(-1)[:S * rh * ACTION_DIM].reshape(S, n, H, ACTION_DIM).copy())
