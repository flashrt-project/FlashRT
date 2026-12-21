"""FlashRT -- RTX Pi0.5 torch frontend.

Loads HuggingFace PyTorch safetensors checkpoints + drives the
framework-agnostic :class:`~flash_rt.models.pi05.pipeline_rtx.Pi05Pipeline`.

This is the "reference" RTX frontend. The RTX JAX frontend
(:mod:`flash_rt.frontends.jax.pi05_rtx`) mirrors this API but loads
from Orbax and uses JAX for weight quantization.

Usage::

    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtxRtx
    pipe = Pi05TorchFrontendRtxRtx("/path/to/pi05_libero_pytorch", num_views=2)
    pipe.set_prompt("pick up the red block")
    pipe.calibrate_with_real_data([obs_dict])   # once, ~1 s
    out = pipe.infer({"image": img, "wrist_image": wrist})
    actions = out["actions"]     # (chunk_size, 7) numpy
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import re
import pathlib
import time
import threading
from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

from flash_rt.core.utils.actions import unnormalize_actions, LIBERO_ACTION_DIM
from flash_rt.frontends._fp8_layout import select_fp8_layout
from flash_rt.frontends.torch._pi05_smoothquant import (
    calibration_identity,
    ENCODER_PROJECTIONS, inverse_input_scale, load_activation_max,
)
from flash_rt.models.pi05._lifecycle import serialized, reload_guard
from flash_rt.hardware.rtx.attn_backend import RtxFlashAttnBackend
from flash_rt.models.pi05.pipeline_rtx import (
    Pi05Pipeline,
    VIS_L, VIS_D, VIS_H, VIS_PATCH_FLAT,
    ENC_L, ENC_D, ENC_H,
    DEC_L, DEC_D, DEC_H, DEC_HD,
    ACTION_DIM, NUM_STEPS_DEFAULT,
)
from flash_rt.models.pi05.pipeline_rtx_cfg import Pi05CFGPipeline
from flash_rt.models.pi05.pipeline_rtx_batched import Pi05BatchedPipeline
from flash_rt.models.pi05.pipeline_rtx_cfg_batched import Pi05CFGBatchedPipeline
from flash_rt.hardware.rtx.attn_backend_batched_pi05 import (
    PI05_BATCH_SIZE,
    RtxFlashAttnBatchedBackendPi05,
)
from flash_rt.core.utils.hardware import supports_fp8
from flash_rt.core.utils.pi05_prompt import PI05_STATE_PROMPT_MAX_LEN, format_pi05_prompt

logger = logging.getLogger(__name__)

bf16 = torch.bfloat16
fp8_e4m3 = torch.float8_e4m3fn

CHUNK_SIZE = 10
IMG_HW = 224
MAX_PROMPT_LEN_DEFAULT = 48


# ════════════════════════════════════════════════════════════════════
#   HF safetensors → pipeline weight dict (BF16 torch tensors)
# ════════════════════════════════════════════════════════════════════


def _interleave_qk(w: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Interleave Q/K output dim from HF contiguous to JAX RoPE format."""
    out_dim, in_dim = w.shape
    head_dim = out_dim // num_heads
    return (
        w.reshape(num_heads, head_dim, in_dim)
         .reshape(num_heads, 2, head_dim // 2, in_dim)
         .permute(0, 2, 1, 3)
         .reshape(out_dim, in_dim)
    )


class _StateReader:
    """Uniform ``keys()`` / ``get_tensor()`` over a safetensors file or an
    in-memory state dict (safetensors-style names)."""

    def __init__(self, source):
        if isinstance(source, (str, pathlib.Path)):
            from safetensors import safe_open
            self._file = safe_open(str(source), framework="pt")
            self._dict = None
        else:
            self._file = None
            self._dict = source

    def keys(self):
        return self._file.keys() if self._file is not None else list(self._dict.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        if self._file is not None:
            return self._file.get_tensor(key)
        return self._dict[key]


class _SinkDict(dict):
    """dict that hands every stored tensor to ``sink(key, tensor, layer)``
    and keeps nothing, so a conversion can stream into existing buffers."""

    def __init__(self, sink):
        super().__init__()
        self._sink = sink

    def __setitem__(self, key, value):
        if value is not None:
            self._sink(key, value, None)

    def put_layer(self, key, layer, value):
        self._sink(key, value, layer)


class _LayerList(list):
    """Per-layer tensors of one stacked checkpoint group. With a sink
    destination every appended tensor is handed over at once (layer by
    layer) instead of being kept for the final stack."""

    def __init__(self, key, ckpt):
        super().__init__()
        self._key = key
        self._ckpt = ckpt if isinstance(ckpt, _SinkDict) else None
        self._layer = 0

    def append(self, value):
        if self._ckpt is not None:
            self._ckpt.put_layer(self._key, self._layer, value)
            self._layer += 1
        else:
            super().append(value)


def _stack(layers: list):
    """The group's layers stacked; the per-layer tensors are released here,
    so the conversion holds one copy of a group, not two, until it returns."""
    if not len(layers):
        return None
    stacked = torch.stack(layers)
    layers.clear()
    return stacked


# The action expert's checkpoint parameters: the expert's layers and final
# norm modulation, the time MLP and the two action projections. A policy
# that trains these and keeps the vision tower and the language model frozen
# changes nothing else the pipelines read.
ACTION_EXPERT_MODEL = "paligemma_with_expert.gemma_expert.model"
_EXPERT_LAYER_LEAVES = (
    "input_layernorm.dense.weight", "input_layernorm.dense.bias",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "post_attention_layernorm.dense.weight", "post_attention_layernorm.dense.bias",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
ACTION_EXPERT_NAMES = (
    tuple(f"{ACTION_EXPERT_MODEL}.layers.{i}.{leaf}" for i in range(DEC_L) for leaf in _EXPERT_LAYER_LEAVES)
    + (f"{ACTION_EXPERT_MODEL}.norm.dense.weight", f"{ACTION_EXPERT_MODEL}.norm.dense.bias")
    + tuple(f"{name}.{leaf}" for name in ("time_mlp_in", "time_mlp_out", "action_in_proj", "action_out_proj")
            for leaf in ("weight", "bias")))


def convert_action_expert_tensors(g, ckpt) -> None:
    """The action expert's converted tensors (``decoder_*`` from
    :data:`ACTION_EXPERT_NAMES`), written into ``ckpt``: a dict, or a
    ``_SinkDict`` that streams each tensor (layer by layer) to its sink.
    ``g(name)`` reads a checkpoint parameter as a BF16 device tensor. The
    one mapping of these parameters: :func:`convert_pi05_safetensors` and an
    expert-only reload both run it."""
    # ── Decoder (18 Gemma-300M layers) ──
    dp = f"{ACTION_EXPERT_MODEL}.layers"
    dec_qkv_list, dec_o_list = _LayerList("decoder_attn_qkv_w", ckpt), _LayerList("decoder_attn_o_w", ckpt)
    dec_gate_list, dec_up_list, dec_down_list = _LayerList("decoder_ffn_gate_w", ckpt), _LayerList("decoder_ffn_up_w", ckpt), _LayerList("decoder_ffn_down_w", ckpt)
    dec_attn_mod_w_list, dec_attn_mod_b_list = _LayerList("decoder_pre_attn_norm_mod_w", ckpt), _LayerList("decoder_pre_attn_norm_mod_b", ckpt)
    dec_ffn_mod_w_list, dec_ffn_mod_b_list = _LayerList("decoder_pre_ffn_norm_mod_w", ckpt), _LayerList("decoder_pre_ffn_norm_mod_b", ckpt)

    for i in range(DEC_L):
        dec_attn_mod_w_list.append(g(f"{dp}.{i}.input_layernorm.dense.weight").t())
        dec_attn_mod_b_list.append(g(f"{dp}.{i}.input_layernorm.dense.bias"))

        q_w = g(f"{dp}.{i}.self_attn.q_proj.weight")
        k_w = g(f"{dp}.{i}.self_attn.k_proj.weight")
        v_w = g(f"{dp}.{i}.self_attn.v_proj.weight")
        q_w = _interleave_qk(q_w.float(), 8).to(q_w.dtype)
        k_w = _interleave_qk(k_w.float(), 1).to(k_w.dtype)
        dec_qkv_list.append(torch.cat([q_w, k_w, v_w], dim=0).t())

        dec_o_list.append(g(f"{dp}.{i}.self_attn.o_proj.weight").t())

        dec_ffn_mod_w_list.append(
            g(f"{dp}.{i}.post_attention_layernorm.dense.weight").t())
        dec_ffn_mod_b_list.append(
            g(f"{dp}.{i}.post_attention_layernorm.dense.bias"))

        dec_gate_list.append(g(f"{dp}.{i}.mlp.gate_proj.weight").t())
        dec_up_list.append(g(f"{dp}.{i}.mlp.up_proj.weight").t())
        dec_down_list.append(g(f"{dp}.{i}.mlp.down_proj.weight").t())

    ckpt["decoder_attn_qkv_w"] = _stack(dec_qkv_list)
    ckpt["decoder_attn_o_w"] = _stack(dec_o_list)
    ckpt["decoder_ffn_gate_w"] = _stack(dec_gate_list)
    ckpt["decoder_ffn_up_w"] = _stack(dec_up_list)
    ckpt["decoder_ffn_down_w"] = _stack(dec_down_list)
    ckpt["decoder_pre_attn_norm_mod_w"] = _stack(dec_attn_mod_w_list)
    ckpt["decoder_pre_attn_norm_mod_b"] = _stack(dec_attn_mod_b_list)
    ckpt["decoder_pre_ffn_norm_mod_w"] = _stack(dec_ffn_mod_w_list)
    ckpt["decoder_pre_ffn_norm_mod_b"] = _stack(dec_ffn_mod_b_list)

    ckpt["decoder_final_norm_mod_w"] = g(f"{ACTION_EXPERT_MODEL}.norm.dense.weight").t()
    ckpt["decoder_final_norm_mod_b"] = g(f"{ACTION_EXPERT_MODEL}.norm.dense.bias")

    # ── Time MLP ──
    ckpt["decoder_time_mlp_in_w"] = g("time_mlp_in.weight").t()
    ckpt["decoder_time_mlp_in_b"] = g("time_mlp_in.bias")
    ckpt["decoder_time_mlp_out_w"] = g("time_mlp_out.weight").t()
    ckpt["decoder_time_mlp_out_b"] = g("time_mlp_out.bias")

    # ── Action projections (pre-scaled by frontend before pipeline build) ──
    ckpt["decoder_action_in_proj_w"] = g("action_in_proj.weight").t()
    ckpt["decoder_action_in_proj_b"] = g("action_in_proj.bias")
    ckpt["decoder_action_out_proj_w"] = g("action_out_proj.weight").t()
    ckpt["decoder_action_out_proj_b"] = g("action_out_proj.bias")


def convert_pi05_safetensors(safetensors_path, sink=None) -> dict:
    """Convert a HuggingFace Pi0.5 safetensors file to BF16 torch tensor dict.

    ``safetensors_path`` may also be an in-memory mapping of the same
    tensor names (a merged checkpoint that never touched disk). With
    ``sink`` the converted tensors are passed to ``sink(key, tensor)`` one
    by one instead of being collected (the returned dict is then empty).

    Key transformations (verified bit-exact against the openpi PyTorch
    reference forward on LIBERO data):

      - Vision attention: separate Q/K/V → merged, transposed (in, 3*out).
      - Vision patch embedding: ``(C_out, C_in, H, W)`` → ``(H, W, C_in, C_out)``.
      - Encoder RMSNorm fold: multiply Q/K/V/gate/up weights by ``(1 + norm_w)``
        in FP32 to avoid bf16 rounding near -1.0.
      - Encoder Q/K heads: interleave for fused RoPE kernel.
      - Decoder Q/K heads: interleave (no RMS fold — AdaRMSNorm is runtime).
      - Decoder AdaRMSNorm modulation: ``input_layernorm.dense`` →
        ``pre_attn_norm_mod`` (kept separate, BF16).
      - Output projection: frontend pre-scales ``decoder_action_out_proj_w/b``
        by ``-1.0 / num_steps`` (matching the flow-matching residual accumulation).
      - 10-step sinusoidal time embeddings.
    """
    from flash_rt.executors.torch_weights import _autodetect_strip_prefix

    if isinstance(safetensors_path, (str, pathlib.Path)):
        logger.info("Loading Pi0.5 safetensors: %s", safetensors_path)
    f = _StateReader(safetensors_path)
    ckpt: dict = _SinkDict(sink) if sink is not None else {}
    # Auto-strip the lerobot HF policy ``model.`` wrap so the openpi
    # bare-key lookups below resolve transparently on either layout.
    _strip = _autodetect_strip_prefix(set(f.keys()))

    # Tensors are moved to the GPU as they are read: the layout work below
    # (transposes, head interleaving, norm folds) is hundreds of small ops
    # that are slow on the host, and streaming one tensor at a time keeps
    # the peak at one converted copy of the model.
    def g(key: str) -> torch.Tensor:
        return f.get_tensor((_strip + key) if _strip else key).to("cuda", bf16, non_blocking=True)

    def g_raw(key: str) -> torch.Tensor:
        return f.get_tensor((_strip + key) if _strip else key).to("cuda", non_blocking=True)


    # ── Vision encoder (27 SigLIP layers) ──
    vp = "paligemma_with_expert.paligemma.model.vision_tower.vision_model"
    pe_w = g(f"{vp}.embeddings.patch_embedding.weight")   # (1152, 3, 14, 14)
    # Target layout (14, 14, 3, 1152) flattens contiguously to (588, 1152)
    # row-major as (h, w, c, o) — matches the patch_im2col output order.
    ckpt["vision_patch_embedding_w"] = pe_w.permute(2, 3, 1, 0).contiguous()
    ckpt["vision_patch_embedding_b"] = g(f"{vp}.embeddings.patch_embedding.bias")
    ckpt["vision_position_embedding"] = g(f"{vp}.embeddings.position_embedding.weight")

    qkv_w_list, qkv_b_list = _LayerList("vision_attn_qkv_w", ckpt), _LayerList("vision_attn_qkv_b", ckpt)
    o_w_list, o_b_list = _LayerList("vision_attn_o_w", ckpt), _LayerList("vision_attn_o_b", ckpt)
    up_w_list, up_b_list = _LayerList("vision_ffn_up_w", ckpt), _LayerList("vision_ffn_up_b", ckpt)
    down_w_list, down_b_list = _LayerList("vision_ffn_down_w", ckpt), _LayerList("vision_ffn_down_b", ckpt)
    ln1_w_list, ln1_b_list = _LayerList("vision_pre_attn_norm_w", ckpt), _LayerList("vision_pre_attn_norm_b", ckpt)
    ln2_w_list, ln2_b_list = _LayerList("vision_pre_ffn_norm_w", ckpt), _LayerList("vision_pre_ffn_norm_b", ckpt)

    for i in range(VIS_L):
        lp = f"{vp}.encoder.layers.{i}"
        q_w = g(f"{lp}.self_attn.q_proj.weight")
        k_w = g(f"{lp}.self_attn.k_proj.weight")
        v_w = g(f"{lp}.self_attn.v_proj.weight")
        qkv_w_list.append(torch.cat([q_w, k_w, v_w], dim=0).t())

        q_b = g(f"{lp}.self_attn.q_proj.bias")
        k_b = g(f"{lp}.self_attn.k_proj.bias")
        v_b = g(f"{lp}.self_attn.v_proj.bias")
        qkv_b_list.append(torch.cat([q_b, k_b, v_b]))

        o_w_list.append(g(f"{lp}.self_attn.out_proj.weight").t())
        o_b_list.append(g(f"{lp}.self_attn.out_proj.bias"))

        up_w_list.append(g(f"{lp}.mlp.fc1.weight").t())
        up_b_list.append(g(f"{lp}.mlp.fc1.bias"))

        down_w_list.append(g(f"{lp}.mlp.fc2.weight").t())
        down_b_list.append(g(f"{lp}.mlp.fc2.bias"))

        ln1_w_list.append(g(f"{lp}.layer_norm1.weight"))
        ln1_b_list.append(g(f"{lp}.layer_norm1.bias"))
        ln2_w_list.append(g(f"{lp}.layer_norm2.weight"))
        ln2_b_list.append(g(f"{lp}.layer_norm2.bias"))

    ckpt["vision_attn_qkv_w"] = _stack(qkv_w_list)
    ckpt["vision_attn_qkv_b"] = _stack(qkv_b_list)
    ckpt["vision_attn_o_w"] = _stack(o_w_list)
    ckpt["vision_attn_o_b"] = _stack(o_b_list)
    ckpt["vision_ffn_up_w"] = _stack(up_w_list)
    ckpt["vision_ffn_up_b"] = _stack(up_b_list)
    ckpt["vision_ffn_down_w"] = _stack(down_w_list)
    ckpt["vision_ffn_down_b"] = _stack(down_b_list)
    ckpt["vision_pre_attn_norm_w"] = _stack(ln1_w_list)
    ckpt["vision_pre_attn_norm_b"] = _stack(ln1_b_list)
    ckpt["vision_pre_ffn_norm_w"] = _stack(ln2_w_list)
    ckpt["vision_pre_ffn_norm_b"] = _stack(ln2_b_list)
    ckpt["vision_final_norm_w"] = g(f"{vp}.post_layernorm.weight")
    ckpt["vision_final_norm_b"] = g(f"{vp}.post_layernorm.bias")

    # ── Multi-modal projector ──
    mp = "paligemma_with_expert.paligemma.model.multi_modal_projector.linear"
    ckpt["encoder_multi_modal_projector_w"] = g(f"{mp}.weight").t()
    ckpt["encoder_multi_modal_projector_b"] = g(f"{mp}.bias")

    # ── Encoder (18 Gemma-2B layers with RMSNorm fold) ──
    ep = "paligemma_with_expert.paligemma.model.language_model.layers"
    enc_qkv_list, enc_o_list = _LayerList("encoder_attn_qkv_w", ckpt), _LayerList("encoder_attn_o_w", ckpt)
    enc_gate_list, enc_up_list, enc_down_list = _LayerList("encoder_ffn_gate_w", ckpt), _LayerList("encoder_ffn_up_w", ckpt), _LayerList("encoder_ffn_down_w", ckpt)

    for i in range(ENC_L):
        # CRITICAL: fuse in FP32 — bf16 rounds values near -1.0 to exactly
        # -1.0, collapsing (1 + scale) to 0 and zeroing entire channels.
        attn_scale = g_raw(f"{ep}.{i}.input_layernorm.weight").float()
        fuse_attn = 1.0 + attn_scale  # (2048,)

        q_w = g_raw(f"{ep}.{i}.self_attn.q_proj.weight").float()
        k_w = g_raw(f"{ep}.{i}.self_attn.k_proj.weight").float()
        v_w = g_raw(f"{ep}.{i}.self_attn.v_proj.weight").float()
        q_w = _interleave_qk(q_w, 8)
        k_w = _interleave_qk(k_w, 1)
        q_w = q_w * fuse_attn.unsqueeze(0)
        k_w = k_w * fuse_attn.unsqueeze(0)
        v_w = v_w * fuse_attn.unsqueeze(0)
        qkv = torch.cat([q_w, k_w, v_w], dim=0).t().to(bf16)
        enc_qkv_list.append(qkv)

        enc_o_list.append(g(f"{ep}.{i}.self_attn.o_proj.weight").t())

        ffn_scale = g_raw(f"{ep}.{i}.post_attention_layernorm.weight").float()
        fuse_ffn = 1.0 + ffn_scale

        gate_w = g_raw(f"{ep}.{i}.mlp.gate_proj.weight").float() * fuse_ffn.unsqueeze(0)
        up_w = g_raw(f"{ep}.{i}.mlp.up_proj.weight").float() * fuse_ffn.unsqueeze(0)
        enc_gate_list.append(gate_w.t().to(bf16))
        enc_up_list.append(up_w.t().to(bf16))

        enc_down_list.append(g(f"{ep}.{i}.mlp.down_proj.weight").t())

    ckpt["encoder_attn_qkv_w"] = _stack(enc_qkv_list)
    ckpt["encoder_attn_o_w"] = _stack(enc_o_list)
    ckpt["encoder_ffn_gate_w"] = _stack(enc_gate_list)
    ckpt["encoder_ffn_up_w"] = _stack(enc_up_list)
    ckpt["encoder_ffn_down_w"] = _stack(enc_down_list)

    # ── The action expert: decoder layers, final norm, time MLP, action projections ──
    convert_action_expert_tensors(g, ckpt)

    # ── Sinusoidal time embeddings (no weight enters them) ──
    num_steps = NUM_STEPS_DEFAULT
    dt = -1.0 / num_steps
    t = torch.tensor(1.0, dtype=torch.float32)
    min_period, max_period = 4e-3, 4.0
    embedding_dim = DEC_D
    fraction = torch.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    time_emb_list = []
    for _ in range(num_steps):
        sinusoid_input = t.unsqueeze(-1) * (1.0 / period).unsqueeze(0) * 2 * math.pi
        time_emb_list.append(
            torch.cat([torch.sin(sinusoid_input), torch.cos(sinusoid_input)], dim=-1).to(bf16)
        )
        t = t + dt
    ckpt["decoder_time_embeds"] = torch.cat(time_emb_list, dim=0)  # (10, 1024)


    # ── Embedding matrix (for prompt tokenisation) ──
    ckpt["embedding_weight"] = g("paligemma_with_expert.paligemma.lm_head.weight")

    logger.info("Converted %d weight groups", len(ckpt))
    return ckpt


_TOKENIZERS: dict = {}


def _get_tokenizer(max_len: int):
    """Tokenizer instance, built once per process.

    Returns ``("openpi", PaligemmaTokenizer)`` when openpi is importable
    and its tokenizer can be constructed, else ``("sp", SentencePiece)``
    through the FlashRT locator. Building either re-reads the 4 MiB
    SentencePiece model from disk (~40 ms), which used to be paid on
    every prompt change, per prompt.
    """
    key = ("openpi", int(max_len))
    tok = _TOKENIZERS.get(key)
    if tok is not None:
        return tok
    try:
        # Preferred: openpi's PaligemmaTokenizer (exact same vocab,
        # same prompt prefix logic FlashRT was built against).
        from openpi.models.tokenizer import PaligemmaTokenizer
        tok = ("openpi", PaligemmaTokenizer(max_len=max_len))
        _TOKENIZERS[key] = tok
        return tok
    except (ImportError, FileNotFoundError, OSError, RuntimeError):
        pass
    tok = _TOKENIZERS.get(("sp",))
    if tok is None:
        # Fallback: locate the SentencePiece model directly via the
        # FlashRT helper (clear error if not found — never silent
        # segfault).
        from flash_rt.utils.paligemma_tokenizer import (
            load_paligemma_sentencepiece,
        )
        tok = ("sp", load_paligemma_sentencepiece())
        _TOKENIZERS[("sp",)] = tok
    return tok


def _prompt_token_ids(prompt_text: str, max_len: int = 48, state=None) -> list:
    """Token ids for a prompt (host side), via the cached tokenizer."""
    kind, tok = _get_tokenizer(max_len)
    if kind == "openpi":
        try:
            tokens_np, mask_np = tok.tokenize(prompt_text, state=state)
            prompt_len = int(mask_np.sum())
            return [int(t) for t in tokens_np[:prompt_len]]
        except (FileNotFoundError, OSError, RuntimeError):
            _TOKENIZERS.pop(("openpi", int(max_len)), None)
            kind, tok = _get_tokenizer(max_len)
            if kind == "openpi":
                raise
    sp = tok
    if state is None:
        # Same normalization as openpi's PaligemmaTokenizer (strip,
        # "_" and "\n" become spaces) so both tokenizer paths yield
        # the same ids; matters for RL prompts that carry a "\n"
        # before the advantage tag. 108 is PaliGemma's `\n` token,
        # used by openpi as the prompt-end separator before the
        # action prefix.
        from flash_rt.utils.paligemma_tokenizer import encode_pi05_prompt
        return encode_pi05_prompt(sp, prompt_text)
    return list(sp.Encode(format_pi05_prompt(prompt_text, state), add_bos=True))


def _embed_prompt(prompt_text: str, embedding_weight: torch.Tensor,
                  max_len: int = 48, state=None) -> tuple[torch.Tensor, int]:
    """Tokenise + embed via PaliGemma embedding table (CUDA, bf16)."""
    # PaliGemma tokenizer resolution — see
    # `flash_rt.utils.paligemma_tokenizer` for the search order and
    # the download instructions emitted on failure.
    tokens = _prompt_token_ids(prompt_text, max_len=max_len, state=state)
    token_ids = torch.tensor(tokens, dtype=torch.long, device="cuda")
    prompt_len = len(tokens)

    if embedding_weight.device.type != "cuda":
        embedding_weight = embedding_weight.to(device="cuda")

    embeds = F.embedding(token_ids, embedding_weight)
    embeds = embeds * float(embeds.shape[-1] ** 0.5)
    return embeds, prompt_len


class _PromptEmbedCache:
    """Per-frontend cache of prompt embeddings (device bf16 rows + the
    host uint16 copy the pipelines upload), keyed by prompt text, state
    and max length. A fleet cycles through a few dozen task strings;
    without the cache every episode boundary re-tokenised, re-embedded
    and synchronised every slot of the batch. Cleared on weight reload
    (the embedding table changes)."""

    def __init__(self, capacity: int = 512):
        self._d: dict = {}
        self._cap = int(capacity)

    @staticmethod
    def key(prompt_text: str, max_len: int, state):
        st = None
        if state is not None:
            st = np.asarray(state, dtype=np.float32).tobytes()
        return (str(prompt_text), int(max_len), st)

    def get(self, key):
        v = self._d.get(key)
        if v is not None:
            # move to the back: least recently used is evicted first
            self._d.pop(key)
            self._d[key] = v
        return v

    def put(self, key, value) -> None:
        if len(self._d) >= self._cap:
            self._d.pop(next(iter(self._d)))
        self._d[key] = value

    def clear(self) -> None:
        self._d.clear()

    def __len__(self) -> int:
        return len(self._d)


def _host_image_bf16(im: np.ndarray) -> torch.Tensor:
    """Host image normalization: ``[0, 255]`` pixels to BF16 in ``[-1, 1]``
    (FP32 ``pixel / 127.5 - 1.0`` in NumPy, rounded to BF16 by PyTorch)."""
    return torch.from_numpy(im.astype(np.float32) / 127.5 - 1.0).to(bf16)


class _Uint8FrameStaging:
    """Normalizes ``uint8`` frames on the device instead of the host.

    The bytes are copied into a pinned buffer, uploaded asynchronously and
    mapped through the 256-entry table of :func:`_host_image_bf16`, so the
    BF16 values are the host path's bit for bit. All work is enqueued on the
    current stream and nothing synchronizes the host.
    """

    def __init__(self, shape):
        self.table = _host_image_bf16(np.arange(256, dtype=np.uint8)).to("cuda")
        self.host = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        self._host_np = self.host.numpy()
        self.dev = torch.empty(shape, dtype=torch.uint8, device="cuda")
        self.index = torch.empty(self.dev.numel(), dtype=torch.int32, device="cuda")
        self.uploaded = torch.cuda.Event()  # the upload has read the pinned bytes
        self.ready = torch.cuda.Event()     # frames complete, for another stream

    def stage(self, frames, out: torch.Tensor) -> None:
        """Enqueue ``frames`` (``uint8``, ``shape[1:]`` each) into ``out``."""
        self.uploaded.synchronize()  # reuse the pinned bytes only once uploaded
        for v, frame in enumerate(frames):
            np.copyto(self._host_np[v], frame)
        self.dev.copy_(self.host, non_blocking=True)
        self.uploaded.record()
        self.index.copy_(self.dev.view(-1))
        torch.index_select(self.table, 0, self.index, out=out.view(-1))


# ════════════════════════════════════════════════════════════════════
#   Weight FP8 quantization + precomputed decoder styles
# ════════════════════════════════════════════════════════════════════


def _quantize_fp8_e4m3(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor symmetric FP8 E4M3 quantization (no host sync: the scale
    stays a device tensor so hundreds of tensors quantize back to back)."""
    w = w_bf16.float()
    # Match the original Python-double scale and scalar-division rounding.
    # FP32 scale arithmetic can move BF16 weights across FP8 midpoints.
    scale_tensor = (w.abs().amax().double() / 448.0).clamp_min(1e-12).float().reshape(1)
    w_fp8 = (w * scale_tensor.reciprocal()).clamp(-448.0, 448.0).to(fp8_e4m3)
    return w_fp8, scale_tensor


def _resolve_effective_hardware(hardware: Optional[str]) -> Optional[str]:
    """Resolve the RTX hardware tag used by lower-level policy decisions."""
    if hardware is not None:
        return hardware
    try:
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            if major == 8 and minor == 9:
                return "rtx_sm89"
            if major == 12:
                return "rtx_sm120"
    except Exception:
        pass
    return hardware


def _precompute_decoder_styles(ckpt: dict, chunk_size: int,
                               num_steps: int = NUM_STEPS_DEFAULT) -> dict:
    """Pre-compute the time-MLP + per-layer style modulations in torch.

    Output dict has numpy arrays (dtype bf16 via torch→numpy view):
        time_emb:    (num_steps, chunk_size, DEC_D)
        style_attn:  (num_steps, DEC_L, chunk_size, 3 * DEC_D)
        style_ffn:   (num_steps, DEC_L, chunk_size, 3 * DEC_D)
        style_final: (num_steps, chunk_size, 3 * DEC_D)

    All computation runs on CUDA in bf16, then is moved to CPU and viewed
    as uint16 so it can be uploaded verbatim to CudaBuffer (bf16 = 2 bytes,
    numpy doesn't natively support bf16 but the bytes round-trip).

    Time embeddings are regenerated from scratch for the given num_steps so
    that any step count works correctly (e.g. num_steps=5 gives
    t=1.0, 0.8, 0.6, 0.4, 0.2 with dt=-0.2, not a truncation of the
    10-step table stored in the checkpoint).
    """
    W = {k: v.to("cuda", bf16) if isinstance(v, torch.Tensor) else v
         for k, v in ckpt.items()}

    # Regenerate sinusoidal time embeddings for the given num_steps / dt.
    # The checkpoint stores a 10-step table; generate fresh ones so any
    # step count gets the correct (t=1, t=1-dt, …) time schedule.
    dt = -1.0 / num_steps
    t = torch.tensor(1.0, dtype=torch.float32)
    min_period, max_period = 4e-3, 4.0
    fraction = torch.linspace(0.0, 1.0, DEC_D // 2, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** fraction
    _time_emb_rows = []
    for _ in range(num_steps):
        # period has shape (DEC_D//2,); t is a scalar tensor → sinusoid: (DEC_D//2,)
        sinusoid = t * (1.0 / period) * 2 * math.pi
        _time_emb_rows.append(
            torch.cat([torch.sin(sinusoid), torch.cos(sinusoid)], dim=-1).to(bf16))
        t = t + dt
    time_emb_schedule = torch.stack(_time_emb_rows, dim=0).to("cuda")  # (steps, DEC_D)
    t_in_w = W["decoder_time_mlp_in_w"]                       # (1024, 1024)
    t_in_b = W["decoder_time_mlp_in_b"]                       # (1024,)
    t_out_w = W["decoder_time_mlp_out_w"]
    t_out_b = W["decoder_time_mlp_out_b"]

    attn_mod_w = W["decoder_pre_attn_norm_mod_w"]             # (L, 1024, 3072)
    attn_mod_b = W["decoder_pre_attn_norm_mod_b"]             # (L, 3072)
    ffn_mod_w = W["decoder_pre_ffn_norm_mod_w"]
    ffn_mod_b = W["decoder_pre_ffn_norm_mod_b"]
    final_mod_w = W["decoder_final_norm_mod_w"]               # (1024, 3072)
    final_mod_b = W["decoder_final_norm_mod_b"]               # (3072,)

    time_emb_out = torch.empty(num_steps, chunk_size, DEC_D, dtype=bf16, device="cuda")
    style_attn = torch.empty(num_steps, DEC_L, chunk_size, 3 * DEC_D, dtype=bf16, device="cuda")
    style_ffn = torch.empty(num_steps, DEC_L, chunk_size, 3 * DEC_D, dtype=bf16, device="cuda")
    style_final = torch.empty(num_steps, chunk_size, 3 * DEC_D, dtype=bf16, device="cuda")

    for step in range(num_steps):
        te = time_emb_schedule[step:step + 1]                 # (1, 1024)
        tmp = te @ t_in_w + t_in_b[None, :]                   # SiLU input
        tmp = (tmp.float() * torch.sigmoid(tmp.float())).to(bf16)
        tmp2 = tmp @ t_out_w + t_out_b[None, :]
        tmp2 = (tmp2.float() * torch.sigmoid(tmp2.float())).to(bf16)
        te_expanded = tmp2.expand(chunk_size, -1).contiguous()  # (chunk, 1024)
        time_emb_out[step] = te_expanded

        for i in range(DEC_L):
            style_attn[step, i] = te_expanded @ attn_mod_w[i] + attn_mod_b[i][None, :]
            style_ffn[step, i] = te_expanded @ ffn_mod_w[i] + ffn_mod_b[i][None, :]

        style_final[step] = te_expanded @ final_mod_w + final_mod_b[None, :]

    # View as uint16 (bf16 bit pattern) so numpy can round-trip bytes.
    def _to_np_u16(t: torch.Tensor) -> np.ndarray:
        return t.contiguous().view(torch.uint16).cpu().numpy()

    return {
        "time_emb": _to_np_u16(time_emb_out),
        "style_attn": _to_np_u16(style_attn),
        "style_ffn": _to_np_u16(style_ffn),
        "style_final": _to_np_u16(style_final),
    }


# ════════════════════════════════════════════════════════════════════
#   Pi05TorchFrontendRtx frontend
# ════════════════════════════════════════════════════════════════════


class Pi05TorchFrontendRtx:
    """RTX consumer GPU Pi0.5 Torch frontend.

    Mirrors the :class:`ThorPipelineTorch` public API (``set_prompt`` +
    ``infer`` + ``calibrate_with_real_data`` + ``get_latency_stats``) so the
    same eval scripts work on both hardware families.
    """

    # Pipeline class of the single-sample paths. A hardware binding of this
    # frontend may name its own lowering of the same pipeline here.
    _pipeline_cls = Pi05Pipeline

    def __init__(self,
                 checkpoint_dir: Union[str, pathlib.Path],
                 num_views: int = 2,
                 chunk_size: int = CHUNK_SIZE,
                 max_prompt_len: int = MAX_PROMPT_LEN_DEFAULT,
                 num_steps: int = NUM_STEPS_DEFAULT,
                 vision_pool_factor: int = 1,
                 vision_num_layers: Optional[int] = None,
                 cache_frames: int = 1,
                 use_fp8: bool = True,
                 hardware: Optional[str] = None,
                 fp8_layout: Optional[str] = None,
                 state_prompt_mode: str = "exact",
                 use_cuda_graph: bool = True,
                 denoise_trace: bool = False,
                 prefix_features: bool = False,
                 decoder_kernel: Optional[str] = None,
                 prefix_precision: Optional[str] = None,
                 sde: bool = False,
                 decoder_precision: Optional[str] = None,
                 smoothquant_stats_path: Optional[Union[str, pathlib.Path]] = None,
                 smoothquant_alpha: float = 0.25,
                 smoothquant_preprocessing_id: Optional[str] = None,
                 weights=None,
                 decoder_wide_rows: bool = False):
        # ``weights``: a mapping of safetensors-style names to tensors (a
        # model already in memory) converted instead of
        # ``checkpoint_dir/model.safetensors``; ``checkpoint_dir`` then only
        # locates the norm stats.
        if checkpoint_dir is None and weights is None:
            raise ValueError("pass checkpoint_dir or weights")
        checkpoint_dir = (pathlib.Path(checkpoint_dir)
                          if checkpoint_dir is not None else None)
        # Stochastic sampler: pipelines take a per-step noise scale and
        # per-step noise (infer(..., sde_sigma=, step_noise=)); with no
        # sigma the sampler is the ODE one bit for bit. Construction-time
        # because the buffers are read by the captured graph.
        self._sde = bool(sde)
        # Prefix (SigLIP + Gemma-2B) precision: "fp8" (per-tensor, calibrated)
        # or "nvfp4" (sm_120a): every SigLIP GEMM and the Gemma FFNs run
        # block-scaled 4-bit weights and activations with the quantization
        # fused into their producers; the Gemma attention projections stay
        # FP8.
        # The decoder is not affected. FLASHRT_PI05_PREFIX_PRECISION
        # overrides the default.
        self._prefix_precision = (prefix_precision
                                  or os.environ.get("FLASHRT_PI05_PREFIX_PRECISION", "fp8")).lower()
        if self._prefix_precision not in ("fp8", "nvfp4"):
            raise ValueError(f"prefix_precision must be fp8 or nvfp4, got {self._prefix_precision!r}")
        # Decoder GEMM family for the calibrated FP8 decoder: "auto" picks
        # the skinny K-split kernels on sm_120a builds, "cublaslt" keeps
        # the library GEMMs, "skinny" requires the kernels, "mega" runs the
        # NVFP4 decoder as one kernel on top of them. The environment
        # variable FLASHRT_PI05_DECODER_KERNEL overrides the default.
        self._lifecycle_lock = threading.RLock()
        self._reload_failed = False
        # A skinny decoder chunk of 17 to 64 rows on the wide kernels (opt-in:
        # other kernels than the one-tile family, other bits).
        self._decoder_wide_rows = bool(decoder_wide_rows)
        self._decoder_kernel = (decoder_kernel
                                or os.environ.get("FLASHRT_PI05_DECODER_KERNEL", "cublaslt"))
        # Decoder GEMM precision: "fp8" (per-tensor, calibrated) or "nvfp4"
        # (block-scaled 4-bit weights and activations on the skinny decoder
        # family, sm_120a only; activation global scales reuse the FP8
        # calibration). FLASHRT_PI05_DECODER_PRECISION overrides the default.
        default_precision = "nvfp4" if self._decoder_kernel == "mega" else "fp8"
        self._decoder_precision = (decoder_precision
                                   or os.environ.get("FLASHRT_PI05_DECODER_PRECISION", default_precision)).lower()
        if self._decoder_precision not in ("fp8", "nvfp4"):
            raise ValueError(f"decoder_precision must be fp8 or nvfp4, got {self._decoder_precision!r}")
        if self._decoder_kernel == "mega" and self._decoder_precision != "nvfp4":
            raise ValueError("decoder_kernel='mega' runs the NVFP4 decoder: it needs decoder_precision='nvfp4'")
        if self._decoder_precision == "nvfp4":
            if decoder_kernel is None and "FLASHRT_PI05_DECODER_KERNEL" not in os.environ:
                self._decoder_kernel = "skinny"
            elif self._decoder_kernel not in ("skinny", "mega"):
                raise ValueError("decoder_precision='nvfp4' runs on the skinny decoder family "
                                 "(decoder_kernel='skinny' or 'mega'), "
                                 f"got decoder_kernel={self._decoder_kernel!r}")
        # Batched-mode width; set_batched_mode(batch_size=N) changes it.
        self._batch_size = PI05_BATCH_SIZE
        # Prefix features: pipelines export the encoder's final hidden
        # state and infer()/infer_batch() return its mean over the valid
        # (vision + prompt) tokens under "prefix_features". Off by default.
        self._prefix_features = bool(prefix_features)
        self._last_prompt_len = 0
        # Denoise trace: every pipeline this frontend builds records the
        # per-step state and increment of the denoising loop, returned by
        # infer()/infer_batch() under "denoise_trace". Construction-time
        # because the copies are captured into the CUDA graph. Off by
        # default; the default graphs are then unchanged.
        self._denoise_trace = bool(denoise_trace)
        # State-in-prompt graph strategy (Pi0.5 renders robot state into the
        # prompt, so its token length drifts with the state values):
        #   "exact" (default): a separate pipeline captured per exact length,
        #       cached; pair with warm_state_prompt_buckets() to front-load the
        #       lengths you expect so the control loop avoids a mid-loop capture.
        #   "fixed": ONE pipeline + ONE captured graph at the max prompt length;
        #       every length is served by masking the padded prefix (FA2
        #       seqused) + appending decoder K/V at the valid offset (devpos),
        #       so a changing length never re-captures and no warmup is needed.
        # Env override: FLASHRT_PI05_STATE_PROMPT_MODE.
        _spm = os.environ.get("FLASHRT_PI05_STATE_PROMPT_MODE", state_prompt_mode)
        if _spm not in ("fixed", "exact"):
            raise ValueError(
                f"state_prompt_mode must be 'fixed' or 'exact', got {_spm!r}")
        self._state_prompt_mode = _spm
        self.num_views = int(num_views)
        self.chunk_size = int(chunk_size)
        self.max_prompt_len = int(max_prompt_len)
        self._num_steps = int(num_steps)
        self._vision_pool_factor = int(vision_pool_factor)
        if self._num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {self._num_steps}")
        if self._vision_pool_factor not in (1, 2, 4):
            raise ValueError(
                "vision_pool_factor must be one of {1, 2, 4}; "
                f"got {self._vision_pool_factor}")
        # Temporal K/V caching: run full pipeline every `cache_frames` frames,
        # intermediate frames reuse the cached encoder K/V (decoder-only).
        # cache_frames=1 (default) = no caching, every frame is full.
        # cache_frames=2 = full, decode, full, decode, ...
        self._cache_frames = int(cache_frames)
        if self._cache_frames < 1:
            raise ValueError(f"cache_frames must be >= 1, got {self._cache_frames}")
        self._frame_count = 0
        from flash_rt.models.pi05.pipeline_rtx import VIS_L as _VIS_L
        self._vision_num_layers = _VIS_L if vision_num_layers is None else int(vision_num_layers)
        if not 1 <= self._vision_num_layers <= _VIS_L:
            raise ValueError(
                f"vision_num_layers must be in [1, {_VIS_L}], "
                f"got {self._vision_num_layers}")
        # _use_int8_vision_static is set after _force_int8_decoder below
        self.use_fp8 = bool(use_fp8)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.hardware = _resolve_effective_hardware(hardware)
        from flash_rt import flash_rt_kernels as _fvk     # the loaded cuBLASLt decides SM120's layout
        self.fp8_layout = select_fp8_layout(hardware, fp8_layout, kernels=_fvk)

        self.latency_records: list[float] = []
        self.calibrated = False
        self.graph_recorded = False
        self.current_prompt_len = 0
        self.pipeline: Optional[Pi05Pipeline] = None
        self._prompt_pipeline_cache: dict[int, Pi05Pipeline] = {}
        # Fixed-shape (state_prompt_mode="fixed") pipeline, cached separately so
        # switching to a no-state prompt and back reuses the already-calibrated,
        # already-captured graph instead of rebuilding it.
        self._fixed_pipeline: Optional[Pi05Pipeline] = None
        # RL inference configuration. ``None`` = default behaviour (single
        # forward, no advantage-conditioned prompt injection). When set
        # by :meth:`set_rl_mode`, the next :meth:`set_prompt` call builds
        # a Pi05CFGPipeline and runs classifier-free guidance.
        self._rl_config: Optional[dict] = None
        self._rl_current_prompt_text: Optional[str] = None
        self._force_int8_decoder = os.environ.get(
            "FVK_PI05_RTX_FORCE_INT8", "0") == "1"
        # FVK_PI05_RTX_INT8_ENCODER_ONLY=1: enable INT8 for encoder (large M,
        # 92% GPU utilisation) but keep decoder in BF16 (M=10 → INT8 CUTLASS
        # tile waste makes it slower than cuBLASLt BF16 for small M).
        _enc_only = os.environ.get("FVK_PI05_RTX_INT8_ENCODER_ONLY", "0") == "1"
        if _enc_only:
            self._force_int8_decoder = False   # BF16 decoder
        # On non-FP8 GPUs (e.g. Orin SM87), enable encoder INT8 alongside
        # decoder INT8 so all large GEMMs benefit from tensor-core acceleration.
        self._use_int8_encoder = self._force_int8_decoder or _enc_only
        self._int8_encoder_only = _enc_only
        # Vision GEMMs (VIS_D=1152, seq=512): static per-tensor INT8 was
        # measured to break encoder cosine (0.991 → 0.282) — disabled
        # permanently. Dynamic per-row INT8 is opt-in via
        # FVK_PI05_RTX_INT8_VISION=1 (untested at branch time; enabling
        # it requires cosine validation on the actual deployment).
        self._use_int8_vision = (
            os.environ.get("FVK_PI05_RTX_INT8_VISION", "0") == "1")
        self._use_int8_vision_static = False
        env_force_bf16 = os.environ.get("FVK_PI05_RTX_FORCE_BF16", "0") == "1"
        self._force_bf16 = (
            (env_force_bf16 or not supports_fp8()) and
            not self._force_int8_decoder
        )

        self._encoder_smoothquant_scales: dict[tuple[int, str], torch.Tensor] = {}
        encoder_activation_max = {}
        if smoothquant_stats_path is not None:
            if not self._use_int8_encoder or torch.cuda.get_device_capability() != (8, 7):
                raise ValueError("Pi0.5 encoder SmoothQuant requires the SM87 INT8 encoder")
            if os.environ.get("FVK_PI05_RTX_INT8_ENCODER_STATIC", "0") == "1":
                raise ValueError("Pi0.5 SmoothQuant requires dynamic INT8 activation scales")

        # ── Load norm_stats ──
        self._load_norm_stats(checkpoint_dir)

        # ── Load + convert safetensors ──
        if weights is not None:
            if smoothquant_stats_path is not None:
                raise ValueError("SmoothQuant identifies the checkpoint by its file; "
                                 "pass checkpoint_dir instead of weights")
            safetensors_path = weights
            self._checkpoint_path = None
        else:
            safetensors_path = checkpoint_dir / "model.safetensors"
            if not safetensors_path.exists():
                raise FileNotFoundError(
                    f"safetensors not found at {safetensors_path} — "
                    "Pi05TorchFrontendRtx expects a HuggingFace-style PyTorch checkpoint")
            self._checkpoint_path = str(safetensors_path)
        if smoothquant_stats_path is not None:
            identity = self._smoothquant_identity(smoothquant_preprocessing_id)
            encoder_activation_max = load_activation_max(
                smoothquant_stats_path, ENC_L, ENC_D, smoothquant_alpha, identity=identity)
        raw_ckpt = convert_pi05_safetensors(safetensors_path)

        # Move all tensors to CUDA bf16 (retain as member attrs so their
        # memory stays alive across pipeline rebuilds).
        self._ckpt_bf16 = {}
        for k, v in raw_ckpt.items():
            if isinstance(v, torch.Tensor):
                self._ckpt_bf16[k] = v.to("cuda", bf16).contiguous()
            else:
                self._ckpt_bf16[k] = v
        self.embedding_weight = self._ckpt_bf16["embedding_weight"]

        # Pre-scale decoder action output projection by -1/num_steps.
        # Scaling is specific to the step count (ODE integration step size).
        num_steps = self._num_steps
        self._ckpt_bf16["decoder_action_out_proj_w"] = \
            self._ckpt_bf16["decoder_action_out_proj_w"] * (-1.0 / num_steps)
        self._ckpt_bf16["decoder_action_out_proj_b"] = \
            self._ckpt_bf16["decoder_action_out_proj_b"] * (-1.0 / num_steps)

        # ── Low-precision weight stores ──
        self._fp8_weights: dict = {}
        self._fp8_store: list = []  # holds tensors alive
        self._int8_weights: dict = {}
        self._int8_store: list = []
        self._int8_weight_scales: dict[str, torch.Tensor] = {}
        if self.use_fp8 and not self._force_bf16 and not self._force_int8_decoder:
            self._quantize_all_fp8()
        self._ffn_nvfp4_weights: dict = {}
        if self._prefix_precision == "nvfp4":
            if not (self.use_fp8 and not self._force_bf16 and not self._force_int8_decoder):
                raise ValueError("prefix_precision='nvfp4' needs the FP8 frontend (use_fp8=True)")
            self._quantize_ffn_nvfp4()
        self._dec_nvfp4_weights: dict = {}
        self._dec_nvfp4_store: list = []
        if self._decoder_precision == "nvfp4":
            if not (self.use_fp8 and not self._force_bf16 and not self._force_int8_decoder):
                raise ValueError("decoder_precision='nvfp4' needs the FP8 frontend (use_fp8=True)")
            self._quantize_decoder_nvfp4()
        if self._force_int8_decoder:
            self._quantize_decoder_int8()
        if self._use_int8_encoder:
            self._quantize_encoder_int8(encoder_activation_max, smoothquant_alpha)
        if self._use_int8_vision:
            self._quantize_vision_int8()
        if self._use_int8_vision_static:
            self._quantize_vision_int8()  # pre-quantize weights; activations use static calibrated scales

        # ── Pre-compute decoder styles (time MLP + style modulation) ──
        self._precomputed_styles = _precompute_decoder_styles(
            self._ckpt_bf16, self.chunk_size, num_steps=self._num_steps)

        # ── Attention backend (torch, owns Q/K/V/O) ──
        enc_seq_max = self.num_views * 256 + self.max_prompt_len
        self.attn_backend = RtxFlashAttnBackend(
            num_views=self.num_views,
            encoder_seq_max=enc_seq_max,
            chunk_size=self.chunk_size,
            num_encoder_layers=ENC_L,
            encoder_splitkv=self._encoder_splitkv())

        # ── fvk module + GemmRunner ──
        from flash_rt import flash_rt_kernels as fvk
        self.fvk = fvk
        self.gemm = fvk.GemmRunner()

        # ── Reusable pre-allocated input buffers (match Thor style) ──
        self._img_buf = torch.empty(
            self.num_views, IMG_HW, IMG_HW, 3, dtype=bf16, device="cuda")
        self._noise_buf = torch.empty(
            self.chunk_size, ACTION_DIM, dtype=bf16, device="cuda")
        self._noise_out = torch.empty(
            self.chunk_size, ACTION_DIM, dtype=bf16, device="cuda")
        if self._denoise_trace:
            self._trace_x_out = torch.empty(
                self._num_steps, self.chunk_size, ACTION_DIM,
                dtype=bf16, device="cuda")
            self._trace_delta_out = torch.empty_like(self._trace_x_out)
        from flash_rt.core.cuda_buffer import _cudart
        self._cudart = _cudart

        logger.info(
            "Pi05TorchFrontendRtx initialised (num_views=%d, chunk=%d, fp8_layout=%s)",
            self.num_views, self.chunk_size, self.fp8_layout)

    @staticmethod
    def _encoder_splitkv() -> bool:
        """Split-KV for the prefix attention: on SM120 (RTX 50) the unsplit
        FA2 kernel is faster at Pi0.5 prefix lengths (~31 vs ~37 us per
        layer at 2 views)."""
        return torch.cuda.get_device_capability()[0] != 12

    def _ensure_prompt_capacity(self, required_prompt_len: int) -> None:
        """Grow RTX attention buffers before building longer prompt pipelines."""
        if required_prompt_len <= self.max_prompt_len:
            return
        self.max_prompt_len = int(required_prompt_len)
        enc_seq_max = self.num_views * 256 + self.max_prompt_len
        self.attn_backend = RtxFlashAttnBackend(
            num_views=self.num_views,
            encoder_seq_max=enc_seq_max,
            chunk_size=self.chunk_size,
            num_encoder_layers=ENC_L,
            encoder_splitkv=self._encoder_splitkv())
        self._prompt_pipeline_cache.clear()
        self._fixed_pipeline = None
        self.pipeline = None
        self.current_prompt_len = 0
        self.graph_recorded = False
        self.calibrated = False
        logger.info("Grew Pi0.5 RTX prompt capacity to %d tokens",
                    self.max_prompt_len)

    def _pipeline_precision_kwargs(self) -> dict:
        kwargs = self._pipeline_precision_kwargs_base()
        kwargs["decoder_kernel"] = self._decoder_kernel
        kwargs["prefix_precision"] = self._prefix_precision
        kwargs["decoder_precision"] = self._decoder_precision
        return kwargs

    def _pipeline_precision_kwargs_base(self) -> dict:
        if self._force_int8_decoder or getattr(self, "_int8_encoder_only", False):
            mode = ("INT8 encoder+decoder" if self._force_int8_decoder
                    else "INT8 encoder only (decoder stays BF16 for M=10 efficiency)")
            logger.warning("FVK_PI05_RTX_FORCE_INT8/INT8_ENCODER_ONLY set: %s", mode)
            return {
                "use_fp8": False,
                "use_fp8_decoder": False,
                "use_int8_decoder": self._force_int8_decoder,
                "use_int8_encoder": self._use_int8_encoder,
                "use_int8_vision": self._use_int8_vision,
                "use_int8_vision_static": self._use_int8_vision_static,
            }
        if self._force_bf16:
            reason = (
                "FVK_PI05_RTX_FORCE_BF16=1 set"
                if os.environ.get("FVK_PI05_RTX_FORCE_BF16", "0") == "1"
                else "GPU does not advertise FP8 support"
            )
            logger.warning(
                "%s: disabling FP8 paths for the Pi0.5 RTX pipeline.",
                reason,
            )
            return {
                "use_fp8": False,
                "use_fp8_decoder": False,
                "use_int8_decoder": False,
                "use_int8_encoder": False,
                "use_int8_vision": False,
                "use_int8_vision_static": False,
            }
        return {
            "use_fp8": self.use_fp8,
            "use_fp8_decoder": self.use_fp8,
            "use_int8_decoder": False,
            "use_int8_encoder": False,
            "use_int8_vision": False,
            "use_int8_vision_static": False,
        }

    # -----------------------------------------------------------------
    # Checkpoint helpers
    # -----------------------------------------------------------------

    def _smoothquant_identity(self, preprocessing_id):
        config = {
            "num_views": self.num_views,
            "max_prompt_len": self.max_prompt_len,
            "state_prompt_mode": self._state_prompt_mode,
            "vision_pool_factor": self._vision_pool_factor,
            "vision_num_layers": self._vision_num_layers,
            "int8_vision": self._use_int8_vision,
            "strict_visual": os.environ.get("FLASHRT_PI05_STRICT_VISUAL", "0") == "1",
            "prefix_features": self._prefix_features,
        }
        return calibration_identity(
            self._checkpoint_path, _get_tokenizer(self.max_prompt_len), config=config,
            norm_stats=self.norm_stats, preprocessing_id=preprocessing_id)

    def _load_norm_stats(self, checkpoint_dir: pathlib.Path) -> None:
        if checkpoint_dir is None:
            raise ValueError("the norm stats are read beside checkpoint_dir; pass it with in-memory weights")
        from flash_rt.core.utils.norm_stats import (
            load_norm_stats, pi05_candidates,
        )
        try:
            self.norm_stats = load_norm_stats(
                pi05_candidates(checkpoint_dir), checkpoint_dir=checkpoint_dir)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"norm_stats not found near checkpoint: {e}") from e

    def _quantize_all_fp8(self, inplace: bool = False) -> None:
        """Pre-quantize all large GEMM weights to FP8 E4M3.

        With ``inplace=True`` (weight reload) every quantized tensor and
        scale is written into the buffer the pipelines already point at.
        """
        W = self._ckpt_bf16
        store = self._fp8_store
        fp8 = self._fp8_weights

        if inplace:
            store_index = self._fp8_store_index
        else:
            store_index = {}
            self._fp8_store_index = store_index

        def quant(name: str, w: torch.Tensor):
            if self.fp8_layout == "nk":
                w = w.t().contiguous()
            else:
                w = w.contiguous()
            w_fp8, scale = _quantize_fp8_e4m3(w)
            if inplace:
                idx = store_index[name]
                store[idx].copy_(w_fp8)
                store[idx + 1].copy_(scale)
                return
            store_index[name] = len(store)
            store.append(w_fp8)
            store.append(scale)
            fp8[name] = (w_fp8.data_ptr(), scale.data_ptr())

        # Vision (27 layers × 4) + projector
        for i in range(VIS_L):
            quant(f"vision_attn_qkv_w_{i}", W["vision_attn_qkv_w"][i])
            quant(f"vision_attn_o_w_{i}", W["vision_attn_o_w"][i])
            quant(f"vision_ffn_up_w_{i}", W["vision_ffn_up_w"][i])
            quant(f"vision_ffn_down_w_{i}", W["vision_ffn_down_w"][i])
        quant("vision_projector_w", W["encoder_multi_modal_projector_w"])

        # Encoder (18 layers × 4) — fuse gate+up into (D, 2H)
        for i in range(ENC_L):
            quant(f"encoder_attn_qkv_w_{i}", W["encoder_attn_qkv_w"][i])
            quant(f"encoder_attn_o_w_{i}", W["encoder_attn_o_w"][i])
            gate_up = torch.cat(
                [W["encoder_ffn_gate_w"][i], W["encoder_ffn_up_w"][i]], dim=1
            ).contiguous()
            quant(f"encoder_ffn_gate_up_w_{i}", gate_up)
            quant(f"encoder_ffn_down_w_{i}", W["encoder_ffn_down_w"][i])

        # Decoder (18 layers × 4)
        for i in range(DEC_L):
            quant(f"decoder_attn_qkv_w_{i}", W["decoder_attn_qkv_w"][i])
            quant(f"decoder_attn_o_w_{i}", W["decoder_attn_o_w"][i])
            gate_up = torch.cat(
                [W["decoder_ffn_gate_w"][i], W["decoder_ffn_up_w"][i]], dim=1
            ).contiguous()
            quant(f"decoder_ffn_gate_up_w_{i}", gate_up)
            quant(f"decoder_ffn_down_w_{i}", W["decoder_ffn_down_w"][i])

        logger.info("FP8 quantized %d GEMM weights (layout=%s)", len(fp8), self.fp8_layout)

        # The skinny decoder family streams weight rows, i.e. wants [N, K].
        # On the "kn" layout keep a transposed copy of the decoder weights
        # under "<name>__nk" (same values, same per-tensor scale); the
        # calibration and fallback paths keep using the "kn" tensors.
        if (self.fp8_layout == "kn" and self._skinny_weights_wanted()
                and self._decoder_precision != "nvfp4"):
            n_copies = 0
            for i in range(DEC_L):
                for base in ("decoder_attn_qkv_w", "decoder_attn_o_w",
                             "decoder_ffn_gate_up_w", "decoder_ffn_down_w"):
                    name = f"{base}_{i}"
                    w_fp8, scale = store[store_index[name]], store[store_index[name] + 1]
                    w_nk = w_fp8.view(torch.uint8).t().contiguous().view(w_fp8.dtype)
                    if inplace:
                        store[store_index[name + "__nk"]].copy_(w_nk)
                        continue
                    store_index[name + "__nk"] = len(store)
                    store.append(w_nk)
                    fp8[name + "__nk"] = (w_nk.data_ptr(), scale.data_ptr())
                    n_copies += 1
            if not inplace:
                logger.info("FP8 decoder weights transposed for the skinny family: %d", n_copies)

    # -----------------------------------------------------------------
    # Weight hot swap
    # -----------------------------------------------------------------

    @property
    def weight_version(self) -> int:
        """Number of successful :meth:`reload_weights` calls."""
        return getattr(self, "_weight_version", 0)

    def _live_pipelines(self) -> list:
        seen: dict[int, object] = {}
        parked = [c.get("pipeline") for c in getattr(self, "_batch_ctx", {}).values()]
        for pipe in [self.pipeline, getattr(self, "_fixed_pipeline", None),
                     *getattr(self, "_prompt_pipeline_cache", {}).values(), *parked]:
            if pipe is not None:
                seen[id(pipe)] = pipe
        return list(seen.values())

    def _refresh_derived_weights(self, source) -> None:
        """Refresh, in place, the weights a hardware binding derives from the
        checkpoint (``source``: the mapping being loaded) or from the converted
        weights, and keeps in tensors of its own. Called by
        :meth:`reload_weights` while it mutates, inside its guard: an
        exception here leaves the frontend refusing to run, as a failed
        reload of the primary weights does. The base pipeline's own copy is
        the position embedding repeated over the views (and, in a batched
        pipeline, over its samples), taken at construction and read by every
        captured graph."""
        for pipe in self._live_pipelines():
            if hasattr(pipe, "_build_pos_embed_expanded"):
                pipe._build_pos_embed_expanded()
            if hasattr(pipe, "_fill_pos_embed_b2"):
                pipe._fill_pos_embed_b2()
        torch.cuda.synchronize()

    @reload_guard
    def reload_weights(self, source) -> float:
        """Replace every model weight in place without rebuilding or
        re-capturing anything.

        ``source`` is a checkpoint directory, a ``model.safetensors`` path
        or an in-memory mapping of safetensors-style tensor names (for
        example a LoRA merge that never touched disk). The tensors must
        have the shapes of the loaded model.

        What is refreshed: the BF16 weight tensors the pipelines point at
        (copied in place, output projection pre-scaled as at load time),
        the FP8 weight tensors and their per-tensor scales (re-quantized
        into the same buffers, transposed copies included), the
        pre-computed decoder styles of every live pipeline (uploaded into
        the existing device buffers) and the language embeddings of the
        current prompt(s). Captured CUDA graphs keep replaying; they read
        the same addresses.

        What is kept: the FP8 activation scales from the last calibration.
        They describe the activation range of the model that was
        calibrated; for the usual fine-tuning steps of an RL loop that
        range moves little. Call :meth:`calibrate` again to refresh them
        (that re-captures the graph).

        INT8 modes are not supported. Returns the wall time in seconds.
        """
        if self._int8_weights or self._force_int8_decoder:
            raise NotImplementedError("weight reload is not available for INT8 modes")
        t0 = time.perf_counter()
        if isinstance(source, (str, pathlib.Path)):
            from safetensors.torch import load_file
            path = pathlib.Path(source)
            if path.is_dir():
                path = path / "model.safetensors"
            source = load_file(str(path))
        scale_out = -1.0 / self._num_steps

        # Complete conversion/shape preflight before touching graph-owned storage.
        # Streaming twice avoids holding a second full model on the device.
        seen = set()
        def validate(key, value, layer):
            if not isinstance(value, torch.Tensor):
                return
            if key not in self._ckpt_bf16:
                raise ValueError(f"reload_weights: unexpected converted key {key}")
            dst = self._ckpt_bf16[key]
            if layer is not None:
                dst = dst[layer]
            if value.shape != dst.shape or value.dtype != dst.dtype:
                raise ValueError(f"reload_weights: incompatible shape/dtype for {key}")
            seen.add((key, layer))

        for key, value in source.items():
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                raise ValueError(f"reload_weights: {key} must be a floating-point tensor")
        convert_pi05_safetensors(source, sink=validate)
        for key, value in self._ckpt_bf16.items():
            if isinstance(value, torch.Tensor) and (key, None) not in seen:
                if not all((key, layer) in seen for layer in range(value.shape[0])):
                    raise ValueError(f"reload_weights: missing converted weight {key}")
        torch.cuda.synchronize()
        self._reload_mutating = True

        def sink(key: str, value, layer) -> None:
            if not isinstance(value, torch.Tensor):
                return
            dst = self._ckpt_bf16.get(key)
            if dst is None:
                return
            if layer is not None:
                dst = dst[layer]
            if tuple(dst.shape) != tuple(value.shape):
                raise ValueError(
                    f"reload_weights: {key} has shape {tuple(value.shape)}, "
                    f"loaded model has {tuple(dst.shape)}")
            value = value.to("cuda", bf16)
            if key in ("decoder_action_out_proj_w", "decoder_action_out_proj_b"):
                value = value * scale_out
            dst.copy_(value)

        phases = {}
        with torch.no_grad():
            # Streams group by group into the existing tensors: the peak is
            # one converted group, not a second copy of the model.
            convert_pi05_safetensors(source, sink=sink)
            torch.cuda.synchronize(); phases["convert_copy"] = time.perf_counter() - t0
            if self._fp8_weights:
                self._quantize_all_fp8(inplace=True)
            if self._ffn_nvfp4_weights:
                self._quantize_ffn_nvfp4(inplace=True)
            if self._dec_nvfp4_weights:
                self._quantize_decoder_nvfp4(inplace=True)
            self._refresh_derived_weights(source)
            torch.cuda.synchronize(); phases["quantize"] = time.perf_counter() - t0 - sum(phases.values())
            self._precomputed_styles = _precompute_decoder_styles(
                self._ckpt_bf16, self.chunk_size, num_steps=self._num_steps)
        for pipe in self._live_pipelines():
            pipe.weights["precomputed"] = self._precomputed_styles
            pipe._upload_precomputed_styles()
        torch.cuda.synchronize(); phases["styles"] = time.perf_counter() - t0 - sum(phases.values())
        # Prompt embeddings come from the (now updated) embedding table.
        cache = getattr(self, "_prompt_embed_cache", None)
        if cache is not None:
            cache.clear()
        self._batch_prompt_texts = None
        call = getattr(self, "_last_prompt_call", None)
        if call is not None:
            if call[0] == "single":
                self.set_prompt(call[1], call[2])
            else:
                self.set_prompt_batch(list(call[1]))
        torch.cuda.synchronize()
        self._weight_version = self.weight_version + 1
        elapsed = time.perf_counter() - t0
        phases["prompt"] = elapsed - sum(phases.values())
        self._last_reload_phases = phases
        logger.info("Weights reloaded in place (version %d, %.2f s: %s)", self._weight_version, elapsed,
                    ", ".join(f"{k} {v:.2f}" for k, v in phases.items()))
        return elapsed

    # Prefix GEMM sites quantized to NVFP4: name -> (checkpoint key, layer index or None)
    # SigLIP FFN hidden width padded to a multiple of 128 for the NVFP4
    # producers and the block-scaled K loop (zero weight rows / columns).
    _VIS_H_PAD = (VIS_H + 127) // 128 * 128

    def _nvfp4_weight(self, w_nk: torch.Tensor, dst: "tuple | None" = None) -> tuple:
        """BF16 [N, K] -> NVFP4 (e2m1 + UE4M3 block scales in the CUTLASS
        swizzled layout) with a per-tensor global scale amax / (6 * 448) and a
        squared-error block-scale search. Returns (packed, sf_swizzled, alpha,
        sf_linear); with ``dst`` the existing tensors are refilled."""
        from flash_rt import flash_rt_kernels as fvk
        w_nk = w_nk.to(torch.bfloat16).contiguous()
        N, K = w_nk.shape
        gs = (w_nk.float().abs().amax() / (6.0 * 448.0)).clamp_min(1e-12).reshape(1).contiguous()
        q = dst[0] if dst else torch.empty(N, K // 2, dtype=torch.uint8, device="cuda")
        sf_lin = dst[3] if dst else torch.empty(N, K // 16, dtype=torch.uint8, device="cuda")
        rc = fvk.nvfp4_skinny_quantize_weight(w_nk.data_ptr(), gs.data_ptr(), q.data_ptr(), sf_lin.data_ptr(),
                                              N, K, 0, 4)
        if rc != 0:
            raise RuntimeError(f"NVFP4 weight quantization failed for [{N}, {K}]: cudaError {rc}")
        swz = dst[1] if dst else torch.zeros(fvk.nvfp4_sf_swizzled_bytes(N, K), dtype=torch.uint8, device="cuda")
        fvk.nvfp4_sf_linear_to_swizzled(sf_lin.data_ptr(), swz.data_ptr(), N, K, True, 0)
        return q, swz, float(gs.item()), sf_lin

    # Opt-in: Gemma attention output projection on NVFP4 too (static global
    # scale from its FP8 calibration). The Q/K/V projections stay FP8.
    _ENC_O_NVFP4 = os.environ.get("FLASHRT_PI05_ENC_O_NVFP4", "0") == "1"

    def _quantize_ffn_nvfp4(self, inplace: bool = False) -> None:
        """NVFP4 prefix weights: SigLIP QKV / O and up / down (hidden padded
        to a multiple of 128 with zero rows, columns and bias) and the Gemma
        GeGLU — gate and up quantized separately, then row-interleaved
        (gate row i -> column 2i, up row i -> 2i + 1) for the GeGLU-fold GEMM —
        and down. With ``inplace=True`` the existing buffers are refilled
        (weight reload; the captured graphs keep their pointers)."""
        from flash_rt import flash_rt_kernels as fvk
        W = self._ckpt_bf16
        hp = self._VIS_H_PAD
        old = self._ffn_nvfp4_store if inplace else None
        store: dict = {} if not inplace else old
        table = {"vis": [], "enc": []}

        def site(key, w_nk, extra=None):
            q, swz, alpha, lin = self._nvfp4_weight(w_nk, old[key][:4] if inplace else None)
            store[key] = (q, swz, alpha, lin) + ((extra,) if extra is not None else ())
            return q.data_ptr(), swz.data_ptr(), alpha

        def keep_bias(key, b):
            b = b.to(torch.bfloat16).contiguous()
            if inplace:
                store[key].copy_(b)
                return store[key].data_ptr()
            store[key] = b
            return b.data_ptr()

        with torch.no_grad():
            for i in range(VIS_L):
                up = torch.zeros(hp, VIS_D, dtype=torch.bfloat16, device="cuda")
                up[:VIS_H] = W["vision_ffn_up_w"][i].t()
                up_b = torch.zeros(hp, dtype=torch.bfloat16, device="cuda")
                up_b[:VIS_H] = W["vision_ffn_up_b"][i]
                down = torch.zeros(VIS_D, hp, dtype=torch.bfloat16, device="cuda")
                down[:, :VIS_H] = W["vision_ffn_down_w"][i].t()
                table["vis"].append({"up": site(f"vu{i}", up), "up_b": keep_bias(f"vub{i}", up_b),
                                     "down": site(f"vd{i}", down),
                                     "qkv": site(f"vq{i}", W["vision_attn_qkv_w"][i].t()),
                                     "o": site(f"vo{i}", W["vision_attn_o_w"][i].t())})
            for i in range(ENC_L):
                gq, gsf_swz, ga, gsf = self._nvfp4_weight(W["encoder_ffn_gate_w"][i].t())
                uq, usf_swz, ua, usf = self._nvfp4_weight(W["encoder_ffn_up_w"][i].t())
                il = torch.empty(2 * ENC_H, ENC_D // 2, dtype=torch.uint8, device="cuda")
                il[0::2], il[1::2] = gq, uq
                il_sf = torch.empty(2 * ENC_H, ENC_D // 16, dtype=torch.uint8, device="cuda")
                il_sf[0::2], il_sf[1::2] = gsf, usf
                del gq, uq, gsf_swz, usf_swz
                key = f"egu{i}"
                if inplace:
                    store[key][0].copy_(il)
                    fvk.nvfp4_sf_linear_to_swizzled(il_sf.data_ptr(), store[key][1].data_ptr(), 2 * ENC_H, ENC_D,
                                                    False, 0)
                    store[key] = store[key][:2] + (ga, ua)
                else:
                    swz = torch.zeros(fvk.nvfp4_sf_swizzled_bytes(2 * ENC_H, ENC_D), dtype=torch.uint8,
                                      device="cuda")
                    fvk.nvfp4_sf_linear_to_swizzled(il_sf.data_ptr(), swz.data_ptr(), 2 * ENC_H, ENC_D, False, 0)
                    store[key] = (il, swz, ga, ua)
                entry = {"gate_up": (store[key][0].data_ptr(), store[key][1].data_ptr(), ga, ua),
                         "down": site(f"ed{i}", W["encoder_ffn_down_w"][i].t())}
                if self._ENC_O_NVFP4:
                    entry["o"] = site(f"eo{i}", W["encoder_attn_o_w"][i].t())
                table["enc"].append(entry)
        self._ffn_nvfp4_store = store
        if inplace:
            self._ffn_nvfp4_weights["vis"][:] = table["vis"]
            self._ffn_nvfp4_weights["enc"][:] = table["enc"]
            for pipe in self._live_pipelines():
                if getattr(pipe, "_ffn_fp4", False):
                    pipe._ffn_fp4_refresh()
        else:
            self._ffn_nvfp4_weights = table
            logger.info("NVFP4 FFN weights: %d SigLIP + %d encoder layers", VIS_L, ENC_L)

    _DEC_NVFP4_SITES = ("decoder_attn_qkv_w", "decoder_attn_o_w", "decoder_ffn_gate_up_w", "decoder_ffn_down_w")

    def _quantize_decoder_nvfp4(self, inplace: bool = False) -> None:
        """Quantize the decoder GEMM weights to NVFP4 for the skinny family:
        [N, K] e2m1 with per-16 UE4M3 scales and a per-tensor global scale
        (amax / (6 * 448)), repacked into the fragment-major layout the
        kernels stream. With ``inplace=True`` the existing buffers are
        refilled (weight reload)."""
        from flash_rt import flash_rt_kernels as fvk
        missing = [fn for fn in Pi05Pipeline._DEC_FP4_KERNELS if not hasattr(fvk, fn)]
        if missing:
            raise RuntimeError("decoder_precision='nvfp4' needs a GPU_ARCH=120 build with "
                               "FLASHRT_ENABLE_PI05_SKINNY=ON and FLASHRT_ENABLE_PI05_NVFP4=ON "
                               f"(missing: {', '.join(missing)})")
        W = self._ckpt_bf16
        store = self._dec_nvfp4_store
        if inplace:
            index = self._dec_nvfp4_store_index
        else:
            index = {}
            self._dec_nvfp4_store_index = index

        def _check(rc: int, what: str, name: str) -> None:
            if rc != 0:
                raise RuntimeError(f"decoder NVFP4 {what} failed for {name}: cudaError {rc}")

        for i in range(DEC_L):
            for base in self._DEC_NVFP4_SITES:
                name = f"{base}_{i}"
                if base == "decoder_ffn_gate_up_w":
                    w_kn = torch.cat([W["decoder_ffn_gate_w"][i], W["decoder_ffn_up_w"][i]], dim=1)
                else:
                    w_kn = W[base][i]
                w_nk = w_kn.t().contiguous().to(torch.bfloat16)
                N, K = w_nk.shape
                if inplace:
                    packed, sf_packed, gs = (store[index[name] + j] for j in range(3))
                else:
                    packed = torch.empty(N * K // 2, dtype=torch.uint8, device="cuda")
                    sf_packed = torch.empty(N * K // 16, dtype=torch.uint8, device="cuda")
                    gs = torch.empty(1, dtype=torch.float32, device="cuda")
                gs.copy_((w_nk.float().abs().amax() / (6.0 * 448.0)).clamp_min(1e-12).reshape(1))
                q = torch.empty(N, K // 2, dtype=torch.uint8, device="cuda")
                sf = torch.empty(N, K // 16, dtype=torch.uint8, device="cuda")
                _check(fvk.nvfp4_skinny_quantize_weight(w_nk.data_ptr(), gs.data_ptr(), q.data_ptr(),
                                                        sf.data_ptr(), N, K, 0), "quantize", name)
                _check(fvk.nvfp4_skinny_pack_weight(q.data_ptr(), sf.data_ptr(), packed.data_ptr(),
                                                    sf_packed.data_ptr(), N, K, 0), "pack", name)
                if not inplace:
                    index[name] = len(store)
                    store.extend((packed, sf_packed, gs))
                self._dec_nvfp4_weights[name] = (packed.data_ptr(), sf_packed.data_ptr(), gs.data_ptr())
        if not inplace:
            logger.info("NVFP4 decoder weights: %d tensors", len(self._dec_nvfp4_weights))

    def _skinny_weights_wanted(self) -> bool:
        """Whether the FP8 decoder may run on the skinny GEMM family."""
        if not self.use_fp8 or self._decoder_kernel == "cublaslt":
            return False
        from flash_rt import flash_rt_kernels as fvk
        probe = getattr(fvk, "pi05_dec_skinny_available", None)
        return bool(probe is not None and probe())

    def _quantize_decoder_int8(self) -> None:
        """Pre-quantize the decoder hot-path GEMM weights to INT8."""
        W = self._ckpt_bf16
        store = self._int8_store
        int8_weights = self._int8_weights

        def quant(name: str, w: torch.Tensor):
            # CUTLASS fused INT8 path expects weights as [N, K] ColumnMajor,
            # so transpose once up front and keep per-output-channel scales.
            w_f32 = w.float().transpose(0, 1).contiguous()
            scale_t = torch.clamp(
                w_f32.abs().amax(dim=1) / 127.0, min=1e-12
            ).to(device=w.device, dtype=torch.float32).contiguous()
            q = torch.clamp(
                torch.round(w_f32 / scale_t[:, None]), -127, 127
            ).to(torch.int8).contiguous()
            store.append(q)
            store.append(scale_t)
            int8_weights[name] = (q.data_ptr(), scale_t.data_ptr())
            self._int8_weight_scales[name] = scale_t

        for i in range(DEC_L):
            quant(f"decoder_attn_qkv_w_{i}", W["decoder_attn_qkv_w"][i])
            quant(f"decoder_attn_o_w_{i}", W["decoder_attn_o_w"][i])
            # Separate gate and up for SiLU-gated EVT fusion (same as encoder).
            quant(f"decoder_ffn_gate_w_{i}", W["decoder_ffn_gate_w"][i])
            quant(f"decoder_ffn_up_w_{i}", W["decoder_ffn_up_w"][i])
            quant(f"decoder_ffn_down_w_{i}", W["decoder_ffn_down_w"][i])

        logger.info("INT8 quantized %d decoder GEMM weights", len(int8_weights))

    def _quantize_encoder_int8(self, activation_max, alpha: float) -> None:
        """Quantize the encoder weights, optionally compensating input scales."""
        W = self._ckpt_bf16
        store = self._int8_store   # shared with decoder, keeps tensors alive
        int8_weights = self._int8_weights  # shared dict, encoder_ prefix avoids collision

        input_scales = self._encoder_smoothquant_scales
        for (i, site), values in activation_max.items():
            weights = [W[f"encoder_{p}_w"][i] for p in ENCODER_PROJECTIONS[site]]
            maxima = torch.as_tensor(values, device=weights[0].device)
            input_scales[i, site] = inverse_input_scale(maxima, weights, alpha)

        def quant(name: str, w: torch.Tensor, input_scale=None):
            w_f32 = w.float()
            if input_scale is not None:
                w_f32 = w_f32 / input_scale.float()[:, None]
            # CUTLASS rowwise INT8 expects B in [N, K] ColumnMajor layout.
            w_f32 = w_f32.transpose(0, 1).contiguous()
            scale_t = torch.clamp(
                w_f32.abs().amax(dim=1) / 127.0, min=1e-12
            ).to(device=w.device, dtype=torch.float32).contiguous()
            q = torch.clamp(
                torch.round(w_f32 / scale_t[:, None]), -127, 127
            ).to(torch.int8).contiguous()
            store.append(q)
            store.append(scale_t)
            int8_weights[name] = (q.data_ptr(), scale_t.data_ptr())
            self._int8_weight_scales[name] = scale_t

        for i in range(ENC_L):
            quant(f"encoder_attn_qkv_w_{i}", W["encoder_attn_qkv_w"][i],
                  input_scales.get((i, "qkv")))
            quant(f"encoder_attn_o_w_{i}", W["encoder_attn_o_w"][i])
            ffn_scale = input_scales.get((i, "ffn"))
            quant(f"encoder_ffn_gate_w_{i}", W["encoder_ffn_gate_w"][i], ffn_scale)
            quant(f"encoder_ffn_up_w_{i}", W["encoder_ffn_up_w"][i], ffn_scale)
            quant(f"encoder_ffn_down_w_{i}", W["encoder_ffn_down_w"][i])

        logger.info("INT8 quantized %d encoder GEMM weights", 5 * ENC_L)

    def _quantize_vision_int8(self) -> None:
        """Pre-quantize the SigLIP vision encoder GEMM weights to INT8.

        Uses the same per-output-channel symmetric INT8 scheme.  The
        vision GEMMs (seq=512, VIS_D=1152, VIS_H=4304) all fit inside
        the encoder INT8 scratch buffers that ``Pi05Pipeline`` allocates,
        so no additional device memory is needed.

        Keys written into ``self._int8_weights`` (``vision_`` prefix):
            vision_attn_qkv_w_{0..26}, vision_attn_o_w_{0..26},
            vision_ffn_up_w_{0..26}, vision_ffn_down_w_{0..26}
        """
        W = self._ckpt_bf16
        store = self._int8_store
        int8_weights = self._int8_weights

        def quant(name: str, w: torch.Tensor):
            w_f32 = w.float().transpose(0, 1).contiguous()
            scale_t = torch.clamp(
                w_f32.abs().amax(dim=1) / 127.0, min=1e-12
            ).to(device=w.device, dtype=torch.float32).contiguous()
            q = torch.clamp(
                torch.round(w_f32 / scale_t[:, None]), -127, 127
            ).to(torch.int8).contiguous()
            store.append(q)
            store.append(scale_t)
            int8_weights[name] = (q.data_ptr(), scale_t.data_ptr())
            self._int8_weight_scales[name] = scale_t

        for i in range(VIS_L):
            quant(f"vision_attn_qkv_w_{i}", W["vision_attn_qkv_w"][i])
            quant(f"vision_attn_o_w_{i}", W["vision_attn_o_w"][i])
            quant(f"vision_ffn_up_w_{i}", W["vision_ffn_up_w"][i])
            quant(f"vision_ffn_down_w_{i}", W["vision_ffn_down_w"][i])

        logger.info("INT8 quantized %d vision GEMM weights", 4 * VIS_L)

    def _build_pipeline_weights(self) -> dict:
        """Produce the pointer dict that Pi05Pipeline expects."""
        W = self._ckpt_bf16

        def p(key: str) -> int:
            return W[key].data_ptr()

        def p_list(key: str) -> list[int]:
            t = W[key]
            stride = t.stride(0) * t.element_size()
            base = t.data_ptr()
            return [base + i * stride for i in range(t.shape[0])]

        weights = {
            # Vision BF16
            "vision_patch_embedding_w": p("vision_patch_embedding_w"),
            "vision_patch_embedding_b": p("vision_patch_embedding_b"),
            "vision_position_embedding": p("vision_position_embedding"),
            "vision_pre_attn_norm_w": p_list("vision_pre_attn_norm_w"),
            "vision_pre_attn_norm_b": p_list("vision_pre_attn_norm_b"),
            "vision_pre_ffn_norm_w": p_list("vision_pre_ffn_norm_w"),
            "vision_pre_ffn_norm_b": p_list("vision_pre_ffn_norm_b"),
            "vision_attn_qkv_w": p_list("vision_attn_qkv_w"),  # BF16 fallback
            "vision_attn_qkv_b": p_list("vision_attn_qkv_b"),
            "vision_attn_o_w": p_list("vision_attn_o_w"),
            "vision_attn_o_b": p_list("vision_attn_o_b"),
            "vision_ffn_up_w": p_list("vision_ffn_up_w"),
            "vision_ffn_up_b": p_list("vision_ffn_up_b"),
            "vision_ffn_down_w": p_list("vision_ffn_down_w"),
            "vision_ffn_down_b": p_list("vision_ffn_down_b"),
            "vision_final_norm_w": p("vision_final_norm_w"),
            "vision_final_norm_b": p("vision_final_norm_b"),

            # Encoder
            "encoder_multi_modal_projector_w": p("encoder_multi_modal_projector_w"),
            "encoder_multi_modal_projector_b": p("encoder_multi_modal_projector_b"),
            "encoder_attn_qkv_w": p_list("encoder_attn_qkv_w"),
            "encoder_attn_o_w": p_list("encoder_attn_o_w"),
            "encoder_ffn_gate_w": p_list("encoder_ffn_gate_w"),
            "encoder_ffn_up_w": p_list("encoder_ffn_up_w"),
            "encoder_ffn_down_w": p_list("encoder_ffn_down_w"),

            # Decoder
            "decoder_action_in_proj_w": p("decoder_action_in_proj_w"),
            "decoder_action_in_proj_b": p("decoder_action_in_proj_b"),
            "decoder_action_out_proj_w": p("decoder_action_out_proj_w"),
            "decoder_action_out_proj_b": p("decoder_action_out_proj_b"),
            "decoder_attn_qkv_w": p_list("decoder_attn_qkv_w"),
            "decoder_attn_o_w": p_list("decoder_attn_o_w"),
            "decoder_ffn_gate_w": p_list("decoder_ffn_gate_w"),
            "decoder_ffn_up_w": p_list("decoder_ffn_up_w"),
            "decoder_ffn_down_w": p_list("decoder_ffn_down_w"),

            # FP8 quantized weights
            "fp8": self._fp8_weights,
            # NVFP4 prefix weights: name -> (packed, swizzled SF, alpha, K padded, K)
            "ffn_nvfp4": self._ffn_nvfp4_weights,
            "dec_nvfp4": self._dec_nvfp4_weights,
            "int8": self._int8_weights,
            "encoder_smoothquant": {
                site: tensor.data_ptr()
                for site, tensor in getattr(self, "_encoder_smoothquant_scales", {}).items()
            },
            "fp8_layout": self.fp8_layout,
            "hardware": self.hardware,
            # (a subclass with a constructor of its own, the JAX frontend, may not set it)
            "decoder_wide_rows": getattr(self, "_decoder_wide_rows", False),

            # Precomputed decoder styles (numpy bf16 as uint16 view)
            "precomputed": self._precomputed_styles,
        }
        return weights

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    @serialized
    def set_rl_mode(
        self,
        *,
        cfg_enable: bool = True,
        cfg_beta: float = 1.5,
        advantage_positive: bool = True,
    ) -> None:
        """Enable / configure advantage-conditioned RL inference (opt-in).

        Once enabled, subsequent :meth:`set_prompt` calls will build a
        :class:`Pi05CFGPipeline` instead of the standard
        :class:`Pi05Pipeline`. The conditioned prompt has the
        ``"Advantage: positive"`` (or ``"negative"``) tag appended; the
        unconditioned prompt is the original task text. Each denoising
        step runs the action expert twice and combines the two velocity
        predictions with strength ``cfg_beta``.

        Calling this with ``cfg_enable=False`` clears any RL configuration
        so the next :meth:`set_prompt` reverts to the standard pipeline
        (this rebuilds the pipeline so the change takes effect).

        Args:
            cfg_enable: If ``True``, activate CFG inference. If
                ``False``, clear any previous RL configuration.
            cfg_beta: CFG guidance strength. Must be ``>= 1.0``. Common
                deployment range is ``[1.5, 2.5]``. Ignored when
                ``cfg_enable`` is ``False``.
            advantage_positive: Whether the conditioned prompt uses the
                positive advantage tag (the standard "select for high
                advantage" use case). Set ``False`` only for debugging.
        """
        if cfg_enable and getattr(self, "_encoder_smoothquant_scales", None):
            raise NotImplementedError("Pi0.5 SmoothQuant supports single-sample inference only")
        if not cfg_enable:
            self._rl_config = None
            # If a CFG pipeline was previously built, drop it so the
            # next set_prompt rebuilds the standard pipeline.
            if isinstance(self.pipeline, Pi05CFGPipeline):
                self.pipeline = None
                self.current_prompt_len = 0
                self.graph_recorded = False
                self.calibrated = False
            return
        if self._denoise_trace or self._prefix_features or self._sde:
            raise NotImplementedError(
                "denoise_trace / prefix_features / sde are not supported by the CFG "
                "pipelines yet; build the frontend without them to use RL CFG mode")
        if getattr(self, "_batched_active", False) and self._batch_size != 2:
            raise ValueError(
                f"RL CFG batched mode needs batch_size=2 (cond + uncond); "
                f"set_batched_mode was called with batch_size={self._batch_size}")
        if cfg_beta < 1.0:
            raise ValueError(
                f"cfg_beta must be >= 1.0 (1.0 disables CFG); got {cfg_beta}")
        new_config = {
            "cfg_beta": float(cfg_beta),
            "advantage_positive": bool(advantage_positive),
        }
        if self._rl_config != new_config:
            self._rl_config = new_config
            # Force pipeline rebuild on next set_prompt so the new mode
            # / beta takes effect.
            self.pipeline = None
            self.current_prompt_len = 0
            self.graph_recorded = False
            self.calibrated = False
        logger.info(
            "RL mode enabled: cfg_beta=%.2f, advantage_positive=%s",
            new_config["cfg_beta"], new_config["advantage_positive"])

    def _embed_prompt_cached(self, prompt_text: str, max_len: int, state=None):
        """``(embeds_bf16_cuda, prompt_len, host_uint16)`` for a prompt, from
        the per-frontend cache for task-only prompts. Dynamic state bypasses
        storage so per-frame states cannot retain host/device embeddings."""
        cache = getattr(self, "_prompt_embed_cache", None)
        if cache is None:
            cache = self._prompt_embed_cache = _PromptEmbedCache()
        key = _PromptEmbedCache.key(prompt_text, max_len, state)
        hit = cache.get(key) if state is None else None
        if hit is not None:
            return hit
        embeds, prompt_len = _embed_prompt(
            prompt_text, self.embedding_weight, max_len=max_len, state=state)
        embeds = embeds.contiguous()
        host = np.ascontiguousarray(embeds.view(torch.uint16).cpu().numpy())
        hit = (embeds, int(prompt_len), host)
        if state is None:
            cache.put(key, hit)
        return hit

    @serialized
    def set_prompt(self, prompt_text: str, state=None) -> None:
        """Tokenise prompt + (re)build the pipeline for the exact prompt length.

        When RL mode is enabled (see :meth:`set_rl_mode`), this also
        builds the unconditioned prompt embeddings and uploads both into
        the CFG-aware pipeline.
        """
        self._last_prompt_call = ("single", prompt_text, state)
        if self._rl_config is not None:
            if state is not None:
                raise ValueError(
                    "Pi0.5 RL CFG mode does not support state-in-prompt yet")
            self._set_prompt_rl(prompt_text)
            # RL has no state-in-prompt; ensure the shared backend is not stuck
            # in fixed-shape mode from a prior state prompt.
            self.attn_backend.set_fixed_shape(
                bool(getattr(self.pipeline, "_fixed_shape", False)))
            return

        max_len = (PI05_STATE_PROMPT_MAX_LEN if state is not None
                   else MAX_PROMPT_LEN_DEFAULT)
        if self._set_prompt_on_device(prompt_text, state, max_len):
            return
        embeds, prompt_len, embeds_np = self._embed_prompt_cached(
            prompt_text, max_len, state=state)
        self._last_prompt_len = int(prompt_len)

        if self._state_prompt_mode == "fixed" and state is not None:
            self._set_prompt_fixed(prompt_len)
        else:
            self._set_prompt_per_length(state, prompt_len)

        # The attention backend is shared across pipelines, so sync its
        # fixed-shape mode to the now-active pipeline BEFORE running it. Without
        # this, a frontend that ran a fixed state prompt and then a no-state
        # prompt (which falls back to a per-length pipeline) would keep the
        # backend in fixed mode and reuse stale seqused/devpos buffers.
        self.attn_backend.set_fixed_shape(
            bool(getattr(self.pipeline, "_fixed_shape", False)))

        # Upload language embeds into pipeline's encoder_x slot. In fixed mode
        # set_language_embeds pads to max + updates the seqused/devpos buffers.
        self.pipeline.set_language_embeds(embeds_np)
        self._frame_count = 0
        logger.info("Set prompt: '%s' (%d tokens, state=%s, mode=%s)",
                    prompt_text, prompt_len, state is not None,
                    self._state_prompt_mode)

    def _set_prompt_on_device(self, prompt_text: str, state, max_len: int) -> bool:
        """Update a captured pipeline's language rows on its replay stream.

        The language rows are written on the pipeline's replay stream: from the
        token ids for a state prompt, from the cached device rows for a
        task-only prompt (those repeat). Returns False when the prompt has no
        captured pipeline yet; :meth:`set_prompt` then takes the host path,
        which builds one.
        """
        # Leave eager and specialized pipelines on the host path without
        # touching their weights or tokenizing the same prompt twice.
        if self._pipeline_cls is not Pi05Pipeline or not self.use_cuda_graph:
            return False
        table = self.embedding_weight
        if not isinstance(table, torch.Tensor) or table.device.type != "cuda" or table.dtype != bf16:
            return False
        fixed = self._state_prompt_mode == "fixed" and state is not None
        if state is None:
            embeds, prompt_len, _ = self._embed_prompt_cached(prompt_text, max_len)
        else:
            token_ids = np.asarray(
                _prompt_token_ids(prompt_text, max_len=max_len, state=state), dtype=np.int64)
            prompt_len = int(token_ids.shape[0])
        pipe = self._fixed_pipeline if fixed else self._prompt_pipeline_cache.get(prompt_len)
        if type(pipe) is not Pi05Pipeline or getattr(pipe, "_graph", None) is None:
            return False
        if fixed:
            self._set_prompt_fixed(prompt_len)
        else:
            self._set_prompt_per_length(state, prompt_len)
        if self.pipeline is not pipe:
            return False  # the prompt capacity grew, which drops captured pipelines
        self._last_prompt_len = prompt_len
        self.attn_backend.set_fixed_shape(bool(pipe._fixed_shape))
        if state is None:
            self._copy_tensor_to_pipeline_buf_stream(embeds, pipe._lang_embeds_buf, pipe._graph_stream)
            pipe._lang_rows_src = embeds  # keep the rows alive until the queued copy has run
        else:
            pipe.set_language_tokens(token_ids, table.data_ptr(), float(table.shape[1] ** 0.5))
        self._frame_count = 0
        logger.info("Set prompt: '%s' (%d tokens, state=%s, mode=%s)",
                    prompt_text, prompt_len, state is not None, self._state_prompt_mode)
        return True

    def _set_prompt_fixed(self, prompt_len: int) -> None:
        """Fixed-shape mode: build ONE max-length pipeline + one graph; later
        prompt lengths only update embeds + seqused/devpos (no re-capture).

        The fixed pipeline is cached in ``self._fixed_pipeline`` so that
        switching to a no-state prompt (which activates a per-length pipeline)
        and back REUSES the already-calibrated, already-captured graph instead
        of rebuilding it — a rebuild would re-run FP8 calibration/autotune on a
        backend the per-length pipeline has since touched (observed CUDA illegal
        access) and would also perturb numerics via autotune variance.
        """
        self._ensure_prompt_capacity(PI05_STATE_PROMPT_MAX_LEN)
        if self._fixed_pipeline is None:
            logger.info("Building fixed-shape Pi05Pipeline (max_prompt_len=%d)...",
                        PI05_STATE_PROMPT_MAX_LEN)
            pipeline_weights = self._build_pipeline_weights()
            self._fixed_pipeline = self._pipeline_cls(
                gemm=self.gemm, fvk=self.fvk, attn_backend=self.attn_backend,
                weights=pipeline_weights,
                num_views=self.num_views,
                max_prompt_len=PI05_STATE_PROMPT_MAX_LEN,
                chunk_size=self.chunk_size,
                num_steps=self._num_steps,
                vision_pool_factor=self._vision_pool_factor,
                vision_num_layers=self._vision_num_layers,
                fixed_shape=True,
                denoise_trace=self._denoise_trace,
                prefix_export=self._prefix_features,
                sde=self._sde,
                **self._pipeline_precision_kwargs())
            if self._fixed_pipeline.use_int8_vision_static:
                self._fixed_pipeline.vis_int8_static_calibrated = False
                self._fixed_pipeline.vis_int8_static_scales = {}
        # (Re)activate the cached fixed pipeline, restoring calibration/capture
        # state from the instance (mirrors the per-length cache reuse path) so
        # predict() does not re-calibrate or re-capture on switch-back.
        if self.pipeline is not self._fixed_pipeline:
            self.pipeline = self._fixed_pipeline
            self.graph_recorded = (
                getattr(self._fixed_pipeline, "_graph", None) is not None)
            self.calibrated = (
                self.graph_recorded
                or bool(getattr(self._fixed_pipeline, "fp8_calibrated", False)))
        self.current_prompt_len = prompt_len

    def _set_prompt_per_length(self, state, prompt_len: int) -> None:
        """Legacy 'exact' mode: a separate pipeline captured per exact length
        (cached so a recurring length is not re-built)."""
        required_capacity = (PI05_STATE_PROMPT_MAX_LEN if state is not None
                             else prompt_len)
        self._ensure_prompt_capacity(required_capacity)

        if self.pipeline is None or prompt_len != self.current_prompt_len:
            cached = self._prompt_pipeline_cache.get(prompt_len)
            if cached is not None:
                self.pipeline = cached
                self.graph_recorded = getattr(cached, "_graph", None) is not None
                self.calibrated = (
                    self.graph_recorded
                    or bool(getattr(cached, "fp8_calibrated", False)))
                logger.info("Reusing cached Pi05Pipeline for prompt_len=%d",
                            prompt_len)
            else:
                logger.info("Building Pi05Pipeline for prompt_len=%d...",
                            prompt_len)
                pipeline_weights = self._build_pipeline_weights()
                pipeline = self._pipeline_cls(
                    gemm=self.gemm, fvk=self.fvk, attn_backend=self.attn_backend,
                    weights=pipeline_weights,
                    num_views=self.num_views,
                    max_prompt_len=prompt_len,
                    chunk_size=self.chunk_size,
                    num_steps=self._num_steps,
                    vision_pool_factor=self._vision_pool_factor,
                    vision_num_layers=self._vision_num_layers,
                    denoise_trace=self._denoise_trace,
                    prefix_export=self._prefix_features,
                    sde=self._sde,
                    **self._pipeline_precision_kwargs())
                # Static INT8 vision scales are per-pipeline-instance.
                if pipeline.use_int8_vision_static:
                    pipeline.vis_int8_static_calibrated = False
                    pipeline.vis_int8_static_scales = {}
                self._prompt_pipeline_cache[prompt_len] = pipeline
                self.pipeline = pipeline
                self.graph_recorded = False
                self.calibrated = False
            self.current_prompt_len = prompt_len

    def warm_state_prompt_buckets(self, prompt_text: str, states,
                                  sample_observation: dict) -> list[int]:
        """Pre-build runtime buckets for Pi0.5 state-in-prompt lengths.

        The prompt text is kept in the OpenPI format. This method only
        front-loads graph capture/autotune for the token lengths reached
        by the supplied representative states.
        """
        if self._rl_config is not None:
            raise ValueError(
                "Pi0.5 RL CFG mode does not support state prompt bucket warmup")
        if isinstance(states, np.ndarray) and states.ndim == 1:
            state_list = [states]
        else:
            state_list = list(states)
        if not state_list:
            raise ValueError("states must contain at least one representative state")

        warmed: set[int] = set()
        for state in state_list:
            self.set_prompt(prompt_text, state=state)
            prompt_len = int(self.current_prompt_len)
            if prompt_len in warmed and getattr(self.pipeline, "_graph", None) is not None:
                continue
            if not self.calibrated:
                self.calibrate_with_real_data([sample_observation])
            warmed.add(prompt_len)

        logger.info("Warmed Pi0.5 state prompt buckets: %s", sorted(warmed))
        return sorted(warmed)

    def _set_prompt_rl(self, prompt_text: str) -> None:
        """RL-mode set_prompt: build conditioned + unconditioned embeddings.

        When batched mode is also active (Phase 3b), the pipeline type
        is :class:`Pi05CFGBatchedPipeline` which runs cond + uncond as
        the two slots of a B=2 fused forward. Otherwise the serial
        :class:`Pi05CFGPipeline` runs them sequentially (Phase 1+2).
        """
        from flash_rt.core.rl import build_acp_tagged_task

        cfg = self._rl_config
        if cfg is None:
            raise RuntimeError("_set_prompt_rl called without RL config")

        cond_text = build_acp_tagged_task(
            prompt_text, is_positive=cfg["advantage_positive"])
        uncond_text = prompt_text

        cond_embeds, cond_len = _embed_prompt(
            cond_text, self.embedding_weight, max_len=MAX_PROMPT_LEN_DEFAULT)
        uncond_embeds, uncond_len = _embed_prompt(
            uncond_text, self.embedding_weight, max_len=MAX_PROMPT_LEN_DEFAULT)
        target_len = max(cond_len, uncond_len)

        use_batched_cfg = getattr(self, "_batched_active", False)

        if use_batched_cfg:
            expected_cls = Pi05CFGBatchedPipeline
            cls_name = "Pi05CFGBatchedPipeline"
        else:
            expected_cls = Pi05CFGPipeline
            cls_name = "Pi05CFGPipeline"

        rebuild = (
            self.pipeline is None
            or not isinstance(self.pipeline, expected_cls)
            or target_len != self.current_prompt_len
            or self.pipeline.cfg_beta != cfg["cfg_beta"])

        if rebuild:
            logger.info(
                "Building %s for prompt_len=%d (cfg_beta=%.2f)...",
                cls_name, target_len, cfg["cfg_beta"])
            self.current_prompt_len = target_len
            self.graph_recorded = False
            self.calibrated = False

            pipeline_weights = self._build_pipeline_weights()
            if use_batched_cfg:
                # Need the batched attention backend (already set up by
                # set_batched_mode).
                if not isinstance(self.attn_backend,
                                  RtxFlashAttnBatchedBackendPi05):
                    raise RuntimeError(
                        "batched CFG requires set_batched_mode(enable=True) "
                        "to have been called first to install the batched "
                        "attention backend")
                self.pipeline = Pi05CFGBatchedPipeline(
                    gemm=self.gemm, fvk=self.fvk,
                    attn_backend=self.attn_backend,
                    weights=pipeline_weights,
                    num_views=self.num_views,
                    max_prompt_len=target_len,
                    chunk_size=self.chunk_size,
                    **self._pipeline_precision_kwargs(),
                    cfg_beta=cfg["cfg_beta"])
            else:
                self.pipeline = Pi05CFGPipeline(
                    gemm=self.gemm, fvk=self.fvk,
                    attn_backend=self.attn_backend,
                    weights=pipeline_weights,
                    num_views=self.num_views,
                    max_prompt_len=target_len,
                    chunk_size=self.chunk_size,
                    **self._pipeline_precision_kwargs(),
                    cfg_beta=cfg["cfg_beta"])

        cond_np = cond_embeds.contiguous().view(torch.uint16).cpu().numpy()
        uncond_np = uncond_embeds.contiguous().view(torch.uint16).cpu().numpy()

        if use_batched_cfg:
            # Pad both to target_len here (the batched set_language_embeds_batch
            # inherited by Pi05CFGBatchedPipeline expects equal prompt lengths).
            def _pad(arr, to_len):
                if arr.shape[0] == to_len:
                    return np.ascontiguousarray(arr)
                pad = np.zeros((to_len - arr.shape[0], arr.shape[1]),
                               dtype=arr.dtype)
                return np.ascontiguousarray(np.concatenate([arr, pad], axis=0))
            cond_np = _pad(cond_np, target_len)
            uncond_np = _pad(uncond_np, target_len)
            # Also seed parent's B=1 lang slot for the FP8 calibration pass
            # (same pattern set_prompt_batch uses).
            self.pipeline.set_language_embeds(cond_np)

        self.pipeline.set_language_embeds_pair(cond_np, uncond_np)
        self._rl_current_prompt_text = prompt_text
        self._frame_count = 0
        logger.info(
            "Set RL prompt: '%s' (cond_len=%d, uncond_len=%d, padded=%d, batched=%s)",
            prompt_text, cond_len, uncond_len, target_len, use_batched_cfg)

    @serialized
    def calibrate(
        self,
        observations,
        *,
        percentile: float = 99.9,
        max_samples: Optional[int] = None,
        verbose: bool = False,
    ) -> None:
        """Unified calibration entry point (see Pi0TorchFrontendRtx.calibrate).

        N=1 → single-frame path, bit-equal to legacy.
        N>=2 → per-sample amax, reduced via ``np.percentile(..., axis=0)``.
        """
        if self.pipeline is None:
            raise RuntimeError("set_prompt must be called before calibrate")
        if self.calibrated:
            logger.warning(
                "calibrate() called a second time; returning without re-running.")
            return

        if isinstance(observations, dict):
            obs_list = [observations]
        elif isinstance(observations, list):
            obs_list = observations
        else:
            obs_list = list(observations)
        if max_samples is not None:
            obs_list = obs_list[:max_samples]
        n = len(obs_list)
        if n == 0:
            raise ValueError("observations must contain at least 1 sample")
        if not 0.0 <= percentile <= 100.0:
            raise ValueError(f"percentile must be in [0, 100], got {percentile}")

        if getattr(self.pipeline, "use_int8_decoder", False):
            if n > 1:
                logger.info(
                    "INT8 decoder path uses runtime-dynamic activation scales; "
                    "using the first sample to warm buffers and capture the graph.")
            self._calibrate_single_frame(obs_list[0])
            return

        if n == 1:
            self._calibrate_single_frame(obs_list[0])
        else:
            self._calibrate_multi_frame(
                obs_list, percentile=percentile, verbose=verbose)

    @serialized
    def calibrate_with_real_data(self, sample_observations) -> None:
        """Legacy alias for :meth:`calibrate`."""
        self.calibrate(sample_observations)

    def _calibrate_single_frame(self, sample) -> None:
        logger.info("Preparing Pi0.5 runtime with a single real sample...")

        # Create a dedicated torch stream for both the calibration pass and
        # graph capture so flash_attn_func + our fvk kernels land on the
        # same stream.
        self._graph_torch_stream = torch.cuda.Stream()

        with torch.cuda.stream(self._graph_torch_stream):
            images = self._stack_images(sample)
            noise = torch.randn(
                self.chunk_size, ACTION_DIM, dtype=bf16, device="cuda")

            stream_int = self._graph_torch_stream.cuda_stream
            self._copy_tensor_to_pipeline_buf_stream(
                images, self.pipeline.input_images_buf, stream_int)
            self._copy_tensor_to_pipeline_buf_stream(
                noise, self.pipeline.input_noise_buf, stream_int)

            # Batched pipelines carry their own calibrate_fp8 that drives
            # a parent-B=1 forward internally — calling run_pipeline here
            # would fire the batched path with only the parent's B=1
            # slots populated. Skip the preemptive run for batched
            # subclasses and let calibrate_fp8 do the work.
            if not isinstance(self.pipeline, Pi05BatchedPipeline):
                self.pipeline.run_pipeline(stream=stream_int)

            self._cudart.cudaStreamSynchronize(
                ctypes.c_void_p(stream_int))

            # FP8 calibration (no-op for INT8 pipelines).
            self.pipeline.calibrate_fp8()
            # Static INT8 vision: the run_pipeline() call above already ran one
            # vision forward with quantize_int8_device, writing per-site scales
            # into vis_int8_static_scales. Flip the flag to switch to the fast
            # static path (quantize_int8_static) for all subsequent calls.
            if self.pipeline.use_int8_vision_static:
                self.pipeline.vis_int8_static_calibrated = True
                logger.info("Static INT8 vision calibrated: %d sites",
                            len(self.pipeline.vis_int8_static_scales))
            # Static encoder INT8 (opt-in via FVK_PI05_RTX_INT8_ENCODER_STATIC=1).
            # After run_pipeline() above wrote per-row scales via the
            # dynamic kernel, freeze them and flip the hot path to
            # quantize_int8_rowwise_static (single-pass, no per-row amax
            # reduction).
            #
            # WARNING — measured on Orin SM87, single-frame calibration:
            #   * Latency saving: ~1.4 ms p50 (125.9 → 124.5 ms). Smaller
            #     than the roofline-predicted 4-8 ms because most of the
            #     encoder time is in the CUTLASS GEMM, not the quantize.
            #   * Cosine vs dynamic baseline: drops from 0.991 to
            #     ~0.93-0.98 across a 6-frame test sequence. Failed the
            #     "lossless" bar — frozen per-row scales calibrated on
            #     one sample don't generalize: vision-token rows whose
            #     magnitude exceeds the calibration max get clipped.
            # Default OFF. Opt-in only when the application explicitly
            # accepts this trade-off (or after a future multi-sample
            # calibration with proper safety inflation makes the cosine
            # drop acceptable).
            if (self.pipeline.use_int8_encoder
                    and not getattr(self, "_encoder_smoothquant_scales", None)
                    and os.environ.get(
                        "FVK_PI05_RTX_INT8_ENCODER_STATIC", "0") == "1"):
                self.pipeline.int8_encoder_static_calibrated = True
                logger.warning(
                    "Static INT8 encoder enabled — frozen per-row scales "
                    "from one calibration sample. Expect cosine drop "
                    "(~0.96 vs dynamic 0.991 on test sequence). Set "
                    "FVK_PI05_RTX_INT8_ENCODER_STATIC=0 to disable.")
            self.pipeline.autotune_gemms()
            self._record_infer_graph_if_enabled(stream_int)

        self.calibrated = True
        self.graph_recorded = self.use_cuda_graph
        self._precision_spec = self._snapshot_precision_spec(
            method="single_frame", n=1, percentile=None)
        self._warn_if_scale_ceiling_exceeded()
        logger.info(
            "Calibration%s complete",
            " + graph capture" if self.use_cuda_graph else "")

    def _calibrate_multi_frame(
        self, obs_list, *, percentile: float, verbose: bool,
    ) -> None:
        from flash_rt.core.calibration import (
            accumulate_amax,
            format_summary,
            summarize_amax_dispersion,
        )

        n = len(obs_list)
        logger.info(
            "Preparing Pi0.5 runtime across %d real samples (percentile=%.2f)...",
            n, percentile)
        self._graph_torch_stream = torch.cuda.Stream()
        self.pipeline.fp8_calibrated = False

        per_sample: list[np.ndarray] = []
        names: Optional[list[str]] = None

        with torch.cuda.stream(self._graph_torch_stream):
            stream_int = self._graph_torch_stream.cuda_stream
            for i, obs in enumerate(obs_list):
                images = self._stack_images(obs)
                noise = torch.randn(
                    self.chunk_size, ACTION_DIM, dtype=bf16, device="cuda")
                self._copy_tensor_to_pipeline_buf_stream(
                    images, self.pipeline.input_images_buf, stream_int)
                self._copy_tensor_to_pipeline_buf_stream(
                    noise, self.pipeline.input_noise_buf, stream_int)
                self._zero_pipeline_scales()
                self.pipeline.run_pipeline(stream=stream_int)
                self._cudart.cudaStreamSynchronize(
                    ctypes.c_void_p(stream_int))

                if names is None:
                    names = list(self.pipeline.fp8_act_scales.keys())
                sample_vec = np.array(
                    [float(self.pipeline.fp8_act_scales[k].download_new(
                        (1,), np.float32)[0]) for k in names],
                    dtype=np.float32)
                per_sample.append(sample_vec)

                if verbose and (i + 1) % max(1, n // 10) == 0:
                    logger.info("  calibration sample %d/%d", i + 1, n)

            final_amax = accumulate_amax(per_sample, percentile=percentile)
            if verbose:
                logger.info(format_summary(
                    summarize_amax_dispersion(per_sample, final_amax)))

            for idx, name in enumerate(names or []):
                self.pipeline.fp8_act_scales[name].upload(
                    np.array([final_amax[idx]], dtype=np.float32))

            self.pipeline.fp8_calibrated = True
            self.pipeline.autotune_gemms()
            self._record_infer_graph_if_enabled(stream_int)

        self.calibrated = True
        self.graph_recorded = self.use_cuda_graph
        self._precision_spec = self._snapshot_precision_spec(
            method="percentile", n=n, percentile=percentile)
        self._warn_if_scale_ceiling_exceeded(label=f"pi05_rtx_N{n}")
        logger.info(
            "Pi0.5 multi-frame calibration%s complete "
            "(N=%d, percentile=%.2f)",
            " + graph capture" if self.use_cuda_graph else "",
            n, percentile)

    def _zero_pipeline_scales(self) -> None:
        for buf in self.pipeline.fp8_act_scales.values():
            buf.zero_()
        for buf in getattr(self.pipeline, "int8_act_scales", {}).values():
            buf.zero_()
        # Cleared on the legacy default stream; the measurement that follows
        # runs on the calibration stream and must not overtake the clear.
        self._cudart.cudaStreamSynchronize(ctypes.c_void_p(0))

    def _record_infer_graph_if_enabled(self, stream_int: int) -> None:
        """Apply capture hooks and record graphs when graph mode is enabled."""
        if not self.use_cuda_graph:
            return
        from flash_rt.subgraphs.capture import apply_frontend_capture_hooks
        apply_frontend_capture_hooks(self)
        self.pipeline.record_infer_graph(external_stream_int=stream_int)

    def _warn_if_scale_ceiling_exceeded(self, label: str = "pi05_rtx") -> None:
        """Diagnostic warning if any FP8 scale exceeds the sanity ceiling."""
        from flash_rt.core.calibration import check_scale_ceiling
        scales = {
            name: float(buf.download_new((1,), np.float32)[0])
            for name, buf in self.pipeline.fp8_act_scales.items()
        }
        check_scale_ceiling(scales, label=label)

    def _snapshot_precision_spec(self, *, method: str, n: int,
                                  percentile: Optional[float]):
        from flash_rt.core.precision_spec import (
            ModelPrecisionSpec,
            PrecisionSpec,
        )

        if getattr(self.pipeline, "use_int8_decoder", False):
            spec = ModelPrecisionSpec(source="manual")
            for name, scale_t in self._int8_weight_scales.items():
                scale_val = scale_t.detach().cpu().numpy().astype(np.float32, copy=False)
                entry = PrecisionSpec(
                    dtype="int8",
                    granularity="per_tensor",
                    scheme="symmetric",
                    scale_source="manual",
                    scale=scale_val,
                )
                entry.validate()
                spec.weight_specs[name] = entry

            for name, buf in self.pipeline.int8_act_scales.items():
                count = buf.nbytes // np.dtype(np.float32).itemsize
                scale_val = buf.download_new((count,), np.float32)
                entry = PrecisionSpec(
                    dtype="int8",
                    granularity="per_tensor",
                    scheme="symmetric",
                    scale_source="runtime_dynamic",
                    scale=scale_val,
                    calibration_method=method,
                    calibration_samples=n,
                    calibration_percentile=percentile,
                )
                entry.validate()
                spec.decoder_layer_specs[name] = entry
            return spec

        spec = ModelPrecisionSpec(source="calibration")
        for name, buf in self.pipeline.fp8_act_scales.items():
            scale_val = float(buf.download_new((1,), np.float32)[0])
            entry = PrecisionSpec(
                dtype="fp8_e4m3",
                granularity="per_tensor",
                scheme="symmetric",
                scale_source="calibration",
                scale=np.array([scale_val], dtype=np.float32),
                calibration_method=method,
                calibration_samples=n,
                calibration_percentile=percentile,
            )
            entry.validate()
            if name.startswith("vision_"):
                spec.activation_specs[name] = entry
            elif name.startswith("encoder_"):
                spec.encoder_layer_specs[name] = entry
            elif name.startswith("decoder_") or name.startswith("action_"):
                spec.decoder_layer_specs[name] = entry
            else:
                spec.activation_specs[name] = entry
        return spec

    @property
    def precision_spec(self):
        """:class:`ModelPrecisionSpec` captured at calibration time."""
        return getattr(self, "_precision_spec", None)

    @serialized
    def infer(self, observation: dict, debug: bool = False, *,
              noise=None, generator=None, step_noise=None, sde_sigma=None, return_noise: bool = False) -> dict:
        """Run inference on a single observation.

        All GPU work happens on ``self._graph_torch_stream`` — the same
        stream the graph was captured on — so replay + pre/post D2D copies
        are serialized correctly.

        Sampling is reproducible on request: ``noise`` supplies the
        initial diffusion noise ``(chunk_size, 32)`` directly and
        ``generator`` (a CUDA ``torch.Generator``) seeds the internal
        draw; with neither, the draw is unseeded as before. The noise
        actually used is returned under ``"noise"`` only with
        ``return_noise=True``; the same noise,
        prompt and weights give bit-identical actions. When the
        frontend was built with ``denoise_trace=True`` the result also
        carries ``"raw_actions"`` (normalized, ``(chunk, 32)``) and
        ``"denoise_trace"`` (see :meth:`_download_denoise_trace`).

        When the active pipeline is :class:`Pi05CFGBatchedPipeline`
        (RL mode + batched mode both on), this routes through a B=2
        forward that fuses CFG's conditioned and unconditioned branches
        into a single captured graph. The single ``observation`` is
        replicated across both batch slots (cond and uncond use the
        same image / state); the two prompts differ and were already
        uploaded by :meth:`_set_prompt_rl`.
        """
        if self.pipeline is None:
            raise RuntimeError("set_prompt must be called before infer")
        if not self.calibrated and (self.pipeline.use_fp8 or self.pipeline.use_fp8_decoder):
            raise RuntimeError(
                f"Pi0.5 is not calibrated for prompt length {self.current_prompt_len}. "
                "Call calibrate([observation]) after set_prompt() or use "
                "VLAModel.predict() for automatic calibration.")

        if isinstance(self.pipeline, Pi05CFGBatchedPipeline):
            return self._infer_cfg_batched(
                observation, debug=debug, noise=noise, generator=generator,
                return_noise=return_noise)

        t0 = time.perf_counter()

        # Temporal K/V caching: every cache_frames-th frame runs the full
        # pipeline (vision + encoder + decoder); intermediate frames skip
        # vision and encoder and replay only the decoder with fresh noise,
        # reusing the encoder K/V cache from the last full forward.
        use_full = self._use_full_pipeline_for_next_frame()

        with torch.cuda.stream(self._graph_torch_stream):
            stream_int = self._graph_torch_stream.cuda_stream

            # With an explicit initial noise and a schedule, the generator
            # feeds the step noise only.
            init_gen = None if (noise is not None and sde_sigma is not None and step_noise is None) else generator
            self._fill_noise(self._noise_buf, noise, init_gen)
            self._copy_tensor_to_pipeline_buf_stream(
                self._noise_buf, self.pipeline.input_noise_buf, stream_int)
            sde_used = self._fill_sde(step_noise, sde_sigma, generator, stream_int)

            if use_full:
                on_device = self._fill_img_buf(observation)
                self._copy_tensor_to_pipeline_buf_stream(
                    self._img_buf, self.pipeline.input_images_buf, stream_int)
                if on_device:
                    self._order_before_replay(self._graph_torch_stream)
                out_ptr = self.pipeline.forward(stream=stream_int)
            else:
                # Decode-only: skip vision+encoder, reuse cached K/V
                out_ptr = self.pipeline.forward_decode_only(stream=stream_int)

            # D2D download → staging torch tensor
            self._cudart.cudaMemcpyAsync(
                ctypes.c_void_p(self._noise_out.data_ptr()),
                ctypes.c_void_p(out_ptr),
                self._noise_out.numel() * 2, 3, stream_int)
            if self._denoise_trace:
                self._enqueue_denoise_trace_download(stream_int)
            if self._prefix_features:
                self._enqueue_prefix_download(stream_int)

        self._cudart.cudaStreamSynchronize(
            ctypes.c_void_p(self._graph_torch_stream.cuda_stream))

        latency_ms = (time.perf_counter() - t0) * 1000
        self.latency_records.append(latency_ms)

        raw_actions = self._noise_out.float().cpu().numpy()  # (chunk, 32)
        if getattr(self.pipeline, "_mega", None) is not None:
            self.pipeline.check_decoder_run(raw_actions)
        unnorm = unnormalize_actions(raw_actions, self.norm_stats)
        robot_actions = unnorm[:, :LIBERO_ACTION_DIM]

        if debug:
            logger.info("Raw actions[0,:5]: %s", raw_actions[0, :5])
            logger.info("Latency: %.1f ms", latency_ms)

        result = {"actions": robot_actions}
        if return_noise:
            result["noise"] = self._noise_buf.float().cpu().numpy()
        if self._denoise_trace:
            result["raw_actions"] = raw_actions
            result["denoise_trace"] = self._denoise_trace_result()
        if self._prefix_features:
            result["prefix_features"] = self._prefix_features_result()[0]
        if sde_used is not None:
            result["step_noise"], result["sde_sigma"] = sde_used
        return result

    def _use_full_pipeline_for_next_frame(self) -> bool:
        """Advance the frame counter and select full vs decode-only work."""
        self._frame_count += 1
        return (self._cache_frames <= 1 or
                self._frame_count % self._cache_frames == 1)

    def _infer_cfg_batched(self, observation: dict,
                           debug: bool = False, *,
                           noise=None, generator=None, return_noise: bool = False) -> dict:
        """Batched CFG inference: single obs replicated across cond + uncond slots."""
        t0 = time.perf_counter()

        with torch.cuda.stream(self._graph_torch_stream):
            stream_int = self._graph_torch_stream.cuda_stream

            # Replicate the single observation into both batch slots.
            stacked = self._stack_images(observation)
            for b in range(self._batch_size):
                self._img_buf_b2[b].copy_(stacked)
            # Each denoising step starts from independent noise in each
            # slot; cond slot is the one CFG reads / updates. Sampling
            # once and copying into both slots ensures the uncond slot
            # starts at the same noise the cond does, which matches
            # the paper-faithful CFG contract.
            self._fill_noise(self._noise_buf, noise, generator)
            for b in range(self._batch_size):
                self._noise_buf_b2[b].copy_(self._noise_buf)

            self._copy_tensor_to_pipeline_buf_stream(
                self._img_buf_b2, self.pipeline.input_images_buf_b2, stream_int)
            self._copy_tensor_to_pipeline_buf_stream(
                self._noise_buf_b2, self.pipeline.input_noise_buf_b2, stream_int)

            # Graph replay returns the cond slot's noise pointer.
            out_ptr = self.pipeline.forward(stream=stream_int)

            # D2D download of just the cond slot (chunk * ACTION_DIM bf16)
            self._cudart.cudaMemcpyAsync(
                ctypes.c_void_p(self._noise_out.data_ptr()),
                ctypes.c_void_p(out_ptr),
                self._noise_out.numel() * 2, 3, stream_int)

        self._cudart.cudaStreamSynchronize(
            ctypes.c_void_p(self._graph_torch_stream.cuda_stream))

        latency_ms = (time.perf_counter() - t0) * 1000
        self.latency_records.append(latency_ms)

        raw_actions = self._noise_out.float().cpu().numpy()
        unnorm = unnormalize_actions(raw_actions, self.norm_stats)
        robot_actions = unnorm[:, :LIBERO_ACTION_DIM]

        if debug:
            logger.info(
                "CFG batched raw actions[0,:5]: %s", raw_actions[0, :5])
            logger.info("CFG batched latency: %.1f ms", latency_ms)

        result = {"actions": robot_actions}
        if return_noise:
            result["noise"] = self._noise_buf.float().cpu().numpy()
        return result

    # -----------------------------------------------------------------
    # Batched (B=N) inference path — _b2 names are historical, not a width limit
    # -----------------------------------------------------------------

    @serialized
    def set_batched_mode(self, *, enable: bool = True,
                         batch_size: int = PI05_BATCH_SIZE) -> None:
        """Enable / disable B=N batching (N >= 1, default 2; opt-in).

        Once enabled, the next :meth:`set_prompt_batch` call builds a
        :class:`Pi05BatchedPipeline` (with a
        :class:`RtxFlashAttnBatchedBackendPi05` attention backend) and
        :meth:`infer_batch` becomes available. The single-sample
        :meth:`infer` API path remains untouched.

        Disabling rebuilds the standard single-sample pipeline on the
        next :meth:`set_prompt`.
        """
        if enable and getattr(self, "_encoder_smoothquant_scales", None):
            raise NotImplementedError("Pi0.5 SmoothQuant supports single-sample inference only")
        if not enable:
            if isinstance(self.pipeline, Pi05BatchedPipeline):
                self.pipeline = None
                self.current_prompt_len = 0
                self.graph_recorded = False
                self.calibrated = False
                self._batched_active = False
            return
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self._batch_size = int(batch_size)
        # Switch to a batched-capable attention backend of the requested
        # width if not already installed.
        if (not isinstance(self.attn_backend, RtxFlashAttnBatchedBackendPi05)
                or self.attn_backend.batch_size != self._batch_size):
            enc_seq_max = self.num_views * 256 + self.max_prompt_len
            self.attn_backend = RtxFlashAttnBatchedBackendPi05(
                num_views=self.num_views,
                encoder_seq_max=enc_seq_max,
                chunk_size=self.chunk_size,
                num_encoder_layers=ENC_L,
                batch_size=self._batch_size)
            self.pipeline = None
            self.current_prompt_len = 0
            self.graph_recorded = False
            self.calibrated = False
            # Replacing the backend orphans any single-sample pipelines that were
            # bound to the old one; drop the caches so they are rebuilt on the
            # new backend (mirrors _ensure_prompt_capacity()).
            self._prompt_pipeline_cache.clear()
            self._fixed_pipeline = None
        self._batched_active = True
        # Force pipeline rebuild so set_prompt_batch picks the batched class.
        if not isinstance(self.pipeline, Pi05BatchedPipeline):
            self.pipeline = None
            self.current_prompt_len = 0
            self.graph_recorded = False
            self.calibrated = False
        # Pre-allocate batched input/output staging tensors.
        self._img_buf_b2 = torch.empty(
            self._batch_size, self.num_views, IMG_HW, IMG_HW, 3,
            dtype=bf16, device="cuda")
        self._noise_buf_b2 = torch.empty(
            self._batch_size, self.chunk_size, ACTION_DIM,
            dtype=bf16, device="cuda")
        self._noise_out_b2 = torch.empty(
            self._batch_size, self.chunk_size, ACTION_DIM,
            dtype=bf16, device="cuda")
        logger.info(
            "Pi05TorchFrontendRtx: batched mode enabled (B=%d)",
            self._batch_size)

    # Per-width state of a batched pipeline (everything set_batched_mode,
    # set_prompt_batch and calibrate_batch touch); the weights are shared.
    _BATCH_CTX_ATTRS = (
        "attn_backend", "pipeline", "current_prompt_len", "graph_recorded",
        "calibrated", "_batched_active", "_batch_size", "_img_buf_b2",
        "_noise_buf_b2", "_noise_out_b2", "_batch_prompt_texts", "_batch_prompt_lens",
        "_last_prompt_call", "_graph_torch_stream", "_sde_eps_stage")

    @property
    def batch_sizes(self) -> tuple:
        """Widths that have a batched pipeline: the active one and the parked ones."""
        out = set(getattr(self, "_batch_ctx", {}).keys())
        if getattr(self, "_batched_active", False):
            out.add(int(self._batch_size))
        return tuple(sorted(out))

    @serialized
    def select_batch_size(self, batch_size: int) -> None:
        """Make the batched pipeline of width ``batch_size`` the active one.

        Several batched pipelines can live in one frontend. They share every
        weight buffer (BF16, FP8 and NVFP4 copies, decoder styles); each has
        its own attention backend, staging tensors, prompts, FP8 activation
        scales and captured graph. The first call for a new width parks the
        current one and enables batched mode for the new width, after which
        :meth:`set_prompt_batch` and :meth:`calibrate_batch` build it as
        usual; later calls swap the active width in O(1). A fleet server
        runs the smallest width that fits the pending requests instead of
        padding every call to the largest.

        Weights reloaded while a width was parked are already in place when
        it comes back (the buffers are shared and :meth:`reload_weights`
        refreshes every live pipeline's styles); its prompts are re-embedded
        from the new embedding table on the swap.
        """
        bs = int(batch_size)
        if bs < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        active = getattr(self, "_batched_active", False)
        cur = int(self._batch_size) if active else None
        if cur == bs:
            return
        ctxs = self.__dict__.setdefault("_batch_ctx", {})
        if cur is not None:
            saved = {a: getattr(self, a, None) for a in self._BATCH_CTX_ATTRS}
            saved["_weight_version"] = self.weight_version
            ctxs[cur] = saved
        if bs in ctxs:
            saved = ctxs.pop(bs)
            version = saved.pop("_weight_version")
            for a, v in saved.items():
                setattr(self, a, v)
            call = self._last_prompt_call
            if version != self.weight_version and call is not None and call[0] == "batch":
                self._batch_prompt_texts = None
                self.set_prompt_batch(list(call[1]))
            return
        # New width: a fresh backend, staging tensors and (on the next
        # set_prompt_batch) pipeline. Parked widths keep theirs.
        self.attn_backend = None
        self.pipeline = None
        self._last_prompt_call = None
        self._batch_prompt_texts = None
        self._batched_active = False
        self.set_batched_mode(enable=True, batch_size=bs)

    @serialized
    def set_prompt_batch(self, prompts: list) -> None:
        """Set per-sample prompts for the batched pipeline.

        Args:
            prompts: list of length B (the configured batch_size). Each entry is a
                task description string. Prompts are individually
                tokenised, then padded to a common length so the
                encoder sees a fixed-shape buffer.
        """
        if not getattr(self, "_batched_active", False):
            raise RuntimeError(
                "set_batched_mode(enable=True) must be called before "
                "set_prompt_batch")
        if len(prompts) != self._batch_size:
            raise ValueError(
                f"set_prompt_batch expects {self._batch_size} prompts, "
                f"got {len(prompts)}")
        self._last_prompt_call = ("batch", tuple(prompts))
        entries = [self._embed_prompt_cached(p, MAX_PROMPT_LEN_DEFAULT)
                   for p in prompts]
        prompt_lens = [e[1] for e in entries]
        target_len = max(prompt_lens)
        self._batch_prompt_lens = tuple(prompt_lens)

        # Pad each embed to target_len (BF16 zeros are valid pad tokens).
        padded_np_list = []
        for (_, plen, arr) in entries:
            if plen < target_len:
                pad = np.zeros(
                    (target_len - plen, arr.shape[1]), dtype=arr.dtype)
                arr = np.ascontiguousarray(np.concatenate([arr, pad], axis=0))
            padded_np_list.append(arr)

        rebuild = (
            self.pipeline is None
            or not isinstance(self.pipeline, Pi05BatchedPipeline)
            or target_len != self.current_prompt_len)

        if rebuild:
            logger.info(
                "Building Pi05BatchedPipeline (B=%d) for prompt_len=%d...",
                self._batch_size, target_len)
            self.current_prompt_len = target_len
            self.graph_recorded = False
            self.calibrated = False
            pipeline_weights = self._build_pipeline_weights()
            self.pipeline = Pi05BatchedPipeline(
                gemm=self.gemm, fvk=self.fvk, attn_backend=self.attn_backend,
                weights=pipeline_weights,
                num_views=self.num_views,
                max_prompt_len=target_len,
                chunk_size=self.chunk_size,
                denoise_trace=self._denoise_trace,
                prefix_export=self._prefix_features,
                sde=self._sde,
                **self._pipeline_precision_kwargs())
        # Only the slots whose prompt changed are uploaded again (same
        # padded length, so the device rows are the same size); a fleet
        # whose tasks rotate at episode boundaries pays for the slots
        # that actually changed.
        prev = None if rebuild else getattr(self, "_batch_prompt_texts", None)
        if prev is None or len(prev) != len(prompts):
            slots = list(range(self._batch_size))
        else:
            slots = [b for b in range(self._batch_size) if prev[b] != prompts[b]]
        if rebuild or 0 in slots:
            # B=1 pipeline path is what calibrate_fp8 uses for FP8 scale collection.
            self.pipeline.set_language_embeds(padded_np_list[0])
        self.pipeline.set_language_embeds_batch(padded_np_list, slots=slots)
        self._batch_prompt_texts = tuple(prompts)
        self._frame_count = 0
        logger.info(
            "Set batch prompt (B=%d, padded_len=%d): %s",
            self._batch_size, target_len,
            [p[:30] + ("…" if len(p) > 30 else "") for p in prompts])

    @serialized
    def calibrate_batch(self, sample_observations) -> None:
        """Calibrate FP8 scales for the batched pipeline.

        Uses the parent B=1 calibration pass (per-tensor scales are
        sample-invariant) on the first observation; the batched B=N
        forward then reuses those scales.
        """
        if not isinstance(self.pipeline, Pi05BatchedPipeline):
            raise RuntimeError(
                "calibrate_batch requires set_prompt_batch to have built a "
                "Pi05BatchedPipeline first")
        if isinstance(sample_observations, dict):
            sample_observations = [sample_observations]
        sample = sample_observations[0]

        # Mirror calibrate(): write inputs into the parent B=1 buffers,
        # call parent's calibrate_fp8 + autotune + record graph.
        self._graph_torch_stream = torch.cuda.Stream()
        with torch.cuda.stream(self._graph_torch_stream):
            stream_int = self._graph_torch_stream.cuda_stream
            images = self._stack_images(sample)
            noise = torch.randn(self.chunk_size, ACTION_DIM,
                                dtype=bf16, device="cuda")
            self._copy_tensor_to_pipeline_buf_stream(
                images, self.pipeline.input_images_buf, stream_int)
            self._copy_tensor_to_pipeline_buf_stream(
                noise, self.pipeline.input_noise_buf, stream_int)
            # calibrate_fp8 runs the parent forward on stream 0. Its inputs
            # must be complete before crossing from this non-default stream.
            self._cudart.cudaStreamSynchronize(ctypes.c_void_p(stream_int))
            self.pipeline.calibrate_fp8()
            self.pipeline.autotune_gemms()
            self._record_infer_graph_if_enabled(stream_int)
        self.calibrated = True
        self.graph_recorded = self.use_cuda_graph

    @serialized
    def infer_batch(self, observations: list, *,
                    noise=None, generator=None, step_noise=None, sde_sigma=None, return_noise: bool = False) -> list:
        """Run B=N inference on N independent observations.

        Args:
            observations: list of length B (the configured batch_size) of obs dicts
                matching :meth:`infer`'s contract (``image``,
                ``wrist_image`` if ``num_views >= 2``, ``state``).
            noise: optional initial noise ``(B, chunk_size, 32)``; one
                slot per observation. ``generator`` seeds the internal
                draw instead. See :meth:`infer`.

        Returns:
            List of length B; each entry is ``{"actions": (action_horizon,
            action_dim), "noise": (chunk_size, 32)}`` plus
            ``"raw_actions"`` and ``"denoise_trace"`` when the frontend
            was built with ``denoise_trace=True``.
        """
        if not isinstance(self.pipeline, Pi05BatchedPipeline):
            raise RuntimeError("set_batched_mode + set_prompt_batch required")
        if len(observations) != self._batch_size:
            raise ValueError(
                f"infer_batch expects {self._batch_size} observations, "
                f"got {len(observations)}")
        t0 = time.perf_counter()

        with torch.cuda.stream(self._graph_torch_stream):
            # Stage per-sample inputs into B=N tensors (_b2 is a legacy suffix).
            for b, obs in enumerate(observations):
                self._img_buf_b2[b].copy_(self._stack_images(obs))
            init_gen = None if (noise is not None and sde_sigma is not None and step_noise is None) else generator
            self._fill_noise(self._noise_buf_b2, noise, init_gen)
            sde_used = self._fill_sde(step_noise, sde_sigma, generator,
                                      self._graph_torch_stream.cuda_stream, batched=True)
            stream_int = self._graph_torch_stream.cuda_stream
            self._copy_tensor_to_pipeline_buf_stream(
                self._img_buf_b2, self.pipeline.input_images_buf_b2, stream_int)
            self._copy_tensor_to_pipeline_buf_stream(
                self._noise_buf_b2, self.pipeline.input_noise_buf_b2, stream_int)

            out_ptr = self.pipeline.forward(stream=stream_int)

            self._cudart.cudaMemcpyAsync(
                ctypes.c_void_p(self._noise_out_b2.data_ptr()),
                ctypes.c_void_p(out_ptr),
                self._noise_out_b2.numel() * 2, 3, stream_int)
            if self._denoise_trace:
                self._enqueue_denoise_trace_download(stream_int, batched=True)
            if self._prefix_features:
                self._enqueue_prefix_download(stream_int, batched=True)

        self._cudart.cudaStreamSynchronize(
            ctypes.c_void_p(self._graph_torch_stream.cuda_stream))

        latency_ms = (time.perf_counter() - t0) * 1000
        self.latency_records.append(latency_ms)

        trace = self._denoise_trace_result(batched=True) if self._denoise_trace else None
        prefix = self._prefix_features_result(batched=True) if self._prefix_features else None
        results = []
        for b in range(self._batch_size):
            raw = self._noise_out_b2[b].float().cpu().numpy()
            unnorm = unnormalize_actions(raw, self.norm_stats)
            entry = {"actions": unnorm[:, :LIBERO_ACTION_DIM]}
            if return_noise:
                entry["noise"] = self._noise_buf_b2[b].float().cpu().numpy()
            if prefix is not None:
                entry["prefix_features"] = prefix[b]
            if trace is not None:
                entry["raw_actions"] = raw
                entry["denoise_trace"] = {
                    "x": trace["x"][:, b], "delta": trace["delta"][:, b],
                    "timesteps": trace["timesteps"]}
            if sde_used is not None:
                entry["step_noise"] = sde_used[0][:, b]
                entry["sde_sigma"] = sde_used[1]
            results.append(entry)
        return results

    def get_latency_stats(self) -> dict:
        if not self.latency_records:
            return {}
        lat = np.array(self.latency_records)
        return {
            "count": len(lat),
            "mean_ms": float(np.mean(lat)),
            "std_ms": float(np.std(lat)),
            "min_ms": float(np.min(lat)),
            "max_ms": float(np.max(lat)),
            "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)),
            "hz": float(1000 / np.mean(lat)),
        }

    # -----------------------------------------------------------------
    # Internals
    # -----------------------------------------------------------------

    def _stack_images(self, observation: dict) -> torch.Tensor:
        """Stack and normalize observation images into a new bf16 tensor."""
        if "images" in observation:
            img_list = observation["images"]
        else:
            img_list = [observation["image"], observation["wrist_image"]]
            if self.num_views >= 3 and "wrist_image_right" in observation:
                img_list.append(observation["wrist_image_right"])
        tensors = []
        for im in img_list[:self.num_views]:
            tensors.append(
                torch.from_numpy(im.astype(np.float32) / 127.5 - 1.0).to("cuda", bf16))
        return torch.stack(tensors)

    def _fill_img_buf(self, observation: dict) -> bool:
        """Fill ``self._img_buf`` in place without allocating new tensors.

        ``num_views`` ``uint8`` frames of ``(224, 224, 3)`` are normalized on
        the device, enqueued on the current stream without a host
        synchronization (:class:`_Uint8FrameStaging`, allocated on first
        use); returns ``True`` then. Other inputs are normalized on the host
        and uploaded synchronously as before; returns ``False``.
        """
        if "images" in observation:
            img_list = observation["images"]
        else:
            img_list = [observation["image"], observation["wrist_image"]]
            if self.num_views >= 3 and "wrist_image_right" in observation:
                img_list.append(observation["wrist_image_right"])
        frames = img_list[:self.num_views]
        if len(frames) == self.num_views and all(
                isinstance(im, np.ndarray) and im.dtype == np.uint8
                and im.shape == (IMG_HW, IMG_HW, 3) for im in frames):
            staging = getattr(self, "_uint8_staging", None)
            if staging is None:
                staging = self._uint8_staging = _Uint8FrameStaging(self._img_buf.shape)
            staging.stage(frames, self._img_buf)
            return True
        for v, im in enumerate(frames):
            self._img_buf[v].copy_(_host_image_bf16(im))
        return False

    def _order_before_replay(self, stream: torch.cuda.Stream) -> None:
        """Make the active pipeline's graph replay wait for ``stream``'s work.

        A captured graph replays on its capture stream, and each
        ``calibrate()`` creates a new stream, so with one pipeline per prompt
        length the active pipeline need not replay on ``stream``. The host
        path's blocking upload drains ``stream`` (noise included) before the
        replay is launched; frames staged on the device leave that work
        queued, so the replay waits for it on this event instead.
        """
        replay = getattr(self.pipeline, "_graph_stream", None)
        if getattr(self.pipeline, "_graph", None) is None or replay is None:
            return  # forward() runs on ``stream`` itself
        handle = getattr(replay, "value", replay) or 0
        if handle == stream.cuda_stream:
            return
        ready = self._uint8_staging.ready
        ready.record(stream)
        torch.cuda.ExternalStream(handle).wait_event(ready)

    def _copy_tensor_to_pipeline_buf(self, src: torch.Tensor, dst_buf) -> None:
        """D2D cudaMemcpyAsync from a torch tensor into a CudaBuffer slot.

        Uses the current torch stream so downstream ops see the copy.
        """
        stream_int = torch.cuda.current_stream().cuda_stream
        self._copy_tensor_to_pipeline_buf_stream(src, dst_buf, stream_int)

    # ── Reproducible sampling + denoise trace ────────────────────────

    def _fill_noise(self, buf: torch.Tensor, noise, generator) -> None:
        """Fill the staging noise tensor without a host copy or synchronization.

        ``noise`` (tensor or array shaped like ``buf``) is copied in;
        otherwise ``buf`` is drawn from ``generator`` when given, else
        from the default CUDA generator. Host export is opt-in at the
        inference boundary, after the forward stream has completed.
        """
        if noise is not None:
            if generator is not None:
                raise ValueError("pass either noise or generator, not both")
            src = torch.as_tensor(noise)
            if tuple(src.shape) != tuple(buf.shape):
                raise ValueError(
                    f"noise must have shape {tuple(buf.shape)}, got {tuple(src.shape)}")
            buf.copy_(src.to(device=buf.device, dtype=buf.dtype))
        elif generator is not None:
            buf.normal_(generator=generator)
        else:
            buf.normal_()

    def _fill_sde(self, step_noise, sde_sigma, generator, stream_int: int,
                  batched: bool = False):
        """Upload the stochastic sampler's per-step sigma and noise.

        ``sde_sigma`` is a sequence of ``num_steps`` non-negative floats
        (the std of the Gaussian added after step ``s``: ``x[s+1] = x[s] +
        delta[s] + sigma[s] * eps[s]``); ``step_noise`` is
        ``(num_steps, chunk, 32)`` (``(num_steps, B, chunk, 32)`` batched),
        else drawn from ``generator`` or the default CUDA generator. Returns
        ``(step_noise_f32, sigma_list)`` when a sigma was given (what a
        caller passes back to reproduce the sample), ``None`` otherwise;
        without a sigma the sigma buffer is zeroed and the sampler is the
        ODE one bit for bit.
        """
        if sde_sigma is None and step_noise is None:
            if self._sde:
                self._sde_sigma_dev().zero_()
                self._copy_tensor_to_pipeline_buf_stream(
                    self._sde_sigma_dev(), self.pipeline.sde_sigma_buf, stream_int)
            return None
        if not self._sde:
            raise ValueError("step_noise / sde_sigma need a frontend built with sde=True")
        if sde_sigma is None:
            raise ValueError("step_noise needs sde_sigma")
        sigma = np.asarray(sde_sigma, dtype=np.float32).reshape(-1)
        if (sigma.shape[0] != self._num_steps or not np.isfinite(sigma).all()
                or (sigma < 0).any()):
            raise ValueError(f"sde_sigma must hold {self._num_steps} finite non-negative values")
        self._sde_sigma_dev().copy_(torch.from_numpy(sigma))
        self._copy_tensor_to_pipeline_buf_stream(
            self._sde_sigma_dev(), self.pipeline.sde_sigma_buf, stream_int)
        shape = ((self._num_steps, self._batch_size, self.chunk_size, ACTION_DIM) if batched
                 else (self._num_steps, self.chunk_size, ACTION_DIM))
        buf = getattr(self, "_sde_eps_stage", None)
        if buf is None or tuple(buf.shape) != shape:
            buf = self._sde_eps_stage = torch.empty(shape, dtype=bf16, device="cuda")
        self._fill_noise(buf, step_noise, generator)
        eps_used = buf.float().cpu().numpy()
        dst = self.pipeline.sde_eps_buf_b2 if batched else self.pipeline.sde_eps_buf
        self._copy_tensor_to_pipeline_buf_stream(buf, dst, stream_int)
        return eps_used, [float(v) for v in sigma]

    def _sde_sigma_dev(self) -> torch.Tensor:
        t = getattr(self, "_sde_sigma_stage", None)
        if t is None or t.numel() != self._num_steps:
            t = self._sde_sigma_stage = torch.zeros(self._num_steps, dtype=torch.float32, device="cuda")
        return t

    def denoise_timesteps(self) -> list:
        """Flow-matching time of each denoising step (``1, 1-dt, ..., dt``)."""
        dt = -1.0 / self._num_steps
        return [1.0 + k * dt for k in range(self._num_steps)]

    def _enqueue_denoise_trace_download(self, stream_int: int,
                                        batched: bool = False) -> None:
        """Queue D2D copies of the pipeline trace buffers into staging tensors."""
        if batched:
            x_buf = self.pipeline.denoise_trace_x_buf_b2
            d_buf = self.pipeline.denoise_trace_delta_buf_b2
            need = (self._num_steps, self._batch_size, self.chunk_size, ACTION_DIM)
        else:
            x_buf = self.pipeline.denoise_trace_x_buf
            d_buf = self.pipeline.denoise_trace_delta_buf
            need = (self._num_steps, self.chunk_size, ACTION_DIM)
        if tuple(self._trace_x_out.shape) != need:
            self._trace_x_out = torch.empty(need, dtype=bf16, device="cuda")
            self._trace_delta_out = torch.empty_like(self._trace_x_out)
        for dst, src in ((self._trace_x_out, x_buf), (self._trace_delta_out, d_buf)):
            nbytes = dst.numel() * dst.element_size()
            assert nbytes == src.nbytes, f"trace size mismatch: {nbytes} vs {src.nbytes}"
            self._cudart.cudaMemcpyAsync(
                ctypes.c_void_p(dst.data_ptr()), src.ptr, nbytes, 3, stream_int)

    def _denoise_trace_result(self, batched: bool = False) -> dict:
        """Host copy of the last trace. Call after the stream is synchronized.

        ``x[s]`` is the denoising state entering step ``s`` (``x[0]`` is
        the initial noise) and ``delta[s]`` the increment the step adds,
        so ``x[s+1] == x[s] + delta[s]`` and the final raw actions are
        ``x[-1] + delta[-1]``. For the linear flow-matching schedule
        ``delta[s] == -v[s] / num_steps``. Shapes are
        ``(num_steps, chunk, 32)`` (``(num_steps, B, chunk, 32)`` when
        batched), float32 on the host; ``timesteps`` lists the flow time
        of each step.
        """
        return {
            "x": self._trace_x_out.float().cpu().numpy(),
            "delta": self._trace_delta_out.float().cpu().numpy(),
            "timesteps": self.denoise_timesteps(),
        }

    def _enqueue_prefix_download(self, stream_int: int, batched: bool = False) -> None:
        """Queue a D2D copy of the exported prefix hidden state into staging."""
        buf = self.pipeline.prefix_hidden_buf_b2 if batched else self.pipeline.prefix_hidden_buf
        rows = buf.nbytes // (ENC_D * 2)
        if getattr(self, "_prefix_out", None) is None or self._prefix_out.numel() != rows * ENC_D:
            self._prefix_out = torch.empty(rows, ENC_D, dtype=bf16, device="cuda")
        self._cudart.cudaMemcpyAsync(
            ctypes.c_void_p(self._prefix_out.data_ptr()), buf.ptr, buf.nbytes, 3, stream_int)

    def _prefix_features_result(self, batched: bool = False) -> np.ndarray:
        """Mean of the exported hidden state over the valid tokens, ``(B, ENC_D)`` float32.

        Valid tokens are the pooled vision tokens followed by the prompt
        tokens; padded prompt positions are excluded. Call after the
        stream is synchronized.
        """
        es = int(self.pipeline.encoder_seq_len)
        if batched:
            n_slots = self._batch_size
            prompt_lens = self._batch_prompt_lens
        else:
            n_slots = 1
            prompt_lens = (int(self._last_prompt_len),)
        hidden = self._prefix_out.view(n_slots, es, ENC_D)
        pooled = [hidden[b, :int(self.pipeline.vision_seq_enc) + plen].float().mean(dim=0)
                  for b, plen in enumerate(prompt_lens)]
        return torch.stack(pooled).cpu().numpy()

    def _copy_tensor_to_pipeline_buf_stream(
            self, src: torch.Tensor, dst_buf, stream_int: int) -> None:
        """D2D cudaMemcpyAsync on a specific stream."""
        nbytes = src.numel() * src.element_size()
        assert nbytes == dst_buf.nbytes, \
            f"size mismatch: src {nbytes} vs dst {dst_buf.nbytes}"
        self._cudart.cudaMemcpyAsync(
            dst_buf.ptr, ctypes.c_void_p(src.data_ptr()), nbytes, 3, stream_int)
