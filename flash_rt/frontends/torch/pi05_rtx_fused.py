"""FlashRT -- Pi0.5 torch frontend on the fused BF16 lowerings, the base of
the target bindings that run them (SM90: H100; SM80: A100 / A800).

A binding, not a second model: the semantic pipeline, checkpoint loading,
calibration entry points and graph capture are those of
:class:`~flash_rt.frontends.torch.pi05_rtx.Pi05TorchFrontendRtx`. A target
subclass names its hardware tag and display name (``HARDWARE``,
``TARGET_NAME``); this class fixes what such a target runs and refuses what
it does not. BF16 is the tier validated on these targets, so it is bound by
construction and every request for another tier or kernel family is refused
before a weight is read. See ``docs/pi05_sm90.md`` and ``docs/pi05_sm80.md``.
"""

from __future__ import annotations

import math
import os
import pathlib
import time
from typing import Mapping, Optional, Union

import numpy as np
import torch

from flash_rt.frontends.torch.pi05_rtx import (
    _interleave_qk,
    _precompute_decoder_styles,
    _StateReader,
    CHUNK_SIZE,
    IMG_HW,
    MAX_PROMPT_LEN_DEFAULT,
    NUM_STEPS_DEFAULT,
    Pi05TorchFrontendRtx,
)
from flash_rt.core.utils.actions import LIBERO_ACTION_DIM, unnormalize_actions
from flash_rt.models.pi05._lifecycle import reload_guard, serialized
from flash_rt.models.pi05.pipeline_rtx import ACTION_DIM, DEC_D, DEC_L, VIS_NH, VIS_SEQ_PER_VIEW
from flash_rt.models.pi05.pipeline_rtx_fused import Pi05PipelineFused

# The arithmetic a binding instance computes: "deploy" (the default) or
# "train_isomorphic", the definitions a trainer can compute
# (flash_rt/models/pi05/pipeline_rtx_fused.py).
ARITHMETIC_MODES = Pi05PipelineFused.ARITHMETIC_MODES

# Jetson Orin (SM87) switches of the shared frontend and pipeline: the INT8
# tier and the visual fusion that requires it. "1" turns each on; the
# kernels behind them are not built for sm_90.
_ORIN_SWITCHES = (
    "FVK_PI05_RTX_FORCE_INT8",
    "FVK_PI05_RTX_INT8_ENCODER_ONLY",
    "FVK_PI05_RTX_INT8_VISION",
    "FLASHRT_PI05_STRICT_VISUAL",
)

# Attention sites the RTX backend serves from the vendored FlashAttention-2
# module unless FVK_RTX_FA2 / FVK_RTX_FA2_SITES move them to the external
# flash-attn package.
_FA2_SITES = frozenset(("siglip", "encoder", "decoder"))


def flow_timesteps_f32(steps: int) -> np.ndarray:
    """The deterministic sampler's times, ``(steps,)`` FP32: ``t`` from 1 in
    FP32 steps of ``dt = -1 / steps``."""
    out = np.empty(steps, dtype=np.float32)
    dt = np.float32(-1.0) / np.float32(steps)
    t = np.float32(1.0)
    for step in range(steps):
        out[step] = t
        t = np.float32(t + dt)
    return out


def time_embedding_f32(steps: int, dim: int = DEC_D, times: Optional[np.ndarray] = None) -> np.ndarray:
    """The sinusoidal time embedding of every denoising step, ``(steps, dim)``
    FP32: sin | cos of ``2 pi t / period`` with periods from 4e-3 to 4,
    evaluated in float64 and rounded once to FP32; ``t`` is ``times[step]``
    (FP32 values), by default the deterministic sampler's
    (:func:`flow_timesteps_f32`)."""
    half = dim // 2
    times = flow_timesteps_f32(steps) if times is None else np.asarray(times, dtype=np.float32).reshape(-1)
    if times.shape != (steps,):
        raise ValueError(f"times must hold {steps} values, got shape {times.shape}")
    out = np.empty((steps, dim), dtype=np.float32)
    for step in range(steps):
        t = float(times[step])
        for j in range(half):
            period = 4e-3 * math.pow(4.0 / 4e-3, j / (half - 1))
            argument = 1.0 / period * 2.0 * math.pi * t
            out[step, j] = math.sin(argument)
            out[step, half + j] = math.cos(argument)
    return out


def check_fused_options(*,
                        target: str,
                        target_name: str,
                        binding: str,
                        use_fp8: bool = False,
                       hardware: Optional[str] = None,
                       prefix_precision: Optional[str] = None,
                       decoder_precision: Optional[str] = None,
                       decoder_kernel: Optional[str] = None,
                       arithmetic: str = "deploy",
                       environ: Optional[Mapping[str, str]] = None) -> None:
    """Refuse every option that selects another tier or kernel family.

    Raises ``ValueError`` naming the option and what to do instead. An
    argument left at ``None`` falls back to the environment variable the
    shared frontend reads for it, so both spellings are refused alike.
    Reads no checkpoint and touches no GPU state; the frontend calls it
    first.
    """
    env = os.environ if environ is None else environ
    if arithmetic not in ARITHMETIC_MODES:
        raise ValueError(
            f"arithmetic must be one of {ARITHMETIC_MODES}, got {arithmetic!r}")
    if arithmetic == "train_isomorphic":
        kernel = (decoder_kernel or env.get("FLASHRT_PI05_DECODER_KERNEL") or "auto").lower()
        if kernel == "cublaslt":
            raise ValueError(
                "arithmetic='train_isomorphic' runs the fused BF16 passes; "
                "decoder_kernel='cublaslt' (or FLASHRT_PI05_DECODER_KERNEL) selects the "
                "shared kernels. Leave it unset.")
        if env.get(Pi05PipelineFused.GEMM_TIMING_ENV, "0") == "1":
            raise ValueError(
                f"{Pi05PipelineFused.GEMM_TIMING_ENV}=1 picks GEMM algorithms by timing; "
                "arithmetic='train_isomorphic' keeps the library's algorithms. Unset it.")
    if hardware not in (None, target):
        raise ValueError(
            f"{binding} is the {target!r} binding; got "
            f"hardware={hardware!r}")
    if use_fp8:
        raise ValueError(
            f"Pi0.5 on {target_name} runs the BF16 pipeline only; FP8 is not "
            "validated on this target. Pass use_fp8=False.")

    def requested(name, value, env_name):
        if value is not None:
            return f"{name}={value!r}", value.lower()
        value = env.get(env_name)
        return f"{env_name}={value!r}", None if value is None else value.lower()

    for name, value, env_name in (
            ("prefix_precision", prefix_precision, "FLASHRT_PI05_PREFIX_PRECISION"),
            ("decoder_precision", decoder_precision, "FLASHRT_PI05_DECODER_PRECISION")):
        # "fp8" is the shared frontend's default for these and has no
        # effect on the BF16 pipeline; any other value but "nvfp4" is left
        # to the shared frontend's own validation, which also precedes the
        # checkpoint.
        spelled, tier = requested(name, value, env_name)
        if tier == "nvfp4":
            raise ValueError(
                f"{spelled} is not available on {target_name}: the NVFP4 "
                "tiers are Blackwell (SM120) kernels. Leave it unset.")
    spelled, kernel = requested(
        "decoder_kernel", decoder_kernel, "FLASHRT_PI05_DECODER_KERNEL")
    if kernel == "skinny":
        raise ValueError(
            f"{spelled} is not available on {target_name}: the skinny decoder "
            "family is an sm_120a kernel build. Leave it unset (library "
            "BF16 GEMMs).")
    for name in _ORIN_SWITCHES:
        if env.get(name, "0") == "1":
            raise ValueError(
                f"{name}='1' selects the Jetson Orin (SM87) INT8 tier, which "
                f"is not available on {target_name}. Unset it: this target "
                "runs the BF16 pipeline only.")
    fa2, sites = env.get("FVK_RTX_FA2"), env.get("FVK_RTX_FA2_SITES")
    if fa2 not in (None, "1"):
        raise ValueError(
            f"FVK_RTX_FA2={fa2!r} moves attention to the external flash-attn "
            f"package, which is not validated on {target_name}. Unset it.")
    if sites is not None and frozenset(
            site.strip() for site in sites.split(",")) != _FA2_SITES:
        raise ValueError(
            f"FVK_RTX_FA2_SITES={sites!r} moves attention sites to the "
            f"external flash-attn package, which is not validated on {target_name}. "
            "Unset it.")


def decoder_passes_selected(decoder_kernel: Optional[str], *, kernels=None,
                            environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether the action expert runs on the fused BF16 passes.

    ``decoder_kernel="cublaslt"`` (or ``FLASHRT_PI05_DECODER_KERNEL``) keeps
    the shared BF16 kernels; otherwise the passes are taken when the build
    has them (``-DFLASHRT_ENABLE_PI05_FUSED_BF16=ON``). ``kernels`` is the
    extension module, imported here when not given.
    """
    env = os.environ if environ is None else environ
    mode = (decoder_kernel or env.get("FLASHRT_PI05_DECODER_KERNEL") or "auto").lower()
    if mode == "cublaslt":
        return False
    if kernels is None:
        try:
            from flash_rt import flash_rt_kernels as kernels
        except ImportError:
            return False   # the shared frontend reports the missing build
    return all(hasattr(kernels, name) for name in Pi05PipelineFused.DECODER_KERNELS)


def frame_value_table(arithmetic: str = "deploy") -> torch.Tensor:
    """The BF16 value of every ``uint8`` pixel, 256 entries, on the CPU.

    ``deploy``: as the shared frontend's host staging computes it
    (``float32(pixel) / 127.5 - 1.0`` in NumPy, cast to BF16 by PyTorch on
    the host). ``train_isomorphic``: as FlashRT-Train maps a pixel
    (``frt_images_to_model``, the training host's ``pixel / 255 * 2 - 1`` on
    the device: FP32 ``(pixel * float32(1 / 255)) * 2 - 1``, each operation
    rounded, then rounded to BF16)."""
    pixels = np.arange(256, dtype=np.uint8).astype(np.float32)
    if arithmetic == "train_isomorphic":
        reciprocal = np.float32(1.0) / np.float32(255.0)
        values = (pixels * reciprocal) * np.float32(2.0) - np.float32(1.0)
        return torch.from_numpy(values.astype(np.float32)).to(torch.bfloat16)
    return torch.from_numpy(pixels / 127.5 - 1.0).to(torch.bfloat16)


_ISO_EXPERT = "paligemma_with_expert.gemma_expert.model"
_ISO_PARAMS = (("time_mlp_in", "time_mlp_out", "action_in_proj", "action_out_proj")
               + tuple(f"{_ISO_EXPERT}.layers.{i}.{norm}.dense" for i in range(DEC_L)
                       for norm in ("input_layernorm", "post_attention_layernorm"))
               + (f"{_ISO_EXPERT}.norm.dense",))

# The action expert's checkpoint parameters: the expert's layers and final
# norm modulation, the time MLP and the two action projections. A policy
# that trains these and keeps the vision tower and the language model
# frozen changes nothing else the pipelines read.
_EXPERT_LAYER_LEAVES = (
    "input_layernorm.dense.weight", "input_layernorm.dense.bias",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "post_attention_layernorm.dense.weight", "post_attention_layernorm.dense.bias",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
ACTION_EXPERT_NAMES = (
    tuple(f"{_ISO_EXPERT}.layers.{i}.{leaf}" for i in range(DEC_L) for leaf in _EXPERT_LAYER_LEAVES)
    + (f"{_ISO_EXPERT}.norm.dense.weight", f"{_ISO_EXPERT}.norm.dense.bias")
    + tuple(f"{name}.{leaf}" for name in ("time_mlp_in", "time_mlp_out", "action_in_proj", "action_out_proj")
            for leaf in ("weight", "bias")))


def convert_action_expert(source, sink) -> None:
    """The action expert's part of ``convert_pi05_safetensors``: the same
    converted tensors under the same keys (``decoder_*``, the time
    embedding table aside, which no weight enters), streamed to
    ``sink(key, tensor, layer)``. ``source`` is a mapping or a safetensors
    path holding :data:`ACTION_EXPERT_NAMES`, with or without the
    ``model.`` wrap."""
    from flash_rt.executors.torch_weights import _autodetect_strip_prefix

    reader = _StateReader(source)
    strip = _autodetect_strip_prefix(set(reader.keys()))
    bf16 = torch.bfloat16

    def g(key: str) -> torch.Tensor:
        return reader.get_tensor((strip + key) if strip else key).to("cuda", bf16, non_blocking=True)

    dp = f"{_ISO_EXPERT}.layers"
    for i in range(DEC_L):
        sink("decoder_pre_attn_norm_mod_w", g(f"{dp}.{i}.input_layernorm.dense.weight").t(), i)
        sink("decoder_pre_attn_norm_mod_b", g(f"{dp}.{i}.input_layernorm.dense.bias"), i)
        q_w = g(f"{dp}.{i}.self_attn.q_proj.weight")
        k_w = g(f"{dp}.{i}.self_attn.k_proj.weight")
        v_w = g(f"{dp}.{i}.self_attn.v_proj.weight")
        q_w = _interleave_qk(q_w.float(), 8).to(q_w.dtype)
        k_w = _interleave_qk(k_w.float(), 1).to(k_w.dtype)
        sink("decoder_attn_qkv_w", torch.cat([q_w, k_w, v_w], dim=0).t(), i)
        sink("decoder_attn_o_w", g(f"{dp}.{i}.self_attn.o_proj.weight").t(), i)
        sink("decoder_pre_ffn_norm_mod_w", g(f"{dp}.{i}.post_attention_layernorm.dense.weight").t(), i)
        sink("decoder_pre_ffn_norm_mod_b", g(f"{dp}.{i}.post_attention_layernorm.dense.bias"), i)
        sink("decoder_ffn_gate_w", g(f"{dp}.{i}.mlp.gate_proj.weight").t(), i)
        sink("decoder_ffn_up_w", g(f"{dp}.{i}.mlp.up_proj.weight").t(), i)
        sink("decoder_ffn_down_w", g(f"{dp}.{i}.mlp.down_proj.weight").t(), i)
    sink("decoder_final_norm_mod_w", g(f"{_ISO_EXPERT}.norm.dense.weight").t(), None)
    sink("decoder_final_norm_mod_b", g(f"{_ISO_EXPERT}.norm.dense.bias"), None)
    for name, key in (("time_mlp_in", "decoder_time_mlp_in"), ("time_mlp_out", "decoder_time_mlp_out"),
                      ("action_in_proj", "decoder_action_in_proj"), ("action_out_proj", "decoder_action_out_proj")):
        sink(f"{key}_w", g(f"{name}.weight").t(), None)
        sink(f"{key}_b", g(f"{name}.bias"), None)


class Pi05TorchFrontendRtxFused(Pi05TorchFrontendRtx):
    """Pi0.5 on the fused BF16 lowerings: the RTX frontend on its BF16 pipeline.
    A target subclass sets ``HARDWARE`` and ``TARGET_NAME``.

    Same public surface as :class:`Pi05TorchFrontendRtx` (``set_prompt``,
    ``calibrate``, ``infer``, ``get_latency_stats``). ``use_fp8`` defaults
    to ``False`` and ``True`` is refused; the NVFP4 tiers, the skinny
    decoder family, the Orin INT8 switches and the external flash-attn
    switches are refused as well, all before the checkpoint is opened.

    Bound for the target, all BF16 and the same model: frames are staged on
    the device (``_fill_img_buf``); GEMMs keep the library's default
    algorithms, so processes reproduce each other
    (:class:`~flash_rt.models.pi05.pipeline_rtx_fused.Pi05PipelineFused`); and
    the action expert's elementwise stages run as fused passes when the build
    has them (``decoder_kernel="cublaslt"`` keeps the shared BF16 kernels).
    """

    _pipeline_cls = Pi05PipelineFused
    HARDWARE: Optional[str] = None       # the target's hardware tag (flash_rt.hardware)
    TARGET_NAME: Optional[str] = None    # how its messages name the target
    # train-isomorphic: the mode's sampler (sde=True, denoise_trace=True); __init__ sets them.
    _iso_sde = False
    _iso_trace = False
    _iso_prefix_rows = None

    def __init__(self,
                 checkpoint_dir: Union[str, pathlib.Path],
                 num_views: int = 2,
                 chunk_size: int = CHUNK_SIZE,
                 max_prompt_len: int = MAX_PROMPT_LEN_DEFAULT,
                 num_steps: int = NUM_STEPS_DEFAULT,
                 vision_pool_factor: int = 1,
                 vision_num_layers: Optional[int] = None,
                 cache_frames: int = 1,
                 use_fp8: bool = False,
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
                 arithmetic: str = "deploy",
                 isomorphic_prefix_rows: Optional[int] = None):
        if self.HARDWARE is None:
            raise TypeError("Pi05TorchFrontendRtxFused is a base: construct a target binding "
                            "(Pi05TorchFrontendRtxSm90, Pi05TorchFrontendRtxSm80)")
        check_fused_options(
            target=self.HARDWARE, target_name=self.TARGET_NAME, binding=type(self).__name__,
            use_fp8=use_fp8, hardware=hardware,
            prefix_precision=prefix_precision,
            decoder_precision=decoder_precision,
            decoder_kernel=decoder_kernel,
            arithmetic=arithmetic)
        use_passes = decoder_passes_selected(decoder_kernel)
        self.arithmetic = arithmetic
        self._isomorphic = arithmetic == "train_isomorphic"
        # train-isomorphic: the prefix rows a sample has in the trainer whose arithmetic the mode computes (its image
        # rows and its text token slots: FlashRT-Train's prefix_len()), where a target picks the prefix GEMMs'
        # algorithms at the trainer's row counts (ISOMORPHIC_GEMM_SAMPLES); None: the prompt's own rows.
        if isomorphic_prefix_rows is not None and (not self._isomorphic or int(isomorphic_prefix_rows) <= 0):
            raise ValueError("isomorphic_prefix_rows is a positive row count of arithmetic='train_isomorphic'")
        self._iso_prefix_rows = None if isomorphic_prefix_rows is None else int(isomorphic_prefix_rows)
        if self._isomorphic and not use_passes:
            raise RuntimeError(
                "arithmetic='train_isomorphic' needs the fused BF16 passes: rebuild with "
                "-DFLASHRT_ENABLE_PI05_FUSED_BF16=ON")
        # train-isomorphic: the prefix norms' FP32 weight vectors 1 + g, [layers, 2048] each
        self._enc_norm_attn_f32: Optional[torch.Tensor] = None
        self._enc_norm_ffn_f32: Optional[torch.Tensor] = None
        # train-isomorphic: the two ends' FP32 tensors (_isomorphic_ends) and the last call's FP32 actions
        self._iso: Optional[dict] = None
        self._iso_actions: Optional[np.ndarray] = None
        # train-isomorphic: sde and denoise_trace select the mode's own sampler on FP32 buffers (the stochastic
        # schedule of set_sampler_schedule and infer's step_noise; the trace of every step's state and velocity),
        # not the deploy sampler's BF16 ones. The schedule's times (None: the deterministic sampler's), the
        # checkpoint path the time tables are computed from, whether a schedule was given.
        self._iso_sde = self._isomorphic and bool(sde)
        self._iso_trace = self._isomorphic and bool(denoise_trace)
        self._iso_times: Optional[np.ndarray] = None
        self._iso_params = None   # the FP32 parameters the two ends are computed from (host copies)
        self._iso_batches = {}    # (batch, text slots) -> Pi05IsoBatch
        self._iso_batch_size = 16
        self._iso_schedule_set = False
        self._dec_gate_up: Optional[torch.Tensor] = None
        super().__init__(
            checkpoint_dir,
            num_views=num_views,
            chunk_size=chunk_size,
            max_prompt_len=max_prompt_len,
            num_steps=num_steps,
            vision_pool_factor=vision_pool_factor,
            vision_num_layers=vision_num_layers,
            cache_frames=cache_frames,
            use_fp8=False,
            hardware=self.HARDWARE,
            fp8_layout=fp8_layout,
            state_prompt_mode=state_prompt_mode,
            use_cuda_graph=use_cuda_graph,
            denoise_trace=denoise_trace and not self._isomorphic,
            prefix_features=prefix_features,
            decoder_kernel=decoder_kernel,
            prefix_precision=prefix_precision,
            sde=sde and not self._isomorphic,
            decoder_precision=decoder_precision)

        # Device-side frame staging buffers, made on first use (_fill_img_buf).
        self._frame_table: Optional[torch.Tensor] = None
        if use_passes:
            self._dec_gate_up = self._merged_gate_up()
        if self._isomorphic:
            self._unfold_prefix(self._checkpoint_path)
            self._isomorphic_ends(self._checkpoint_path)

    # The fused passes read gate and up as one projection: the two decoder
    # FFN weights stacked along N, [L, K, 2H], kept alive here and refreshed
    # in place by the shared reload (_refresh_derived_weights, inside its
    # guard).

    def _merged_gate_up(self) -> torch.Tensor:
        W = self._ckpt_bf16
        with torch.no_grad():
            return torch.cat([W["decoder_ffn_gate_w"], W["decoder_ffn_up_w"]], dim=2).contiguous()

    # Train-isomorphic arithmetic: the prefix projections are the checkpoint's
    # (the shared conversion folds each RMS norm's 1 + g into the weights that
    # read the norm) and the norms multiply by 1 + g themselves, an FP32
    # vector per norm. The weight tensors are rewritten in place, so the
    # pointers the pipelines hold stay valid.

    def _unfold_prefix(self, source) -> None:
        from flash_rt.executors.torch_weights import _autodetect_strip_prefix
        if isinstance(source, (str, pathlib.Path)) and pathlib.Path(source).is_dir():
            source = pathlib.Path(source) / "model.safetensors"
        reader = _StateReader(source)
        strip = _autodetect_strip_prefix(set(reader.keys()))
        layers = "paligemma_with_expert.paligemma.model.language_model.layers"
        W = self._ckpt_bf16
        count = W["encoder_attn_qkv_w"].shape[0]
        device = W["encoder_attn_qkv_w"].device
        bf16 = torch.bfloat16

        def raw(key: str) -> torch.Tensor:
            return reader.get_tensor((strip + key) if strip else key).to(device).float()

        attn, ffn = [], []
        with torch.no_grad():
            for i in range(count):
                q = _interleave_qk(raw(f"{layers}.{i}.self_attn.q_proj.weight"), 8)
                k = _interleave_qk(raw(f"{layers}.{i}.self_attn.k_proj.weight"), 1)
                v = raw(f"{layers}.{i}.self_attn.v_proj.weight")
                W["encoder_attn_qkv_w"][i].copy_(torch.cat([q, k, v], dim=0).t().to(bf16))
                W["encoder_ffn_gate_w"][i].copy_(raw(f"{layers}.{i}.mlp.gate_proj.weight").t().to(bf16))
                W["encoder_ffn_up_w"][i].copy_(raw(f"{layers}.{i}.mlp.up_proj.weight").t().to(bf16))
                attn.append(1.0 + raw(f"{layers}.{i}.input_layernorm.weight"))
                ffn.append(1.0 + raw(f"{layers}.{i}.post_attention_layernorm.weight"))
            attn, ffn = torch.stack(attn).contiguous(), torch.stack(ffn).contiguous()
            if self._enc_norm_attn_f32 is None:
                self._enc_norm_attn_f32, self._enc_norm_ffn_f32 = attn, ffn
            else:
                self._enc_norm_attn_f32.copy_(attn)
                self._enc_norm_ffn_f32.copy_(ffn)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Train-isomorphic arithmetic of the two ends, from the checkpoint's FP32
    # parameters (the deploy tables come from their BF16 rounding, and its
    # output projection carries the step size):
    #   time embedding  sin / cos of 2 pi t / period in float64, rounded once
    #                   to FP32; t from 1 in FP32 steps of dt = -1 / steps;
    #   time MLP and the adaptive norms' dense layers  FP32 linears whose
    #                   inner sum has a stated order: 32 lanes of fma
    #                   chains added as a tree, then the bias
    #                   (shared_linear_ordered), SiLU x / (1 + exp(-x)) in
    #                   FP32 (shared_silu): one FP32 modulation row
    #                   [scale | shift | gate] per step and norm;
    #   action projections  the FP32 weights and biases as they are.
    # Computed here, at load, at a weight reload and when a stochastic
    # schedule brings other times (set_sampler_schedule), so a step costs
    # nothing more. The denoising state and the velocity are FP32 buffers of
    # the frontend's, and so are the stochastic sampler's schedule and noise
    # and the trace; the tensors are rewritten in place.

    # The checkpoint's FP32 parameters the two ends are computed from, by name.
    _ISO_EXPERT = _ISO_EXPERT
    _ISO_PARAMS = _ISO_PARAMS

    def _isomorphic_ends(self, source) -> None:
        """The two ends' FP32 tensors from `source` (a checkpoint path or an in-memory mapping), or, with None, from
        the parameters the last load or reload kept (a schedule with other times): a host copy of the FP32
        parameters they are computed from is kept at every load and reload, so other times are computed from the
        weights in use whatever the source was."""
        if source is None and self._iso_params is None:
            raise RuntimeError("the two ends are computed from a checkpoint first (load or reload_weights)")
        fvk = self.fvk
        missing = [name for name in ("shared_linear_ordered", "shared_silu") if not hasattr(fvk, name)]
        if missing:
            raise RuntimeError(
                "arithmetic='train_isomorphic' needs the kernels of stated arithmetic: rebuild with "
                "-DFLASHRT_ENABLE_SHARED_ARITH=ON (missing " + ", ".join(missing) + ")")
        if source is not None:
            from flash_rt.executors.torch_weights import _autodetect_strip_prefix
            if isinstance(source, (str, pathlib.Path)) and pathlib.Path(source).is_dir():
                source = pathlib.Path(source) / "model.safetensors"
            reader = _StateReader(source)
            strip = _autodetect_strip_prefix(set(reader.keys()))
            kept = {}
            for prefix in self._ISO_PARAMS:
                for leaf in (".weight", ".bias"):
                    key = prefix + leaf
                    # a copy of its own: a CPU FP32 tensor of the caller's would otherwise be kept as it is
                    kept[key] = reader.get_tensor((strip + key) if strip else key).to("cpu", torch.float32, copy=True).contiguous()
            self._iso_params = kept
        device = self._ckpt_bf16["decoder_attn_qkv_w"].device
        steps, f32 = self._num_steps, torch.float32

        def raw(key: str) -> torch.Tensor:
            return self._iso_params[key].to(device).contiguous()

        def launched(code: int, what: str) -> None:
            if code != 0:
                raise RuntimeError(f"{what}: CUDA error {code}")

        def linear(x: torch.Tensor, prefix: str) -> torch.Tensor:
            weight, bias = raw(prefix + ".weight"), raw(prefix + ".bias")
            out = torch.empty(x.shape[0], weight.shape[0], dtype=f32, device=device)
            launched(fvk.shared_linear_ordered(x.data_ptr(), weight.data_ptr(), bias.data_ptr(), out.data_ptr(),
                                               x.shape[0], weight.shape[1], weight.shape[0],
                                               Pi05PipelineFused.ORDERED_LANES, False, 0), prefix)
            torch.cuda.synchronize()            # weight and bias stay alive until the launch is done
            return out

        def silu(x: torch.Tensor) -> torch.Tensor:
            launched(fvk.shared_silu(x.data_ptr(), x.data_ptr(), x.numel(), 0), "SiLU")
            return x

        expert = self._ISO_EXPERT
        with torch.no_grad():
            embedding = torch.from_numpy(time_embedding_f32(steps, times=self._iso_times)).to(device)
            condition = silu(linear(silu(linear(embedding, "time_mlp_in")), "time_mlp_out"))
            modulation = torch.empty(steps, 2 * DEC_L + 1, 3 * DEC_D, dtype=f32, device=device)
            for i in range(DEC_L):
                modulation[:, 2 * i] = linear(condition, f"{expert}.layers.{i}.input_layernorm.dense")
                modulation[:, 2 * i + 1] = linear(condition, f"{expert}.layers.{i}.post_attention_layernorm.dense")
            modulation[:, 2 * DEC_L] = linear(condition, f"{expert}.norm.dense")
            fresh = {
                "time_embedding": embedding, "condition": condition, "modulation": modulation.contiguous(),
                "action_in_w": raw("action_in_proj.weight").t().contiguous(),    # [32, 1024]
                "action_in_b": raw("action_in_proj.bias"),
                "action_out_w": raw("action_out_proj.weight"),                  # [32, 1024]
                "action_out_b": raw("action_out_proj.bias"),
            }
            if self._iso is None:
                fresh["state"] = torch.zeros(self.chunk_size, ACTION_DIM, dtype=f32, device=device)
                fresh["noise"] = torch.zeros(self.chunk_size, ACTION_DIM, dtype=f32, device=device)  # the initial noise
                fresh["velocity"] = torch.zeros(self.chunk_size, ACTION_DIM, dtype=f32, device=device)
                # SigLIP attention's row maxima and sums (scratch): two FP32 [views * heads * tokens]
                fresh["vision_stats"] = torch.zeros(2, self.num_views * VIS_NH * VIS_SEQ_PER_VIEW, dtype=f32, device=device)
                rows = (steps, self.chunk_size, ACTION_DIM)
                if self._iso_sde:
                    # [a, b, sigma] per step, the deterministic sampler's (1, dt, 0) until a schedule is given
                    schedule = torch.zeros(steps, 3, dtype=f32)
                    schedule[:, 0] = 1.0
                    schedule[:, 1] = float(np.float32(-1.0) / np.float32(steps))
                    fresh["schedule"] = schedule.to(device)
                    fresh["step_noise"] = torch.zeros(rows, dtype=f32, device=device)
                if self._iso_trace:
                    fresh["trace_x"] = torch.zeros(rows, dtype=f32, device=device)
                    fresh["trace_v"] = torch.zeros(rows, dtype=f32, device=device)
                self._iso = fresh
            else:
                for key, value in fresh.items():
                    self._iso[key].copy_(value)
        torch.cuda.synchronize()

    @serialized
    def set_prompt(self, prompt_text: str, state=None) -> None:
        """The shared frontend's, with the call's stream the one the active
        pipeline's graph replays on.

        A pipeline captures its graph on the stream the frontend had when it
        was calibrated, and a calibration makes the frontend a new stream: with
        the pipelines of two prompt lengths, the inputs of a call (frames,
        noise) went onto the last calibration's stream and the graph of the
        other prompt replayed on its own, with nothing ordering the two, so a
        replay could read the previous call's inputs (seen with another process
        on the device). The prompt's uploads and its copy into the prefix rows
        run on the legacy default stream, which the call's stream does not wait
        for: a device synchronize closes them."""
        super().set_prompt(prompt_text, state)
        replay = getattr(self.pipeline, "_graph_stream", None)
        handle = getattr(replay, "value", replay)
        if getattr(self.pipeline, "_graph", None) is not None and handle:
            current = getattr(self, "_graph_torch_stream", None)
            if current is None or current.cuda_stream != int(handle):
                self._graph_torch_stream = torch.cuda.ExternalStream(int(handle))
        torch.cuda.synchronize()

    def _fill_noise(self, buf: torch.Tensor, noise, generator) -> None:
        """Train-isomorphic, the initial noise: FP32 as given (or drawn in FP32), the state's start; the BF16
        staging buffer gets its rounding. Everything else: the shared frontend's."""
        if not (self._isomorphic and self._iso is not None and buf is getattr(self, "_noise_buf", None)):
            super()._fill_noise(buf, noise, generator)
            return
        super()._fill_noise(self._iso["noise"], noise, generator)
        buf.copy_(self._iso["noise"].view(buf.shape))

    def _frame_value_table_device(self) -> torch.Tensor:
        """The mode's pixel table (frame_value_table) on the device."""
        return frame_value_table(self.arithmetic).to("cuda")

    @serialized
    def infer_isomorphic_batch(self, images, prompts, noise, step_noise, *, text_tokens: int):
        """Several observations in one replay, each with its own prompt, through this mode's arithmetic in a
        training engine's prefix layout (flash_rt.models.pi05.pipeline_rtx_iso_batch): `images` per observation a list
        of `num_views` uint8 frames, `noise` (n, chunk, 32) and `step_noise` (num_steps, n, chunk, 32) FP32, the
        schedule set_sampler_schedule's; `text_tokens` the text slots of a sample's prefix. Returns (actions, trace x,
        trace v) FP32 host arrays of the caller's own, (n, chunk, 32) and (num_steps, n, chunk, 32). A batch of
        `max_batch` (isomorphic_batch_size) observations is built on first use and kept; a call of more observations
        runs it several times and leaves no prefix (isomorphic_batch_prefix refuses)."""
        if not self._iso_schedule_set:
            raise RuntimeError("the stochastic sampler has no schedule: set_sampler_schedule(times, a, b, sigma) first")
        from flash_rt.models.pi05.pipeline_rtx_iso_batch import Pi05IsoBatch
        key = (self._iso_batch_size, int(text_tokens))
        batch = self._iso_batches.get(key)
        if batch is None:
            batch = self._iso_batches[key] = Pi05IsoBatch(self, *key)
        n = len(images)
        self._iso_last_batch = None              # no prefix until a call of one pass has run
        if n > batch.B:
            out = [batch.run(images[i:i + batch.B], prompts[i:i + batch.B], noise[i:i + batch.B],
                             step_noise[:, i:i + batch.B])
                   for i in range(0, n, batch.B)]
            return (np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out], axis=1),
                    np.concatenate([o[2] for o in out], axis=1))
        result = batch.run(images, prompts, noise, step_noise)
        self._iso_last_batch = batch
        return result

    @serialized
    def isomorphic_batch_prefix(self) -> dict:
        """The last infer_isomorphic_batch call's prefix (Pi05IsoBatch.prefix): device pointers valid until the next
        call. Read under the frontend's lock; a caller that hands them on does so before the frontend's next call
        (callers sharing a frontend between threads order the two themselves). Refused when the last call failed or
        ran in several passes (more observations than isomorphic_batch_size): no pass holds the whole call's prefix."""
        batch = getattr(self, "_iso_last_batch", None)
        if batch is None:
            raise RuntimeError("no prefix: no batched call of at most isomorphic_batch_size observations has completed "
                               "since the last call")
        return batch.prefix()

    @serialized
    def set_isomorphic_batch_size(self, size: int) -> None:
        """The batch infer_isomorphic_batch builds (its graph's): a call of fewer observations fills it, more runs
        it several times."""
        if int(size) < 1:
            raise ValueError("a positive batch size")
        self._iso_batch_size = int(size)

    @serialized
    def raw_actions(self) -> np.ndarray:
        """The last call's actions in the model's normalized space,
        ``(chunk, 32)`` FP32: the BF16 state widened (deploy), or the FP32
        state itself (train-isomorphic)."""
        if self._isomorphic:
            return self._iso_actions.copy()
        return self._noise_out.float().cpu().numpy()

    @serialized
    def set_sampler_schedule(self, times, a, b, sigma) -> None:
        """The stochastic sampler's schedule (``arithmetic="train_isomorphic"``,
        ``sde=True``): step ``s`` evaluates the velocity ``v`` at ``(x,
        times[s])`` and sets ``x <- (a[s] x + b[s] v) + sigma[s] eps[s]`` in
        FP32, each product and each sum rounded on its own; ``eps`` is
        :meth:`infer`'s ``step_noise``. ``times``, ``a``, ``b``, ``sigma``:
        ``num_steps`` finite values each (taken as FP32), ``sigma``
        non-negative. Kept for the calls that follow. When the times are not
        the current ones the time conditioning of every step is computed again
        here, by the kernels, from the parameters of the last load or reload
        (whether it came from a path or an in-memory mapping); the sampler then
        reads nothing per step that the deterministic one does not. Under the
        frontend's lock, as a call is."""
        if not self._iso_sde:
            raise RuntimeError(
                "set_sampler_schedule is the train_isomorphic stochastic sampler's: build the frontend with "
                "arithmetic='train_isomorphic', sde=True (the deploy sampler takes infer(sde_sigma=, step_noise=))")
        values = [np.asarray(v, dtype=np.float32).reshape(-1) for v in (times, a, b, sigma)]
        steps = self._num_steps
        for name, value in zip(("times", "a", "b", "sigma"), values):
            if value.shape != (steps,) or not np.isfinite(value).all():
                raise ValueError(f"{name} must hold {steps} finite values")
        times, a, b, sigma = values
        if (sigma < 0).any():
            raise ValueError("sigma must be non-negative")
        current = flow_timesteps_f32(steps) if self._iso_times is None else self._iso_times
        if not np.array_equal(times.view(np.uint32), current.view(np.uint32)):
            previous = self._iso_times
            self._iso_times = times.copy()
            try:
                self._isomorphic_ends(None)      # from the parameters in use
            except Exception:
                self._iso_times = previous
                raise
        with torch.no_grad():
            self._iso["schedule"].copy_(torch.from_numpy(np.stack([a, b, sigma], axis=1)))
        torch.cuda.synchronize()
        self._iso_schedule_set = True

    def _sampler_timesteps(self) -> list:
        """The flow time of each denoising step the sampler conditions on:
        the schedule's times (train-isomorphic, after
        :meth:`set_sampler_schedule`), else ``1, 1 + dt, ...`` in FP32 steps."""
        times = self._iso_times if self._isomorphic and self._iso_times is not None else flow_timesteps_f32(self._num_steps)
        return [float(t) for t in times]

    def _fill_sde(self, step_noise, sde_sigma, generator, stream_int: int, batched: bool = False):
        """Deploy: the shared frontend's. Train-isomorphic: ``step_noise``
        ``(num_steps, chunk, 32)`` FP32 into the mode's noise buffer, on the
        call's stream; it is required with ``sde=True`` and refused without,
        and ``sde_sigma`` is refused (the schedule is set_sampler_schedule's)."""
        if not self._isomorphic:
            return super()._fill_sde(step_noise, sde_sigma, generator, stream_int, batched)
        if sde_sigma is not None:
            raise ValueError("arithmetic='train_isomorphic' takes its schedule from set_sampler_schedule(times, a, b, sigma); "
                             "sde_sigma is the deploy sampler's")
        if not self._iso_sde:
            if step_noise is not None:
                raise ValueError("step_noise needs a frontend built with sde=True")
            return None
        if not self._iso_schedule_set:
            raise RuntimeError("the stochastic sampler has no schedule: set_sampler_schedule(times, a, b, sigma) first")
        if step_noise is None:
            raise ValueError("arithmetic='train_isomorphic' with sde=True needs step_noise, (num_steps, chunk, 32) FP32")
        self._fill_noise(self._iso["step_noise"], step_noise, None)
        return None

    @serialized
    def infer(self, observation: dict, *args, **kwargs) -> dict:
        """The shared frontend's call. Train-isomorphic: ``actions`` from the
        FP32 state; with ``sde=True`` ``step_noise`` is required (the schedule
        is :meth:`set_sampler_schedule`'s); with ``denoise_trace=True`` the
        result carries ``raw_actions`` (the FP32 state) and ``denoise_trace``:
        ``x`` and ``v``, every step's input state and velocity, ``(num_steps,
        chunk, 32)`` FP32, and ``timesteps``; with ``return_noise=True``
        ``noise`` is the FP32 initial noise the state started from (a call
        given it again computes the same bits)."""
        result = super().infer(observation, *args, **kwargs)
        if self._isomorphic:
            # The graph's stream is synchronized: the FP32 state is final.
            if "noise" in result:
                result["noise"] = self._iso["noise"].cpu().numpy()
            self._iso_actions = self._iso["state"].cpu().numpy()
            result["actions"] = unnormalize_actions(self._iso_actions, self.norm_stats)[:, :LIBERO_ACTION_DIM]
            if self._iso_trace:
                result["raw_actions"] = self._iso_actions.copy()
                result["denoise_trace"] = {"x": self._iso["trace_x"].cpu().numpy(), "v": self._iso["trace_v"].cpu().numpy(),
                                           "timesteps": self._sampler_timesteps()}
        return result

    def _pipeline_precision_kwargs(self) -> dict:
        kwargs = super()._pipeline_precision_kwargs()
        if self._isomorphic:
            kwargs["arithmetic"] = self.arithmetic
            if self._iso_sde:
                kwargs["isomorphic_sde"] = True
            if self._iso_trace:
                kwargs["isomorphic_trace"] = True
            if self._iso_prefix_rows is not None:
                kwargs["isomorphic_prefix_rows"] = self._iso_prefix_rows
        return kwargs

    def set_batched_mode(self, *args, **kwargs):
        if self._isomorphic:
            raise NotImplementedError(
                "arithmetic='train_isomorphic' serves several observations a call through infer_isomorphic_batch "
                "(set_isomorphic_batch_size); set_batched_mode / infer_batch run the shared batched pipeline's "
                "deploy arithmetic")
        return super().set_batched_mode(*args, **kwargs)

    def set_rl_mode(self, *args, **kwargs):
        if self._isomorphic:
            raise NotImplementedError(
                f"arithmetic='train_isomorphic' is the single-sample {self.TARGET_NAME} pipeline; "
                "RL / guidance mode runs the shared pipeline's arithmetic")
        return super().set_rl_mode(*args, **kwargs)

    def _build_pipeline_weights(self) -> dict:
        weights = super()._build_pipeline_weights()
        if self._isomorphic:
            for key, vectors in (("enc_norm_attn_f32", self._enc_norm_attn_f32),
                                 ("enc_norm_ffn_f32", self._enc_norm_ffn_f32)):
                weights[key] = [vectors[i].data_ptr() for i in range(vectors.shape[0])]
            weights["iso"] = {key: tensor.data_ptr() for key, tensor in self._iso.items()}
        if self._dec_gate_up is not None:
            merged = self._dec_gate_up
            weights["dec_gate_up"] = [merged[i].data_ptr() for i in range(merged.shape[0])]
        return weights

    def _refresh_derived_weights(self, source) -> None:
        if self._isomorphic:
            self._unfold_prefix(source)
            self._isomorphic_ends(source)
            for batch in self._iso_batches.values():
                batch._text_cache.clear()        # the prompts' rows come from the embedding table
        if self._dec_gate_up is not None:
            with torch.no_grad():
                self._dec_gate_up.copy_(self._merged_gate_up())

    ACTION_EXPERT_NAMES = ACTION_EXPERT_NAMES

    @reload_guard
    def reload_action_expert(self, source) -> float:
        """Replace the action expert's weights in place, the rest of the model
        kept as loaded: :meth:`reload_weights` for a policy whose vision tower
        and language model stay frozen.

        ``source`` is a mapping (or a safetensors path) of exactly
        :data:`ACTION_EXPERT_NAMES`, with or without the ``model.`` wrap,
        floating-point tensors of the loaded model's shapes; any other name
        is refused, so a changed vision or language weight cannot be left
        behind (those take :meth:`reload_weights`). What is refreshed is what
        :meth:`reload_weights` refreshes from these weights: the decoder's
        BF16 tensors, their quantized copies, the merged gate and up, the
        train-isomorphic ends and the decoder styles of every live pipeline.
        The prefix's weights, its norm vectors and the prompts' rows are kept
        (none of these parameters enters them). Captured graphs keep
        replaying. Returns the wall time in seconds."""
        if self._int8_weights or self._force_int8_decoder:
            raise NotImplementedError("weight reload is not available for INT8 modes")
        from flash_rt.executors.torch_weights import _autodetect_strip_prefix

        t0 = time.perf_counter()
        reader = _StateReader(source)
        keys = set(reader.keys())
        strip = _autodetect_strip_prefix(keys)
        expected = {strip + name for name in ACTION_EXPERT_NAMES}
        missing, extra = sorted(expected - keys), sorted(keys - expected)
        if missing or extra:
            raise ValueError("reload_action_expert takes exactly the action expert's parameters: "
                             + (f"missing {missing[:3]} ({len(missing)}) " if missing else "")
                             + (f"not the expert's {extra[:3]} ({len(extra)}), reload_weights takes those" if extra else ""))
        for key in expected:
            value = reader.get_tensor(key)
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                raise ValueError(f"reload_action_expert: {key} must be a floating-point tensor")

        seen = set()

        def validate(key, value, layer):
            dst = self._ckpt_bf16[key]
            if layer is not None:
                dst = dst[layer]
            if value.shape != dst.shape or value.dtype != dst.dtype:
                raise ValueError(f"reload_action_expert: incompatible shape/dtype for {key}")
            seen.add((key, layer))

        with torch.no_grad():
            convert_action_expert(source, validate)
        torch.cuda.synchronize()
        self._reload_mutating = True
        scale_out = -1.0 / self._num_steps

        def sink(key, value, layer):
            dst = self._ckpt_bf16[key]
            if layer is not None:
                dst = dst[layer]
            if key in ("decoder_action_out_proj_w", "decoder_action_out_proj_b"):
                value = value * scale_out
            dst.copy_(value)

        phases = {}
        with torch.no_grad():
            convert_action_expert(source, sink)
            torch.cuda.synchronize(); phases["convert_copy"] = time.perf_counter() - t0
            if self._fp8_weights:
                self._quantize_all_fp8(inplace=True)
            if self._ffn_nvfp4_weights:
                self._quantize_ffn_nvfp4(inplace=True)
            if self._dec_nvfp4_weights:
                self._quantize_decoder_nvfp4(inplace=True)
            if self._isomorphic:
                self._isomorphic_ends(source)
            if self._dec_gate_up is not None:
                self._dec_gate_up.copy_(self._merged_gate_up())
            torch.cuda.synchronize(); phases["derived"] = time.perf_counter() - t0 - sum(phases.values())
            self._precomputed_styles = _precompute_decoder_styles(
                self._ckpt_bf16, self.chunk_size, num_steps=self._num_steps)
        for pipe in self._live_pipelines():
            pipe.weights["precomputed"] = self._precomputed_styles
            pipe._upload_precomputed_styles()
        torch.cuda.synchronize(); phases["styles"] = time.perf_counter() - t0 - sum(phases.values())
        self._weight_version = self.weight_version + 1
        elapsed = time.perf_counter() - t0
        self._last_reload_phases = phases
        return elapsed

    def _fill_img_buf(self, observation: dict) -> None:
        """Fill ``self._img_buf`` from ``uint8`` frames on the device.

        The shared frontend normalizes the frames on the host, which costs
        the call CPU arithmetic over every pixel. Here the bytes are
        uploaded as they are and mapped through the 256-entry table of that
        same arithmetic, so the staged BF16 values are the host path's bit
        for bit. Anything but ``uint8`` frames of the model's size takes the
        host path.
        """
        if "images" in observation:
            frames = observation["images"]
        else:
            frames = [observation["image"], observation["wrist_image"]]
            if self.num_views >= 3 and "wrist_image_right" in observation:
                frames.append(observation["wrist_image_right"])
        frames = frames[:self.num_views]
        shape = (IMG_HW, IMG_HW, 3)
        if len(frames) != self.num_views or any(
                not isinstance(f, np.ndarray) or f.dtype != np.uint8 or f.shape != shape
                for f in frames):
            if self._isomorphic:
                raise ValueError(
                    f"arithmetic='train_isomorphic' stages {self.num_views} uint8 frames of {shape} "
                    "(the trainer's pixel map); got other frames")
            super()._fill_img_buf(observation)
            return
        if self._frame_table is None:
            self._frame_table = frame_value_table(self.arithmetic).to("cuda")
            self._frame_bytes = torch.empty(
                self.num_views, IMG_HW, IMG_HW, 3, dtype=torch.uint8, device="cuda")
            self._frame_index = torch.empty(
                self._frame_bytes.numel(), dtype=torch.int32, device="cuda")
        for view, frame in enumerate(frames):
            self._frame_bytes[view].copy_(torch.from_numpy(np.ascontiguousarray(frame)))
        self._frame_index.copy_(self._frame_bytes.view(-1))
        torch.index_select(self._frame_table, 0, self._frame_index,
                           out=self._img_buf.view(-1))
