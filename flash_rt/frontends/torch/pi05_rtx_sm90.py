"""FlashRT -- Pi0.5 torch frontend bound to Hopper (SM90, H100).

A target binding, not a second model: the semantic pipeline, checkpoint
loading, calibration entry points and graph capture are those of
:class:`~flash_rt.frontends.torch.pi05_rtx.Pi05TorchFrontendRtx`. This
class only fixes what the target runs and refuses what it does not.

The shared frontend picks FP8 whenever the GPU reports compute capability
8.9 or later, which on SM90 would select FP8 GEMM kernels and an FP8
weight layout that were never validated there. BF16 is the one tier
validated on SM90, so it is bound here by construction and every other
request for another tier or kernel family is refused before a weight is read. See
``docs/pi05_sm90.md`` for the supported tuple and the validation gaps.

Usage::

    from flash_rt.frontends.torch.pi05_rtx_sm90 import Pi05TorchFrontendRtxSm90
    fe = Pi05TorchFrontendRtxSm90(checkpoint_dir, num_views=3, chunk_size=50)
    fe.set_prompt("pick up the black bowl and place it on the plate")
    fe.calibrate([observation])   # BF16: warms the buffers, captures the graph
    actions = fe.infer(observation)["actions"]
"""

from __future__ import annotations

import os
import pathlib
from typing import Mapping, Optional, Union

import numpy as np
import torch

from flash_rt.frontends.torch.pi05_rtx import (
    _interleave_qk,
    _StateReader,
    CHUNK_SIZE,
    IMG_HW,
    MAX_PROMPT_LEN_DEFAULT,
    NUM_STEPS_DEFAULT,
    Pi05TorchFrontendRtx,
)
from flash_rt.models.pi05.pipeline_rtx_sm90 import Pi05PipelineSm90

HARDWARE = "rtx_sm90"

# The arithmetic a binding instance computes: "deploy" (the default) or
# "train_isomorphic", the definitions a trainer can compute
# (flash_rt/models/pi05/pipeline_rtx_sm90.py).
ARITHMETIC_MODES = Pi05PipelineSm90.ARITHMETIC_MODES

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


def check_sm90_options(*,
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
        if env.get(Pi05PipelineSm90.GEMM_TIMING_ENV, "0") == "1":
            raise ValueError(
                f"{Pi05PipelineSm90.GEMM_TIMING_ENV}=1 picks GEMM algorithms by timing; "
                "arithmetic='train_isomorphic' keeps the library's algorithms. Unset it.")
    if hardware not in (None, HARDWARE):
        raise ValueError(
            f"Pi05TorchFrontendRtxSm90 is the {HARDWARE!r} binding; got "
            f"hardware={hardware!r}")
    if use_fp8:
        raise ValueError(
            "Pi0.5 on SM90 (H100) runs the BF16 pipeline only; FP8 is not "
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
                f"{spelled} is not available on SM90 (H100): the NVFP4 "
                "tiers are Blackwell (SM120) kernels. Leave it unset.")
    spelled, kernel = requested(
        "decoder_kernel", decoder_kernel, "FLASHRT_PI05_DECODER_KERNEL")
    if kernel == "skinny":
        raise ValueError(
            f"{spelled} is not available on SM90 (H100): the skinny decoder "
            "family is an sm_120a kernel build. Leave it unset (library "
            "BF16 GEMMs).")
    for name in _ORIN_SWITCHES:
        if env.get(name, "0") == "1":
            raise ValueError(
                f"{name}='1' selects the Jetson Orin (SM87) INT8 tier, which "
                "is not available on SM90 (H100). Unset it: this target "
                "runs the BF16 pipeline only.")
    fa2, sites = env.get("FVK_RTX_FA2"), env.get("FVK_RTX_FA2_SITES")
    if fa2 not in (None, "1"):
        raise ValueError(
            f"FVK_RTX_FA2={fa2!r} moves attention to the external flash-attn "
            "package, which is not validated on SM90 (H100). Unset it.")
    if sites is not None and frozenset(
            site.strip() for site in sites.split(",")) != _FA2_SITES:
        raise ValueError(
            f"FVK_RTX_FA2_SITES={sites!r} moves attention sites to the "
            "external flash-attn package, which is not validated on SM90 "
            "(H100). Unset it.")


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
    return all(hasattr(kernels, name) for name in Pi05PipelineSm90.DECODER_KERNELS)


def frame_value_table() -> torch.Tensor:
    """The BF16 value of every ``uint8`` pixel, as the shared frontend's host
    staging computes it (``float32(pixel) / 127.5 - 1.0`` in NumPy, cast to
    BF16 by PyTorch on the host). 256 entries, on the CPU."""
    pixels = np.arange(256, dtype=np.uint8)
    return torch.from_numpy(pixels.astype(np.float32) / 127.5 - 1.0).to(torch.bfloat16)


class Pi05TorchFrontendRtxSm90(Pi05TorchFrontendRtx):
    """Pi0.5 on Hopper (SM90): the RTX frontend on its BF16 pipeline.

    Same public surface as :class:`Pi05TorchFrontendRtx` (``set_prompt``,
    ``calibrate``, ``infer``, ``get_latency_stats``). ``use_fp8`` defaults
    to ``False`` and ``True`` is refused; the NVFP4 tiers, the skinny
    decoder family, the Orin INT8 switches and the external flash-attn
    switches are refused as well, all before the checkpoint is opened.

    Bound for the target, all BF16 and the same model: frames are staged on
    the device (``_fill_img_buf``); GEMMs keep the library's default
    algorithms, so processes reproduce each other
    (:class:`~flash_rt.models.pi05.pipeline_rtx_sm90.Pi05PipelineSm90`); and
    the action expert's elementwise stages run as fused passes when the build
    has them (``decoder_kernel="cublaslt"`` keeps the shared BF16 kernels).
    """

    _pipeline_cls = Pi05PipelineSm90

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
                 arithmetic: str = "deploy"):
        check_sm90_options(
            use_fp8=use_fp8, hardware=hardware,
            prefix_precision=prefix_precision,
            decoder_precision=decoder_precision,
            decoder_kernel=decoder_kernel,
            arithmetic=arithmetic)
        use_passes = decoder_passes_selected(decoder_kernel)
        self.arithmetic = arithmetic
        self._isomorphic = arithmetic == "train_isomorphic"
        if self._isomorphic and not use_passes:
            raise RuntimeError(
                "arithmetic='train_isomorphic' needs the fused BF16 passes: rebuild with "
                "-DFLASHRT_ENABLE_PI05_FUSED_BF16=ON")
        # train-isomorphic: the prefix norms' FP32 weight vectors 1 + g, [layers, 2048] each
        self._enc_norm_attn_f32: Optional[torch.Tensor] = None
        self._enc_norm_ffn_f32: Optional[torch.Tensor] = None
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
            hardware=HARDWARE,
            fp8_layout=fp8_layout,
            state_prompt_mode=state_prompt_mode,
            use_cuda_graph=use_cuda_graph,
            denoise_trace=denoise_trace,
            prefix_features=prefix_features,
            decoder_kernel=decoder_kernel,
            prefix_precision=prefix_precision,
            sde=sde,
            decoder_precision=decoder_precision)

        # Device-side frame staging buffers, made on first use (_fill_img_buf).
        self._frame_table: Optional[torch.Tensor] = None
        if use_passes:
            self._dec_gate_up = self._merged_gate_up()
        if self._isomorphic:
            self._unfold_prefix(self._checkpoint_path)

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

    def _pipeline_precision_kwargs(self) -> dict:
        kwargs = super()._pipeline_precision_kwargs()
        if self._isomorphic:
            kwargs["arithmetic"] = self.arithmetic
        return kwargs

    def set_batched_mode(self, *args, **kwargs):
        if self._isomorphic:
            raise NotImplementedError(
                "arithmetic='train_isomorphic' is the single-sample SM90 pipeline; "
                "batched inference runs the shared pipeline's arithmetic")
        return super().set_batched_mode(*args, **kwargs)

    def set_rl_mode(self, *args, **kwargs):
        if self._isomorphic:
            raise NotImplementedError(
                "arithmetic='train_isomorphic' is the single-sample SM90 pipeline; "
                "RL / guidance mode runs the shared pipeline's arithmetic")
        return super().set_rl_mode(*args, **kwargs)

    def _build_pipeline_weights(self) -> dict:
        weights = super()._build_pipeline_weights()
        if self._isomorphic:
            for key, vectors in (("enc_norm_attn_f32", self._enc_norm_attn_f32),
                                 ("enc_norm_ffn_f32", self._enc_norm_ffn_f32)):
                weights[key] = [vectors[i].data_ptr() for i in range(vectors.shape[0])]
        if self._dec_gate_up is not None:
            merged = self._dec_gate_up
            weights["dec_gate_up"] = [merged[i].data_ptr() for i in range(merged.shape[0])]
        return weights

    def _refresh_derived_weights(self, source) -> None:
        if self._isomorphic:
            self._unfold_prefix(source)
        if self._dec_gate_up is not None:
            with torch.no_grad():
                self._dec_gate_up.copy_(self._merged_gate_up())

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
            super()._fill_img_buf(observation)
            return
        if self._frame_table is None:
            self._frame_table = frame_value_table().to("cuda")
            self._frame_bytes = torch.empty(
                self.num_views, IMG_HW, IMG_HW, 3, dtype=torch.uint8, device="cuda")
            self._frame_index = torch.empty(
                self._frame_bytes.numel(), dtype=torch.int32, device="cuda")
        for view, frame in enumerate(frames):
            self._frame_bytes[view].copy_(torch.from_numpy(np.ascontiguousarray(frame)))
        self._frame_index.copy_(self._frame_bytes.view(-1))
        torch.index_select(self._frame_table, 0, self._frame_index,
                           out=self._img_buf.view(-1))
