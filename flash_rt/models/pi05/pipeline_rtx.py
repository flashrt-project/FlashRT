"""FlashRT — RTX (consumer discrete GPU) Pi0.5 inference pipeline.

Framework-agnostic pipeline for Pi0.5 on consumer RTX GPUs (Blackwell SM120
/ Ada SM89, 5090 / 4090). Mirrors the ``flash_rt/hardware/thor/pipeline_pi05.py``
design philosophy: the pipeline owns kernel composition, frontends own
weights/framework choice.

Architecture::

    frontend (torch safetensors, JAX Orbax, ...)
        │
        ├── loads + FP8-quantizes weights into framework-native tensors
        │   then exposes raw device pointer ints
        │
        ├── instantiates RtxFlashAttnBackend (owns Q/K/V/O bf16 tensors,
        │   framework-neutral — used by both torch and jax frontends)
        │
        └── constructs Pi05Pipeline(gemm, fvk, attn_backend, weights_ptrs, dims)
                │
                ├── allocates internal working buffers as CudaBuffer (no torch)
                ├── runs fvk kernels via pointers for all GEMM / norm / fused ops
                ├── delegates attention to attn_backend (pluggable)
                └── captures a CUDA graph via flash_rt.core.cuda_graph

The attention kernel itself is vendored Flash-Attention 2 (see
``csrc/attention/flash_attn_2_src/``) shipped as
``flash_rt.flash_rt_fa2``. ``RtxFlashAttnBackend`` uses
``torch.empty`` for the Q/K/V/O scratch tensors only — the attention
call is framework-neutral. A future pass will swap the allocator for
:class:`flash_rt.core.cuda_buffer.CudaBuffer` to remove that
transitive torch dependency entirely.

All activations are BF16. FP8 E4M3 quantization on weights + activations for
the large GEMMs (vision attn/FFN, encoder attn/FFN, decoder attn/FFN); see
``_quantize_weights_fp8`` in the frontend.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os

import numpy as np
import ml_dtypes

from flash_rt.core.cuda_buffer import CudaBuffer, _cudart
from flash_rt.core.cuda_graph import CUDAGraph

logger = logging.getLogger(__name__)


def _fp8_nt_autotune_enabled(hardware: str | None, fp8_layout: str) -> bool:
    """Whether to run cuBLASLt top-N autotune for FP8 NT GEMMs.

    ``auto`` keeps FP8 inference enabled but avoids benchmarking non-top-1
    FP8 NT candidates on Ada / SM89, where a bad cuBLASLt candidate can poison
    the CUDA context with an illegal memory access. The default heuristic
    algorithm selected when the GEMM descriptor is created remains active.
    """
    policy = os.environ.get("FLASHRT_FP8_NT_AUTOTUNE", "auto").strip().lower()
    if policy in ("1", "true", "on", "force"):
        return True
    if policy in ("0", "false", "off", "safe", "skip"):
        return False
    if policy != "auto":
        logger.warning(
            "Unknown FLASHRT_FP8_NT_AUTOTUNE=%r; using auto policy", policy)

    if fp8_layout == "nk" and hardware in ("rtx_sm89", "sm89", "ada"):
        return False
    return True


# Fixed Pi0.5 model dimensions
VIS_L = 27           # SigLIP-L layers
VIS_D = 1152         # SigLIP hidden dim
VIS_H = 4304         # SigLIP FFN hidden
VIS_NH = 16          # SigLIP num attn heads
VIS_HD = 72          # SigLIP head dim
VIS_SEQ_PER_VIEW = 256
VIS_PATCH_FLAT = 14 * 14 * 3  # 588

ENC_L = 18           # Gemma-2B encoder layers
ENC_D = 2048
ENC_H = 16384
ENC_NH = 8           # query heads (GQA)
ENC_NKV = 1          # kv heads (GQA)
ENC_HD = 256

DEC_L = 18           # Gemma-300M decoder layers
DEC_D = 1024
DEC_H = 4096
DEC_NH = 8
DEC_NKV = 1
DEC_HD = 256

ACTION_DIM = 32
NUM_STEPS_DEFAULT = 10

# BF16 tagging for numpy arrays. There are two cases:
#   BF16 (np.float16): SIZING-ONLY. CudaBuffer allocations only use this
#     to compute nbytes = count * 2, which matches BF16. Safe because
#     the buffer is never filled with numeric values from numpy directly.
#   BF16_NP (ml_dtypes.bfloat16): REAL BF16 with the correct bit layout.
#     Must be used for any numpy staging array that carries meaningful
#     numeric values (ones vector, RoPE cos/sin, ...). ``np.float16`` has
#     the same byte width but a different exponent/mantissa layout —
#     using it for BF16 data yields silent ~500x underflow when the
#     BF16 kernel re-interprets the bits.
BF16 = np.float16            # sizing placeholder only
BF16_NP = ml_dtypes.bfloat16  # real BF16 numpy dtype for numeric staging
FP8 = np.uint8
FP32 = np.float32
INT8 = np.int8
INT32 = np.int32


def _cleared_scale_buf(count: int) -> CudaBuffer:
    """A device buffer of ``count`` FP32 zeros whose clearing has landed.

    ``CudaBuffer.device_zeros`` clears on the legacy default stream. A scale
    buffer is first asked for in the middle of a pass on another stream,
    which then writes it; the clear must not land after that write.
    """
    buf = CudaBuffer.device_zeros(count, FP32)
    _cudart.cudaStreamSynchronize(ctypes.c_void_p(0))
    return buf


class Pi05Loops:
    """The model's loops, written once: SigLIP's layers, the prefix's layers,
    and the denoising steps over the action expert's layers.

    A pipeline (:class:`Pi05Pipeline` and the target lowerings that override
    its pieces) and a pass over buffers of its own (the batched
    ``train_isomorphic`` pass) run these loops and supply the pieces:
    ``_vision_layer``, ``_encoder_layer``, and ``_decoder_begin``,
    ``_decoder_step_in``, ``_decoder_layer``, ``_decoder_step_out``. They run
    no loop of their own. The loops read ``vision_num_layers``,
    ``num_steps``, ``chunk_size`` and ``encoder_seq_len``."""

    def _vision_layers(self, seq: int, use_fp8: bool, stream: int) -> None:
        """SigLIP's layers in order (``vision_num_layers`` of them)."""
        last = self.vision_num_layers - 1
        for i in range(self.vision_num_layers):
            self._vision_layer(i, seq, use_fp8, stream, is_last=(i == last))

    def _encoder_layers(self, seq: int, fused: bool, stream: int) -> None:
        """The prefix's 18 layers in order; with ``fused``, every layer after
        the first opens on the norm the layer before it closed with."""
        for i in range(ENC_L):
            self._encoder_layer(i, seq, fuse_b1=(i > 0 and fused), stream=stream)

    def _copy_rtc_prefix(self, prefix_len: int, stream: int = 0) -> None:
        """A pass without an RTC prefix: nothing to re-impose (a pipeline
        overrides this with its own)."""
        if prefix_len > 0:
            raise NotImplementedError(f"{type(self).__name__} does not take an RTC prefix")

    def _decoder_one_kernel(self, rtc_prefix_len: int, stream: int) -> bool:
        """Launch the denoising loop below as one kernel, if the pass has one
        for this call (:class:`Pi05Pipeline` with ``kernel_mode="mega"``).
        Returns whether it did."""
        return False

    def transformer_decoder(self, stream: int = 0,
                            rtc_prefix_len: int = 0) -> None:
        """The denoising steps (``num_steps``) over the action expert's layers.

        The one denoising loop of the model: per step the input projection
        (:meth:`_decoder_step_in`), the decoder layers (:meth:`_decoder_layer`)
        and the output projection with the state's update
        (:meth:`_decoder_step_out`), the RTC prefix re-imposed around them. A
        hardware binding overrides those three with its lowerings, and so
        does a pass over buffers of its own; neither runs a loop of its own."""
        if self._decoder_one_kernel(rtc_prefix_len, stream):
            return
        enc_seq = self.encoder_seq_len
        ds = self.chunk_size
        self._decoder_begin(rtc_prefix_len, stream)
        prev_decoder_step = getattr(self, "_fp8_current_decoder_step", -1)
        try:
            for step in range(self.num_steps):
                self._fp8_current_decoder_step = step
                self._copy_rtc_prefix(rtc_prefix_len, stream)
                skip_c1 = self._decoder_step_in(step, ds, stream)
                for i in range(DEC_L):
                    self._decoder_layer(i, step, enc_seq, ds, skip_c1(i), stream)
                self._decoder_step_out(step, ds, stream)
                self._copy_rtc_prefix(rtc_prefix_len, stream)
        finally:
            self._fp8_current_decoder_step = prev_decoder_step


def _check_cuda(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"Pi0.5 {what} failed: cudaError {rc}")


class Pi05Pipeline(Pi05Loops):
    """Pi0.5 inference pipeline for RTX (Blackwell / Ada) consumer GPUs.

    The pipeline composes ``flash_rt_kernels`` kernels + ``GemmRunner``
    cuBLASLt calls + an injected :class:`~flash_rt.hardware.rtx.attn_backend.AttnBackend`
    into the full SigLIP → Gemma encoder → Gemma decoder flow.

    Args:
        gemm:         ``fvk.GemmRunner()`` — cuBLASLt BF16/FP8 GEMM driver.
        fvk:          The ``flash_rt_kernels`` module (raw pointer kernels).
        attn_backend: Attention backend implementing the
                      :class:`~flash_rt.hardware.rtx.attn_backend.AttnBackend`
                      protocol (owns Q/K/V/O tensors, runs attention).
        weights:      Dict of weight pointers — see class docstring for schema.
        num_views:    Number of observation camera views (1/2/3).
        max_prompt_len: Max tokenised prompt length (language embeds buffer size).
        chunk_size:   Diffusion action chunk length (default 10).
        use_fp8:      Enable FP8 E4M3 quantization for large GEMMs.
        use_fp8_decoder: Enable FP8 on decoder branch (else BF16).
        use_int8_decoder: Enable experimental decoder-only INT8 GEMMs.
        num_steps:    Diffusion denoise steps (default 10).

    Expected weights dict keys:
        Vision BF16:
            vision_patch_embedding_w (588,1152), vision_patch_embedding_b (1152,),
            vision_position_embedding (256,1152),
            vision_pre_attn_norm_w[L], vision_pre_attn_norm_b[L],
            vision_pre_ffn_norm_w[L], vision_pre_ffn_norm_b[L],
            vision_attn_qkv_b[L], vision_attn_o_b[L],
            vision_ffn_up_b[L], vision_ffn_down_b[L],
            vision_final_norm_w, vision_final_norm_b,
            encoder_multi_modal_projector_b,
        Vision FP8 (each entry is (fp8_ptr, scale_ptr) tuple):
            fp8.vision_attn_qkv_w_{0..26}, fp8.vision_attn_o_w_{0..26},
            fp8.vision_ffn_up_w_{0..26},   fp8.vision_ffn_down_w_{0..26},
            fp8.vision_projector_w,
        Encoder FP8:
            fp8.encoder_attn_qkv_w_{0..17}, fp8.encoder_attn_o_w_{0..17},
            fp8.encoder_ffn_gate_up_w_{0..17}  (merged gate+up: (D,2H)),
            fp8.encoder_ffn_down_w_{0..17},
        Decoder BF16:
            decoder_time_mlp_in_w/b, decoder_time_mlp_out_w/b,
            decoder_time_embeds (10,1024),
            decoder_pre_attn_norm_mod_w/b[L], decoder_pre_ffn_norm_mod_w/b[L],
            decoder_final_norm_mod_w/b,
            decoder_action_in_proj_w/b,
            decoder_action_out_proj_w/b   (frontend MUST pre-scale by -1/num_steps),
        Decoder FP8:
            fp8.decoder_attn_qkv_w_{0..17}, fp8.decoder_attn_o_w_{0..17},
            fp8.decoder_ffn_gate_up_w_{0..17}, fp8.decoder_ffn_down_w_{0..17},
        Decoder INT8:
            int8.decoder_attn_qkv_w_{0..17}, int8.decoder_attn_o_w_{0..17},
            int8.decoder_ffn_gate_w_{0..17}, int8.decoder_ffn_up_w_{0..17},
            int8.decoder_ffn_down_w_{0..17},
        Language (rebound per-prompt by frontend):
            language_embeds_ptr   — pointer to bf16 (max_prompt_len, 2048) buffer
    """

    # Epsilon of the BF16 path's SigLIP layer norms.
    _siglip_ln_eps = 1e-5

    # Megakernel mode uses specialized prefix operators and a persistent
    # decoder. Graphs reference their resources for the pipeline lifetime.
    _mega_requested = False
    _mega = None
    _mega_prefix = None

    def __init__(self, gemm, fvk, attn_backend, weights, *,
                 num_views: int, max_prompt_len: int,
                 chunk_size: int = NUM_STEPS_DEFAULT,
                 use_fp8: bool = True, use_fp8_decoder: bool = True,
                 use_int8_decoder: bool = False,
                 use_int8_encoder: bool = False,
                 use_int8_vision: bool = False,
                 use_int8_vision_static: bool = False,
                 vision_pool_factor: int = 1,
                 vision_num_layers: int = VIS_L,
                 num_steps: int = NUM_STEPS_DEFAULT,
                 fixed_shape: bool = False,
                 denoise_trace: bool = False,
                 prefix_export: bool = False,
                 decoder_kernel: str | None = None,
                 prefix_precision: str = "fp8",
                 sde: bool = False,
                 decoder_precision: str = "fp8",
                 kernel_mode: str | None = None):
        if kernel_mode is None:
            kernel_mode = decoder_kernel if decoder_kernel is not None else "cublaslt"
        elif decoder_kernel is not None and kernel_mode.lower() != decoder_kernel.lower():
            raise ValueError("Conflicting kernel_mode and decoder_kernel. Set only one kernel mode.")
        self.gemm = gemm
        self.fvk = fvk
        self.attn = attn_backend
        self.weights = weights
        # Denoise trace: record every denoising step's input x_s and its
        # increment delta_s into two extra buffers. The copies are issued
        # inside transformer_decoder, so they are captured into the graph
        # with everything else; off by default, in which case the default
        # graph is byte-identical to a pipeline built without the option.
        self.denoise_trace = bool(denoise_trace)
        # Prefix export: after the encoder, copy the final Gemma-2B hidden
        # state (vision + language tokens) into a separate buffer so a
        # consumer can pool it as a feature (value functions). Captured
        # into the graph like the trace; off by default.
        self.prefix_export = bool(prefix_export)
        # Stochastic sampler: every denoising step adds sigma[step] * eps[step]
        # on top of the flow increment (eps and sigma live in device buffers
        # written per call; sigma == 0 reproduces the ODE sampler bit for bit,
        # so one captured graph serves both).
        self.sde = bool(sde)
        if self.sde and not hasattr(fvk, "pi05_sde_residual_add"):
            raise RuntimeError("sde=True requires FLASHRT_ENABLE_PI05_SDE=ON")

        # Fixed-shape state-prompt mode: one captured graph at the MAX prompt
        # length serves every length via seqused masking + devpos K/V append.
        # The attention backend masks padded keys; this pipeline appends the
        # decoder K/V right after the valid prefix. set_fixed_shape validates
        # the FA2 seqused path is available (fail-fast for fixed pipelines).
        # NOTE: the backend is SHARED across pipelines, so the frontend re-syncs
        # backend.set_fixed_shape(active_pipeline._fixed_shape) on every prompt
        # — this build-time call must not be relied on for run-time mode.
        self._fixed_shape = bool(fixed_shape)
        self.attn.set_fixed_shape(self._fixed_shape)

        self.num_views = int(num_views)
        self.max_prompt_len = int(max_prompt_len)
        self.chunk_size = int(chunk_size)
        self.num_steps = int(num_steps)
        self.use_fp8 = bool(use_fp8)
        self.use_fp8_decoder = bool(use_fp8_decoder)
        self.use_int8_decoder = bool(use_int8_decoder)
        self.use_int8_encoder = bool(use_int8_encoder)
        self.use_int8_vision = bool(use_int8_vision)
        # Static INT8 vision: uses pre-calibrated per-layer per-tensor scales.
        # Eliminates the per-row amax reduction → 1 quantize kernel vs 3.
        # Scales are collected once during calibrate_int8_vision_static().
        self.use_int8_vision_static = bool(use_int8_vision_static)
        self.vis_int8_static_scales: dict = {}   # name → CudaBuffer(1, FP32)
        self.vis_int8_static_calibrated = False
        # Encoder INT8 static-rowwise: after calibration, the per-row scale
        # buffers populated by quantize_int8_rowwise during the calibration
        # forward are *frozen* and reused on every subsequent inference. The
        # hot-path quantize switches from rowwise (3-pass over data, with a
        # per-row amax warp+block reduction) to rowwise_static (1-pass, no
        # reduction). Saves ~4-8 ms/inference on the encoder activation
        # quantize calls. The scales are accurate for input distributions
        # similar to the calibration sample; for prompt rows they are exact
        # (prompt is fixed at set_prompt time), for vision rows they assume
        # camera-similarity. Toggle via FVK_PI05_RTX_INT8_ENCODER_STATIC=1.
        # Default off until cosine validation passes on the target setup.
        self.int8_encoder_static_calibrated = False
        self.vision_pool_factor = int(vision_pool_factor)
        self.vision_num_layers = int(vision_num_layers)
        if self.num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {self.num_steps}")
        if self.vision_pool_factor not in (1, 2, 4):
            raise ValueError(
                "vision_pool_factor must be one of {1, 2, 4}; "
                f"got {self.vision_pool_factor}")
        if not 1 <= self.vision_num_layers <= VIS_L:
            raise ValueError(
                f"vision_num_layers must be in [1, {VIS_L}], "
                f"got {self.vision_num_layers}")
        self.fp8_layout = weights.get("fp8_layout", "kn")
        if self.fp8_layout not in ("kn", "nk"):
            raise ValueError(f"unsupported FP8 layout: {self.fp8_layout!r}")
        self.hardware = weights.get("hardware")
        self._strict_visual_fusion = os.environ.get("FLASHRT_PI05_STRICT_VISUAL", "0") == "1"
        if self._strict_visual_fusion:
            required = ("pi05_strict_visual_available", "qkv_split_bias_bf16",
                        "pi05_projector_bias_rms_norm_int8")
            if any(not callable(getattr(fvk, name, None)) for name in required):
                raise RuntimeError("Pi0.5 strict visual fusion: rebuild the extension with "
                                   "FLASHRT_ENABLE_PI05_STRICT_VISUAL_SM87=ON")
            if not fvk.pi05_strict_visual_available():
                raise RuntimeError("Pi0.5 strict visual fusion was not built; enable "
                                   "FLASHRT_ENABLE_PI05_STRICT_VISUAL_SM87=ON on SM87")
            if (type(self) is not Pi05Pipeline
                    or self.use_fp8 or self.use_int8_vision or self.use_int8_vision_static
                    or not self.use_int8_encoder or not self.use_int8_decoder
                    or self._fixed_shape or self.vision_pool_factor != 1
                    or os.environ.get("FVK_PI05_RTX_INT8_ENCODER_STATIC", "0") == "1"):
                raise ValueError("Pi0.5 strict visual fusion requires the single-policy pipeline, "
                                 "BF16 vision, dynamic INT8 encoder+decoder, pool=1 "
                                 "and exact prompt lengths")
        self._autotune_fp8_nt = _fp8_nt_autotune_enabled(
            self.hardware, self.fp8_layout)
        if self.fp8_layout == "nk" and not self._autotune_fp8_nt:
            logger.info(
                "Skipping FP8 NT top-N autotune for hardware=%s; keeping "
                "cuBLASLt heuristic top-1 algorithm. Set "
                "FLASHRT_FP8_NT_AUTOTUNE=force to override.",
                self.hardware or "unknown")

        # Derived sizes
        # vision_seq: full SigLIP token count (pre-pooling) — used for SigLIP buffers
        # vision_seq_enc: token count fed to the Gemma encoder (post-pooling)
        self.vision_seq = self.num_views * VIS_SEQ_PER_VIEW
        pf = self.vision_pool_factor
        self.vision_seq_enc = self.vision_seq // (pf * pf)
        self.encoder_seq_len = self.vision_seq_enc + self.max_prompt_len
        self.total_kv = self.encoder_seq_len + self.chunk_size

        # Attention pointers (owned by attn_backend)
        self._attn_ptrs = attn_backend.get_ptrs()
        self._enc_kv_layer_stride = self._attn_ptrs["enc_k_layer_stride_bytes"]

        # Allocate internal buffers (all CudaBuffer, all BF16 unless noted)
        self.bufs = self._allocate_buffers()

        # RoPE table (max positions = encoder_seq_len + chunk_size)
        self._build_rope_table()

        # valid_encoder_len placeholder — updated per forward
        _valid_len = np.array([self.vision_seq + 1], dtype=np.int32)
        self.bufs["valid_encoder_len"] = CudaBuffer.from_numpy(_valid_len)

        # Pre-allocated RMS norm "ones" weight vectors (REAL BF16 bit pattern)
        _ones_2048 = np.ones(ENC_D, dtype=BF16_NP)
        _ones_1024 = np.ones(DEC_D, dtype=BF16_NP)
        self._rms_ones_enc = CudaBuffer.from_numpy(_ones_2048)
        self._rms_ones_dec = CudaBuffer.from_numpy(_ones_1024)

        # FP8 activation scratch buffers + per-layer static scales
        self.fp8_act_scales = {}  # name -> CudaBuffer(1, fp32)
        self.fp8_calibrated = False
        # Device-side prompt embedding (set_language_tokens), allocated on first use.
        self._lang_ids_buf = None
        self._lang_text_rows = None
        # Set once autotune_gemms() has benchmarked this pipeline's (fixed) GEMM
        # shapes, so repeat calls (frontend + record_infer_graph) are no-ops.
        self._gemms_autotuned = False
        self._fp8_current_decoder_step = -1
        self._allocate_fp8_scratch()
        # Both skinny and mega use the calibrated skinny decoder resources.
        # Mega additionally selects the specialized NVFP4 prefix below.
        self._skinny = self._init_skinny_decoder(kernel_mode)
        # NVFP4 decoder: the skinny family's GEMMs on block-scaled 4-bit
        # weights and activations; the consumers emit NVFP4 directly.
        self._dec_fp4 = self._init_decoder_nvfp4(decoder_precision)
        if self._skinny and self._dec_fp4:
            self._skinny_attn_tiles = self._SKINNY_ATTN_WIDE_TILES_NVFP4
        self._mega_requested = (kernel_mode or "").lower() == "mega"
        if self._mega_requested and (not self._dec_fp4 or (prefix_precision or "").lower() != "nvfp4"):
            raise ValueError("kernel_mode='mega' requires both NVFP4 tiers. "
                             "Set prefix_precision and decoder_precision to 'nvfp4'.")
        # NVFP4 prefix FFNs: SigLIP and Gemma FFNs on block-scaled 4-bit
        # operands with the quantization fused into their producers; the
        # attention projections keep the calibrated FP8 path.
        self._ffn_fp4 = self._init_ffn_nvfp4(prefix_precision)
        self.int8_act_scales = {}  # name -> CudaBuffer(rows, fp32), runtime-dynamic
        self._allocate_int8_scratch()
        self._allocate_encoder_int8_scratch()
        self._allocate_vision_int8_static_scratch()

        # Pre-computed decoder style params — frontend pre-computes these in
        # its native framework and passes raw bf16 bytes; see frontend's
        # ``_precompute_decoder_styles_numpy`` helper.
        self._upload_precomputed_styles()

        # CUDA graph state (set by record_infer_graph)
        self._graph = None
        self._decoder_only_graph = None  # for temporal K/V caching
        self._graph_stream = None  # ctypes.c_void_p
        from flash_rt.core.cuda_buffer import _cudart
        self._cudart = _cudart
        # Only the single-sample RTX pipeline has this layout. Decide once,
        # independently of a later decoder fallback on a particular graph.
        if type(self) is Pi05Pipeline and self._mega_requested and self._ffn_fp4:
            from flash_rt.models.pi05.mega_prefix import PrefixOperators
            self._mega_prefix = PrefixOperators.create(_cudart)

        # Pre-expand vision position embedding across num_views (see
        # ``vision_encoder``'s patch embed path). Blackwell uses
        # ``torch.expand().reshape()`` which creates an ad-hoc contiguous
        # copy; we do the same by replicating the (256, VIS_D) pos_emb
        # ``num_views`` times into a dedicated pipeline buffer so we can
        # feed it to the BF16 ``bias_residual`` kernel. ``fvk.patch_embed_bias_pos``
        # is FP16-only and cannot be used for BF16 data.
        self._build_pos_embed_expanded()

    # ══════════════════════════════════════════════════════════════════
    #   Buffer allocation
    # ══════════════════════════════════════════════════════════════════

    def _allocate_buffers(self) -> dict:
        """Allocate all pipeline working buffers as CudaBuffer."""
        nv = self.num_views
        vs = self.vision_seq
        es = self.encoder_seq_len
        ds = self.chunk_size
        B = {}

        # ── Vision (SigLIP) ──
        # observation_images_normalized is the input slot; frontend writes here.
        B["observation_images_normalized"] = CudaBuffer.device_empty(
            nv * 224 * 224 * 3, BF16)
        # Patch-embedded + residual stream (full pre-pool token count)
        B["vision_x"] = CudaBuffer.device_empty(vs * VIS_D, BF16)
        B["vision_x_norm"] = CudaBuffer.device_empty(vs * VIS_D, BF16)
        # Pooled vision tokens fed to the Gemma encoder (== vision_x when pool_factor=1)
        vs_enc = self.vision_seq_enc
        if self.vision_pool_factor > 1:
            B["vision_x_pooled"] = CudaBuffer.device_empty(vs_enc * VIS_D, BF16)
        else:
            B["vision_x_pooled"] = B["vision_x"]  # no-op alias
        B["vision_QKV"] = CudaBuffer.device_empty(vs * 3 * VIS_D, BF16)
        B["vision_hidden"] = CudaBuffer.device_empty(vs * VIS_H, BF16)
        # Position embedding expanded (nv * 256, 1152) — built once, reused
        B["vision_pos_embed_expanded"] = CudaBuffer.device_empty(vs * VIS_D, BF16)

        # ── Encoder (Gemma-2B) ──
        B["encoder_rope_weights"] = CudaBuffer.device_empty(es * 2 * ENC_HD // 2, BF16)
        # (Sized conservatively: encoder_seq_len * 256 bf16 elements.)
        B["encoder_x"] = CudaBuffer.device_empty(es * ENC_D, BF16)
        B["encoder_x_norm"] = CudaBuffer.device_empty(es * ENC_D, BF16)
        B["encoder_QKV"] = CudaBuffer.device_empty(es * (ENC_NH + 2 * ENC_NKV) * ENC_HD, BF16)
        B["encoder_hidden"] = CudaBuffer.device_empty(es * ENC_H, BF16)
        # Merged gate/up buffer, reused as up-projection scratch for INT8.
        B["encoder_gate_merged"] = CudaBuffer.device_empty(es * 2 * ENC_H, BF16)
        # Separate gate projection for INT8.
        B["encoder_gate_buf"] = CudaBuffer.device_empty(es * ENC_H, BF16)

        # ── Decoder (Gemma-300M) ──
        B["decoder_rope_weights"] = CudaBuffer.device_empty(ds * 256, BF16)
        B["decoder_x"] = CudaBuffer.device_empty(ds * DEC_D, BF16)
        B["decoder_action_buf"] = CudaBuffer.device_empty(ds * ACTION_DIM, BF16)
        # Pre-computed per-step, per-layer style params (BF16)
        B["decoder_time_emb"] = CudaBuffer.device_empty(
            self.num_steps * ds * DEC_D, BF16)
        B["decoder_style_attn"] = CudaBuffer.device_empty(
            self.num_steps * DEC_L * ds * 3 * DEC_D, BF16)
        B["decoder_style_ffn"] = CudaBuffer.device_empty(
            self.num_steps * DEC_L * ds * 3 * DEC_D, BF16)
        B["decoder_style_final"] = CudaBuffer.device_empty(
            self.num_steps * ds * 3 * DEC_D, BF16)
        B["decoder_QKV"] = CudaBuffer.device_empty(
            ds * (DEC_NH + 2 * DEC_NKV) * DEC_HD, BF16)
        B["decoder_hidden"] = CudaBuffer.device_empty(ds * DEC_H, BF16)
        # Merged gate/up buffer, reused as up-projection scratch for INT8.
        B["decoder_gate_merged"] = CudaBuffer.device_empty(ds * 2 * DEC_H, BF16)
        # Separate gate projection for INT8.
        B["decoder_gate_buf"] = CudaBuffer.device_empty(ds * DEC_H, BF16)
        B["diffusion_noise"] = CudaBuffer.device_empty(ds * ACTION_DIM, BF16)
        # Optional RTC-prefix conditioning slot. It is only read by the
        # explicit rtc-prefix action graph, not by the default full graph.
        B["rtc_prev_action_chunk"] = CudaBuffer.device_empty(
            ds * ACTION_DIM, BF16)
        # Optional full RTC-guidance controls. These are producer hot inputs
        # for a future VJP-guided action graph; default/prefix graphs ignore
        # them and therefore keep byte-identical behavior.
        B["rtc_prefix_weights"] = CudaBuffer.device_empty(ds, FP32)
        B["rtc_guidance_weight"] = CudaBuffer.device_empty(1, FP32)
        if self.denoise_trace:
            self._allocate_denoise_trace_buffers(B, ds)
        if self.sde:
            self._allocate_sde_buffers(B, ds)
        if self.prefix_export:
            B["prefix_hidden"] = CudaBuffer.device_empty(es * ENC_D, BF16)
        # Decoder scratch for ada_rms_norm output + gate
        B["x_normed_buf"] = CudaBuffer.device_empty(ds * DEC_D, BF16)
        B["gate_buf"] = CudaBuffer.device_empty(ds * DEC_D, BF16)
        # Scratch for vision patch im2col output (BF16 (nv*256, 588))
        B["vision_patches"] = CudaBuffer.device_empty(vs * VIS_PATCH_FLAT, BF16)

        return B

    def _allocate_fp8_scratch(self) -> None:
        """Allocate reusable FP8 activation scratch + scale buffers."""
        if not self.use_fp8:
            return
        B = self.bufs
        vs = self.vision_seq
        es = self.encoder_seq_len
        ds = self.chunk_size

        # Vision FP8 scratch — sized for D=1152 and H=4304
        B["vis_act_fp8"] = CudaBuffer.device_zeros(vs * VIS_D, FP8)
        B["vis_act_fp8_large"] = CudaBuffer.device_zeros(vs * VIS_H, FP8)
        B["vis_act_scale"] = CudaBuffer.device_zeros(1, FP32)

        # Encoder FP8 scratch — D=2048, H_merged=32768 (2*16384)
        B["enc_act_fp8"] = CudaBuffer.device_zeros(es * ENC_D, FP8)
        B["enc_act_fp8_large"] = CudaBuffer.device_zeros(es * 2 * ENC_H, FP8)
        B["enc_act_scale"] = CudaBuffer.device_zeros(1, FP32)

        # Decoder FP8 scratch — D=1024, H_merged=8192
        B["dec_act_fp8"] = CudaBuffer.device_zeros(ds * DEC_D, FP8)
        B["dec_act_fp8_large"] = CudaBuffer.device_zeros(ds * 2 * DEC_H, FP8)
        B["dec_act_scale"] = CudaBuffer.device_zeros(1, FP32)

    def _allocate_int8_scratch(self) -> None:
        """Allocate reusable INT8 activation scratch for the decoder path."""
        if not self.use_int8_decoder:
            return
        B = self.bufs
        ds = self.chunk_size
        B["dec_act_int8"] = CudaBuffer.device_zeros(ds * DEC_D, INT8)
        B["dec_act_int8_large"] = CudaBuffer.device_zeros(ds * 2 * DEC_H, INT8)

    def _allocate_vision_int8_static_scratch(self) -> None:
        """Allocate INT8 activation scratch for static-scale vision path.

        Reuses the encoder INT8 scratch buffers (vision runs before encoder,
        sizes fit: vis_seq=512 × VIS_D=1152 < enc_seq × ENC_D).
        Only allocates the scratch if static vision INT8 is enabled.
        """
        if not self.use_int8_vision_static:
            return
        # Ensure encoder scratch exists (also needed for static vision INT8)
        B = self.bufs
        es = self.encoder_seq_len
        if "enc_act_int8" not in B:
            B["enc_act_int8"] = CudaBuffer.device_zeros(es * ENC_D, INT8)
        if "enc_act_int8_large" not in B:
            B["enc_act_int8_large"] = CudaBuffer.device_zeros(es * ENC_H, INT8)

    def _allocate_encoder_int8_scratch(self) -> None:
        """Allocate reusable INT8 activation scratch for encoder + vision paths.

        Vision runs before encoder and reuses these same buffers (sequential,
        never concurrent). Vision shapes always fit within the encoder-sized
        scratch (VIS_D=1152 < ENC_D=2048, VIS_H=4304 < ENC_H=16384).

        Two sizes:
          enc_act_int8       — (es * ENC_D) INT8: covers encoder QKV/O/gate_up
                               and vision QKV/O/up (K ≤ ENC_D)
          enc_act_int8_large — (es * ENC_H) INT8: covers encoder down
                               and vision down (K ≤ ENC_H)
        """
        if not (self.use_int8_encoder or self.use_int8_vision):
            return
        B = self.bufs
        es = self.encoder_seq_len
        B["enc_act_int8"] = CudaBuffer.device_zeros(es * ENC_D, INT8)
        B["enc_act_int8_large"] = CudaBuffer.device_zeros(es * ENC_H, INT8)

    # ══════════════════════════════════════════════════════════════════
    #   RoPE table
    # ══════════════════════════════════════════════════════════════════

    def _build_rope_table(self) -> None:
        """Build the BF16 interleaved cos/sin RoPE table (max_pos, 256).

        The encoder uses the prefix of the table. The decoder uses a slice
        starting at the current valid prefix length.
        """
        max_pos = self.encoder_seq_len + self.chunk_size
        inv_freq = 1.0 / (10000 ** (np.arange(0, 256, 2, dtype=np.float64) / 256))
        positions = np.arange(max_pos, dtype=np.float64)
        phase = positions[:, None] * inv_freq[None, :]  # (max_pos, 128)
        cos = np.cos(phase).astype(BF16_NP)
        sin = np.sin(phase).astype(BF16_NP)
        # Interleaved [cos0, sin0, cos1, sin1, ...] → (max_pos, 256)
        self._upload_rope_table(np.stack([cos, sin], axis=-1).reshape(max_pos, 256))

    def _upload_rope_table(self, interleaved: np.ndarray) -> None:
        self._rope_table_np = interleaved

        # Keep the suffix rows on device in fixed-shape mode so the decoder
        # can copy its current slice on the replay stream.
        enc_rope_slice = interleaved if self._fixed_shape else interleaved[:self.encoder_seq_len]
        # Need to allocate a correctly-sized CudaBuffer, overwriting the placeholder
        self.bufs["encoder_rope_weights"] = CudaBuffer.from_numpy(
            np.ascontiguousarray(enc_rope_slice))

        # Decoder RoPE: placeholder, will be overwritten per-prompt.
        # Decoder suffix positions start after the valid prefix tokens.
        # This mirrors openpi's ``prefix_offsets + cumsum(suffix_mask) - 1``:
        # the first action token is at position ``vision_seq_enc + prompt_len``.
        # Use vision_seq_enc (not vision_seq) so the rope table isn't overrun
        # when vision_pool_factor > 1.
        dec_rope_slice = interleaved[
            self.vision_seq_enc : self.vision_seq_enc + self.chunk_size]
        self.bufs["decoder_rope_weights"] = CudaBuffer.from_numpy(
            np.ascontiguousarray(dec_rope_slice))

    def _set_decoder_rope_for_prompt(
            self, prompt_len: int, *, stream: ctypes.c_void_p | None = None) -> None:
        """Update ``decoder_rope_weights`` for a new prompt length."""
        start = self.vision_seq_enc + prompt_len
        decoder_rope = self.bufs["decoder_rope_weights"]
        if stream is None:
            end = start + self.chunk_size
            decoder_rope.upload(np.ascontiguousarray(self._rope_table_np[start:end]))
        else:
            table_ptr = self.bufs["encoder_rope_weights"].ptr.value
            offset = start * self._rope_table_np.strides[0]
            _check_cuda(self._cudart.cudaMemcpyAsync(
                decoder_rope.ptr, ctypes.c_void_p(table_ptr + offset),
                decoder_rope.nbytes, 3, stream), "decoder RoPE copy")

    def _build_pos_embed_expanded(self) -> None:
        """Replicate (256, VIS_D) pos_emb ``num_views`` times into a pipeline buffer.

        The source pos_emb comes from the frontend as a raw device pointer
        and is BF16 ``(256, VIS_D)``. We D2D-copy it num_views times into
        a pipeline-owned contiguous (num_views*256, VIS_D) BF16 buffer so
        that ``bias_residual`` can read it as a flat row-major tensor.
        """
        pos_src_ptr = self.weights["vision_position_embedding"]
        per_view_nbytes = VIS_SEQ_PER_VIEW * VIS_D * 2  # bf16 = 2 bytes
        dst_buf = self.bufs["vision_pos_embed_expanded"]
        assert dst_buf.nbytes == self.num_views * per_view_nbytes
        for v in range(self.num_views):
            self._cudart.cudaMemcpy(
                ctypes.c_void_p(dst_buf.ptr.value + v * per_view_nbytes),
                ctypes.c_void_p(pos_src_ptr),
                per_view_nbytes, 3)  # D2D
        self._cudart.cudaDeviceSynchronize()

    # ══════════════════════════════════════════════════════════════════
    #   Helpers
    # ══════════════════════════════════════════════════════════════════

    @staticmethod
    def _p(buf) -> int:
        """Extract int pointer from a CudaBuffer."""
        return buf.ptr.value

    def _weight_fp8(self, name: str) -> tuple[int, int]:
        """Look up an FP8-quantized weight: returns (data_ptr, scale_ptr)."""
        return self.weights["fp8"][name]

    def _weight_int8(self, name: str) -> tuple[int, int]:
        """Look up an INT8-quantized weight: returns (data_ptr, scale_ptr)."""
        return self.weights["int8"][name]

    def _fp8_matmul(self, act_fp8_ptr: int, weight_fp8_ptr: int,
                    out_bf16_ptr: int, M: int, N: int, K: int,
                    act_scale_ptr: int, weight_scale_ptr: int,
                    stream: int) -> None:
        """Dispatch the FP8 GEMM for the selected weight layout."""
        if self.fp8_layout == "nk":
            self.gemm.fp8_nt_dev(
                act_fp8_ptr, weight_fp8_ptr, out_bf16_ptr,
                M, N, K, act_scale_ptr, weight_scale_ptr, stream=stream)
        else:
            self.gemm.fp8_nn_dev(
                act_fp8_ptr, weight_fp8_ptr, out_bf16_ptr,
                M, N, K, act_scale_ptr, weight_scale_ptr, stream=stream)

    def _autotune_fp8_matmul(self, act_fp8_ptr: int, weight_fp8_ptr: int,
                             out_bf16_ptr: int, M: int, N: int, K: int,
                             act_scale_ptr: int, weight_scale_ptr: int) -> None:
        """Autotune the FP8 GEMM for the selected weight layout."""
        if self.fp8_layout == "nk":
            if not getattr(self, "_autotune_fp8_nt", True):
                return
            self.gemm.autotune_fp8_nt_dev(
                act_fp8_ptr, weight_fp8_ptr, out_bf16_ptr,
                M, N, K, act_scale_ptr, weight_scale_ptr)
        else:
            self.gemm.autotune_fp8_nn_dev(
                act_fp8_ptr, weight_fp8_ptr, out_bf16_ptr,
                M, N, K, act_scale_ptr, weight_scale_ptr)

    def _upload_precomputed_styles(self) -> None:
        """Upload frontend-precomputed decoder style/time buffers.

        Expects ``self.weights['precomputed']`` dict with keys (numpy
        arrays, dtype = BF16-equivalent, 2 bytes per element):
            time_emb      — (num_steps, chunk_size, DEC_D)
            style_attn    — (num_steps, DEC_L, chunk_size, 3*DEC_D)
            style_ffn     — (num_steps, DEC_L, chunk_size, 3*DEC_D)
            style_final   — (num_steps, chunk_size, 3*DEC_D)
        """
        pre = self.weights["precomputed"]
        self.bufs["decoder_time_emb"].upload(
            np.ascontiguousarray(pre["time_emb"]))
        self.bufs["decoder_style_attn"].upload(
            np.ascontiguousarray(pre["style_attn"]))
        self.bufs["decoder_style_ffn"].upload(
            np.ascontiguousarray(pre["style_ffn"]))
        self.bufs["decoder_style_final"].upload(
            np.ascontiguousarray(pre["style_final"]))

    def _style_slice_ptr(self, buf_name: str, step: int,
                         layer: int | None = None) -> int:
        """Compute the device pointer of a per-step (per-layer) style slice.

        Layout (bf16, 2 bytes per element):
            style_attn/ffn: (num_steps, DEC_L, chunk_size, 3*DEC_D)
                            slice ``[step, layer]`` has nbytes = chunk * 3*D * 2
            style_final:   (num_steps, chunk_size, 3*DEC_D)
                            slice ``[step]`` has nbytes = chunk * 3*D * 2
            time_emb:      (num_steps, chunk_size, DEC_D)
                            slice ``[step]`` has nbytes = chunk * D * 2
        """
        base = self.bufs[buf_name].ptr.value
        ds = self.chunk_size
        if buf_name == "decoder_time_emb":
            return base + step * ds * DEC_D * 2
        if buf_name == "decoder_style_final":
            return base + step * ds * 3 * DEC_D * 2
        # style_attn / style_ffn
        per_layer = ds * 3 * DEC_D * 2
        per_step = DEC_L * per_layer
        return base + step * per_step + layer * per_layer

    def _enc_kv_layer_ptrs(self, layer: int, offset_tokens: int = 0) -> tuple[int, int]:
        """Compute (K_ptr, V_ptr) for encoder/decoder cross-attn layer cache.

        The attention backend owns ``enc_K`` / ``enc_V`` as
        ``(num_enc_layers, total_kv_max, 1, HD) bf16``. We compute the
        per-layer slice plus an optional token offset (used by the decoder
        which writes into ``[enc_seq : enc_seq+dec_seq]``).
        """
        k_base = self._attn_ptrs["enc_K"]
        v_base = self._attn_ptrs["enc_V"]
        layer_stride = self._enc_kv_layer_stride  # bytes
        token_offset_bytes = offset_tokens * ENC_NKV * ENC_HD * 2  # bf16
        return (k_base + layer * layer_stride + token_offset_bytes,
                v_base + layer * layer_stride + token_offset_bytes)

    # ══════════════════════════════════════════════════════════════════
    #   FP8 GEMM helpers
    # ══════════════════════════════════════════════════════════════════

    def _fp8_scale_buf(self, name: str) -> CudaBuffer:
        """Get (lazy-allocate) the per-layer FP8 activation scale buffer."""
        buf = self.fp8_act_scales.get(name)
        if buf is None:
            buf = _cleared_scale_buf(1)
            self.fp8_act_scales[name] = buf
        return buf

    def _fp8_decoder_step_scale_name(self, weight_name: str, step: int | None = None) -> str:
        if step is None:
            step = getattr(self, "_fp8_current_decoder_step", -1)
        if step >= 0 and weight_name.startswith("decoder_"):
            return f"{weight_name}__step_{step}"
        return weight_name

    def _fp8_static_scale_ptr(self, weight_name: str, *, step: int | None = None) -> int:
        step_name = self._fp8_decoder_step_scale_name(weight_name, step)
        buf = self.fp8_act_scales.get(step_name)
        if buf is None:
            buf = self.fp8_act_scales[weight_name]
        return buf.ptr.value

    def _pick_fp8_scratch(self, weight_name: str, act_n: int) -> tuple[int, int]:
        """Return (act_fp8_ptr, act_scale_ptr) scratch for the right domain.

        Chooses between vision/encoder/decoder FP8 scratch buffers based on
        the weight name prefix, and between the small and large variant
        based on ``act_n`` (number of elements to quantize).
        """
        B = self.bufs
        if weight_name.startswith("vision_") or weight_name == "vision_projector_w":
            small = B["vis_act_fp8"]
            large = B["vis_act_fp8_large"]
            scratch_scale = B["vis_act_scale"]
        elif weight_name.startswith("encoder_"):
            small = B["enc_act_fp8"]
            large = B["enc_act_fp8_large"]
            scratch_scale = B["enc_act_scale"]
        else:
            small = B["dec_act_fp8"]
            large = B["dec_act_fp8_large"]
            scratch_scale = B["dec_act_scale"]
        buf = small if act_n <= (small.nbytes // 1) else large
        return buf.ptr.value, scratch_scale.ptr.value

    def _int8_scale_buf(self, name: str, rows: int) -> CudaBuffer:
        """Get (lazy-allocate) the per-row INT8 activation scale buffer."""
        buf = self.int8_act_scales.get(name)
        if buf is None:
            buf = _cleared_scale_buf(rows)
            self.int8_act_scales[name] = buf
        elif (buf.nbytes // np.dtype(FP32).itemsize) < rows:
            raise ValueError(
                f"int8 scale buffer for {name} is too small: "
                f"{buf.nbytes // np.dtype(FP32).itemsize} < {rows}")
        return buf

    def _pick_int8_scratch(self, act_n: int) -> int:
        """Return the decoder INT8 scratch buffer large enough for ``act_n``."""
        B = self.bufs
        small = B["dec_act_int8"]
        large = B["dec_act_int8_large"]
        buf = small if act_n <= (small.nbytes // np.dtype(INT8).itemsize) else large
        return buf.ptr.value

    def _pick_enc_int8_scratch(self, act_n: int) -> int:
        """Return the encoder INT8 scratch buffer large enough for ``act_n``."""
        B = self.bufs
        small = B["enc_act_int8"]
        large = B["enc_act_int8_large"]
        buf = small if act_n <= (small.nbytes // np.dtype(INT8).itemsize) else large
        return buf.ptr.value

    def _vis_static_scale(self, name: str) -> CudaBuffer:
        """Lazy-allocate per-site vision static INT8 scale buffer (1 float)."""
        buf = self.vis_int8_static_scales.get(name)
        if buf is None:
            buf = _cleared_scale_buf(1)
            self.vis_int8_static_scales[name] = buf
        return buf

    def _vis_static_int8_gemm(self, x_norm_ptr: int, n: int, site_name: str,
                               weight_name: str, out_ptr: int,
                               M: int, N: int, K: int, stream: int) -> None:
        """Vision static INT8 GEMM: static-scale quantize + CUTLASS INT8.

        During calibration: uses quantize_int8_device (dynamic, writes scale).
        After calibration:  uses quantize_int8_static (element-wise only, no reduction).

        The enc_act_int8 scratch is reused (vision shapes fit within it).
        """
        act_i8_ptr = self._pick_enc_int8_scratch(n)
        scale_buf = self._vis_static_scale(site_name)
        fvk = self.fvk
        if self.vis_int8_static_calibrated:
            fvk.quantize_int8_static(
                x_norm_ptr, act_i8_ptr, scale_buf.ptr.value, n, stream=stream)
        else:
            fvk.quantize_int8_device(
                x_norm_ptr, act_i8_ptr, scale_buf.ptr.value, n, stream=stream)
        self._int8_gemm_fused(
            act_i8_ptr, weight_name, out_ptr, M, N, K, scale_buf.ptr.value, stream)

    def calibrate_int8_vision_static(self, stream: int = 0) -> None:
        """Run one vision forward pass to collect per-site static INT8 scales.

        After this call, each vision site (QKV, O, up, down × 27 layers) has
        a calibrated per-tensor scale stored in vis_int8_static_scales.
        Subsequent inference calls use quantize_int8_static (1 kernel per site).
        """
        if self.vis_int8_static_calibrated:
            return
        # One forward pass with dynamic quantize_int8_device fills all scales
        self.vis_int8_static_calibrated = False
        self.vision_encoder(stream=stream)
        self._cudart.cudaDeviceSynchronize()
        self.vis_int8_static_calibrated = True

    def _enc_int8_gemm(self, act_bf16_ptr: int, act_n: int, weight_name: str,
                       out_bf16_ptr: int, M: int, N: int, K: int, stream: int) -> None:
        """INT8 GEMM for the encoder: rowwise-quantize BF16 activation then CUTLASS.

        Mirrors ``_int8_gemm`` but uses the larger encoder INT8 scratch
        buffers so the decoder path's tiny (chunk=10) scratch is not
        accidentally picked for encoder sequences (~560 rows).

        After ``int8_encoder_static_calibrated`` flips True (set by the
        frontend after the calibration run has populated the per-row
        scale buffers), the hot path uses ``quantize_int8_rowwise_static``
        — single-pass over data, no per-row amax reduction. The CUTLASS
        GEMM still reads per-row scales from the same buffer; we just
        stop overwriting it each call.
        """
        act_i8_ptr = self._pick_enc_int8_scratch(act_n)
        layer_scale = self._int8_scale_buf(weight_name, M)
        if self.int8_encoder_static_calibrated:
            self.fvk.quantize_int8_rowwise_static(
                act_bf16_ptr, act_i8_ptr, layer_scale.ptr.value, M, K, stream=stream)
        else:
            self.fvk.quantize_int8_rowwise(
                act_bf16_ptr, act_i8_ptr, layer_scale.ptr.value, M, K, stream=stream)
        self._int8_gemm_fused(
            act_i8_ptr, weight_name, out_bf16_ptr, M, N, K,
            layer_scale.ptr.value, stream)

    # ══════════════════════════════════════════════════════════════════
    #   Skinny FP8 decoder GEMM family (sm_120a)
    # ══════════════════════════════════════════════════════════════════

    # Tile configuration per (N, K) for chunk-sized row counts, measured on
    # RTX 5090 with cold weights and PDL on (see docs/pi05_decoder_skinny.md).
    _SKINNY_CFG_SMALL_ROWS = {
        ((DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D): 3,   # qkv   64x128
        (DEC_D, DEC_NH * DEC_HD): 6,                   # o     128x256, 8 warps
        (2 * DEC_H, DEC_D): 5,                         # gate_up 64x512
        (DEC_D, DEC_H): 5,                             # down  64x512
    }

    # More rows than one 16-row tile, on the wide variants: per (N, K) the
    # configuration and the 16-row tiles one CTA takes; and the query tiles
    # one attention CTA takes.
    # Chosen on the full graph at chunk 50, every call with fresh inputs
    # (RTX 5090, interleaved A/B against the baseline in the same round).
    _SKINNY_CFG_WIDE_ROWS = {
        ((DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D): (5, 1),   # qkv     64x512, 2 splits
        (DEC_D, DEC_NH * DEC_HD): (7, 2),                   # o       256x256, 8 warps
        (2 * DEC_H, DEC_D): (5, 4),                         # gate_up 64x512
        (DEC_D, DEC_H): (5, 2),                             # down    64x512
    }
    _SKINNY_ATTN_WIDE_TILES = 4          # FP8 decoder
    _SKINNY_ATTN_WIDE_TILES_NVFP4 = 2    # NVFP4 decoder (same A/B)

    def _init_skinny_decoder(self, mode: str) -> bool:
        mode = (mode or "auto").lower()
        if mode not in ("auto", "skinny", "mega", "cublaslt"):
            raise ValueError(f"kernel_mode must be auto|skinny|mega|cublaslt, got {mode!r}")
        if mode == "cublaslt" or not (self.use_fp8 and self.use_fp8_decoder):
            return False
        probe = getattr(self.fvk, "pi05_dec_skinny_available", None)
        available = bool(probe is not None and probe())
        if not available:
            if mode in ("skinny", "mega"):
                raise RuntimeError(
                    f"kernel_mode={mode!r} needs the sm_120a kernel build "
                    "(GPU_ARCH=120, FLASHRT_ENABLE_PI05_SKINNY=ON) on a Blackwell GPU")
            return False
        # Weight rows: the family reads [N, K]; the "kn" layout carries a
        # transposed copy under "<name>__nk" (see the frontend), the "nk"
        # layout uses the tensors as they are.
        fp8_weights = self.weights.get("fp8", {})
        if "decoder_attn_qkv_w_0__nk" in fp8_weights:
            self._skinny_weight_suffix = "__nk"
        elif self.fp8_layout == "nk" or self.weights.get("dec_nvfp4"):
            # NVFP4 decoder weights carry their own [N, K] layout.
            self._skinny_weight_suffix = ""
        else:
            if mode == "skinny":
                raise RuntimeError(
                    "kernel_mode='skinny' needs [N, K] decoder weights; the "
                    "frontend did not provide the transposed copies")
            return False
        self._skinny_pdl = os.environ.get("FLASHRT_PI05_SKINNY_PDL", "1") != "0"
        self._skinny_cfg: dict[tuple[int, int], int] = dict(self._SKINNY_CFG_SMALL_ROWS)
        self._skinny_cfg_wide: dict[tuple[int, int], tuple[int, int]] = dict(self._SKINNY_CFG_WIDE_ROWS)
        self._skinny_attn_tiles = self._SKINNY_ATTN_WIDE_TILES
        # A chunk past one 16-row tile (up to 64 rows), where the frontend
        # asks for it (decoder_wide_rows): the wide variants reuse each
        # weight slice over the tiles (the same partials) and attend up to
        # 64 rows a sample. A batch of short chunks keeps the one-tile
        # kernels and their table, whatever its total rows.
        # FLASHRT_PI05_SKINNY_WIDE=0 keeps the one-tile kernels.
        self._skinny_wide = (bool(self.weights.get("decoder_wide_rows", False))
                             and os.environ.get("FLASHRT_PI05_SKINNY_WIDE", "1") != "0"
                             and hasattr(self.fvk, "pi05_dec_skinny_wide_gemm")
                             and self.chunk_size > 16)
        self._skinny_partials: CudaBuffer | None = None
        self._skinny_partials_rows = 0
        self._skinny_ensure_partials(self.chunk_size)
        # Split-KV cross-attention joining the PDL chain
        # (FLASHRT_PI05_SKINNY_ATTN=0 keeps the FlashAttention-2 pair).
        # Needs the packed decoder output buffer and a chunk of <= 16 rows
        # (<= 64 with the wide variants).
        attn_on = (os.environ.get("FLASHRT_PI05_SKINNY_ATTN", "1") != "0"
                   and bool(self._attn_ptrs.get("dec_O", 0)))
        self._skinny_attn_wide = attn_on and self._skinny_wide and self.chunk_size <= 64
        self._skinny_attn = attn_on and (self._skinny_attn_wide or (
            hasattr(self.fvk, "pi05_dec_skinny_attn") and self.chunk_size <= 16))
        self._skinny_attn_scratch: CudaBuffer | None = None
        self._skinny_attn_counters: CudaBuffer | None = None
        self._skinny_attn_samples = 0
        if self._skinny_attn:
            self._skinny_ensure_attn_scratch(1)
        return True

    def _skinny_ensure_attn_scratch(self, samples: int) -> None:
        """Size the split-KV partial scratch and counters for ``samples``
        batch slots (before capture; the batched pipeline calls it with B)."""
        if samples <= self._skinny_attn_samples:
            return
        kv_len = self.encoder_seq_len + self.chunk_size
        prefix = "pi05_dec_skinny_wide_attn" if self._skinny_attn_wide else "pi05_dec_skinny_attn"
        splits = getattr(self.fvk, prefix + "_splits")(kv_len)
        floats = getattr(self.fvk, prefix + "_scratch_floats")(splits, samples, DEC_NH)
        self._skinny_attn_scratch = CudaBuffer.device_zeros(int(floats), FP32)
        self._skinny_attn_counters = CudaBuffer.device_zeros(samples * DEC_NH, INT32)
        self._skinny_attn_samples = samples

    def _skinny_ensure_partials(self, rows: int) -> None:
        """Size the FP32 partial-sum scratch for ``rows`` decoder rows.

        Must run before graph capture (allocation is not capturable); the
        batched pipeline calls it with ``B * chunk`` from its constructor.
        """
        if not getattr(self, "_skinny", False) and self._skinny_partials is not None:
            return
        if rows <= self._skinny_partials_rows:
            return
        elems = 0
        cfgs = list(self._skinny_cfg.items())
        if getattr(self, "_skinny_wide", False):
            cfgs += [(nk, cfg) for nk, (cfg, _) in self._skinny_cfg_wide.items()]
        for (n, k), cfg in cfgs:
            splits = k // self.fvk.pi05_dec_skinny_config_k_chunk(cfg)
            elems = max(elems, splits * rows * n)
        for (n, k), cfg in getattr(self, "_dec_fp4_cfg", {}).items():
            splits = k // self.fvk.nvfp4_skinny_config_k_chunk(cfg)
            elems = max(elems, splits * rows * n)
        self._skinny_partials = CudaBuffer.device_zeros(elems, FP32)
        self._skinny_partials_rows = rows

    def _skinny_shape(self, n: int, k: int) -> tuple[int, int]:
        """(cfg, splits) for a decoder GEMM of weight shape (N, K) (a chunk
        past one 16-row tile: the wide variants' table)."""
        if self._skinny_wide:
            cfg = self._skinny_cfg_wide[(n, k)][0]
        else:
            cfg = self._skinny_cfg[(n, k)]
        return cfg, k // self.fvk.pi05_dec_skinny_config_k_chunk(cfg)

    def _skinny_gemms(self):
        """(gemm, gemm_bf16_act) of the skinny family, called as the skinny
        ones are: for a chunk past one 16-row tile the wide variants (the same
        partials) with the tiles a CTA takes for the shape."""
        fvk = self.fvk
        if not self._skinny_wide:
            return fvk.pi05_dec_skinny_gemm, fvk.pi05_dec_skinny_gemm_bf16_act
        table = self._skinny_cfg_wide

        def gemm(a, w, part, m, n, k, cfg, pdl, stream):
            return fvk.pi05_dec_skinny_wide_gemm(a, w, part, m, n, k, cfg, table[(n, k)][1], pdl, stream)

        def gemm_bf16_act(a, a_scale, w, part, m, n, k, cfg, pdl, stream):
            return fvk.pi05_dec_skinny_wide_gemm_bf16_act(a, a_scale, w, part, m, n, k, cfg, table[(n, k)][1],
                                                          pdl, stream)
        return gemm, gemm_bf16_act

    def _skinny_attention(self, q: int, k_base: int, v_base: int, o: int, ds: int, samples: int, kv_len: int,
                          seqused_ptr: int, kv_sample_stride: int, pdl: bool, stream: int) -> int:
        """The decoder cross-attention in the PDL chain (skinny attn, or its
        wide variant past 16 rows a sample)."""
        scale = 1.0 / math.sqrt(DEC_HD)
        if self._skinny_attn_wide:
            return self.fvk.pi05_dec_skinny_wide_attn(
                q, k_base, v_base, o, ds, samples, DEC_NH, DEC_NH * DEC_HD, kv_len, seqused_ptr,
                kv_sample_stride, scale, self._skinny_attn_scratch.ptr.value, self._skinny_attn_tiles, pdl, stream)
        return self.fvk.pi05_dec_skinny_attn(
            q, k_base, v_base, o, ds, samples, DEC_NH, DEC_NH * DEC_HD, kv_len, seqused_ptr,
            kv_sample_stride, scale, self._skinny_attn_scratch.ptr.value,
            self._skinny_attn_counters.ptr.value, pdl, stream)

    def _decoder_layer_skinny(self, i: int, step: int, enc_seq: int, ds: int,
                              skip_c1: bool, stream: int, *,
                              rows: int | None = None, suffix: str = "",
                              attn_ptrs: dict | None = None,
                              kv_ptrs: tuple[int, int] | None = None,
                              kv_base_ptrs: tuple[int, int] | None = None,
                              devpos_ptr: int = 0, kv_sample_stride: int = 0,
                              dec_o_ptr_fn=None) -> None:
        """One decoder layer on the skinny FP8 family (calibrated FP8 only).

        Per layer: 4 K-split GEMMs, each followed by one fused consumer
        (RoPE + cache write; gated residual + adaptive norm + FP8 quantize
        for the next GEMM; GeGLU + FP8 quantize), plus the attention call.
        The last layer's consumer also performs the final adaptive norm
        into ``x_normed_buf`` so the caller skips its own.
        """
        if self._dec_fp4:
            self._decoder_layer_skinny_fp4(
                i, step, enc_seq, ds, skip_c1, stream, rows=rows, suffix=suffix,
                attn_ptrs=attn_ptrs, kv_ptrs=kv_ptrs, kv_base_ptrs=kv_base_ptrs,
                devpos_ptr=devpos_ptr, kv_sample_stride=kv_sample_stride,
                dec_o_ptr_fn=dec_o_ptr_fn)
            return
        fvk = self.fvk
        B = self.bufs
        m = rows if rows is not None else ds
        pdl = self._skinny_pdl
        part = self._skinny_partials.ptr.value
        ap = attn_ptrs if attn_ptrs is not None else self._attn_ptrs
        x_ptr = B["decoder_x" + suffix].ptr.value
        act_fp8 = B["dec_act_fp8" + suffix].ptr.value
        act_fp8_large = B["dec_act_fp8_large" + suffix].ptr.value
        gate = B["gate_buf" + suffix].ptr.value
        x_normed = B["x_normed_buf" + suffix].ptr.value
        ones = self._rms_ones_dec.ptr.value

        qkv_name = f"decoder_attn_qkv_w_{i}"
        o_name = f"decoder_attn_o_w_{i}"
        gu_name = f"decoder_ffn_gate_up_w_{i}"
        down_name = f"decoder_ffn_down_w_{i}"
        act_scale_qkv = self._fp8_static_scale_ptr(qkv_name)
        act_scale_o = self._fp8_static_scale_ptr(o_name)
        act_scale_gu = self._fp8_static_scale_ptr(gu_name)
        act_scale_down = self._fp8_static_scale_ptr(down_name)

        # C1 (first layer of a step only; later layers get it from the
        # previous layer's consumer).
        if not skip_c1:
            fvk.ada_rms_norm_style_fp8(
                x_ptr, ones,
                self._style_slice_ptr("decoder_style_attn", step, i),
                act_fp8, gate, m, DEC_D, 1e-6, act_scale_qkv, stream=stream)

        def _check(rc: int, what: str) -> None:
            if rc != 0:
                raise RuntimeError(f"skinny decoder {what} failed: cudaError {rc}")

        # QKV projection -> RoPE + K/V cache append.
        w_qkv, ws_qkv = self._weight_fp8(qkv_name + self._skinny_weight_suffix)
        n_qkv = (DEC_NH + 2 * DEC_NKV) * DEC_HD
        gemm, gemm_bf16_act = self._skinny_gemms()
        cfg, splits = self._skinny_shape(n_qkv, DEC_D)
        _check(gemm(act_fp8, w_qkv, part, m, n_qkv, DEC_D, cfg, pdl, stream), "qkv gemm")
        if kv_ptrs is None:
            if self._fixed_shape:
                kv_ptrs = self._enc_kv_layer_ptrs(i, offset_tokens=0)
                devpos_ptr = self.attn.dec_devpos.data_ptr()
            else:
                kv_ptrs = self._enc_kv_layer_ptrs(i, offset_tokens=enc_seq)
        _check(fvk.pi05_dec_skinny_sum_rope(
            part, splits, act_scale_qkv, ws_qkv,
            B["decoder_rope_weights"].ptr.value, ap["dec_Q"], kv_ptrs[0], kv_ptrs[1],
            devpos_ptr, m, DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD, DEC_HD,
            ds, kv_sample_stride, pdl, stream), "qkv rope")

        # Cross-attention over the encoder cache + fresh action rows: one
        # split-KV launch in the PDL chain, or the backend's FA2 pair.
        if self._skinny_attn:
            samples = m // ds
            k_base, v_base = kv_base_ptrs if kv_base_ptrs is not None else self._enc_kv_layer_ptrs(i, 0)
            seqused_ptr = self.attn.dec_seqused.data_ptr() if self._fixed_shape else 0
            dec_o_ptr = ap["dec_O"]
            _check(self._skinny_attention(ap["dec_Q"], k_base, v_base, dec_o_ptr, ds, samples, enc_seq + ds,
                                          seqused_ptr, kv_sample_stride, pdl, stream), "attention")
        elif dec_o_ptr_fn is not None:
            dec_o_ptr = dec_o_ptr_fn()
        else:
            dec_o_ptr = self.attn.run("decoder", i, q_seq=ds, kv_seq=enc_seq + ds, stream=stream)

        # Output projection (BF16 attention output quantized on load) ->
        # gated residual + adaptive norm -> FP8 for gate_up.
        w_o, ws_o = self._weight_fp8(o_name + self._skinny_weight_suffix)
        cfg, splits = self._skinny_shape(DEC_D, DEC_NH * DEC_HD)
        _check(gemm_bf16_act(dec_o_ptr, act_scale_o, w_o, part, m, DEC_D,
                             DEC_NH * DEC_HD, cfg, pdl, stream), "o gemm")
        _check(fvk.pi05_dec_skinny_residual_ada_norm(
            part, splits, act_scale_o, ws_o, x_ptr, gate, ones,
            self._style_slice_ptr("decoder_style_ffn", step, i),
            act_fp8, 0, act_scale_gu, gate, m, DEC_D, 1e-6, pdl, stream), "o norm")

        # gate_up -> GeGLU -> FP8 for down.
        w_gu, ws_gu = self._weight_fp8(gu_name + self._skinny_weight_suffix)
        cfg, splits = self._skinny_shape(2 * DEC_H, DEC_D)
        _check(gemm(act_fp8, w_gu, part, m, 2 * DEC_H, DEC_D, cfg, pdl, stream), "gate_up gemm")
        _check(fvk.pi05_dec_skinny_gate_gelu_fp8(part, splits, act_scale_gu, ws_gu, act_fp8_large,
                                            m, DEC_H, act_scale_down, pdl, stream), "geglu")

        # down -> gated residual + next layer's adaptive norm (FP8), or the
        # final adaptive norm (BF16 into x_normed_buf) on the last layer.
        w_down, ws_down = self._weight_fp8(down_name + self._skinny_weight_suffix)
        cfg, splits = self._skinny_shape(DEC_D, DEC_H)
        _check(gemm(act_fp8_large, w_down, part, m, DEC_D, DEC_H, cfg, pdl, stream), "down gemm")
        if i < DEC_L - 1:
            next_scale = self._fp8_static_scale_ptr(f"decoder_attn_qkv_w_{i + 1}")
            _check(fvk.pi05_dec_skinny_residual_ada_norm(
                part, splits, act_scale_down, ws_down, x_ptr, gate, ones,
                self._style_slice_ptr("decoder_style_attn", step, i + 1),
                act_fp8, 0, next_scale, gate, m, DEC_D, 1e-6, pdl, stream), "down norm")
        else:
            _check(fvk.pi05_dec_skinny_residual_ada_norm(
                part, splits, act_scale_down, ws_down, x_ptr, gate, ones,
                self._style_slice_ptr("decoder_style_final", step),
                0, x_normed, 0, gate, m, DEC_D, 1e-6, pdl, stream), "final norm")

    # ══════════════════════════════════════════════════════════════════
    #   Skinny NVFP4 decoder (sm_120a)
    # ══════════════════════════════════════════════════════════════════

    # Tile configuration per (N, K) for chunk-sized row counts, chosen on the
    # captured decoder graph (RTX 5090): wide K chunks keep the split count -
    # and with it the partial-sum traffic of the fused consumers - low.
    _DEC_FP4_CFG_SMALL_ROWS = {
        ((DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D): 5,   # qkv     128x1024 (one split)
        (DEC_D, DEC_NH * DEC_HD): 6,                   # o       128x256, 8 warps
        (2 * DEC_H, DEC_D): 5,                         # gate_up 128x1024 (one split)
        (DEC_D, DEC_H): 5,                             # down    128x1024 (4 splits)
    }

    _DEC_FP4_KERNELS = ("nvfp4_skinny_gemm", "nvfp4_skinny_gemm_bf16_act", "nvfp4_skinny_config_k_chunk",
                        "nvfp4_skinny_config_supports", "pi05_dec_fp4_residual_ada_norm",
                        "pi05_dec_fp4_gate_gelu", "pi05_dec_fp4_action_in_norm")

    def _init_decoder_nvfp4(self, precision: str) -> bool:
        precision = (precision or "fp8").lower()
        if precision == "fp8":
            return False
        if precision != "nvfp4":
            raise ValueError(f"decoder_precision must be fp8 or nvfp4, got {precision!r}")
        if not self._skinny:
            raise RuntimeError(
                "decoder_precision='nvfp4' runs on the skinny decoder family: it needs "
                "kernel_mode='skinny', the calibrated FP8 decoder and a "
                "FLASHRT_ENABLE_PI05_SKINNY=ON build")
        missing = [fn for fn in self._DEC_FP4_KERNELS if not hasattr(self.fvk, fn)]
        if missing:
            raise RuntimeError("decoder_precision='nvfp4' needs a GPU_ARCH=120 build with "
                               "FLASHRT_ENABLE_PI05_SKINNY=ON and FLASHRT_ENABLE_PI05_NVFP4=ON "
                               f"(missing: {', '.join(missing)})")
        table = self.weights.get("dec_nvfp4") or {}
        if f"decoder_ffn_down_w_{DEC_L - 1}" not in table:
            raise RuntimeError("decoder_precision='nvfp4' but the frontend provided no NVFP4 decoder weights")
        self._dec_fp4_cfg: dict[tuple[int, int], int] = dict(self._DEC_FP4_CFG_SMALL_ROWS)
        for env, key in (("FLASHRT_PI05_DEC_FP4_CFG_QKV", ((DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D)),
                         ("FLASHRT_PI05_DEC_FP4_CFG_O", (DEC_D, DEC_NH * DEC_HD)),
                         ("FLASHRT_PI05_DEC_FP4_CFG_GU", (2 * DEC_H, DEC_D)),
                         ("FLASHRT_PI05_DEC_FP4_CFG_DOWN", (DEC_D, DEC_H))):
            if env in os.environ:
                self._dec_fp4_cfg[key] = int(os.environ[env])
        for (n, k), cfg in self._dec_fp4_cfg.items():
            if not self.fvk.nvfp4_skinny_config_supports(cfg, n, k):
                raise ValueError(f"NVFP4 decoder config {cfg} does not tile N={n}, K={k}")
        self._skinny_partials_rows = 0
        self._skinny_ensure_partials(self.chunk_size)
        self._dec_fp4_ensure_sf("", self.chunk_size)
        return True

    def _dec_fp4_ensure_sf(self, suffix: str, rows: int) -> None:
        """NVFP4 activation scale buffers for ``rows`` decoder rows (before
        capture). The e2m1 data reuses the FP8 activation scratch, which is
        twice as large as needed."""
        B = self.bufs
        for name, cols in (("dec_act_sf", DEC_D // 16), ("dec_act_sf_large", DEC_H // 16)):
            key = name + suffix
            if key not in B or B[key].nbytes < rows * cols:
                B[key] = CudaBuffer.device_zeros(rows * cols, INT8)

    def _dec_fp4_shape(self, n: int, k: int) -> tuple[int, int]:
        cfg = self._dec_fp4_cfg[(n, k)]
        return cfg, k // self.fvk.nvfp4_skinny_config_k_chunk(cfg)

    def _decoder_layer_skinny_fp4(self, i: int, step: int, enc_seq: int, ds: int,
                                  skip_c1: bool, stream: int, *,
                                  rows: int | None = None, suffix: str = "",
                                  attn_ptrs: dict | None = None,
                                  kv_ptrs: tuple[int, int] | None = None,
                                  kv_base_ptrs: tuple[int, int] | None = None,
                                  devpos_ptr: int = 0, kv_sample_stride: int = 0,
                                  dec_o_ptr_fn=None) -> None:
        """One decoder layer on the skinny NVFP4 family.

        Same structure as :meth:`_decoder_layer_skinny`: 4 K-split GEMMs on
        e2m1 operands, each followed by one fused consumer. The consumers
        that feed a GEMM (gated residual + adaptive norm, GeGLU) emit NVFP4
        with the FP8 calibration scale as global scale; the attention output
        is quantized on load inside the output-projection GEMM. No
        standalone quantize launch remains.
        """
        if not skip_c1:
            raise RuntimeError("NVFP4 decoder layers expect the previous consumer to emit their input")
        fvk = self.fvk
        B = self.bufs
        m = rows if rows is not None else ds
        pdl = self._skinny_pdl
        part = self._skinny_partials.ptr.value
        ap = attn_ptrs if attn_ptrs is not None else self._attn_ptrs
        x_ptr = B["decoder_x" + suffix].ptr.value
        act = B["dec_act_fp8" + suffix].ptr.value
        act_large = B["dec_act_fp8_large" + suffix].ptr.value
        if "dec_act_sf" + suffix not in B:
            raise RuntimeError(f"NVFP4 decoder scale buffers for {suffix!r} were not allocated before capture")
        act_sf = B["dec_act_sf" + suffix].ptr.value
        act_sf_large = B["dec_act_sf_large" + suffix].ptr.value
        gate = B["gate_buf" + suffix].ptr.value
        x_normed = B["x_normed_buf" + suffix].ptr.value
        ones = self._rms_ones_dec.ptr.value
        Wq = self.weights["dec_nvfp4"]

        qkv_name = f"decoder_attn_qkv_w_{i}"
        o_name = f"decoder_attn_o_w_{i}"
        gu_name = f"decoder_ffn_gate_up_w_{i}"
        down_name = f"decoder_ffn_down_w_{i}"
        gs_qkv = self._fp8_static_scale_ptr(qkv_name, step=step)
        gs_o = self._fp8_static_scale_ptr(o_name, step=step)
        gs_gu = self._fp8_static_scale_ptr(gu_name, step=step)
        gs_down = self._fp8_static_scale_ptr(down_name, step=step)

        def _check(rc: int, what: str) -> None:
            if rc != 0:
                raise RuntimeError(f"NVFP4 decoder {what} failed: cudaError {rc}")

        # QKV projection -> RoPE + K/V cache append (FP8 family consumer).
        w, wsf, wgs = Wq[qkv_name]
        n_qkv = (DEC_NH + 2 * DEC_NKV) * DEC_HD
        cfg, splits = self._dec_fp4_shape(n_qkv, DEC_D)
        _check(fvk.nvfp4_skinny_gemm(act, act_sf, w, wsf, part, m, n_qkv, DEC_D, cfg, pdl, stream), "qkv gemm")
        if kv_ptrs is None:
            if self._fixed_shape:
                kv_ptrs = self._enc_kv_layer_ptrs(i, offset_tokens=0)
                devpos_ptr = self.attn.dec_devpos.data_ptr()
            else:
                kv_ptrs = self._enc_kv_layer_ptrs(i, offset_tokens=enc_seq)
        _check(fvk.pi05_dec_skinny_sum_rope(
            part, splits, gs_qkv, wgs,
            B["decoder_rope_weights"].ptr.value, ap["dec_Q"], kv_ptrs[0], kv_ptrs[1],
            devpos_ptr, m, DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD, DEC_HD,
            ds, kv_sample_stride, pdl, stream), "qkv rope")

        if self._skinny_attn:
            samples = m // ds
            k_base, v_base = kv_base_ptrs if kv_base_ptrs is not None else self._enc_kv_layer_ptrs(i, 0)
            seqused_ptr = self.attn.dec_seqused.data_ptr() if self._fixed_shape else 0
            dec_o_ptr = ap["dec_O"]
            _check(self._skinny_attention(ap["dec_Q"], k_base, v_base, dec_o_ptr, ds, samples, enc_seq + ds,
                                          seqused_ptr, kv_sample_stride, pdl, stream), "attention")
        elif dec_o_ptr_fn is not None:
            dec_o_ptr = dec_o_ptr_fn()
        else:
            dec_o_ptr = self.attn.run("decoder", i, q_seq=ds, kv_seq=enc_seq + ds, stream=stream)

        # Output projection (BF16 attention output quantized on load) ->
        # gated residual + adaptive norm -> NVFP4 for gate_up.
        w, wsf, wgs = Wq[o_name]
        cfg, splits = self._dec_fp4_shape(DEC_D, DEC_NH * DEC_HD)
        _check(fvk.nvfp4_skinny_gemm_bf16_act(dec_o_ptr, gs_o, w, wsf, part, m, DEC_D,
                                              DEC_NH * DEC_HD, cfg, pdl, stream), "o gemm")
        _check(fvk.pi05_dec_fp4_residual_ada_norm(
            part, splits, gs_o, wgs, x_ptr, gate, ones,
            self._style_slice_ptr("decoder_style_ffn", step, i),
            act, act_sf, gs_gu, gate, m, DEC_D, 1e-6, pdl, stream), "o norm")

        # gate_up -> GeGLU -> NVFP4 for down.
        w, wsf, wgs = Wq[gu_name]
        cfg, splits = self._dec_fp4_shape(2 * DEC_H, DEC_D)
        _check(fvk.nvfp4_skinny_gemm(act, act_sf, w, wsf, part, m, 2 * DEC_H, DEC_D, cfg, pdl, stream),
               "gate_up gemm")
        _check(fvk.pi05_dec_fp4_gate_gelu(part, splits, gs_gu, wgs, act_large, act_sf_large,
                                          m, DEC_H, gs_down, pdl, stream), "geglu")

        # down -> gated residual + next layer's adaptive norm (NVFP4), or the
        # final adaptive norm (BF16 into x_normed_buf) on the last layer.
        w, wsf, wgs = Wq[down_name]
        cfg, splits = self._dec_fp4_shape(DEC_D, DEC_H)
        _check(fvk.nvfp4_skinny_gemm(act_large, act_sf_large, w, wsf, part, m, DEC_D, DEC_H, cfg, pdl, stream),
               "down gemm")
        if i < DEC_L - 1:
            next_gs = self._fp8_static_scale_ptr(f"decoder_attn_qkv_w_{i + 1}", step=step)
            _check(fvk.pi05_dec_fp4_residual_ada_norm(
                part, splits, gs_down, wgs, x_ptr, gate, ones,
                self._style_slice_ptr("decoder_style_attn", step, i + 1),
                act, act_sf, next_gs, gate, m, DEC_D, 1e-6, pdl, stream), "down norm")
        else:
            _check(fvk.pi05_dec_skinny_residual_ada_norm(
                part, splits, gs_down, wgs, x_ptr, gate, ones,
                self._style_slice_ptr("decoder_style_final", step),
                0, x_normed, 0, gate, m, DEC_D, 1e-6, pdl, stream), "final norm")

    # ══════════════════════════════════════════════════════════════════
    #   NVFP4 prefix GEMMs (sm_120a)
    # ══════════════════════════════════════════════════════════════════

    def _init_ffn_nvfp4(self, precision: str) -> bool:
        precision = (precision or "fp8").lower()
        if precision == "fp8":
            return False
        if precision != "nvfp4":
            raise ValueError(f"prefix_precision must be fp8 or nvfp4, got {precision!r}")
        if not self.use_fp8:
            raise ValueError("prefix_precision='nvfp4' needs the FP8 pipeline (use_fp8=True)")
        table = self.weights.get("ffn_nvfp4") or {}
        if len(table.get("vis", ())) < self.vision_num_layers or len(table.get("enc", ())) < ENC_L:
            raise RuntimeError("prefix_precision='nvfp4' but the frontend provided no NVFP4 FFN weights")
        for fn in ("nvfp4_norm_quant", "nvfp4_gemm_bias_gelu_fp4out", "nvfp4_gemm_geglu_fold_fp4out",
                   "nvfp4_gemm_bias_res_bf16out", "fp4_swiglu_even_col_compact_v2"):
            if not hasattr(self.fvk, fn):
                raise RuntimeError(f"prefix_precision='nvfp4' needs a GPU_ARCH=120 build ({fn} missing)")
        # SigLIP attention projections run NVFP4 too; the Gemma ones stay FP8
        # (4-bit Q/K at head_dim 256 costs ~0.2 action cosine on real frames).
        self._vis_attn_fp4 = "qkv" in table["vis"][0]
        self._enc_o_fp4 = "o" in table["enc"][0]
        self._ffn_fp4_rows = 0
        self._ffn_fp4_ready = False
        self._ffn_fp4_one = CudaBuffer.from_numpy(np.ones(1, dtype=np.float32))
        # Every GEMM alpha / output global scale of the tier lives in one
        # persistent device array: the captured graphs read it at run time,
        # so _ffn_fp4_finalize can rewrite it in place (weight reload).
        keys = [("vis", i, f) for i in range(self.vision_num_layers) for f in ("qkv", "o", "up", "down", "nc")]
        keys += [("enc", i, f) for i in range(ENC_L) for f in ("gate", "up", "down", "nc")]
        if self._enc_o_fp4:
            keys += [("enc_o", i, f) for i in range(ENC_L) for f in ("gs", "alpha")]
        self._ffn_fp4_slot = {k: n for n, k in enumerate(keys)}
        self._ffn_fp4_scalars = CudaBuffer.device_zeros(len(keys), np.float32)
        self._ffn_fp4_zero_bias = CudaBuffer.device_zeros(ENC_D, BF16)
        self._ffn_fp4_ensure(max(self.vision_seq, self.encoder_seq_len))
        return True

    _VIS_H_PAD = (VIS_H + 127) // 128 * 128

    def _ffn_fp4_ensure(self, rows: int) -> None:
        """NVFP4 FFN operand scratch for up to ``rows`` rows (before capture):
        separate SigLIP and encoder buffers, rows padded to the 128-row tile
        of the NVFP4-output epilogues and zero-initialized."""
        if rows <= self._ffn_fp4_rows:
            return
        mp = (rows + 127) // 128 * 128
        sfb = self.fvk.nvfp4_sf_bytes
        B = self.bufs
        for key, cols in (("ffn4_vis_x", VIS_D), ("ffn4_vis_h", self._VIS_H_PAD),
                          ("ffn4_enc_x", ENC_D), ("ffn4_enc_h", ENC_H)):
            B[key] = CudaBuffer.device_zeros(mp * cols // 2, FP8)
            B[key + "_sf"] = CudaBuffer.device_zeros(sfb(mp, cols), FP8)
        B["ffn4_enc_fold"] = CudaBuffer.device_zeros(mp * ENC_H, FP8)   # [mp, 2H] e2m1
        self._ffn_fp4_rows = rows

    def _ffn_fp4_finalize(self) -> None:
        """Write the tier's scalars into the persistent device array.

        Static global scales of the down-projection inputs (the GELU /
        GeGLU outputs, whose range reaches 1e4 in late Gemma layers) come
        from the FP8 calibration: gs = amax / 448. They enter as the
        producing epilogue's norm constant (1 / gs) and the down GEMM's
        alpha (gs * weight scale). The first-GEMM inputs are normalized rows
        and run with global scale 1, so their alpha is the weight scale."""
        if self._ffn_fp4_ready:
            return
        if not self.fp8_calibrated:
            raise RuntimeError("the NVFP4 FFN tier needs the FP8 calibration first")
        table = self.weights["ffn_nvfp4"]
        vals = np.zeros(len(self._ffn_fp4_slot), dtype=np.float32)

        def put(key, v):
            if key in self._ffn_fp4_slot:
                vals[self._ffn_fp4_slot[key]] = v

        def act_gs(name):
            buf = self.fp8_act_scales.get(name)
            if buf is None:
                raise RuntimeError(f"no FP8 calibration scale for {name}")
            return max(float(buf.download_new((1,), np.float32)[0]), 1e-12)

        # the last encoder layer stops at its K/V write unless the prefix is exported
        n_enc = ENC_L if self.prefix_export else ENC_L - 1
        for i in range(self.vision_num_layers):
            t = table["vis"][i]
            gs = act_gs(f"vision_ffn_down_w_{i}")
            put(("vis", i, "qkv"), t["qkv"][2]); put(("vis", i, "o"), t["o"][2]); put(("vis", i, "up"), t["up"][2])
            put(("vis", i, "down"), gs * t["down"][2]); put(("vis", i, "nc"), 1.0 / gs)
        for i in range(n_enc):
            t = table["enc"][i]
            gs = act_gs(f"encoder_ffn_down_w_{i}")
            put(("enc", i, "gate"), t["gate_up"][2]); put(("enc", i, "up"), t["gate_up"][3])
            put(("enc", i, "down"), gs * t["down"][2]); put(("enc", i, "nc"), 1.0 / gs)
            if self._enc_o_fp4:
                # attention output -> NVFP4 with the static gs of its FP8 calibration
                go = act_gs(f"encoder_attn_o_w_{i}")
                put(("enc_o", i, "gs"), go); put(("enc_o", i, "alpha"), go * t["o"][2])
        self._ffn_fp4_scalars.upload(vals)
        self._ffn_fp4_ready = True

    def _ffn_fp4_refresh(self) -> None:
        """After a weight reload: rewrite the scalars the captured graphs read
        (no re-capture). Before the first calibration they are written when
        the graph is recorded."""
        self._ffn_fp4_ready = False
        if self.fp8_calibrated:
            self._ffn_fp4_finalize()

    def _ffn_fp4_s(self, key) -> int:
        """Device pointer of one tier scalar."""
        return self._ffn_fp4_scalars.ptr.value + 4 * self._ffn_fp4_slot[key]

    def _ffn_fp4_check(self, rows: int, stream: int) -> None:
        if rows > self._ffn_fp4_rows:
            raise RuntimeError(f"NVFP4 FFN scratch sized for {self._ffn_fp4_rows} rows, got {rows}")
        if not self._ffn_fp4_ready:
            capturing = ctypes.c_int(0)
            self._cudart.cudaStreamIsCapturing(ctypes.c_void_p(stream), ctypes.byref(capturing))
            if capturing.value:
                raise RuntimeError("NVFP4 FFN scales must be prepared before graph capture")
            self._ffn_fp4_finalize()

    def _vision_attn_nvfp4(self, i: int, m: int, x_ptr: int, qkv_ptr: int, split_fn, attn_fn,
                           stream: int, o_ptr: int = 0, views: int = 0) -> None:
        """x += attn(LayerNorm(x)) on NVFP4: pre-attn LayerNorm -> e2m1, QKV
        GEMM with the bias in its epilogue, attention, attention output ->
        e2m1, O GEMM with bias and residual in its epilogue. With ``o_ptr``
        the attention reads the per-view heads straight from the QKV rows
        (``fused_qkv_attention``, into o_ptr); otherwise ``split_fn`` lays
        the heads out and ``attn_fn`` runs the backend attention."""
        self._ffn_fp4_check(m, stream)
        fvk, W, B = self.fvk, self.weights, self.bufs
        t = W["ffn_nvfp4"]["vis"][i]
        x4, x4sf = B["ffn4_vis_x"].ptr.value, B["ffn4_vis_x_sf"].ptr.value
        one = self._ffn_fp4_one.ptr.value

        def _ck(rc, what):
            if rc != 0:
                raise RuntimeError(f"SigLIP NVFP4 attention {what} layer {i} failed: status {rc}")

        _ck(fvk.nvfp4_norm_quant(x_ptr, W["vision_pre_attn_norm_w"][i], W["vision_pre_attn_norm_b"][i], 0, 1e-5,
                                 x4, x4sf, one, m, VIS_D, stream), "norm")
        w, sf, _ = t["qkv"]
        ops = self._mega_prefix
        if ops is None or not ops.vis_qkv(
                i, m, x4, x4sf, w, sf, W["vision_attn_qkv_b"][i], qkv_ptr,
                self._ffn_fp4_s(("vis", i, "qkv")), stream):
            _ck(fvk.nvfp4_gemm_bias_res_bf16out(x4, w, x4sf, sf, W["vision_attn_qkv_b"][i], 0, qkv_ptr,
                                                m, 3 * VIS_D, VIS_D, self._ffn_fp4_s(("vis", i, "qkv")), 0.0, 0,
                                                stream), "qkv")
        if o_ptr and hasattr(fvk, "fused_qkv_attention"):
            if ops is None or not ops.vis_attn(i, m, qkv_ptr, o_ptr, views, stream):
                _ck(fvk.fused_qkv_attention(1, qkv_ptr, qkv_ptr + 2 * VIS_D, qkv_ptr + 4 * VIS_D, 3 * VIS_D, 0, 0, 0,
                                            0, 0, o_ptr, VIS_D, views, m // views, VIS_NH, VIS_HD, VIS_HD ** -0.5,
                                            stream), "attention")
        else:
            split_fn()
            o_ptr = attn_fn()
        _ck(fvk.nvfp4_quant(o_ptr, VIS_D, x4, x4sf, one, m, VIS_D, stream), "o quant")
        w, sf, _ = t["o"]
        if ops is None or not ops.vis_res(
                "Vot", i, m, x4, x4sf, w, sf, W["vision_attn_o_b"][i], x_ptr,
                self._ffn_fp4_s(("vis", i, "o")), VIS_D, stream):
            _ck(fvk.nvfp4_gemm_bias_res_bf16out(x4, w, x4sf, sf, W["vision_attn_o_b"][i], x_ptr, x_ptr,
                                                m, VIS_D, VIS_D, self._ffn_fp4_s(("vis", i, "o")), 1.0, 0, stream), "o")

    def _vision_ffn_nvfp4(self, i: int, m: int, x_ptr: int, stream: int) -> None:
        """x += FFN(LayerNorm(x)) on NVFP4: LayerNorm -> e2m1, up GEMM with
        bias + tanh-GELU -> e2m1 in its epilogue, down GEMM with bias and the
        residual add in its epilogue (in place on x)."""
        self._ffn_fp4_check(m, stream)
        fvk, W, B = self.fvk, self.weights, self.bufs
        t = W["ffn_nvfp4"]["vis"][i]
        mp = (m + 127) // 128 * 128
        hp = self._VIS_H_PAD
        x4, x4sf = B["ffn4_vis_x"].ptr.value, B["ffn4_vis_x_sf"].ptr.value
        h4, h4sf = B["ffn4_vis_h"].ptr.value, B["ffn4_vis_h_sf"].ptr.value

        def _ck(rc, what):
            if rc != 0:
                raise RuntimeError(f"SigLIP NVFP4 FFN {what} layer {i} failed: status {rc}")

        _ck(fvk.nvfp4_norm_quant(x_ptr, W["vision_pre_ffn_norm_w"][i], W["vision_pre_ffn_norm_b"][i], 0, 1e-5,
                                 x4, x4sf, self._ffn_fp4_one.ptr.value, m, VIS_D, stream), "norm")
        up_w, up_sf, _ = t["up"]
        ops = self._mega_prefix
        if ops is None or not ops.vis_up(
                i, mp, x4, x4sf, up_w, up_sf, t["up_b"], h4, h4sf, self._ffn_fp4_s(("vis", i, "up")),
                self._ffn_fp4_s(("vis", i, "nc")), hp, stream):
            _ck(fvk.nvfp4_gemm_bias_gelu_fp4out(x4, up_w, x4sf, up_sf, t["up_b"], h4, h4sf, mp, hp, VIS_D,
                                                self._ffn_fp4_s(("vis", i, "up")), self._ffn_fp4_s(("vis", i, "nc")),
                                                stream), "up")
        dn_w, dn_sf, _ = t["down"]
        if ops is None or not ops.vis_res(
                "Vdn", i, m, h4, h4sf, dn_w, dn_sf, W["vision_ffn_down_b"][i], x_ptr,
                self._ffn_fp4_s(("vis", i, "down")), hp, stream):
            _ck(fvk.nvfp4_gemm_bias_res_bf16out(h4, dn_w, h4sf, dn_sf, W["vision_ffn_down_b"][i], x_ptr, x_ptr,
                                                m, VIS_D, hp, self._ffn_fp4_s(("vis", i, "down")), 1.0, 0, stream),
                "down")

    def _encoder_ffn_nvfp4(self, i: int, m: int, x_ptr: int, x_norm_ptr: int, stream: int) -> None:
        """x += x_norm (the attention projection), then x_norm = FFN(RMS(x))
        on NVFP4: residual + RMSNorm -> e2m1, gate|up GEMM with the GeGLU and
        the e2m1 quantization in its epilogue, even-column compaction, down
        GEMM (stream-K). The next layer's fused RMSNorm adds x_norm back."""
        self._ffn_fp4_check(m, stream)
        fvk, B = self.fvk, self.bufs
        t = self.weights["ffn_nvfp4"]["enc"][i]
        mp = (m + 127) // 128 * 128
        x4, x4sf = B["ffn4_enc_x"].ptr.value, B["ffn4_enc_x_sf"].ptr.value
        h4, h4sf = B["ffn4_enc_h"].ptr.value, B["ffn4_enc_h_sf"].ptr.value
        fold = B["ffn4_enc_fold"].ptr.value

        def _ck(rc, what):
            if rc != 0:
                raise RuntimeError(f"Gemma NVFP4 FFN {what} layer {i} failed: status {rc}")

        _ck(fvk.nvfp4_norm_quant(x_ptr, 0, 0, 1, 1e-6, x4, x4sf, self._ffn_fp4_one.ptr.value, m, ENC_D, stream,
                                 residual=x_norm_ptr), "residual norm")
        gu_w, gu_sf = t["gate_up"][:2]
        ops = self._mega_prefix
        if ops is None or not ops.gemma_gu(self, i, m, x4, x4sf, gu_w, gu_sf, h4, h4sf, stream):
            _ck(fvk.nvfp4_gemm_geglu_fold_fp4out(x4, gu_w, x4sf, gu_sf, fold, h4sf, mp, 2 * ENC_H, ENC_D,
                                                 self._ffn_fp4_s(("enc", i, "gate")), self._ffn_fp4_s(("enc", i, "up")),
                                                 self._ffn_fp4_s(("enc", i, "nc")), stream), "gate_up")
            fvk.fp4_swiglu_even_col_compact_v2(fold, h4, m, ENC_H, stream)
        dn_w, dn_sf, _ = t["down"]
        _ck(fvk.nvfp4_gemm_bias_res_bf16out(h4, dn_w, h4sf, dn_sf, self._ffn_fp4_zero_bias.ptr.value, 0, x_norm_ptr,
                                            m, ENC_D, ENC_H, self._ffn_fp4_s(("enc", i, "down")), 0.0, 1, stream),
            "down")

    def _fp8_gemm(self, act_bf16_ptr: int, act_n: int, weight_name: str,
                  out_bf16_ptr: int, M: int, N: int, K: int, stream: int) -> None:
        """FP8 GEMM path: dynamic-quantize activation → FP8 matmul → BF16 out.

        After calibration, uses the per-layer static scale buffer (single
        kernel path). During calibration, writes the dynamic scale into the
        layer's static scale buffer so subsequent inference can reuse it.
        """
        fvk = self.fvk
        w_fp8_ptr, w_scale_ptr = self._weight_fp8(weight_name)
        act_fp8_ptr, scratch_scale_ptr = self._pick_fp8_scratch(weight_name, act_n)

        if self.fp8_calibrated and weight_name in self.fp8_act_scales:
            static_scale_ptr = self._fp8_static_scale_ptr(weight_name)
            fvk.quantize_fp8_static(
                act_bf16_ptr, act_fp8_ptr, static_scale_ptr, act_n, stream=stream)
            self._fp8_matmul(
                act_fp8_ptr, w_fp8_ptr, out_bf16_ptr,
                M, N, K, static_scale_ptr, w_scale_ptr, stream)
        else:
            # Dynamic calibration path: use the per-call scratch scale for
            # this GEMM, while accumulating a max into the persistent static
            # scale. Decoder weights are visited once per denoise step; direct
            # writes would leave only the final step's scale.
            layer_scale = self._fp8_scale_buf(weight_name)
            step_scale = self._fp8_scale_buf(
                self._fp8_decoder_step_scale_name(weight_name))
            fvk.quantize_fp8_device(
                act_bf16_ptr, act_fp8_ptr, scratch_scale_ptr, act_n, stream=stream)
            fvk.fp8_accumulate_scale_max(
                scratch_scale_ptr, layer_scale.ptr.value, stream=stream)
            if step_scale is not layer_scale:
                fvk.fp8_accumulate_scale_max(
                    scratch_scale_ptr, step_scale.ptr.value, stream=stream)
            self._fp8_matmul(
                act_fp8_ptr, w_fp8_ptr, out_bf16_ptr,
                M, N, K, scratch_scale_ptr, w_scale_ptr, stream)

    def _fp8_gemm_fused(self, act_fp8_ptr: int, weight_name: str,
                        out_bf16_ptr: int, M: int, N: int, K: int,
                        act_scale_ptr: int, stream: int) -> None:
        """FP8 GEMM with pre-quantized activation (from fused norm→FP8 kernel)."""
        w_fp8_ptr, w_scale_ptr = self._weight_fp8(weight_name)
        self._fp8_matmul(
            act_fp8_ptr, w_fp8_ptr, out_bf16_ptr,
            M, N, K, act_scale_ptr, w_scale_ptr, stream)

    def _int8_gemm_fused(self, act_i8_ptr: int, weight_name: str,
                         out_bf16_ptr: int, M: int, N: int, K: int,
                         act_scale_ptr: int, stream: int) -> None:
        """INT8 GEMM with pre-quantized rowwise activation."""
        fvk = self.fvk
        w_i8_ptr, w_scale_ptr = self._weight_int8(weight_name)
        status = fvk.cutlass_int8_rowwise_bf16out(
            act_i8_ptr, w_i8_ptr, act_scale_ptr, w_scale_ptr,
            out_bf16_ptr, M, N, K, stream=stream)
        if status != 0:
            raise RuntimeError(
                f"CUTLASS INT8 fused GEMM failed for {weight_name}: "
                f"status={status} shape=({M},{N},{K})")

    def _int8_gemm(self, act_bf16_ptr: int, act_n: int, weight_name: str,
                   out_bf16_ptr: int, M: int, N: int, K: int, stream: int) -> None:
        """INT8 GEMM path: rowwise quantize activation -> fused CUTLASS BF16 out."""
        fvk = self.fvk
        act_i8_ptr = self._pick_int8_scratch(act_n)
        layer_scale = self._int8_scale_buf(weight_name, M)
        fvk.quantize_int8_rowwise(
            act_bf16_ptr, act_i8_ptr, layer_scale.ptr.value, M, K, stream=stream)
        self._int8_gemm_fused(
            act_i8_ptr, weight_name, out_bf16_ptr, M, N, K,
            layer_scale.ptr.value, stream)

    def _int8_geglu_gemm(self, act_i8_ptr: int, up_name: str,
                         gate_bf16_ptr: int, up_bf16_ptr: int, out_bf16_ptr: int,
                         M: int, N: int, K: int,
                         act_scale_ptr: int, stream: int) -> None:
        """Project up with W8A8 and apply the Pi0.5 GELU gate."""
        if self.hardware == "rtx_sm87" and up_name.startswith("encoder_"):
            fused_geglu = getattr(self.fvk, "cutlass_int8_geglu_bf16out", None)
            if fused_geglu is not None:
                w_i8_ptr, w_scale_ptr = self._weight_int8(up_name)
                status = fused_geglu(
                    act_i8_ptr, w_i8_ptr, act_scale_ptr, w_scale_ptr,
                    gate_bf16_ptr, out_bf16_ptr, M, N, K, stream=stream)
                if status != 0:
                    raise RuntimeError(
                        f"CUTLASS INT8 fused GEGLU failed for {up_name}: "
                        f"status={status} shape=({M},{N},{K})")
                return
        self._int8_gemm_fused(
            act_i8_ptr, up_name, up_bf16_ptr, M, N, K, act_scale_ptr, stream)
        self.fvk.gate_geglu(gate_bf16_ptr, up_bf16_ptr, out_bf16_ptr, M * N,
                            stream=stream)

    def _bias_add_bf16(self, x_ptr: int, bias_ptr: int,
                       seq: int, dim: int, stream: int) -> None:
        """Broadcast-add bias to an (seq, dim) bf16 buffer in place.

        TODO(v2): add a dedicated ``add_bias_bf16`` kernel to fvk. For now
        we reuse ``bias_residual`` with a dedicated persistent zero buffer
        as the ``x`` operand, yielding ``x += bias``. The wasted bandwidth
        is ~0.2 ms total for vision (27 layers × 2 bias adds).
        """
        if not hasattr(self, "_bias_zero_buf"):
            # Size once for the largest shape we'll ever bias-add.
            nbytes = max(
                self.vision_seq * 3 * VIS_D,  # vision QKV
                self.vision_seq * VIS_H,      # vision FFN up
            )
            self._bias_zero_buf = CudaBuffer.device_zeros(nbytes, BF16)
        self.fvk.bias_residual(
            x_ptr, self._bias_zero_buf.ptr.value, bias_ptr,
            seq, dim, stream=stream)

    # ══════════════════════════════════════════════════════════════════
    #   Phase A: Vision (SigLIP)
    # ══════════════════════════════════════════════════════════════════

    def vision_encoder(self, stream: int = 0) -> None:
        """Run the full 27-layer SigLIP vision encoder.

        Input:  ``bufs['observation_images_normalized']`` (num_views, 224, 224, 3) bf16
        Output: ``bufs['vision_x']`` (num_views * 256, 1152) bf16
        """
        fvk = self.fvk
        gemm = self.gemm
        W = self.weights
        B = self.bufs
        seq = self.vision_seq
        nv = self.num_views
        attn_ptrs = self._attn_ptrs

        # A1: Patch embed — im2col + GEMM + bias + pos embed.
        # Note: ``fvk.patch_embed_bias_pos`` is FP16-only; we use the BF16
        # ``bias_residual`` kernel with a pre-replicated pos_emb buffer.
        fvk.patch_im2col(
            B["observation_images_normalized"].ptr.value,
            B["vision_patches"].ptr.value,
            nv, stream)
        gemm.bf16_nn(
            B["vision_patches"].ptr.value,
            W["vision_patch_embedding_w"],
            B["vision_x"].ptr.value,
            seq, VIS_D, VIS_PATCH_FLAT, stream=stream)
        if not self._strict_visual_fusion:
            fvk.bias_residual(
                B["vision_x"].ptr.value,
                B["vision_pos_embed_expanded"].ptr.value,
                W["vision_patch_embedding_b"],
                seq, VIS_D, stream=stream)

        # A2-A6: SigLIP transformer layers (vision_num_layers ≤ VIS_L=27)
        # Reducing layers is a quality/speed trade-off (untrained skip).
        use_fp8 = self.use_fp8 and "vision_attn_qkv_w_0" in self.weights.get("fp8", {})

        # Layer-0 pre-attn LayerNorm runs here (the rest are fused into
        # the prior layer's post-FFN bias_residual, so each iteration
        # arrives with vision_x_norm already containing LN of vision_x).
        # The NVFP4 layers run their own norm straight to e2m1.
        if self._strict_visual_fusion:
            # Preserve BF16 residual storage before the original LN reductions.
            fvk.bias_residual_layer_norm_bf16(
                B["vision_x"].ptr.value, B["vision_pos_embed_expanded"].ptr.value,
                W["vision_patch_embedding_b"],
                W["vision_pre_attn_norm_w"][0], W["vision_pre_attn_norm_b"][0],
                B["vision_x_norm"].ptr.value, seq, VIS_D, 1e-5, stream=stream)
        elif not (self._ffn_fp4 and self._vis_attn_fp4 and use_fp8 and self.fp8_calibrated):
            fvk.layer_norm(
                B["vision_x"].ptr.value,
                W["vision_pre_attn_norm_w"][0], W["vision_pre_attn_norm_b"][0],
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, self._siglip_ln_eps, stream=stream)

        self._vision_layers(seq, use_fp8, stream)

        # A7 (optional): Spatial average pooling — reduce (nv*256, D) to (nv*64, D)
        # Runs only when vision_pool_factor > 1. vision_x_pooled is a separate
        # buffer; vision_x stays intact so this is non-destructive.
        if self.vision_pool_factor > 1:
            H = W_grid = 16  # 14×14 patches → 16×16 after im2col rounding? actually 16×16
            # VIS_SEQ_PER_VIEW = 256 = 16 × 16
            fvk.avg_pool_vision_tokens(
                B["vision_x"].ptr.value,
                B["vision_x_pooled"].ptr.value,
                nv, H, H, VIS_D, self.vision_pool_factor, stream)

    def _vision_layer(self, i: int, seq: int, use_fp8: bool, stream: int,
                       is_last: bool = False) -> None:
        """One SigLIP transformer layer (pre-norm, LayerNorm, GELU FFN).

        Pre-attn LayerNorm is hoisted: layer 0's runs in
        :meth:`vision_encoder` before the loop; layers 1..N-1's runs
        as the LN tail of the previous layer's fused
        bias_residual_layer_norm at the post-FFN-down position.
        Each iteration enters with ``vision_x_norm`` already holding
        ``LayerNorm(vision_x)`` for *this* layer's pre-attn site.
        """
        fvk = self.fvk
        gemm = self.gemm
        W = self.weights
        B = self.bufs
        attn_ptrs = self._attn_ptrs
        use_int8_vis = self.use_int8_vision
        use_int8_vis_static = self.use_int8_vision_static

        if self._ffn_fp4 and self._vis_attn_fp4 and use_fp8 and self.fp8_calibrated:
            # Whole layer on NVFP4: the pre-attn norm runs here (vision_x_norm
            # is not used), the next layer runs its own.
            x_ptr = B["vision_x"].ptr.value
            self._vision_attn_nvfp4(
                i, seq, x_ptr, B["vision_QKV"].ptr.value,
                lambda: fvk.qkv_split(B["vision_QKV"].ptr.value, attn_ptrs["vis_Q"], attn_ptrs["vis_K"],
                                      attn_ptrs["vis_V"], seq, VIS_D, VIS_D, VIS_D, stream=stream),
                lambda: self.attn.run("siglip", i, q_seq=VIS_SEQ_PER_VIEW, stream=stream), stream,
                o_ptr=self.attn._vis_O72.data_ptr(), views=seq // VIS_SEQ_PER_VIEW)
            self._vision_ffn_nvfp4(i, seq, x_ptr, stream)
            return

        # QKV GEMM (static INT8 / dynamic INT8 / FP8 / BF16) → vision_QKV
        if use_int8_vis_static:
            self._vis_static_int8_gemm(
                B["vision_x_norm"].ptr.value, seq * VIS_D,
                f"vis_qkv_{i}", f"vision_attn_qkv_w_{i}",
                B["vision_QKV"].ptr.value,
                seq, 3 * VIS_D, VIS_D, stream)
        elif use_int8_vis:
            # Reuses encoder INT8 scratch (vision shapes always fit).
            self._enc_int8_gemm(
                B["vision_x_norm"].ptr.value, seq * VIS_D,
                f"vision_attn_qkv_w_{i}",
                B["vision_QKV"].ptr.value,
                seq, 3 * VIS_D, VIS_D, stream)
        elif use_fp8:
            self._fp8_gemm(
                B["vision_x_norm"].ptr.value, seq * VIS_D,
                f"vision_attn_qkv_w_{i}",
                B["vision_QKV"].ptr.value,
                seq, 3 * VIS_D, VIS_D, stream)
        else:
            gemm.bf16_nn(
                B["vision_x_norm"].ptr.value, W["vision_attn_qkv_w"][i],
                B["vision_QKV"].ptr.value,
                seq, 3 * VIS_D, VIS_D, stream=stream)
        if self._strict_visual_fusion:
            fvk.qkv_split_bias_bf16(
                B["vision_QKV"].ptr.value, W["vision_attn_qkv_b"][i],
                attn_ptrs["vis_Q"], attn_ptrs["vis_K"], attn_ptrs["vis_V"],
                seq, VIS_D, VIS_D, VIS_D, stream=stream)
        else:
            # add_bias_bf16 is a proper in-place add (no zero-buffer bandwidth waste)
            fvk.add_bias_bf16(
                B["vision_QKV"].ptr.value, W["vision_attn_qkv_b"][i],
                seq, 3 * VIS_D, stream=stream)

            # Split QKV into attn_backend's Q/K/V buffers
            fvk.qkv_split(
                B["vision_QKV"].ptr.value,
                attn_ptrs["vis_Q"], attn_ptrs["vis_K"], attn_ptrs["vis_V"],
                seq, VIS_D, VIS_D, VIS_D, stream=stream)

        # Self-attention (per-view batched)
        vis_o_ptr = self.attn.run(
            "siglip", i, q_seq=VIS_SEQ_PER_VIEW, stream=stream)

        # Attn output projection → x_norm
        if use_int8_vis_static:
            self._vis_static_int8_gemm(
                vis_o_ptr, seq * VIS_D,
                f"vis_o_{i}", f"vision_attn_o_w_{i}",
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, VIS_D, stream)
        elif use_int8_vis:
            self._enc_int8_gemm(
                vis_o_ptr, seq * VIS_D,
                f"vision_attn_o_w_{i}",
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, VIS_D, stream)
        elif use_fp8:
            self._fp8_gemm(
                vis_o_ptr, seq * VIS_D,
                f"vision_attn_o_w_{i}",
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, VIS_D, stream)
        else:
            gemm.bf16_nn(
                vis_o_ptr, W["vision_attn_o_w"][i],
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, VIS_D, stream=stream)
        if (self._ffn_fp4 and use_fp8 and self.fp8_calibrated
                and not use_int8_vis and not use_int8_vis_static):
            # x += attn_out + o_bias, then the NVFP4 FFN updates x in place;
            # the next layer's pre-attn LayerNorm feeds its FP8 QKV.
            fvk.bias_residual(
                B["vision_x"].ptr.value, B["vision_x_norm"].ptr.value,
                W["vision_attn_o_b"][i], seq, VIS_D, stream=stream)
            self._vision_ffn_nvfp4(i, seq, B["vision_x"].ptr.value, stream)
            if not is_last:
                fvk.layer_norm(
                    B["vision_x"].ptr.value,
                    W["vision_pre_attn_norm_w"][i + 1],
                    W["vision_pre_attn_norm_b"][i + 1],
                    B["vision_x_norm"].ptr.value,
                    seq, VIS_D, 1e-5, stream=stream)
            return

        # x += x_norm + o_bias; x_norm = LayerNorm(x).
        # INT8 path uses the fused bf16-strict kernel; default BF16/FP8
        # path keeps the un-fused upstream pair so SM89/SM120 numerics
        # match upstream/main bit-for-bit.
        if self.use_int8_decoder:
            fvk.bias_residual_layer_norm_bf16(
                B["vision_x"].ptr.value,           # residual (in-place)
                B["vision_x_norm"].ptr.value,       # x (attn output)
                W["vision_attn_o_b"][i],            # bias_pre
                W["vision_pre_ffn_norm_w"][i],
                W["vision_pre_ffn_norm_b"][i],
                B["vision_x_norm"].ptr.value,       # out
                seq, VIS_D, 1e-5, stream=stream)
        else:
            fvk.bias_residual(
                B["vision_x"].ptr.value, B["vision_x_norm"].ptr.value,
                W["vision_attn_o_b"][i], seq, VIS_D, stream=stream)
            fvk.layer_norm(
                B["vision_x"].ptr.value,
                W["vision_pre_ffn_norm_w"][i], W["vision_pre_ffn_norm_b"][i],
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, 1e-5, stream=stream)

        # FFN up → hidden, + bias, + GELU
        if use_int8_vis_static:
            self._vis_static_int8_gemm(
                B["vision_x_norm"].ptr.value, seq * VIS_D,
                f"vis_up_{i}", f"vision_ffn_up_w_{i}",
                B["vision_hidden"].ptr.value,
                seq, VIS_H, VIS_D, stream)
        elif use_int8_vis:
            self._enc_int8_gemm(
                B["vision_x_norm"].ptr.value, seq * VIS_D,
                f"vision_ffn_up_w_{i}",
                B["vision_hidden"].ptr.value,
                seq, VIS_H, VIS_D, stream)
        elif use_fp8:
            self._fp8_gemm(
                B["vision_x_norm"].ptr.value, seq * VIS_D,
                f"vision_ffn_up_w_{i}",
                B["vision_hidden"].ptr.value,
                seq, VIS_H, VIS_D, stream)
        else:
            gemm.bf16_nn(
                B["vision_x_norm"].ptr.value, W["vision_ffn_up_w"][i],
                B["vision_hidden"].ptr.value,
                seq, VIS_H, VIS_D, stream=stream)
        # bias + GELU on the FFN-hidden buffer.
        # INT8 path uses the fused bf16-strict kernel; default BF16/FP8
        # path keeps the un-fused upstream pair (add_bias + gelu_inplace)
        # so SM89/SM120 numerics match upstream/main bit-for-bit.
        if self.use_int8_decoder:
            fvk.bias_gelu_bf16_strict(
                B["vision_hidden"].ptr.value, W["vision_ffn_up_b"][i],
                seq, VIS_H, stream=stream)
        else:
            self._bias_add_bf16(
                B["vision_hidden"].ptr.value, W["vision_ffn_up_b"][i],
                seq, VIS_H, stream)
            fvk.gelu_inplace(
                B["vision_hidden"].ptr.value, seq * VIS_H, stream=stream)

        # FFN down → x_norm, then x += x_norm + down_bias
        if use_int8_vis_static:
            self._vis_static_int8_gemm(
                B["vision_hidden"].ptr.value, seq * VIS_H,
                f"vis_down_{i}", f"vision_ffn_down_w_{i}",
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, VIS_H, stream)
        elif use_int8_vis:
            self._enc_int8_gemm(
                B["vision_hidden"].ptr.value, seq * VIS_H,
                f"vision_ffn_down_w_{i}",
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, VIS_H, stream)
        elif use_fp8:
            self._fp8_gemm(
                B["vision_hidden"].ptr.value, seq * VIS_H,
                f"vision_ffn_down_w_{i}",
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, VIS_H, stream)
        else:
            gemm.bf16_nn(
                B["vision_hidden"].ptr.value, W["vision_ffn_down_w"][i],
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, VIS_H, stream=stream)
        if is_last:
            # Last layer: just bias_residual; vision_x is the final residual,
            # consumed by avg_pool_vision_tokens / multi-modal projector.
            # No follow-up LN to fuse.
            fvk.bias_residual(
                B["vision_x"].ptr.value, B["vision_x_norm"].ptr.value,
                W["vision_ffn_down_b"][i], seq, VIS_D, stream=stream)
        else:
            # Layers 0..N-2: post-FFN bias_residual + NEXT layer's pre-attn
            # LayerNorm. INT8 path fuses both into one kernel; default
            # BF16/FP8 path runs the un-fused upstream pair so SM89/SM120
            # numerics match upstream/main bit-for-bit. Either way,
            # vision_x_norm ends up holding LN(vision_x post-residual)
            # ready for layer i+1's attn QKV.
            if self.use_int8_decoder:
                fvk.bias_residual_layer_norm_bf16(
                    B["vision_x"].ptr.value,                  # residual (in-place)
                    B["vision_x_norm"].ptr.value,              # x (FFN-down output)
                    W["vision_ffn_down_b"][i],                 # bias_pre
                    W["vision_pre_attn_norm_w"][i + 1],
                    W["vision_pre_attn_norm_b"][i + 1],
                    B["vision_x_norm"].ptr.value,              # out (next layer's LN input)
                    seq, VIS_D, 1e-5, stream=stream)
            else:
                fvk.bias_residual(
                    B["vision_x"].ptr.value, B["vision_x_norm"].ptr.value,
                    W["vision_ffn_down_b"][i], seq, VIS_D, stream=stream)
                fvk.layer_norm(
                    B["vision_x"].ptr.value,
                    W["vision_pre_attn_norm_w"][i + 1],
                    W["vision_pre_attn_norm_b"][i + 1],
                    B["vision_x_norm"].ptr.value,
                    seq, VIS_D, 1e-5, stream=stream)

    # ══════════════════════════════════════════════════════════════════
    #   Phase B: Gemma-2B encoder
    # ══════════════════════════════════════════════════════════════════

    def transformer_encoder(self, stream: int = 0) -> None:
        """Project vision output + language tokens through the Gemma-2B encoder.

        The language embeddings have already been copied into
        ``bufs['encoder_x'][nv*256 : nv*256+prompt_len]`` by :meth:`forward`.
        """
        fvk = self.fvk
        gemm = self.gemm
        W = self.weights
        B = self.bufs
        seq = self.encoder_seq_len
        # vs_enc: token count fed to the encoder (post-pool); equals vision_seq when no pooling
        vs_enc = self.vision_seq_enc
        use_fp8 = self.use_fp8

        # B0: LayerNorm(vision output) → project 1152→2048 + bias → encoder_x[:vs_enc]
        # When vision_pool_factor > 1, read from vision_x_pooled (reduced token count);
        # otherwise vision_x_pooled aliases vision_x so behaviour is unchanged.
        ops = self._mega_prefix
        projector_fp8 = use_fp8 and "vision_projector_w" in W.get("fp8", {})
        projected = False
        if (ops is not None and projector_fp8 and self.fp8_calibrated
                and "vision_projector_w" in self.fp8_act_scales):
            act_fp8_ptr, _ = self._pick_fp8_scratch("vision_projector_w", vs_enc * VIS_D)
            sp = self._fp8_static_scale_ptr("vision_projector_w")
            if ops.vis_final_ln_fp8(B["vision_x_pooled"].ptr.value, W["vision_final_norm_w"],
                                    W["vision_final_norm_b"], act_fp8_ptr, vs_enc, self._siglip_ln_eps, sp, stream):
                w_fp8_ptr, w_scale_ptr = self._weight_fp8("vision_projector_w")
                self._fp8_matmul(act_fp8_ptr, w_fp8_ptr, B["encoder_x"].ptr.value, vs_enc, ENC_D, VIS_D, sp,
                                 w_scale_ptr, stream)
                projected = True
        if not projected:
            fvk.layer_norm(
                B["vision_x_pooled"].ptr.value,
                W["vision_final_norm_w"], W["vision_final_norm_b"],
                B["vision_x_norm"].ptr.value,
                vs_enc, VIS_D, self._siglip_ln_eps, stream=stream)

            if projector_fp8:
                self._fp8_gemm(
                    B["vision_x_norm"].ptr.value, vs_enc * VIS_D,
                    "vision_projector_w",
                    B["encoder_x"].ptr.value,
                    vs_enc, ENC_D, VIS_D, stream)
            else:
                gemm.bf16_nn(
                    B["vision_x_norm"].ptr.value, W["encoder_multi_modal_projector_w"],
                    B["encoder_x"].ptr.value,
                    vs_enc, ENC_D, VIS_D, stream=stream)
        if not self._strict_visual_fusion:
            fvk.add_bias_bf16(
                B["encoder_x"].ptr.value, W["encoder_multi_modal_projector_b"],
                vs_enc, ENC_D, stream=stream)

        # Language embeds have been written by frontend into encoder_x[vs_enc:vs_enc+lang_len]

        # B1-B5: 18 encoder layers. Fuse previous B5 residual into this B1's RMS→FP8
        self._encoder_layers(seq, use_fp8 and self.fp8_calibrated, stream)

    def _enc_attn_fp8out(self, i: int, seq: int, stream: int) -> None:
        """Write the calibrated FP8 input of the O projection in the FA2 epilogue.

        This saves the BF16 store and the subsequent quantize_fp8_static launch.
        """
        a = self.attn
        wn = f"encoder_attn_o_w_{i}"
        act_fp8_ptr, _ = self._pick_fp8_scratch(wn, seq * ENC_D)
        sp = self._fp8_static_scale_ptr(wn)
        q = a.enc_Q[:seq].unsqueeze(0)
        k = a.enc_K[i, :seq].unsqueeze(0)
        v = a.enc_V[i, :seq].unsqueeze(0)
        o = a._enc_O[:, :seq]
        la, oa = a._enc_lse_accum, a._enc_o_accum
        a._fa2.fwd_bf16_fp8out(
            Q=q.data_ptr(), K=k.data_ptr(), V=v.data_ptr(), O=o.data_ptr(), softmax_lse=a._enc_lse.data_ptr(),
            softmax_lse_accum=la.data_ptr() if la is not None else 0, o_accum=oa.data_ptr() if oa is not None else 0,
            batch=1, seqlen_q=seq, seqlen_k=seq, num_heads_q=q.shape[2], num_heads_kv=k.shape[2], head_dim=q.shape[3],
            q_strides=(q.stride(0), q.stride(1), q.stride(2)), k_strides=(k.stride(0), k.stride(1), k.stride(2)),
            v_strides=(v.stride(0), v.stride(1), v.stride(2)), o_strides=(o.stride(0), o.stride(1), o.stride(2)),
            O_fp8=act_fp8_ptr, o_fp8_scale=sp, o_fp8_strides=(seq * ENC_D, ENC_D, ENC_HD), skip_bf16_output=True,
            softmax_scale=1.0 / (q.shape[3] ** 0.5), num_sms=a._num_sms, stream=stream)
        w_fp8_ptr, w_scale_ptr = self._weight_fp8(wn)
        self._fp8_matmul(act_fp8_ptr, w_fp8_ptr, self.bufs["encoder_x_norm"].ptr.value, seq, ENC_D, ENC_D, sp,
                         w_scale_ptr, stream)

    def _encoder_layer(self, i: int, seq: int, fuse_b1: bool, stream: int) -> None:
        """One Gemma-2B encoder layer."""
        fvk = self.fvk
        gemm = self.gemm
        W = self.weights
        B = self.bufs
        attn_ptrs = self._attn_ptrs
        fused = self.use_fp8 and self.fp8_calibrated
        use_int8_enc = self.use_int8_encoder

        # B1: RMSNorm → QKV GEMM
        ops = self._mega_prefix
        kv_done = False
        if use_int8_enc:
            # Fused RMSNorm → INT8 (one global-memory pass, no intermediate BF16)
            qkv_name = f"encoder_attn_qkv_w_{i}"
            layer_scale_qkv = self._int8_scale_buf(qkv_name, seq)
            act_i8_ptr = self._pick_enc_int8_scratch(seq * ENC_D)
            rms_weight = W.get("encoder_smoothquant", {}).get(
                (i, "qkv"), self._rms_ones_enc.ptr.value)
            if self._strict_visual_fusion and i == 0:
                # Consume the pending projector bias only for visual tokens.
                # Store BF16 back to encoder_x before the unchanged RMS/amax.
                fvk.pi05_projector_bias_rms_norm_int8(
                    B["encoder_x"].ptr.value, W["encoder_multi_modal_projector_b"],
                    rms_weight, act_i8_ptr, layer_scale_qkv.ptr.value,
                    seq, ENC_D, self.vision_seq_enc, 1e-6, stream=stream)
            else:
                fvk.rms_norm_int8_rowwise(
                    B["encoder_x"].ptr.value, rms_weight,
                    act_i8_ptr, layer_scale_qkv.ptr.value,
                    seq, ENC_D, 1e-6, stream=stream)
            self._int8_gemm_fused(
                act_i8_ptr, qkv_name,
                B["encoder_QKV"].ptr.value,
                seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D,
                layer_scale_qkv.ptr.value, stream)
        elif fused:
            qkv_name = f"encoder_attn_qkv_w_{i}"
            act_scale_ptr = self.fp8_act_scales[qkv_name].ptr.value
            if fuse_b1:
                # Fused: previous layer B5 residual + this layer's RMSNorm → FP8
                fvk.residual_add_rms_norm_fp8(
                    B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
                    self._rms_ones_enc.ptr.value,
                    B["enc_act_fp8"].ptr.value,
                    seq, ENC_D, 1e-6, act_scale_ptr, stream=stream)
            else:
                fvk.rms_norm_fp8(
                    B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
                    B["enc_act_fp8"].ptr.value,
                    seq, ENC_D, 1e-6, act_scale_ptr, stream=stream)
            if ops is not None and i == ENC_L - 1 and not self.prefix_export:
                kv_done = ops.gemma_kv_last(self, i, seq, B["enc_act_fp8"].ptr.value, act_scale_ptr, stream)
            if not kv_done:
                self._fp8_gemm_fused(
                    B["enc_act_fp8"].ptr.value, qkv_name,
                    B["encoder_QKV"].ptr.value,
                    seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D,
                    act_scale_ptr, stream)
        elif self.use_fp8:
            # Pre-calibration FP8 path: separate RMSNorm + dynamic quant inside _fp8_gemm
            fvk.rms_norm(
                B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
                B["encoder_x_norm"].ptr.value,
                seq, ENC_D, 1e-6, stream=stream)
            self._fp8_gemm(
                B["encoder_x_norm"].ptr.value, seq * ENC_D,
                f"encoder_attn_qkv_w_{i}",
                B["encoder_QKV"].ptr.value,
                seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D, stream)
        else:
            fvk.rms_norm(
                B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
                B["encoder_x_norm"].ptr.value,
                seq, ENC_D, 1e-6, stream=stream)
            gemm.bf16_nn(
                B["encoder_x_norm"].ptr.value, W["encoder_attn_qkv_w"][i],
                B["encoder_QKV"].ptr.value,
                seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D, stream=stream)

        # Split QKV + apply RoPE. K/V go into attn_backend's layer cache slice.
        k_ptr, v_ptr = self._enc_kv_layer_ptrs(i, offset_tokens=0)
        if not kv_done and ops is not None and fused and not use_int8_enc:
            kv_done = ops.gemma_rope_vec(
                i, B["encoder_QKV"].ptr.value, B["encoder_rope_weights"].ptr.value,
                attn_ptrs["enc_Q"], k_ptr, v_ptr, seq, stream)
        if not kv_done:
            fvk.qkv_split_rope(
                B["encoder_QKV"].ptr.value,
                B["encoder_rope_weights"].ptr.value,
                attn_ptrs["enc_Q"],  # (seq, 8, 256) — split from QKV into attn buf
                k_ptr, v_ptr,
                seq, ENC_NH * ENC_HD, ENC_NKV * ENC_HD, ENC_NKV * ENC_HD,
                ENC_HD, stream=stream)

        if i == ENC_L - 1 and not self.prefix_export:
            # Last layer: no post-attn projection/FFN needed — encoder output is
            # the K/V cache which the decoder reads. Skip to next phase.
            # With prefix_export the layer runs to completion so the exported
            # hidden state is the true final residual stream.
            return

        if (ops is not None and fused and not use_int8_enc and not self._enc_o_fp4
                and not self._fixed_shape and not getattr(self.attn, "_fixed_shape", False)
                and getattr(self.attn, "_fa2_sites", {}).get("encoder", False)
                and hasattr(getattr(self.attn, "_fa2", None), "fwd_bf16_fp8out")
                and f"encoder_attn_o_w_{i}" in self.fp8_act_scales):
            self._enc_attn_fp8out(i, seq, stream)
            ops.record("Fo8", "fwd_bf16_fp8out", seq)
        else:
            # B2: Attention (GQA) — returns output pointer (no copy).
            enc_o_ptr = self.attn.run("encoder", i, q_seq=seq, stream=stream)

            # B3: Attn output projection → x_norm (NVFP4 when the frontend
            # quantized it: FLASHRT_PI05_ENC_O_NVFP4=1, ~1% faster, action cosine
            # min 0.9990 vs 0.9992 on the LIBERO eval frames)
            if fused and self._ffn_fp4 and self._enc_o_fp4 and self.fp8_calibrated:
                self._ffn_fp4_check(seq, stream)
                x4, x4sf = B["ffn4_enc_x"].ptr.value, B["ffn4_enc_x_sf"].ptr.value
                o_w, o_sf, _ = self.weights["ffn_nvfp4"]["enc"][i]["o"]
                rc = fvk.nvfp4_quant(enc_o_ptr, ENC_D, x4, x4sf, self._ffn_fp4_s(("enc_o", i, "gs")), seq, ENC_D, stream)
                if rc == 0:
                    rc = fvk.nvfp4_gemm_bias_res_bf16out(x4, o_w, x4sf, o_sf, self._ffn_fp4_zero_bias.ptr.value, 0,
                                                         B["encoder_x_norm"].ptr.value, seq, ENC_D, ENC_D,
                                                         self._ffn_fp4_s(("enc_o", i, "alpha")), 0.0, 1, stream)
                if rc != 0:
                    raise RuntimeError(f"Gemma NVFP4 attention output layer {i} failed: status {rc}")
            elif use_int8_enc:
                self._enc_int8_gemm(
                    enc_o_ptr, seq * ENC_D,
                    f"encoder_attn_o_w_{i}",
                    B["encoder_x_norm"].ptr.value,
                    seq, ENC_D, ENC_D, stream)
            elif self.use_fp8:
                self._fp8_gemm(
                    enc_o_ptr, seq * ENC_D,
                    f"encoder_attn_o_w_{i}",
                    B["encoder_x_norm"].ptr.value,
                    seq, ENC_D, ENC_D, stream)
            else:
                gemm.bf16_nn(
                    enc_o_ptr, W["encoder_attn_o_w"][i],
                    B["encoder_x_norm"].ptr.value,
                    seq, ENC_D, ENC_D, stream=stream)

        if fused and self._ffn_fp4:
            # NVFP4 FFN: x += x_norm, x_norm = FFN(RMS(x)); the next layer's
            # fused B1 adds x_norm back (no B5 in fused mode).
            self._encoder_ffn_nvfp4(i, seq, B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value, stream)
            return

        # B4: (residual_add + RMSNorm) fused → INT8 gate and up GEMMs
        if use_int8_enc:
            # Fused: x += x_norm (attn_o); RMSNorm(x) → INT8.
            # Gate and up are quantized from the same activation (act_i8, act_scale).
            gate_name = f"encoder_ffn_gate_w_{i}"
            up_name   = f"encoder_ffn_up_w_{i}"
            act_scale = self._int8_scale_buf(gate_name, seq)
            act_i8_ptr = self._pick_enc_int8_scratch(seq * ENC_D)
            rms_weight = W.get("encoder_smoothquant", {}).get(
                (i, "ffn"), self._rms_ones_enc.ptr.value)
            fvk.residual_add_rms_norm_int8_rowwise(
                B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
                rms_weight,
                act_i8_ptr, act_scale.ptr.value,
                seq, ENC_D, 1e-6, stream=stream)
            # Gate GEMM → gate_buf (seq, ENC_H)
            self._int8_gemm_fused(
                act_i8_ptr, gate_name,
                B["encoder_gate_buf"].ptr.value,
                seq, ENC_H, ENC_D,
                act_scale.ptr.value, stream)
            self._int8_geglu_gemm(
                act_i8_ptr, up_name,
                B["encoder_gate_buf"].ptr.value,
                B["encoder_gate_merged"].ptr.value,
                B["encoder_hidden"].ptr.value,
                seq, ENC_H, ENC_D, act_scale.ptr.value, stream)
        elif fused:
            # Fused: residual + RMS → FP8 in one kernel, then FP8 GEMM
            gu_name = f"encoder_ffn_gate_up_w_{i}"
            act_scale_gu = self.fp8_act_scales[gu_name].ptr.value
            fvk.residual_add_rms_norm_fp8(
                B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
                self._rms_ones_enc.ptr.value,
                B["enc_act_fp8"].ptr.value,
                seq, ENC_D, 1e-6, act_scale_gu, stream=stream)
            self._fp8_gemm_fused(
                B["enc_act_fp8"].ptr.value, gu_name,
                B["encoder_gate_merged"].ptr.value,
                seq, 2 * ENC_H, ENC_D, act_scale_gu, stream)
        elif self.use_fp8:
            # Pre-calibration: separate residual + rms + fp8_gemm
            fvk.residual_add(
                B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
                seq * ENC_D, stream=stream)
            fvk.rms_norm(
                B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
                B["encoder_x_norm"].ptr.value,
                seq, ENC_D, 1e-6, stream=stream)
            self._fp8_gemm(
                B["encoder_x_norm"].ptr.value, seq * ENC_D,
                f"encoder_ffn_gate_up_w_{i}",
                B["encoder_gate_merged"].ptr.value,
                seq, 2 * ENC_H, ENC_D, stream)
        else:
            fvk.residual_add(
                B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
                seq * ENC_D, stream=stream)
            fvk.rms_norm(
                B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
                B["encoder_x_norm"].ptr.value,
                seq, ENC_D, 1e-6, stream=stream)
            # Non-FP8 path: gate+up are separate 2 GEMMs into gate and hidden
            gemm.bf16_nn(
                B["encoder_x_norm"].ptr.value, W["encoder_ffn_gate_w"][i],
                B["encoder_gate_merged"].ptr.value,
                seq, ENC_H, ENC_D, stream=stream)
            gemm.bf16_nn(
                B["encoder_x_norm"].ptr.value, W["encoder_ffn_up_w"][i],
                B["encoder_hidden"].ptr.value,
                seq, ENC_H, ENC_D, stream=stream)

        # GELU(gate) * up → hidden, then FFN down GEMM.
        if use_int8_enc:
            # The INT8 gate/up path already filled encoder_hidden.
            self._enc_int8_gemm(
                B["encoder_hidden"].ptr.value, seq * ENC_H,
                f"encoder_ffn_down_w_{i}",
                B["encoder_x_norm"].ptr.value,
                seq, ENC_D, ENC_H, stream)
        elif fused:
            down_name = f"encoder_ffn_down_w_{i}"
            act_scale_down = self.fp8_act_scales[down_name].ptr.value
            fvk.gate_geglu_merged_fp8(
                B["encoder_gate_merged"].ptr.value,
                B["enc_act_fp8_large"].ptr.value,
                seq, ENC_H, act_scale_down, stream=stream)
            self._fp8_gemm_fused(
                B["enc_act_fp8_large"].ptr.value, down_name,
                B["encoder_x_norm"].ptr.value,
                seq, ENC_D, ENC_H, act_scale_down, stream)
        elif self.use_fp8:
            fvk.gate_geglu_merged(
                B["encoder_gate_merged"].ptr.value,
                B["encoder_hidden"].ptr.value,
                seq, ENC_H, stream=stream)
            self._fp8_gemm(
                B["encoder_hidden"].ptr.value, seq * ENC_H,
                f"encoder_ffn_down_w_{i}",
                B["encoder_x_norm"].ptr.value,
                seq, ENC_D, ENC_H, stream)
        else:
            fvk.gate_geglu(
                B["encoder_gate_merged"].ptr.value,
                B["encoder_hidden"].ptr.value,
                B["encoder_hidden"].ptr.value,
                seq * ENC_H, stream=stream)
            gemm.bf16_nn(
                B["encoder_hidden"].ptr.value, W["encoder_ffn_down_w"][i],
                B["encoder_x_norm"].ptr.value,
                seq, ENC_D, ENC_H, stream=stream)

        # B5: Residual (skipped in fused mode — next layer's B1 handles it)
        if not fused:
            fvk.residual_add(
                B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
                seq * ENC_D, stream=stream)

    # ══════════════════════════════════════════════════════════════════
    #   Phase C: Gemma-300M decoder (flow matching)
    # ══════════════════════════════════════════════════════════════════

    def _copy_rtc_prefix(self, prefix_len: int, stream: int = 0) -> None:
        if prefix_len <= 0:
            return
        if prefix_len > self.chunk_size:
            raise ValueError(
                f"rtc prefix_len {prefix_len} exceeds chunk_size "
                f"{self.chunk_size}")
        nbytes = int(prefix_len) * ACTION_DIM * 2
        self.fvk.gpu_copy(
            self.bufs["diffusion_noise"].ptr.value,
            self.bufs["rtc_prev_action_chunk"].ptr.value,
            nbytes,
            stream,
        )

    def _decoder_begin(self, rtc_prefix_len: int, stream: int) -> None:
        """Before the first step of a call: a binding whose denoising state
        is not ``diffusion_noise`` itself prepares it here. The base pipeline
        denoises ``diffusion_noise`` in place."""

    def _decoder_one_kernel(self, rtc_prefix_len: int, stream: int) -> bool:
        if not self._mega_requested:
            return False
        from flash_rt.models.pi05 import mega_decoder
        if not mega_decoder.eligible(self, rtc_prefix_len):
            return False
        if self._mega is None:
            # Created by the first calibrated run: record_infer_graph's warmup.
            capturing = ctypes.c_int(0)
            _check_cuda(self._cudart.cudaStreamIsCapturing(
                ctypes.c_void_p(int(stream)), ctypes.byref(capturing)), "mega stream capture query")
            if capturing.value:
                raise RuntimeError("the mega decoder must be created before graph capture")
            try:
                self._mega = mega_decoder.MegaDecoder(self)
            except mega_decoder.MegaDecoderUnavailable as e:
                logger.warning("kernel_mode='mega' falls back to the skinny kernels: %s", e)
                self._mega_unavailable = str(e)
                self._mega_requested = False
                return False
            logger.info("Pi0.5 mega decoder: enc_seq=%d %s", self.encoder_seq_len, self._mega.info)
        self._mega.launch(stream)
        return True

    def check_decoder_run(self, out: np.ndarray) -> None:
        """Raise if the mega decoder run that returned ``out`` timed out, and
        reset the kernel. It reports a failed run by returning NaN, so finite
        values need no device read. The stream must be synchronized."""
        if np.isfinite(out).all():
            return
        timeouts = self._mega.check()
        if timeouts:
            raise RuntimeError(f"the mega decoder timed out in {timeouts} waits: result discarded, kernel reset")
        raise RuntimeError("the mega decoder returned non-finite actions")

    def _decoder_action_in_nvfp4(self, step: int, rows: int, stream: int,
                                 suffix: str = "") -> None:
        B = self.bufs
        W = self.weights
        # C0 + C1 of layer 0 in one launch, the norm emitting NVFP4.
        rc = self.fvk.pi05_dec_fp4_action_in_norm(
            B["diffusion_noise" + suffix].ptr.value,
            W["decoder_action_in_proj_w"], W["decoder_action_in_proj_b"],
            B["decoder_x" + suffix].ptr.value, self._rms_ones_dec.ptr.value,
            self._style_slice_ptr("decoder_style_attn", step, 0),
            B["dec_act_fp8" + suffix].ptr.value, B["dec_act_sf" + suffix].ptr.value,
            B["gate_buf" + suffix].ptr.value,
            self._fp8_static_scale_ptr("decoder_attn_qkv_w_0", step=step),
            rows, 1e-6, self._skinny_pdl, stream)
        if rc != 0:
            raise RuntimeError(f"NVFP4 decoder action_in failed: cudaError {rc}")

    def _decoder_step_in(self, step: int, ds: int, stream: int):
        """C0 of a denoising step: the action input projection into
        ``decoder_x`` (and, on the fused routes, layer 0's attention norm).
        Returns ``skip_c1(i)``: whether layer ``i``'s attention norm (C1) was
        already written by the launch before it."""
        fvk = self.fvk
        gemm = self.gemm
        W = self.weights
        B = self.bufs
        fused = self.use_fp8_decoder and self.fp8_calibrated
        skinny_step = fused and self._skinny
        if skinny_step and self._dec_fp4:
            self._decoder_action_in_nvfp4(step, ds, stream)
        elif skinny_step:
            # C0 + C1 of layer 0 in one launch: action input
            # projection with bias into the residual stream, then
            # the first adaptive norm to FP8.
            rc = fvk.pi05_dec_skinny_action_in_norm(
                B["diffusion_noise"].ptr.value,
                W["decoder_action_in_proj_w"], W["decoder_action_in_proj_b"],
                B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                self._style_slice_ptr("decoder_style_attn", step, 0),
                B["dec_act_fp8"].ptr.value, B["gate_buf"].ptr.value,
                self._fp8_static_scale_ptr("decoder_attn_qkv_w_0"),
                ds, 1e-6, self._skinny_pdl, stream)
            if rc != 0:
                raise RuntimeError(f"skinny decoder action_in failed: cudaError {rc}")
        else:
            # C0: Action input projection: noise (ds, 32) → decoder_x (ds, 1024)
            gemm.bf16_nn(
                B["diffusion_noise"].ptr.value,
                W["decoder_action_in_proj_w"],
                B["decoder_x"].ptr.value,
                ds, DEC_D, ACTION_DIM, stream=stream)
            self._bias_add_bf16(
                B["decoder_x"].ptr.value, W["decoder_action_in_proj_b"],
                ds, DEC_D, stream)

        def skip_c1(i: int) -> bool:
            return ((fused or self.use_int8_decoder) and i > 0) or skinny_step
        return skip_c1

    def _decoder_step_out(self, step: int, ds: int, stream: int) -> None:
        """C8 of a denoising step: the final norm, the output projection and
        the state's update (Euler, or the stochastic step), the denoise trace
        recorded on the way."""
        fvk = self.fvk
        gemm = self.gemm
        W = self.weights
        B = self.bufs
        fused = self.use_fp8_decoder and self.fp8_calibrated
        skinny_step = fused and self._skinny
        if skinny_step:
            # C8 in one launch: output projection with bias, the
            # trace copies, and the in-place Euler update.
            trace_x = trace_delta = 0
            if self.denoise_trace:
                off = step * ds * ACTION_DIM * 2
                trace_x = B["denoise_trace_x"].ptr.value + off
                trace_delta = B["denoise_trace_delta"].ptr.value + off
            if self.sde:
                rc = fvk.pi05_dec_skinny_action_out_residual_sde(
                    B["x_normed_buf"].ptr.value,
                    W["decoder_action_out_proj_w"], W["decoder_action_out_proj_b"],
                    B["decoder_action_buf"].ptr.value, B["diffusion_noise"].ptr.value,
                    trace_x, trace_delta, *self._sde_step_ptrs(step, ds),
                    ds, self._skinny_pdl, stream)
            else:
                rc = fvk.pi05_dec_skinny_action_out_residual(
                    B["x_normed_buf"].ptr.value,
                    W["decoder_action_out_proj_w"], W["decoder_action_out_proj_b"],
                    B["decoder_action_buf"].ptr.value, B["diffusion_noise"].ptr.value,
                    trace_x, trace_delta, ds, self._skinny_pdl, stream)
            if rc != 0:
                raise RuntimeError(f"skinny decoder action_out failed: cudaError {rc}")
        else:
            # C8: Final AdaRMSNorm + output projection
            fvk.ada_rms_norm_style(
                B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                self._style_slice_ptr("decoder_style_final", step),
                B["x_normed_buf"].ptr.value, B["gate_buf"].ptr.value,
                ds, DEC_D, 1e-6, stream=stream)
            gemm.bf16_nn(
                B["x_normed_buf"].ptr.value,
                W["decoder_action_out_proj_w"],
                B["decoder_action_buf"].ptr.value,
                ds, ACTION_DIM, DEC_D, stream=stream)
            self._bias_add_bf16(
                B["decoder_action_buf"].ptr.value,
                W["decoder_action_out_proj_b"],
                ds, ACTION_DIM, stream)
            if self.denoise_trace:
                self._record_denoise_step(
                    step, B["diffusion_noise"], B["decoder_action_buf"],
                    ds, stream)
            # noise += action_buf (weights pre-scaled by -1/num_steps by frontend)
            if self.sde:
                eps_ptr, sigma_ptr = self._sde_step_ptrs(step, ds)
                rc = fvk.pi05_sde_residual_add(
                    B["diffusion_noise"].ptr.value,
                    B["decoder_action_buf"].ptr.value,
                    eps_ptr, sigma_ptr, ds * ACTION_DIM, stream)
                if rc != 0:
                    raise RuntimeError(f"pi05_sde_residual_add failed: cudaError {rc}")
            else:
                fvk.residual_add(
                    B["diffusion_noise"].ptr.value,
                    B["decoder_action_buf"].ptr.value,
                    ds * ACTION_DIM, stream=stream)

    def _decoder_layer(self, i: int, step: int, enc_seq: int, ds: int,
                       skip_c1: bool, stream: int) -> None:
        """One Gemma-300M decoder layer."""
        fvk = self.fvk
        gemm = self.gemm
        W = self.weights
        B = self.bufs
        attn_ptrs = self._attn_ptrs
        fused = self.use_fp8_decoder and self.fp8_calibrated
        if fused and self._skinny:
            self._decoder_layer_skinny(i, step, enc_seq, ds, skip_c1, stream)
            return

        # C1: AdaRMSNorm with style modulation → FP8 (fused) or BF16
        qkv_name = f"decoder_attn_qkv_w_{i}"
        if fused:
            act_scale_qkv = self._fp8_static_scale_ptr(qkv_name)
            if not skip_c1:
                fvk.ada_rms_norm_style_fp8(
                    B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                    self._style_slice_ptr("decoder_style_attn", step, i),
                    B["dec_act_fp8"].ptr.value, B["gate_buf"].ptr.value,
                    ds, DEC_D, 1e-6, act_scale_qkv, stream=stream)
            self._fp8_gemm_fused(
                B["dec_act_fp8"].ptr.value, qkv_name,
                B["decoder_QKV"].ptr.value,
                ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D,
                act_scale_qkv, stream)
        else:
            if self.use_int8_decoder:
                act_i8_ptr = B["dec_act_int8"].ptr.value
                act_scale_qkv = self._int8_scale_buf(qkv_name, ds).ptr.value
                if not skip_c1:
                    fvk.ada_rms_norm_style_int8(
                        B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                        self._style_slice_ptr("decoder_style_attn", step, i),
                        act_i8_ptr, B["gate_buf"].ptr.value,
                        ds, DEC_D, 1e-6, act_scale_qkv, stream=stream)
            else:
                fvk.ada_rms_norm_style(
                    B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                    self._style_slice_ptr("decoder_style_attn", step, i),
                    B["x_normed_buf"].ptr.value, B["gate_buf"].ptr.value,
                    ds, DEC_D, 1e-6, stream=stream)
            if self.use_fp8_decoder:
                self._fp8_gemm(
                    B["x_normed_buf"].ptr.value, ds * DEC_D,
                    qkv_name,
                    B["decoder_QKV"].ptr.value,
                    ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D, stream)
            elif self.use_int8_decoder:
                self._int8_gemm_fused(
                    B["dec_act_int8"].ptr.value, qkv_name,
                    B["decoder_QKV"].ptr.value,
                    ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D,
                    self._int8_scale_buf(qkv_name, ds).ptr.value, stream)
            else:
                gemm.bf16_nn(
                    B["x_normed_buf"].ptr.value, W["decoder_attn_qkv_w"][i],
                    B["decoder_QKV"].ptr.value,
                    ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D, stream=stream)

        # C2: QKV split + RoPE. Decoder K/V write into enc cache after prefix.
        if self._fixed_shape:
            # Fixed graph: append the action K/V right after the VALID prefix
            # (runtime row offset = devpos), so cross-attn over [0:valid+chunk]
            # is one contiguous (seqused) call. K/V pointers are cache base.
            k_base, v_base = self._enc_kv_layer_ptrs(i, offset_tokens=0)
            fvk.qkv_split_rope_devpos(
                B["decoder_QKV"].ptr.value,
                B["decoder_rope_weights"].ptr.value,
                attn_ptrs["dec_Q"],
                k_base, v_base, self.attn.dec_devpos.data_ptr(),
                ds, DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD,
                DEC_HD, stream=stream)
        else:
            k_ptr, v_ptr = self._enc_kv_layer_ptrs(i, offset_tokens=enc_seq)
            fvk.qkv_split_rope(
                B["decoder_QKV"].ptr.value,
                B["decoder_rope_weights"].ptr.value,
                attn_ptrs["dec_Q"],
                k_ptr, v_ptr,
                ds, DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD,
                DEC_HD, stream=stream)

        # C3: Cross-attention (decoder Q over enc+dec K/V cache) — returns ptr.
        dec_o_ptr = self.attn.run(
            "decoder", i,
            q_seq=ds,
            kv_seq=enc_seq + ds,
            stream=stream,
        )

        # C4: Attn output projection
        if self.use_fp8_decoder:
            self._fp8_gemm(
                dec_o_ptr, ds * DEC_NH * DEC_HD,
                f"decoder_attn_o_w_{i}",
                B["x_normed_buf"].ptr.value,
                ds, DEC_D, DEC_NH * DEC_HD, stream)
        elif self.use_int8_decoder:
            self._int8_gemm(
                dec_o_ptr, ds * DEC_NH * DEC_HD,
                f"decoder_attn_o_w_{i}",
                B["x_normed_buf"].ptr.value,
                ds, DEC_D, DEC_NH * DEC_HD, stream)
        else:
            gemm.bf16_nn(
                dec_o_ptr, W["decoder_attn_o_w"][i],
                B["x_normed_buf"].ptr.value,
                ds, DEC_D, DEC_NH * DEC_HD, stream=stream)

        # C4→C5: gate*residual + AdaRMSNorm + FFN gate/up projections
        gu_name   = f"decoder_ffn_gate_up_w_{i}"    # FP8/BF16 merged name (legacy)
        gate_name = f"decoder_ffn_gate_w_{i}"       # INT8 separate gate
        up_name   = f"decoder_ffn_up_w_{i}"         # INT8 separate up
        if fused:
            act_scale_gu = self._fp8_static_scale_ptr(gu_name)
            fvk.gate_residual_ada_norm_fp8(
                B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
                B["gate_buf"].ptr.value,
                self._rms_ones_dec.ptr.value,
                self._style_slice_ptr("decoder_style_ffn", step, i),
                B["dec_act_fp8"].ptr.value, B["gate_buf"].ptr.value,
                ds, DEC_D, 1e-6, act_scale_gu, stream=stream)
            self._fp8_gemm_fused(
                B["dec_act_fp8"].ptr.value, gu_name,
                B["decoder_gate_merged"].ptr.value,
                ds, 2 * DEC_H, DEC_D, act_scale_gu, stream)
        else:
            if self.use_int8_decoder:
                act_i8_ptr = B["dec_act_int8"].ptr.value
                act_scale_gate = self._int8_scale_buf(gate_name, ds).ptr.value
                fvk.gate_residual_ada_norm_int8(
                    B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
                    B["gate_buf"].ptr.value,
                    self._rms_ones_dec.ptr.value,
                    self._style_slice_ptr("decoder_style_ffn", step, i),
                    act_i8_ptr, B["gate_buf"].ptr.value,
                    ds, DEC_D, 1e-6, act_scale_gate, stream=stream)
            else:
                fvk.gate_mul_residual(
                    B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
                    B["gate_buf"].ptr.value, ds * DEC_D, stream=stream)
                fvk.ada_rms_norm_style(
                    B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                    self._style_slice_ptr("decoder_style_ffn", step, i),
                    B["x_normed_buf"].ptr.value, B["gate_buf"].ptr.value,
                    ds, DEC_D, 1e-6, stream=stream)
            if self.use_fp8_decoder:
                self._fp8_gemm(
                    B["x_normed_buf"].ptr.value, ds * DEC_D,
                    gu_name,
                    B["decoder_gate_merged"].ptr.value,
                    ds, 2 * DEC_H, DEC_D, stream)
            elif self.use_int8_decoder:
                act_scale_gu_ptr = self._int8_scale_buf(gate_name, ds).ptr.value
                act_i8 = B["dec_act_int8"].ptr.value
                self._int8_gemm_fused(
                    act_i8, gate_name,
                    B["decoder_gate_buf"].ptr.value,
                    ds, DEC_H, DEC_D,
                    act_scale_gu_ptr, stream)
                self._int8_geglu_gemm(
                    act_i8, up_name,
                    B["decoder_gate_buf"].ptr.value,
                    B["decoder_gate_merged"].ptr.value,
                    B["decoder_hidden"].ptr.value,
                    ds, DEC_H, DEC_D, act_scale_gu_ptr, stream)
            else:
                gemm.bf16_nn(
                    B["x_normed_buf"].ptr.value, W["decoder_ffn_gate_w"][i],
                    B["decoder_gate_merged"].ptr.value,
                    ds, DEC_H, DEC_D, stream=stream)
                gemm.bf16_nn(
                    B["x_normed_buf"].ptr.value, W["decoder_ffn_up_w"][i],
                    B["decoder_hidden"].ptr.value,
                    ds, DEC_H, DEC_D, stream=stream)

        # C6: GELU(gate) * up → FFN down
        down_name = f"decoder_ffn_down_w_{i}"
        if fused:
            act_scale_down = self._fp8_static_scale_ptr(down_name)
            fvk.gate_geglu_merged_fp8(
                B["decoder_gate_merged"].ptr.value,
                B["dec_act_fp8_large"].ptr.value,
                ds, DEC_H, act_scale_down, stream=stream)
            self._fp8_gemm_fused(
                B["dec_act_fp8_large"].ptr.value, down_name,
                B["x_normed_buf"].ptr.value,
                ds, DEC_D, DEC_H, act_scale_down, stream)
        elif self.use_fp8_decoder:
            fvk.gate_geglu_merged(
                B["decoder_gate_merged"].ptr.value,
                B["decoder_hidden"].ptr.value,
                ds, DEC_H, stream=stream)
            self._fp8_gemm(
                B["decoder_hidden"].ptr.value, ds * DEC_H,
                down_name,
                B["x_normed_buf"].ptr.value,
                ds, DEC_D, DEC_H, stream)
        elif self.use_int8_decoder:
            # C4→C5 already wrote the gated FFN result to decoder_hidden.
            self._int8_gemm(
                B["decoder_hidden"].ptr.value, ds * DEC_H,
                down_name,
                B["x_normed_buf"].ptr.value,
                ds, DEC_D, DEC_H, stream)
        else:
            fvk.gate_geglu(
                B["decoder_gate_merged"].ptr.value,
                B["decoder_hidden"].ptr.value,
                B["decoder_hidden"].ptr.value,
                ds * DEC_H, stream=stream)
            gemm.bf16_nn(
                B["decoder_hidden"].ptr.value, W["decoder_ffn_down_w"][i],
                B["x_normed_buf"].ptr.value,
                ds, DEC_D, DEC_H, stream=stream)

        # C7→C1_next: gate*residual + next layer's AdaRMSNorm → FP8 (fused)
        if fused and i < DEC_L - 1:
            next_qkv = f"decoder_attn_qkv_w_{i + 1}"
            act_scale_next = self._fp8_static_scale_ptr(next_qkv)
            fvk.gate_residual_ada_norm_fp8(
                B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
                B["gate_buf"].ptr.value,
                self._rms_ones_dec.ptr.value,
                self._style_slice_ptr("decoder_style_attn", step, i + 1),
                B["dec_act_fp8"].ptr.value, B["gate_buf"].ptr.value,
                ds, DEC_D, 1e-6, act_scale_next, stream=stream)
        elif self.use_int8_decoder and i < DEC_L - 1:
            next_qkv = f"decoder_attn_qkv_w_{i + 1}"
            act_scale_next = self._int8_scale_buf(next_qkv, ds).ptr.value
            fvk.gate_residual_ada_norm_int8(
                B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
                B["gate_buf"].ptr.value,
                self._rms_ones_dec.ptr.value,
                self._style_slice_ptr("decoder_style_attn", step, i + 1),
                B["dec_act_int8"].ptr.value, B["gate_buf"].ptr.value,
                ds, DEC_D, 1e-6, act_scale_next, stream=stream)
        else:
            fvk.gate_mul_residual(
                B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
                B["gate_buf"].ptr.value, ds * DEC_D, stream=stream)

    # ══════════════════════════════════════════════════════════════════
    #   Full pipeline + calibration + graph
    # ══════════════════════════════════════════════════════════════════

    def run_pipeline(self, stream: int = 0) -> None:
        """Run vision → encoder → decoder end-to-end on ``stream``.

        Re-copies the stored language embeddings into ``encoder_x`` at the
        prompt slot because the encoder layers overwrite that region in
        place (residual stream). Without this, the second call on the
        same pipeline would feed the encoder its own previous output
        instead of fresh language tokens.
        """
        self._copy_lang_embeds_to_encoder_x(stream=stream)
        self.vision_encoder(stream)
        self.transformer_encoder(stream)
        if self.prefix_export:
            self._export_prefix_hidden(stream)
        self.transformer_decoder(stream)

    def calibrate_fp8(self) -> None:
        """Run one forward pass with dynamic quantization to collect FP8 scales.

        Equivalent to the Blackwell path: dynamic quant writes scales directly
        into each layer's persistent scale buffer (via ``_fp8_gemm``), so
        flipping ``fp8_calibrated = True`` afterwards enables the static-scale
        fused kernels with zero further work.
        """
        if not self.use_fp8 or self.fp8_calibrated:
            return

        if len(self.fp8_act_scales) > 0:
            self.fp8_calibrated = True
            logger.info("FP8 reuse-from-forward: %d scales already populated",
                        len(self.fp8_act_scales))
            return

        # Dynamic calibration pass (writes scales into fp8_act_scales as a
        # side effect of _fp8_gemm's non-calibrated code path).
        self.fp8_calibrated = False
        self.run_pipeline(stream=0)
        self._cudart.cudaDeviceSynchronize()
        self.fp8_calibrated = True
        logger.info("FP8 calibrated: %d activation scales collected",
                    len(self.fp8_act_scales))

    def autotune_gemms(self) -> None:
        """Benchmark cuBLASLt algorithms for each GEMM shape and cache the best.

        Call after ``calibrate_fp8()`` and before ``record_infer_graph()``.
        Idempotent: a pipeline's GEMM shapes are fixed, so once tuned, repeat
        calls return immediately (the frontend tunes before capture and
        record_infer_graph tunes again — without this guard that ran twice).
        """
        if self._gemms_autotuned:
            return
        B = self.bufs
        W = self.weights
        gemm = self.gemm
        nv = self.num_views
        vs = self.vision_seq
        seq = self.encoder_seq_len
        ds = self.chunk_size

        logger.info("Autotuning GEMM algorithms...")

        # Vision patch embedding (BF16)
        gemm.autotune_bf16_nn(
            B["vision_patches"].ptr.value,
            W["vision_patch_embedding_w"],
            B["vision_x"].ptr.value,
            vs, VIS_D, VIS_PATCH_FLAT)

        # Vision BF16 attention + FFN shapes (when FP8 and INT8 are both
        # disabled, e.g. Orin SM87).  Autotuning picks the best cuBLASLt
        # algorithm for each shape; all 27 layers share these 5 shapes so
        # one autotune run covers the entire SigLIP stack.
        # Output buffers must be large enough for each shape's output.
        if not self.use_fp8 and not self.use_int8_vision:
            for M_val, N_val, K_val, act_key, out_key, weight_ptr in [
                (vs, 3 * VIS_D, VIS_D, "vision_x_norm", "vision_QKV",
                 W["vision_attn_qkv_w"][0]),
                (vs, VIS_D,     VIS_D, "vision_x_norm", "vision_x_norm",
                 W["vision_attn_o_w"][0]),
                (vs, VIS_H,     VIS_D, "vision_x_norm", "vision_hidden",
                 W["vision_ffn_up_w"][0]),
                (vs, VIS_D,     VIS_H, "vision_hidden",  "vision_x_norm",
                 W["vision_ffn_down_w"][0]),
                (self.vision_seq_enc, ENC_D, VIS_D, "vision_x_norm", "encoder_x",
                 W["encoder_multi_modal_projector_w"]),
            ]:
                gemm.autotune_bf16_nn(
                    B[act_key].ptr.value, weight_ptr,
                    B[out_key].ptr.value,
                    M_val, N_val, K_val)

        # Vision FP8 shapes (the NVFP4 prefix tier does not use them)
        if self.use_fp8 and self.fp8_calibrated and "vision_attn_qkv_w_0" in self.weights.get("fp8", {}):
            for name_prefix, M_val, N_val, K_val, out_key in [
                ("vision_attn_qkv_w_0", vs, 3 * VIS_D, VIS_D, "vision_QKV"),
                ("vision_attn_o_w_0",   vs, VIS_D,     VIS_D, "vision_x_norm"),
                ("vision_ffn_up_w_0",   vs, VIS_H,     VIS_D, "vision_hidden"),
                ("vision_ffn_down_w_0", vs, VIS_D,     VIS_H, "vision_x_norm"),
                ("vision_projector_w",  vs, ENC_D,     VIS_D, "encoder_x"),
            ]:
                w_fp8_ptr, w_scale_ptr = self._weight_fp8(name_prefix)
                act_scale_ptr = self.fp8_act_scales[name_prefix].ptr.value
                act_buf_ptr, _ = self._pick_fp8_scratch(name_prefix, M_val * K_val)
                self._autotune_fp8_matmul(
                    act_buf_ptr, w_fp8_ptr, B[out_key].ptr.value,
                    M_val, N_val, K_val, act_scale_ptr, w_scale_ptr)

        # Encoder FP8 shapes
        if self.use_fp8 and self.fp8_calibrated:
            for name_prefix, M_val, N_val, K_val, out_key in [
                ("encoder_attn_qkv_w_0",    seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D, "encoder_QKV"),
                ("encoder_attn_o_w_0",      seq, ENC_D,      ENC_D, "encoder_x_norm"),
                ("encoder_ffn_gate_up_w_0", seq, 2 * ENC_H,  ENC_D, "encoder_gate_merged"),
                ("encoder_ffn_down_w_0",    seq, ENC_D,      ENC_H, "encoder_x_norm"),
            ]:
                w_fp8_ptr, w_scale_ptr = self._weight_fp8(name_prefix)
                act_scale_ptr = self.fp8_act_scales[name_prefix].ptr.value
                act_buf_ptr, _ = self._pick_fp8_scratch(name_prefix, M_val * K_val)
                self._autotune_fp8_matmul(
                    act_buf_ptr, w_fp8_ptr, B[out_key].ptr.value,
                    M_val, N_val, K_val, act_scale_ptr, w_scale_ptr)
        # Plain encoder GEMMs fall back to BF16 when neither FP8 nor
        # INT8 owns the encoder matmuls.
        elif not self.use_fp8 and not self.use_int8_encoder:
            for M_val, N_val, K_val, act_key, out_key, weight_ptr in [
                (seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D,
                 "encoder_x_norm", "encoder_QKV",
                 W["encoder_attn_qkv_w"][0]),
                (seq, ENC_D, ENC_D,
                 "encoder_x_norm", "encoder_x_norm",
                 W["encoder_attn_o_w"][0]),
                (seq, ENC_H, ENC_D,
                 "encoder_x_norm", "encoder_gate_merged",
                 W["encoder_ffn_gate_w"][0]),
                (seq, ENC_H, ENC_D,
                 "encoder_x_norm", "encoder_hidden",
                 W["encoder_ffn_up_w"][0]),
                (seq, ENC_D, ENC_H,
                 "encoder_hidden", "encoder_x_norm",
                 W["encoder_ffn_down_w"][0]),
            ]:
                gemm.autotune_bf16_nn(
                    B[act_key].ptr.value, weight_ptr,
                    B[out_key].ptr.value,
                    M_val, N_val, K_val)

        # Decoder FP8 shapes
        if self.use_fp8 and self.use_fp8_decoder and self.fp8_calibrated:
            for name_prefix, M_val, N_val, K_val, out_key in [
                ("decoder_attn_qkv_w_0",    ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D, "decoder_QKV"),
                ("decoder_attn_o_w_0",      ds, DEC_D,     DEC_NH * DEC_HD, "x_normed_buf"),
                ("decoder_ffn_gate_up_w_0", ds, 2 * DEC_H, DEC_D, "decoder_gate_merged"),
                ("decoder_ffn_down_w_0",    ds, DEC_D,     DEC_H, "x_normed_buf"),
            ]:
                w_fp8_ptr, w_scale_ptr = self._weight_fp8(name_prefix)
                act_scale_ptr = self.fp8_act_scales[name_prefix].ptr.value
                act_buf_ptr, _ = self._pick_fp8_scratch(name_prefix, M_val * K_val)
                self._autotune_fp8_matmul(
                    act_buf_ptr, w_fp8_ptr, B[out_key].ptr.value,
                    M_val, N_val, K_val, act_scale_ptr, w_scale_ptr)
        # Plain decoder GEMMs fall back to BF16 when neither FP8 nor
        # INT8 owns the decoder matmuls.
        elif not self.use_fp8_decoder and not self.use_int8_decoder:
            # BF16 decoder shapes dominate Orin baseline runtime. Tune them
            # explicitly before graph capture instead of relying on the
            # cuBLASLt heuristic top-1 selected at first use.
            decoder_shapes = [
                (ds, DEC_D, ACTION_DIM,
                 "diffusion_noise", "decoder_x",
                 W["decoder_action_in_proj_w"]),
                (ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D,
                 "x_normed_buf", "decoder_QKV",
                 W["decoder_attn_qkv_w"][0]),
                (ds, DEC_D, DEC_NH * DEC_HD,
                 "decoder_QKV", "x_normed_buf",
                 W["decoder_attn_o_w"][0]),
                (ds, DEC_H, DEC_D,
                 "x_normed_buf", "decoder_gate_merged",
                 W["decoder_ffn_gate_w"][0]),
                (ds, DEC_H, DEC_D,
                 "x_normed_buf", "decoder_hidden",
                 W["decoder_ffn_up_w"][0]),
                (ds, DEC_D, DEC_H,
                 "decoder_hidden", "x_normed_buf",
                 W["decoder_ffn_down_w"][0]),
                (ds, ACTION_DIM, DEC_D,
                 "x_normed_buf", "decoder_action_buf",
                 W["decoder_action_out_proj_w"]),
            ]
            for M_val, N_val, K_val, act_key, out_key, weight_ptr in decoder_shapes:
                gemm.autotune_bf16_nn(
                    B[act_key].ptr.value, weight_ptr,
                    B[out_key].ptr.value,
                    M_val, N_val, K_val)

        if self.use_int8_decoder and "decoder_attn_qkv_w_0" in self.weights.get("int8", {}):
            logger.info(
                "Skipping cuBLASLt INT8 autotune: decoder INT8 uses CUTLASS fused path")

        self._cudart.cudaDeviceSynchronize()
        self._gemms_autotuned = True
        logger.info("Autotune complete")

    # ── opt-in: route graph REPLAY through the FlashRT exec contract ──
    # FLASHRT_PI05_USE_EXEC=1 drives the captured infer/decoder graphs' replay
    # through the exec layer (adopt the ctypes CUDAGraph's instantiated exec,
    # replay on the same wrapped stream) instead of ctypes CUDAGraph.replay().
    # Used by the FP8/default Pi05 path. Default path is byte-identical.
    def _exec_lazy_init(self) -> None:
        if getattr(self, "_exec_inited", False):
            return
        self._exec_inited = True
        import os
        self._use_exec = os.environ.get(
            "FLASHRT_PI05_USE_EXEC", "0") not in ("0", "", "false", "False")
        if not self._use_exec:
            return
        self._exec_enable()

    def _exec_enable(self) -> None:
        """Create the exec ctx/graphs and adopt any already-captured graph
        execs (idempotent). Called from ``_exec_lazy_init`` (env opt-in) and
        from :meth:`export_runtime` (exporting implies exec routing)."""
        from flash_rt.models.pi05.runtime_export import exec_enable
        exec_enable(self)

    def record_infer_graph(self, external_stream_int: int | None = None) -> None:
        """Capture the full pipeline as a CUDA Graph.

        Because the attention backend may run framework-specific kernels
        (e.g. ``flash_attn_func`` via PyTorch), CUDA graph capture must use
        a stream that the backend's framework treats as "current" — otherwise
        the backend's kernels will launch on the framework's default stream,
        creating a cross-stream dependency that ``cudaStreamBeginCapture``
        refuses to record.

        Frontends that use a framework-aware attention backend should pass
        ``external_stream_int`` (the raw ``cudaStream_t`` int handle of a
        framework-owned stream) and wrap the call in their framework's
        "current stream" context. For example, the torch frontend does::

            torch_stream = torch.cuda.Stream()
            with torch.cuda.stream(torch_stream):
                pipeline.record_infer_graph(
                    external_stream_int=torch_stream.cuda_stream)

        If ``external_stream_int`` is ``None``, a raw cuda stream is created
        and used directly (this works only with pure-C attention backends).
        """
        if self.use_fp8 and not self.fp8_calibrated:
            self.calibrate_fp8()
        self.autotune_gemms()
        if self._ffn_fp4:
            self._ffn_fp4_finalize()

        self._graph = CUDAGraph()
        if external_stream_int is None:
            stream = self._graph.create_stream()
            stream_int = stream.value or 0
            stream_handle = stream
        else:
            stream_int = int(external_stream_int)
            stream_handle = ctypes.c_void_p(stream_int)
        self._graph_stream = stream_handle
        if self._fixed_shape and self._lang_ids_buf is None:
            self._allocate_language_token_buffers(self.max_prompt_len, stream_handle)

        # Warmup on the capture stream to stabilize allocations
        for _ in range(3):
            self.run_pipeline(stream=stream_int)
        self._cudart.cudaStreamSynchronize(stream_handle)
        if self._mega_requested and self._mega is None:
            logger.warning("kernel_mode='mega' does not cover this pipeline: its graphs use the skinny kernels")

        # Capture full pipeline
        self._graph.begin_capture(stream_handle)
        self.run_pipeline(stream=stream_int)
        self._graph.end_capture(stream_handle)
        self._cudart.cudaStreamSynchronize(stream_handle)
        logger.info("CUDA Graph captured for Pi05Pipeline")
        self._exec_lazy_init()
        if getattr(self, "_use_exec", False):
            self._exec_full.adopt(0, self._graph._graph_exec.value)

        # Also capture a decoder-only graph for temporal K/V caching.
        # This graph skips vision_encoder + transformer_encoder and runs only
        # transformer_decoder, reusing the K/V cache from the last full forward.
        # The language embeds and encoder K/V buffers are left intact.
        self._decoder_only_graph = CUDAGraph()
        for _ in range(3):
            self.transformer_decoder(stream=stream_int)
        self._cudart.cudaStreamSynchronize(stream_handle)
        self._decoder_only_graph.begin_capture(stream_handle)
        self.transformer_decoder(stream=stream_int)
        self._decoder_only_graph.end_capture(stream_handle)
        self._cudart.cudaStreamSynchronize(stream_handle)
        logger.info("CUDA Graph captured for Pi05Pipeline (decoder-only)")
        if getattr(self, "_use_exec", False):
            self._exec_dec.adopt(0, self._decoder_only_graph._graph_exec.value)

        from flash_rt.subgraphs.capture import run_capture_hooks
        run_capture_hooks(self, stream_handle, stream_int)

    # ══════════════════════════════════════════════════════════════════
    #   Public API
    # ══════════════════════════════════════════════════════════════════

    # ── Input buffer handles (frontend writes to these) ──

    @property
    def input_images_buf(self) -> CudaBuffer:
        """Pipeline input: observation images (num_views, 224, 224, 3) bf16."""
        return self.bufs["observation_images_normalized"]

    @property
    def input_noise_buf(self) -> CudaBuffer:
        """Pipeline input/output: diffusion noise (chunk_size, 32) bf16.

        Frontend writes initial noise here before :meth:`forward`; reads
        final actions from here after.
        """
        return self.bufs["diffusion_noise"]

    @property
    def input_rtc_prev_action_chunk_buf(self) -> CudaBuffer:
        """Optional RTC-prefix input: previous raw action chunk (chunk, 32)."""
        return self.bufs["rtc_prev_action_chunk"]

    # ── Denoise trace (optional, construction-time) ─────────────────

    def _allocate_denoise_trace_buffers(self, B: dict, rows: int,
                                        suffix: str = "") -> None:
        """Allocate ``(num_steps, rows, 32)`` bf16 slots for x_s and delta_s."""
        n = self.num_steps * int(rows) * ACTION_DIM
        B["denoise_trace_x" + suffix] = CudaBuffer.device_empty(n, BF16)
        B["denoise_trace_delta" + suffix] = CudaBuffer.device_empty(n, BF16)

    def _record_denoise_step(self, step: int, x_buf: CudaBuffer,
                             delta_buf: CudaBuffer, rows: int, stream: int,
                             suffix: str = "") -> None:
        """Copy the step's pre-update state and increment into the trace.

        Issued on ``stream`` right before the in-place Euler update, so
        ``trace_x[step]`` is x_s and ``trace_delta[step]`` is the value
        the update adds (``-v_s / num_steps`` for the flow-matching
        schedule). Two device-to-device copies of ``rows * 32`` bf16;
        captured into the CUDA graph like every other node.
        """
        nbytes = int(rows) * ACTION_DIM * 2
        off = int(step) * nbytes
        self.fvk.gpu_copy(
            self.bufs["denoise_trace_x" + suffix].ptr.value + off,
            x_buf.ptr.value, nbytes, stream)
        self.fvk.gpu_copy(
            self.bufs["denoise_trace_delta" + suffix].ptr.value + off,
            delta_buf.ptr.value, nbytes, stream)

    # ── Stochastic sampler buffers (optional, construction-time) ─────

    def _allocate_sde_buffers(self, B: dict, rows: int, suffix: str = "") -> None:
        """``(num_steps, rows, 32)`` bf16 per-step noise and, once per pipeline,
        ``(num_steps,)`` fp32 sigmas; both zero so the sampler starts as the ODE."""
        B["sde_eps" + suffix] = CudaBuffer.device_zeros(self.num_steps * int(rows) * ACTION_DIM, BF16)
        if "sde_sigma" not in B:
            B["sde_sigma"] = CudaBuffer.device_zeros(self.num_steps, FP32)

    def _sde_step_ptrs(self, step: int, rows: int, suffix: str = "") -> tuple:
        """Device pointers of step ``step``'s noise rows and sigma."""
        eps = self.bufs["sde_eps" + suffix].ptr.value + int(step) * int(rows) * ACTION_DIM * 2
        sigma = self.bufs["sde_sigma"].ptr.value + int(step) * 4
        return eps, sigma

    @property
    def sde_eps_buf(self) -> CudaBuffer:
        """Sampler input: per-step noise, ``(num_steps, chunk, 32)`` bf16."""
        if not self.sde:
            raise RuntimeError("pipeline was built without sde=True")
        return self.bufs["sde_eps"]

    @property
    def sde_sigma_buf(self) -> CudaBuffer:
        """Sampler input: per-step noise scale, ``(num_steps,)`` fp32."""
        if not self.sde:
            raise RuntimeError("pipeline was built without sde=True")
        return self.bufs["sde_sigma"]

    @property
    def denoise_trace_x_buf(self) -> CudaBuffer:
        """Trace output: per-step input state, ``(num_steps, chunk, 32)`` bf16."""
        if not self.denoise_trace:
            raise RuntimeError("pipeline was built without denoise_trace=True")
        return self.bufs["denoise_trace_x"]

    @property
    def denoise_trace_delta_buf(self) -> CudaBuffer:
        """Trace output: per-step increment, ``(num_steps, chunk, 32)`` bf16."""
        if not self.denoise_trace:
            raise RuntimeError("pipeline was built without denoise_trace=True")
        return self.bufs["denoise_trace_delta"]

    # ── Prefix hidden-state export (optional, construction-time) ────

    def _export_prefix_hidden(self, stream: int, suffix: str = "",
                              rows: int | None = None) -> None:
        """Materialize the encoder's final hidden state into ``prefix_hidden``.

        ``encoder_x`` holds the residual stream. Without the export the
        last layer stops after its K/V projection (the decoder only
        reads per-layer K/V), so the buffer would hold the state after
        17 of 18 layers; with ``prefix_export`` the last layer runs to
        completion. In the fused FP8 path the last layer's FFN output is
        then left pending in ``encoder_x_norm`` (the next layer's fused
        residual+norm would have added it), so the export adds it; on
        the non-fused paths the residual is already applied. Issued on
        ``stream`` after the encoder, inside the captured graph.
        """
        rows = self.encoder_seq_len if rows is None else int(rows)
        n = rows * ENC_D
        dst = self.bufs["prefix_hidden" + suffix]
        self.fvk.gpu_copy(dst.ptr.value, self.bufs["encoder_x" + suffix].ptr.value,
                          n * 2, stream)
        if self.use_fp8 and self.fp8_calibrated:
            self.fvk.residual_add(dst.ptr.value,
                                  self.bufs["encoder_x_norm" + suffix].ptr.value,
                                  n, stream=stream)

    @property
    def prefix_hidden_buf(self) -> CudaBuffer:
        """Export: final encoder hidden state, ``(encoder_seq_len, ENC_D)`` bf16."""
        if not self.prefix_export:
            raise RuntimeError("pipeline was built without prefix_export=True")
        return self.bufs["prefix_hidden"]

    def denoise_timesteps(self) -> list[float]:
        """Flow-matching time of each denoising step: ``1, 1-dt, ..., dt``.

        Matches the sinusoidal time-embedding schedule the frontend
        precomputes (``t_k = 1 + k * dt`` with ``dt = -1 / num_steps``).
        """
        dt = -1.0 / self.num_steps
        return [1.0 + k * dt for k in range(self.num_steps)]

    @property
    def input_rtc_prefix_weights_buf(self) -> CudaBuffer:
        """Optional RTC VJP input: per-action prefix weights (chunk,)."""
        return self.bufs["rtc_prefix_weights"]

    @property
    def input_rtc_guidance_weight_buf(self) -> CudaBuffer:
        """Optional RTC VJP input: scalar maximum guidance weight."""
        return self.bufs["rtc_guidance_weight"]

    @property
    def input_encoder_x_buf(self) -> CudaBuffer:
        """Pipeline input: encoder_x, with language embeds at [vs:vs+len]."""
        return self.bufs["encoder_x"]

    def set_language_embeds(self, lang_embeds_np) -> None:
        """Store language embeddings for this prompt.

        The embeds are kept as a persistent device-side copy and are
        re-copied into ``encoder_x[vs:vs+prompt_len]`` at the start of
        every :meth:`forward` call, because the encoder layers overwrite
        that slot in-place during each pass (transformer residual stream).

        ``lang_embeds_np`` is a numpy array of shape ``(prompt_len, ENC_D)``
        with 2-byte (bf16) elements.
        """
        prompt_len = lang_embeds_np.shape[0]
        assert prompt_len <= self.max_prompt_len, \
            f"prompt_len {prompt_len} exceeds max_prompt_len {self.max_prompt_len}"
        assert lang_embeds_np.shape[1] == ENC_D

        if self._fixed_shape and prompt_len < self.max_prompt_len:
            # Pad to max with zeros so the in-graph embeds copy is a fixed
            # MAX-row copy; the padded prompt rows are masked (seqused) in
            # attention, so they never affect the valid output.
            padded = np.zeros((self.max_prompt_len, ENC_D),
                              dtype=lang_embeds_np.dtype)
            padded[:prompt_len] = lang_embeds_np
            lang_embeds_np = padded

        # Store a persistent device copy of the (prompt_len, ENC_D) embeds.
        # CUDA Graph capture bakes the source pointer used by
        # _copy_lang_embeds_to_encoder_x(), so same-shape prompt updates must
        # upload into the existing buffer instead of replacing it.
        arr = np.ascontiguousarray(lang_embeds_np)
        if (hasattr(self, "_lang_embeds_buf")
                and self._lang_embeds_buf.nbytes == arr.nbytes):
            self._lang_embeds_buf.upload(arr)
        else:
            self._lang_embeds_buf = CudaBuffer.from_numpy(arr)
        self._current_prompt_len = prompt_len

        # Update decoder RoPE slice for this prompt length
        self._set_decoder_rope_for_prompt(prompt_len)

        # Fixed-shape: update the valid prefix length read by FA2 (seqused) +
        # the devpos K/V append offset. Runtime device buffers; no recapture.
        if self._fixed_shape:
            self.attn.set_fixed_valid_len(self.vision_seq_enc + prompt_len)

        # Initial copy into encoder_x (so the FIRST calibration pass sees
        # the correct lang embeds without needing a prior forward() call).
        self._copy_lang_embeds_to_encoder_x()

    def _allocate_language_token_buffers(self, rows: int, stream: ctypes.c_void_p) -> None:
        ids = CudaBuffer.device_empty(rows, np.int64)
        text_rows = CudaBuffer.device_empty(rows, np.int32)
        # All rows are text. An all-ones int32 is the embedding kernel's -1 sentinel.
        _check_cuda(self._cudart.cudaMemsetAsync(
            text_rows.ptr, 0xff, text_rows.nbytes, stream), "prompt text row initialization")
        self._lang_ids_buf = ids
        self._lang_text_rows = text_rows

    def set_language_tokens(self, token_ids: np.ndarray, embedding_ptr: int,
                            scale: float) -> None:
        """Embed the next prompt on the device; needs a captured graph.

        Writes ``bf16(embedding[id] * scale)`` for each token id into the
        language buffer the graph reads: the rows :meth:`set_language_embeds`
        uploads, without moving them through host memory. The work is queued on
        the graph's replay stream, so the next replay reads the new prompt
        without a device-wide synchronization.

        ``token_ids`` is an ``int64`` array in ordinary (pageable) memory: the
        driver has staged it when the call returns. ``embedding_ptr`` is the
        BF16 table, ``(vocab, ENC_D)``. The rows equal torch's
        ``F.embedding(ids, table) * scale`` bit for bit, except that the kernel
        flushes subnormal table entries to zero.
        """
        if self._graph is None:
            raise RuntimeError("set_language_tokens() needs a captured graph; use set_language_embeds() first")
        token_ids = np.ascontiguousarray(token_ids)
        n = int(token_ids.shape[0])
        row_bytes = ENC_D * 2
        rows = self._lang_embeds_buf.nbytes // row_bytes  # max_prompt_len in fixed-shape mode
        if token_ids.dtype != np.int64 or not (n == rows or (self._fixed_shape and 0 < n < rows)):
            raise ValueError(f"expected {rows} int64 token ids, got {n} ({token_ids.dtype})")
        stream = self._graph_stream
        if self._lang_ids_buf is None:
            self._allocate_language_token_buffers(rows, stream)
        _check_cuda(self._cudart.cudaMemcpyAsync(
            self._lang_ids_buf.ptr, ctypes.c_void_p(token_ids.ctypes.data), n * 8, 1, stream), "prompt id upload")
        self.fvk.embedding_lookup_merge_bf16(
            self._lang_ids_buf.ptr.value, self._lang_text_rows.ptr.value, embedding_ptr, embedding_ptr,
            self._lang_embeds_buf.ptr.value, n, ENC_D, scale, stream.value or 0)
        prev = self._current_prompt_len
        if prev > n:  # rows past the longest prompt so far are zero already
            _check_cuda(self._cudart.cudaMemsetAsync(
                ctypes.c_void_p(self._lang_embeds_buf.ptr.value + n * row_bytes), 0, (prev - n) * row_bytes,
                stream), "prompt padding")
        if n != prev:  # fixed-shape mode only: a per-length pipeline keeps its RoPE slice
            self._set_decoder_rope_for_prompt(n, stream=stream)
        if self._fixed_shape:
            self.attn.set_fixed_valid_len(self.vision_seq_enc + n, stream=stream.value or 0)
        self._current_prompt_len = n

    def _copy_lang_embeds_to_encoder_x(self, stream: int = 0) -> None:
        """D2D copy stored lang embeds into encoder_x[vs:vs+prompt_len]."""
        if not hasattr(self, "_lang_embeds_buf"):
            return  # set_language_embeds not called yet (first build)
        start_byte = self.vision_seq_enc * ENC_D * 2  # language embeds follow pooled vision tokens
        dst_ptr = self.bufs["encoder_x"].ptr.value + start_byte
        self._cudart.cudaMemcpyAsync(
            ctypes.c_void_p(dst_ptr),
            self._lang_embeds_buf.ptr,
            self._lang_embeds_buf.nbytes, 3, stream)  # D2D

    def forward(self, stream: int | None = None) -> int:
        """Replay the captured graph, or run the pipeline without a graph."""
        if self._graph is not None:
            if getattr(self, "_use_exec", False):
                rc = self._exec_full.replay(0, self._exec_gs_id)
                if rc != 0:
                    raise RuntimeError(f"frt pi05 infer replay rc={rc}")
            else:
                self._graph.replay(self._graph_stream)
            self._cudart.cudaStreamSynchronize(self._graph_stream)
        else:
            run_stream = 0 if stream is None else int(stream)
            self.run_pipeline(stream=run_stream)
            self._cudart.cudaStreamSynchronize(ctypes.c_void_p(run_stream))
        return self.bufs["diffusion_noise"].ptr.value

    def forward_decode_only(self, stream: int | None = None) -> int:
        """Replay the decoder-only graph, or run the decoder without a graph."""
        if hasattr(self, "_decoder_only_graph") and self._decoder_only_graph is not None:
            if getattr(self, "_use_exec", False):
                rc = self._exec_dec.replay(0, self._exec_gs_id)
                if rc != 0:
                    raise RuntimeError(f"frt pi05 decode-only replay rc={rc}")
            else:
                self._decoder_only_graph.replay(self._graph_stream)
            self._cudart.cudaStreamSynchronize(self._graph_stream)
        else:
            run_stream = 0 if stream is None else int(stream)
            self.transformer_decoder(stream=run_stream)
            self._cudart.cudaStreamSynchronize(ctypes.c_void_p(run_stream))
        return self.bufs["diffusion_noise"].ptr.value

    def export_runtime(self, identity=None, extra_regions=None):
        """Package the captured pipeline as an ``frt_runtime_export_v1``.

        See :func:`flash_rt.models.pi05.runtime_export.export_runtime` (the
        shared FP8/FP16 producer) for the argument contract.
        """
        from flash_rt.models.pi05.runtime_export import export_runtime
        return export_runtime(self, identity=identity,
                              extra_regions=extra_regions)

    def export_model_runtime(self, identity=None, extra_regions=None,
                             stage_plan="full", io="python",
                             stage_plan_kwargs=None, robot_action_dim=None,
                             state_dim=None, native_overlay=None):
        """Package the captured pipeline as an ``frt_model_runtime_v1``.

        See :func:`flash_rt.models.pi05.runtime_export.export_model_runtime`
        (the shared FP8/FP16 producer) for the port/stage contract.
        """
        from flash_rt.models.pi05.runtime_export import export_model_runtime
        return export_model_runtime(self, identity=identity,
                                    extra_regions=extra_regions,
                                    stage_plan=stage_plan, io=io,
                                    stage_plan_kwargs=stage_plan_kwargs,
                                    robot_action_dim=robot_action_dim,
                                    state_dim=state_dim,
                                    native_overlay=native_overlay)
