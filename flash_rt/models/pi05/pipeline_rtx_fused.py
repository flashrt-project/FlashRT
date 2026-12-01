"""FlashRT -- Pi0.5 RTX pipeline on the fused BF16 lowerings, the pipeline of the
target bindings that run them (SM90: H100; SM80: A100 / A800).

The semantic pipeline is :class:`~flash_rt.models.pi05.pipeline_rtx.Pi05Pipeline`
on its BF16 path; nothing about the model is redefined here. The stages
run in the shared pipeline's order on fewer launches, and the GEMM
algorithms are fixed.

GEMM algorithms. The shared pipeline times the library's candidate
algorithms for every GEMM shape at graph capture and keeps the fastest, a
per-process choice that moves the summation order between processes. Here
the library's default algorithms are kept, so a process reproduces another
bit for bit; ``FLASHRT_PI05_SM90_GEMM_TIMING=1`` restores the timing.

Bit-identical lowerings, each taken when its kernels are in the build:

  * SigLIP layers on the shared module's fused bias kernels, and QKV bias
    + split as one chunked pass;
  * prefix layers with the residual add and the RMS norm that follows it
    as one kernel, and GeGLU and the QKV split + RoPE over 16-byte chunks
    (``-DFLASHRT_ENABLE_PI05_FUSED_BF16=ON``).

The action expert's denoising loop, with the fused BF16 passes of that
build flag:

  * the gated residual and the adaptive norm that follow a projection run
    as one kernel, bit-identical to the two kernels it replaces;
  * gate and up are one library GEMM over ``[K, 2H]`` weights, read by the
    merged GeGLU kernel;
  * the action input projection with its bias and first norm, and the
    output projection with its bias and the Euler update, are one kernel
    each;
  * with ``-DFLASHRT_ENABLE_PI05_SM90=ON`` (an SM90 build: thread block
    clusters), the action rows' attention over the cached prefix is one
    launch that reads the QKV projection (RoPE included), in place of the
    split kernel and the backend's two. A build without it runs the split
    and the backend's attention.

Arithmetic mode. ``arithmetic="deploy"`` (the default) is everything above.
``arithmetic="train_isomorphic"`` keeps the lowerings and takes, where the
deploy form is one a trainer cannot compute, the definition it can:

  * SigLIP's LayerNorm epsilon is the model's, 1e-6 (the shared pipeline's
    norms use 1e-5);
  * the prefix RMS norms multiply by the norm's own weight, an FP32 vector
    ``1 + g`` per norm, over projection weights that are the checkpoint's
    (deploy folds ``1 + g`` into the Q/K/V and gate/up weights at load);
  * the action expert's down projection runs the library's first-ranked
    algorithm that does not split the inner dimension (the library's default
    for a few action rows may split it, another order of the sum).

It needs both build options and refuses GEMM timing.

The mode's sampler. The denoising state is FP32 and so is the velocity;
the deterministic sampler is ``x <- x + dt * v`` (``shared_euler_step``).
With ``isomorphic_sde=True`` every step is instead ``x <- (a x + b v) +
sigma eps`` (``shared_affine_step``), the stochastic schedule of a
trainer's on-policy loop: ``a``, ``b``, ``sigma`` one FP32 value per step
and ``eps`` FP32 ``(steps, chunk, 32)``, device buffers the frontend fills
(``weights["iso"]["schedule"]``, ``["step_noise"]``), and the time
conditioning of the schedule's times in the modulation table. With
``isomorphic_trace=True`` every step's input state and velocity are copied
into FP32 ``(steps, chunk, 32)`` buffers (``["trace_x"]``,
``["trace_v"]``). The deploy sampler's BF16 buffers (``sde``,
``denoise_trace``) and an RTC prefix are refused in the mode.

The GEMMs stay the library's BF16 GEMMs; SigLIP and prefix attention stay
the backend's. The action-expert lowering is taken when the frontend
supplies the merged gate/up weights (``weights["dec_gate_up"]``) and
refused by name when the build cannot serve it; without them the action
expert is the shared pipeline's.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

from flash_rt.core.cuda_buffer import CudaBuffer

from flash_rt.models.pi05.pipeline_rtx import (
    ACTION_DIM, DEC_D, DEC_H, DEC_HD, DEC_L, DEC_NH, DEC_NKV,
    ENC_D, ENC_H, ENC_HD, ENC_L, ENC_NH, ENC_NKV,
    VIS_D, VIS_H, VIS_HD, VIS_NH, VIS_SEQ_PER_VIEW, BF16_NP,
    Pi05Pipeline,
)


def _bf16_bits_rounded_once(x: np.ndarray) -> np.ndarray:
    """float64 values (finite, normal in BF16 or zero) as BF16 bit patterns, each rounded once to nearest, ties to
    even: the 8 significant bits of the binary fraction, then scaled back (exact in float32)."""
    mantissa, exponent = np.frexp(np.asarray(x, dtype=np.float64))
    rounded = np.ldexp(np.round(mantissa * 256.0) / 256.0, exponent)   # np.round: half to even
    return (rounded.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


GEMM_MATCH_ENV = "FLASHRT_ISO_GEMM_MATCH"


def selected_gemm_call(runner, environ=None):
    """The runner's call for a GEMM of the algorithm the library ranks first for a given row count: by default
    bf16_nn_selected, that algorithm itself. FLASHRT_ISO_GEMM_MATCH=1 opts in to bf16_nn_matched where the build has
    it: for the call's rows, the fastest candidate whose output equalled that algorithm's on two inputs of the call's
    shape. Two inputs agreeing is evidence, not a proof that every input does, so the match is an explicit choice
    and never the default."""
    environ = os.environ if environ is None else environ
    value = environ.get(GEMM_MATCH_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{GEMM_MATCH_ENV} is 0 (the selected algorithm, the default) or 1 (the match), got {value!r}")
    if value == "1" and hasattr(runner, "bf16_nn_matched"):
        return runner.bf16_nn_matched
    return runner.bf16_nn_selected


class _SelectedGemm:
    """The GEMM runner of train_isomorphic where ISOMORPHIC_GEMM_SAMPLES is set: every BF16 GEMM gives the bits of the
    algorithm the library ranks first for `samples` times the call's rows (selected_gemm_call). The rest of the
    runner is the runner's."""

    def __init__(self, runner, samples: int, units=None):
        self._runner, self._samples = runner, int(samples)
        self._units = dict(units or {})   # a call's rows -> the trainer's rows per sample at that site (else the rows)
        self._call = selected_gemm_call(runner)

    def _select_rows(self, M):
        return self._samples * self._units.get(M, M)

    def bf16_nn(self, A, B, D, M, N, K, stream=0):
        self._call(A, B, D, M, N, K, N, N, self._select_rows(M), stream)

    bf16_nn_unsplit = bf16_nn  # the down projection as well: the trainer's selection, not the unsplit one

    def bf16_nn_parts(self, A, B, D, M, parts, K, stream=0):
        """D (M, sum(parts)) = A @ B as one GEMM per consecutive column range `parts` of B and D."""
        N, col = sum(parts), 0
        for n in parts:
            self._call(A, B + 2 * col, D + 2 * col, M, n, K, N, N, self._select_rows(M), stream)
            col += n

    def __getattr__(self, name):
        return getattr(self._runner, name)


class Pi05PipelineFused(Pi05Pipeline):
    """Pi05Pipeline on fewer launches: the lowerings of the module docstring."""

    DECODER_KERNELS = (
        "pi05_dec_fused_residual_ada_norm",
        "pi05_dec_fused_action_in_norm",
        "pi05_dec_fused_action_out_residual",
    )
    # The action rows' attention over the cached prefix as one launch that
    # reads the QKV projection and applies RoPE itself
    # (-DFLASHRT_ENABLE_PI05_SM90=ON); qkv_split_rope and the backend's
    # attention when the build does not have it.
    ATTENTION_KERNELS = ("pi05_dec_attn_cluster_qkv", "pi05_dec_attn_cluster_scratch_floats")
    # SigLIP layers on the shared module's fused BF16 kernels (bias + residual
    # + LayerNorm, bias + GELU), which are bit-identical to the pairs the
    # shared pipeline launches there, the sign of a zero aside: the pair adds
    # the bias to x + 0, so a -0 activation with a -0 bias gives +0 there.
    VISION_KERNELS = ("bias_residual_layer_norm_bf16", "bias_gelu_bf16_strict")
    # Prefix layers (-DFLASHRT_ENABLE_PI05_FUSED_BF16=ON): residual add + RMS
    # norm as one kernel, and GeGLU and the QKV split + RoPE over 16-byte
    # chunks; each bit-identical to the shared kernels it stands for.
    PREFIX_PASSES = ("pi05_fused_residual_rms_norm", "pi05_fused_geglu", "pi05_fused_qkv_split_rope")
    # SigLIP's QKV bias and split as one pass over 16-byte chunks, bit-identical
    # to add_bias_bf16 + qkv_split (same build flag).
    VISION_PASSES = ("pi05_fused_bias_qkv_split",)
    # arithmetic="train_isomorphic": the prefix RMS norms with an FP32 weight
    # vector (same build flag as the prefix passes).
    ISOMORPHIC_PASSES = ("pi05_fused_residual_rms_norm_f32w", "pi05_fused_rms_norm_f32w",
                         "pi05_dec_fused_residual_ada_norm_f32m", "pi05_dec_fused_action_in_norm_f32")
    # The kernels of stated arithmetic (-DFLASHRT_ENABLE_SHARED_ARITH=ON) the mode launches.
    ISOMORPHIC_SHARED = ("shared_linear_ordered", "shared_euler_step", "shared_widen_bf16",
                         "shared_attention", "shared_vision_attention")
    # Lanes of the ordered FP32 linears over 1024-wide rows (the time path's and the action head's).
    ORDERED_LANES = 32
    # What the frontend supplies for the mode's two ends (weights["iso"]): FP32 device pointers.
    ISOMORPHIC_ENDS = ("modulation", "action_in_w", "action_in_b", "action_out_w", "action_out_b",
                       "state", "velocity", "vision_stats", "noise")
    # The mode's stochastic sampler (isomorphic_sde): its kernel and its FP32 buffers, per step [a, b, sigma] and the
    # noise; the trace (isomorphic_trace): every step's input state and velocity.
    ISOMORPHIC_SDE_KERNELS = ("shared_affine_step",)
    ISOMORPHIC_SDE_ENDS = ("schedule", "step_noise")
    ISOMORPHIC_TRACE_ENDS = ("trace_x", "trace_v")
    ARITHMETIC_MODES = ("deploy", "train_isomorphic")
    # train_isomorphic's BF16 GEMMs. None: each call runs the library's algorithm for its own rows. An integer n (a
    # target binding's): each runs the algorithm the library ranks first for n times its rows, the way FlashRT-Train
    # pins a GEMM's algorithm at its reference width of n samples on that target, and the action rows' QKV projection
    # is the trainer's three GEMMs (queries, keys, values) over column ranges of the same weight and output.
    ISOMORPHIC_GEMM_SAMPLES = None
    GEMM_TIMING_ENV = "FLASHRT_PI05_SM90_GEMM_TIMING"
    # What a chunked pass returns when it launched nothing (unaligned operand).
    REFUSED = -1
    # The mode of an instance and the mode's sampler; __init__ sets them.
    arithmetic = "deploy"
    _isomorphic = False
    _iso_sde = False
    _iso_trace = False

    def __init__(self, gemm, fvk, attn_backend, weights, *, arithmetic: str = "deploy",
                 isomorphic_sde: bool = False, isomorphic_trace: bool = False,
                 isomorphic_prefix_rows: Optional[int] = None, **kwargs):
        if arithmetic not in self.ARITHMETIC_MODES:
            raise ValueError(f"arithmetic must be one of {self.ARITHMETIC_MODES}, got {arithmetic!r}")
        if (isomorphic_sde or isomorphic_trace) and arithmetic != "train_isomorphic":
            raise ValueError("isomorphic_sde / isomorphic_trace are the train_isomorphic sampler's; "
                             "the deploy sampler takes sde / denoise_trace")
        super().__init__(gemm, fvk, attn_backend, weights, **kwargs)
        self.arithmetic = arithmetic
        self._isomorphic = arithmetic == "train_isomorphic"
        self._iso_sde, self._iso_trace = bool(isomorphic_sde), bool(isomorphic_trace)
        self._dec_fused = self._init_decoder_fused()
        self._vision_fused = (
            not (self.use_fp8 or self.use_int8_vision or self.use_int8_vision_static
                 or self.use_int8_decoder or self._strict_visual_fusion)
            and all(hasattr(fvk, name) for name in self.VISION_KERNELS))
        self._vision_split = self._vision_fused and all(
            hasattr(fvk, name) for name in self.VISION_PASSES)
        self._prefix_fused = (
            not (self.use_fp8 or self.use_int8_encoder or self._strict_visual_fusion)
            and ENC_NKV == 1
            and all(hasattr(fvk, name) for name in self.PREFIX_PASSES))
        if self._isomorphic:
            self._check_isomorphic()
            self._siglip_ln_eps = 1e-6
            if self.ISOMORPHIC_GEMM_SAMPLES:
                if isomorphic_prefix_rows is not None and isomorphic_prefix_rows < self.encoder_seq_len:
                    raise ValueError(f"isomorphic_prefix_rows {isomorphic_prefix_rows}: fewer than the prefix's "
                                     f"{self.encoder_seq_len} rows")
                # a call's rows per sample, as the trainer's: the prefix's are the trainer's prefix rows
                units = {self.encoder_seq_len: isomorphic_prefix_rows} if isomorphic_prefix_rows else {}
                self.gemm = _SelectedGemm(self.gemm, self.ISOMORPHIC_GEMM_SAMPLES, units)
            self._build_rope_table()  # again, in this mode's rounding

    def _build_rope_table(self) -> None:
        """train_isomorphic: the rotary table's cos and sin in float64, each rounded once to BF16 (to nearest, ties
        to even), whatever the installed ml_dtypes does with a float64 (some versions round through float32, which
        moves an entry that lies within float32 rounding of a BF16 tie). Deploy: the shared pipeline's table."""
        if not self._isomorphic:
            super()._build_rope_table()
            return
        max_pos = self.encoder_seq_len + self.chunk_size
        inv_freq = 1.0 / (10000 ** (np.arange(0, 256, 2, dtype=np.float64) / 256))
        phase = np.arange(max_pos, dtype=np.float64)[:, None] * inv_freq[None, :]
        table = np.stack([_bf16_bits_rounded_once(np.cos(phase)), _bf16_bits_rounded_once(np.sin(phase))], axis=-1)
        interleaved = table.reshape(max_pos, 256).view(BF16_NP)
        self._rope_table_np = interleaved
        self.bufs["encoder_rope_weights"] = CudaBuffer.from_numpy(np.ascontiguousarray(interleaved[:self.encoder_seq_len]))
        self.bufs["decoder_rope_weights"] = CudaBuffer.from_numpy(np.ascontiguousarray(
            interleaved[self.vision_seq_enc:self.vision_seq_enc + self.chunk_size]))

    def _check_isomorphic(self) -> None:
        """Everything the train-isomorphic arithmetic runs on, or an error
        that names what is missing: no part of it falls back to deploy."""
        missing = [name for name in self.ISOMORPHIC_PASSES if not hasattr(self.fvk, name)]
        if not hasattr(self.gemm, "bf16_nn_unsplit"):
            missing.append("GemmRunner.bf16_nn_unsplit")
        if self.ISOMORPHIC_GEMM_SAMPLES and not hasattr(self.gemm, "bf16_nn_selected"):
            missing.append("GemmRunner.bf16_nn_selected")
        if not (self._dec_fused and self._vision_fused and self._prefix_fused):
            missing.append("the fused BF16 passes (-DFLASHRT_ENABLE_PI05_FUSED_BF16=ON)")
        if not all(hasattr(self.fvk, name) for name in self.ISOMORPHIC_SHARED):
            missing.append("the kernels of stated arithmetic (-DFLASHRT_ENABLE_SHARED_ARITH=ON)")
        ends = self.weights.get("iso") or {}
        if not all(ends.get(key) for key in self.ISOMORPHIC_ENDS):
            missing.append("weights['iso'] (the frontend's FP32 tensors of the two ends)")
        if self.sde or self.denoise_trace:
            missing.append("the mode's own sampler buffers (sde / denoise_trace are the deploy sampler's "
                           "BF16 state; the mode takes isomorphic_sde / isomorphic_trace)")
        if self._iso_sde:
            missing += [name for name in self.ISOMORPHIC_SDE_KERNELS if not hasattr(self.fvk, name)]
            if not all(ends.get(key) for key in self.ISOMORPHIC_SDE_ENDS):
                missing.append("weights['iso'] schedule and step_noise (the stochastic sampler's FP32 buffers)")
        if self._iso_trace and not all(ends.get(key) for key in self.ISOMORPHIC_TRACE_ENDS):
            missing.append("weights['iso'] trace_x and trace_v (the trace's FP32 buffers)")
        for key in ("enc_norm_attn_f32", "enc_norm_ffn_f32"):
            if len(self.weights.get(key) or ()) != ENC_L:
                missing.append(f"weights[{key!r}] (the frontend's unfolded prefix weights)")
        if missing:
            raise RuntimeError(
                "arithmetic='train_isomorphic' is not available in this build or for "
                "these weights: missing " + ", ".join(missing))

    def _init_decoder_fused(self) -> bool:
        self._dec_attn_scratch = None
        if not self.weights.get("dec_gate_up"):
            return False
        if self.use_fp8 or self.use_fp8_decoder or self.use_int8_decoder:
            raise ValueError("the fused action-expert passes serve the BF16 pipeline only")
        missing = [name for name in self.DECODER_KERNELS if not hasattr(self.fvk, name)]
        if missing:
            raise RuntimeError(
                "the fused BF16 action-expert passes are not in this build "
                f"(missing {missing[0]}); rebuild with "
                "-DFLASHRT_ENABLE_PI05_FUSED_BF16=ON")
        # Scratch of the one-launch attention, when the build has it and it
        # serves this many keys.
        floats = 0
        if (all(hasattr(self.fvk, name) for name in self.ATTENTION_KERNELS)
                and self._attn_ptrs.get("dec_O", 0)):      # the backend's own output buffer
            floats = self.fvk.pi05_dec_attn_cluster_scratch_floats(
                self.chunk_size, DEC_NH, self.encoder_seq_len + self.chunk_size)
        self._dec_attn_scratch = CudaBuffer.device_zeros(floats, np.float32) if floats else None
        return True

    def autotune_gemms(self) -> None:
        if self._isomorphic and os.environ.get(self.GEMM_TIMING_ENV, "0") == "1":
            raise ValueError(
                f"{self.GEMM_TIMING_ENV}=1 picks GEMM algorithms by timing; "
                "arithmetic='train_isomorphic' keeps the library's algorithms. Unset it.")
        if os.environ.get(self.GEMM_TIMING_ENV, "0") != "1":
            # Library default algorithms: nothing here depends on a timing.
            self._gemms_autotuned = True
            return
        tuned = self._gemms_autotuned
        super().autotune_gemms()
        if self._dec_fused and not tuned and self._gemms_autotuned:
            # The merged gate/up shape is this lowering's own.
            B = self.bufs
            self.gemm.autotune_bf16_nn(
                B["x_normed_buf"].ptr.value, self.weights["dec_gate_up"][0],
                B["decoder_gate_merged"].ptr.value, self.chunk_size, 2 * DEC_H, DEC_D)

    def _vision_layer(self, i: int, seq: int, use_fp8: bool, stream: int,
                      is_last: bool = False) -> None:
        """One SigLIP layer of the BF16 path with its bias stages fused.

        The stages and their order are the shared pipeline's; nine launches
        instead of thirteen, bit-identical. Enters with ``vision_x_norm``
        holding this layer's pre-attention LayerNorm, as there.
        """
        if not self._vision_fused or use_fp8:
            super()._vision_layer(i, seq, use_fp8, stream, is_last=is_last)
            return
        fvk, gemm, W, B, ptrs = self.fvk, self.gemm, self.weights, self.bufs, self._attn_ptrs
        x = B["vision_x"].ptr.value
        x_norm = B["vision_x_norm"].ptr.value
        qkv = B["vision_QKV"].ptr.value
        hidden = B["vision_hidden"].ptr.value
        gemm.bf16_nn(x_norm, W["vision_attn_qkv_w"][i], qkv, seq, 3 * VIS_D, VIS_D, stream=stream)
        # bias, then Q | K | V. The chunked pass refuses unaligned operands
        # before it launches; the shared pair serves them.
        if not (self._vision_split and self._ran(fvk.pi05_fused_bias_qkv_split(
                qkv, W["vision_attn_qkv_b"][i], ptrs["vis_Q"], ptrs["vis_K"], ptrs["vis_V"],
                seq, VIS_D, stream), "SigLIP QKV split")):
            fvk.add_bias_bf16(qkv, W["vision_attn_qkv_b"][i], seq, 3 * VIS_D, stream=stream)
            fvk.qkv_split(qkv, ptrs["vis_Q"], ptrs["vis_K"], ptrs["vis_V"],
                          seq, VIS_D, VIS_D, VIS_D, stream=stream)
        if self._isomorphic:
            # The trainer's fused vision attention (the same kernel source).
            views = seq // VIS_SEQ_PER_VIEW
            attn_out = self.attn._vis_O72.data_ptr()
            stats = W["iso"]["vision_stats"]
            self._check(fvk.shared_vision_attention(
                ptrs["vis_Q"], ptrs["vis_K"], ptrs["vis_V"], attn_out, stats,
                stats + views * VIS_NH * VIS_SEQ_PER_VIEW * 4, 1.0 / math.sqrt(VIS_HD),
                views, VIS_SEQ_PER_VIEW, VIS_NH, VIS_HD, stream), "SigLIP attention")
        else:
            attn_out = self.attn.run("siglip", i, q_seq=VIS_SEQ_PER_VIEW, stream=stream)
        gemm.bf16_nn(attn_out, W["vision_attn_o_w"][i], x_norm, seq, VIS_D, VIS_D, stream=stream)
        # bias + residual, then the pre-FFN LayerNorm.
        fvk.bias_residual_layer_norm_bf16(
            x, x_norm, W["vision_attn_o_b"][i],
            W["vision_pre_ffn_norm_w"][i], W["vision_pre_ffn_norm_b"][i],
            x_norm, seq, VIS_D, self._siglip_ln_eps, stream=stream)
        gemm.bf16_nn(x_norm, W["vision_ffn_up_w"][i], hidden, seq, VIS_H, VIS_D, stream=stream)
        fvk.bias_gelu_bf16_strict(hidden, W["vision_ffn_up_b"][i], seq, VIS_H, stream=stream)
        gemm.bf16_nn(hidden, W["vision_ffn_down_w"][i], x_norm, seq, VIS_D, VIS_H, stream=stream)
        if is_last:
            fvk.bias_residual(x, x_norm, W["vision_ffn_down_b"][i], seq, VIS_D, stream=stream)
        else:
            # bias + residual, then the next layer's pre-attention LayerNorm.
            fvk.bias_residual_layer_norm_bf16(
                x, x_norm, W["vision_ffn_down_b"][i],
                W["vision_pre_attn_norm_w"][i + 1], W["vision_pre_attn_norm_b"][i + 1],
                x_norm, seq, VIS_D, self._siglip_ln_eps, stream=stream)

    def _encoder_layer(self, i: int, seq: int, fuse_b1: bool, stream: int) -> None:
        """One Gemma-2B prefix layer of the BF16 path on fewer launches.

        The stages, their order and their arithmetic are the shared
        pipeline's; the result is bit-identical. A residual add and the
        RMS norm that follows it run as one kernel, and the norm that
        opens layer ``i + 1`` is the one that closes layer ``i``, so
        layers run in order, as :meth:`transformer_encoder` runs them.
        GeGLU and the QKV split + RoPE run over 16-byte chunks.
        """
        if not self._prefix_fused:
            super()._encoder_layer(i, seq, fuse_b1, stream)
            return
        fvk, gemm, W, B = self.fvk, self.gemm, self.weights, self.bufs
        ones = self._rms_ones_enc.ptr.value
        x = B["encoder_x"].ptr.value
        x_norm = B["encoder_x_norm"].ptr.value
        qkv = B["encoder_QKV"].ptr.value
        gate = B["encoder_gate_merged"].ptr.value
        hidden = B["encoder_hidden"].ptr.value

        # The two norms of a layer: deploy multiplies by ones (the weight is
        # folded into the projections), train-isomorphic by the norm's own
        # FP32 vector 1 + g.
        def norm_first(layer: int) -> None:
            if self._isomorphic:
                self._check(fvk.pi05_fused_rms_norm_f32w(
                    x, W["enc_norm_attn_f32"][layer], x_norm, seq, ENC_D, 1e-6, stream), "prefix attention norm")
            else:
                fvk.rms_norm(x, ones, x_norm, seq, ENC_D, 1e-6, stream=stream)

        def residual_norm(weight_key: str, layer: int, what: str) -> None:
            if self._isomorphic:
                self._check(fvk.pi05_fused_residual_rms_norm_f32w(
                    x_norm, x, W[weight_key][layer], x_norm, seq, ENC_D, 1e-6, stream), what)
            else:
                self._check(fvk.pi05_fused_residual_rms_norm(
                    x_norm, x, ones, x_norm, seq, ENC_D, 1e-6, stream), what)

        if i == 0:
            norm_first(0)
        gemm.bf16_nn(x_norm, W["encoder_attn_qkv_w"][i], qkv,
                     seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D, stream=stream)
        # Q with RoPE; K (RoPE) and V into this layer's cache slice. The
        # chunked passes refuse unaligned operands before they launch; the
        # shared kernels serve those.
        k_ptr, v_ptr = self._enc_kv_layer_ptrs(i, offset_tokens=0)
        rope = B["encoder_rope_weights"].ptr.value
        if not self._ran(fvk.pi05_fused_qkv_split_rope(
                qkv, rope, self._attn_ptrs["enc_Q"], k_ptr, v_ptr, seq, ENC_NH, ENC_HD, stream),
                "prefix QKV split"):
            fvk.qkv_split_rope(qkv, rope, self._attn_ptrs["enc_Q"], k_ptr, v_ptr,
                               seq, ENC_NH * ENC_HD, ENC_NKV * ENC_HD, ENC_NKV * ENC_HD, ENC_HD,
                               stream=stream)
        if i == ENC_L - 1 and not self.prefix_export:
            # The last layer's output is its K/V, already in the cache.
            return
        if self._isomorphic:
            # The attention of stated arithmetic over the layer's keys and
            # values: the valid prefix rows, by device count in a fixed-shape
            # graph. Q and K hold their rotary pairs adjacent here; the
            # kernel takes the dot products in the model's column order.
            k_base, v_base = self._enc_kv_layer_ptrs(i, offset_tokens=0)
            attn_out = self.attn._enc_O.data_ptr()
            self._check(fvk.shared_attention(
                self._attn_ptrs["enc_Q"], k_base, v_base, attn_out,
                self.attn.enc_seqused.data_ptr() if self._fixed_shape else 0, seq,
                1.0 / math.sqrt(ENC_HD), 1, 1, seq * ENC_NH, ENC_HD,
                seq * ENC_NH * ENC_HD, seq * ENC_HD, True, stream), "prefix attention")
        else:
            attn_out = self.attn.run("encoder", i, q_seq=seq, stream=stream)
        gemm.bf16_nn(attn_out, W["encoder_attn_o_w"][i], x_norm, seq, ENC_D, ENC_D, stream=stream)
        # residual += attention; FFN norm.
        residual_norm("enc_norm_ffn_f32", i, "prefix FFN norm")
        gemm.bf16_nn(x_norm, W["encoder_ffn_gate_w"][i], gate, seq, ENC_H, ENC_D, stream=stream)
        gemm.bf16_nn(x_norm, W["encoder_ffn_up_w"][i], hidden, seq, ENC_H, ENC_D, stream=stream)
        if not self._ran(fvk.pi05_fused_geglu(gate, hidden, hidden, seq * ENC_H, stream),
                         "prefix GeGLU"):
            fvk.gate_geglu(gate, hidden, hidden, seq * ENC_H, stream=stream)
        gemm.bf16_nn(hidden, W["encoder_ffn_down_w"][i], x_norm, seq, ENC_D, ENC_H, stream=stream)
        if i < ENC_L - 1:
            # residual += FFN; the next layer's attention norm.
            residual_norm("enc_norm_attn_f32", i + 1, "prefix attention norm")
        else:
            fvk.residual_add(x, x_norm, seq * ENC_D, stream=stream)

    # The decoder: the shared loop (Pi05Pipeline.transformer_decoder) runs the
    # steps and layers; with the fused passes this binding lowers each piece.

    # train_isomorphic: the denoising state is FP32 (iso["state"]); the BF16
    # buffer holds its rounding, which is what the action projection reads.
    # Each step's modulation is one FP32 row per norm: [step, norm, 3 * D].

    def _iso_modulation(self, step: int, norm: int) -> int:
        return self.weights["iso"]["modulation"] + ((step * (2 * DEC_L + 1) + norm) * 3 * DEC_D) * 4

    def _iso_ada_norm(self, step: int, norm: int, what: str, stream: int) -> None:
        B = self.bufs
        x_normed, gate = B["x_normed_buf"].ptr.value, B["gate_buf"].ptr.value
        self._check(self.fvk.pi05_dec_fused_residual_ada_norm_f32m(
            x_normed, B["decoder_x"].ptr.value, gate, self._iso_modulation(step, norm), x_normed, gate,
            self.chunk_size, DEC_D, 1e-6, stream), what)

    def _decoder_begin(self, rtc_prefix_len: int, stream: int) -> None:
        if not (self._dec_fused and self._isomorphic):
            super()._decoder_begin(rtc_prefix_len, stream)
            return
        if rtc_prefix_len:
            raise NotImplementedError("arithmetic='train_isomorphic' does not take an RTC prefix")
        # the FP32 state starts at the FP32 initial noise as given (the BF16 staging buffer holds its rounding)
        iso = self.weights["iso"]
        self.fvk.gpu_copy(iso["state"], iso["noise"], self.chunk_size * ACTION_DIM * 4, stream)

    def _decoder_step_in(self, step: int, ds: int, stream: int):
        if not self._dec_fused:
            return super()._decoder_step_in(step, ds, stream)
        W, B = self.weights, self.bufs
        if self._isomorphic:
            iso = W["iso"]
            self._check(self.fvk.pi05_dec_fused_action_in_norm_f32(
                B["diffusion_noise"].ptr.value, iso["action_in_w"], iso["action_in_b"], B["decoder_x"].ptr.value,
                self._iso_modulation(step, 0), B["x_normed_buf"].ptr.value, B["gate_buf"].ptr.value,
                ds, 1e-6, stream), "action_in")
            return lambda i: True
        # Action input projection + bias into the residual stream and layer 0's
        # attention norm.
        self._check(self.fvk.pi05_dec_fused_action_in_norm(
            B["diffusion_noise"].ptr.value,
            W["decoder_action_in_proj_w"], W["decoder_action_in_proj_b"],
            B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
            self._style_slice_ptr("decoder_style_attn", step, 0),
            B["x_normed_buf"].ptr.value, B["gate_buf"].ptr.value, ds, 1e-6, stream), "action_in")
        return lambda i: True  # every layer's attention norm comes from the launch before it

    def _decoder_layer(self, i: int, step: int, enc_seq: int, ds: int, skip_c1: bool, stream: int) -> None:
        if not self._dec_fused:
            super()._decoder_layer(i, step, enc_seq, ds, skip_c1, stream)
            return
        fvk, gemm, W, B = self.fvk, self.gemm, self.weights, self.bufs
        ones = self._rms_ones_dec.ptr.value
        x = B["decoder_x"].ptr.value
        x_normed = B["x_normed_buf"].ptr.value
        gate = B["gate_buf"].ptr.value
        merged = B["decoder_gate_merged"].ptr.value
        hidden = B["decoder_hidden"].ptr.value
        # QKV projection.
        if self._isomorphic and self.ISOMORPHIC_GEMM_SAMPLES:
            gemm.bf16_nn_parts(x_normed, W["decoder_attn_qkv_w"][i], B["decoder_QKV"].ptr.value,
                               ds, (DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD), DEC_D, stream=stream)
        else:
            gemm.bf16_nn(x_normed, W["decoder_attn_qkv_w"][i], B["decoder_QKV"].ptr.value,
                         ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D, stream=stream)
        if self._isomorphic:
            # RoPE, the action rows' K and V behind the valid prefix rows of
            # the layer's cache (compact keys), then the attention of stated
            # arithmetic over them.
            k_base, v_base = self._enc_kv_layer_ptrs(i, offset_tokens=0)
            dec_o = self._attn_ptrs["dec_O"]
            if self._fixed_shape:
                fvk.qkv_split_rope_devpos(
                    B["decoder_QKV"].ptr.value, B["decoder_rope_weights"].ptr.value,
                    self._attn_ptrs["dec_Q"], k_base, v_base, self.attn.dec_devpos.data_ptr(),
                    ds, DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD, DEC_HD, stream=stream)
            else:
                k_ptr, v_ptr = self._enc_kv_layer_ptrs(i, offset_tokens=enc_seq)
                fvk.qkv_split_rope(
                    B["decoder_QKV"].ptr.value, B["decoder_rope_weights"].ptr.value,
                    self._attn_ptrs["dec_Q"], k_ptr, v_ptr,
                    ds, DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD, DEC_HD, stream=stream)
            self._check(fvk.shared_attention(
                self._attn_ptrs["dec_Q"], k_base, v_base, dec_o,
                self.attn.dec_seqused.data_ptr() if self._fixed_shape else 0, enc_seq + ds,
                1.0 / math.sqrt(DEC_HD), 1, 1, ds * DEC_NH, DEC_HD,
                ds * DEC_NH * DEC_HD, (enc_seq + ds) * DEC_HD, True, stream), "attention")
        elif self._dec_attn_scratch is not None:
            # Queries, and the action rows as keys, straight from the
            # projection; the prefix keys from the layer's cache.
            k_base, v_base = self._enc_kv_layer_ptrs(i, offset_tokens=0)
            dec_o = self._attn_ptrs["dec_O"]
            self._check(fvk.pi05_dec_attn_cluster_qkv(
                B["decoder_QKV"].ptr.value, B["decoder_rope_weights"].ptr.value,
                k_base, v_base, dec_o, ds, DEC_NH, DEC_HD, enc_seq + ds,
                self.attn.dec_devpos.data_ptr() if self._fixed_shape else 0, enc_seq,
                1.0 / math.sqrt(DEC_HD), self._dec_attn_scratch.ptr.value, stream), "attention")
        else:
            # RoPE + K/V cache append, then the backend's attention.
            if self._fixed_shape:
                k_base, v_base = self._enc_kv_layer_ptrs(i, offset_tokens=0)
                fvk.qkv_split_rope_devpos(
                    B["decoder_QKV"].ptr.value, B["decoder_rope_weights"].ptr.value,
                    self._attn_ptrs["dec_Q"], k_base, v_base, self.attn.dec_devpos.data_ptr(),
                    ds, DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD, DEC_HD, stream=stream)
            else:
                k_ptr, v_ptr = self._enc_kv_layer_ptrs(i, offset_tokens=enc_seq)
                fvk.qkv_split_rope(
                    B["decoder_QKV"].ptr.value, B["decoder_rope_weights"].ptr.value,
                    self._attn_ptrs["dec_Q"], k_ptr, v_ptr,
                    ds, DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD, DEC_HD, stream=stream)
            dec_o = self.attn.run("decoder", i, q_seq=ds, kv_seq=enc_seq + ds, stream=stream)
        # Output projection -> gated residual + FFN norm.
        gemm.bf16_nn(dec_o, W["decoder_attn_o_w"][i], x_normed,
                     ds, DEC_D, DEC_NH * DEC_HD, stream=stream)
        if self._isomorphic:
            self._iso_ada_norm(step, 2 * i + 1, "o norm", stream)
        else:
            self._check(fvk.pi05_dec_fused_residual_ada_norm(
                x_normed, x, gate, ones, self._style_slice_ptr("decoder_style_ffn", step, i),
                x_normed, gate, ds, DEC_D, 1e-6, stream), "o norm")
        # gate | up in one GEMM -> GeGLU.
        gemm.bf16_nn(x_normed, W["dec_gate_up"][i], merged, ds, 2 * DEC_H, DEC_D, stream=stream)
        fvk.gate_geglu_merged(merged, hidden, ds, DEC_H, stream=stream)
        # down -> gated residual + the next layer's attention norm, or the
        # final norm after the last layer.
        # The down projection: the library's default algorithm for the action
        # rows, or (train-isomorphic) its first one that keeps the inner
        # dimension in one piece.
        down_gemm = gemm.bf16_nn_unsplit if self._isomorphic else gemm.bf16_nn
        down_gemm(hidden, W["decoder_ffn_down_w"][i], x_normed,
                  ds, DEC_D, DEC_H, stream=stream)
        if self._isomorphic:
            self._iso_ada_norm(step, 2 * (i + 1), "down norm", stream)       # 2 * DEC_L: the final norm
            return
        style = (self._style_slice_ptr("decoder_style_attn", step, i + 1) if i < DEC_L - 1
                 else self._style_slice_ptr("decoder_style_final", step))
        self._check(fvk.pi05_dec_fused_residual_ada_norm(
            x_normed, x, gate, ones, style, x_normed, gate, ds, DEC_D, 1e-6, stream),
            "down norm")

    def _decoder_step_out(self, step: int, ds: int, stream: int) -> None:
        if not self._dec_fused:
            super()._decoder_step_out(step, ds, stream)
            return
        fvk, gemm, W, B = self.fvk, self.gemm, self.weights, self.bufs
        x_normed = B["x_normed_buf"].ptr.value
        if self._isomorphic:
            # v = the FP32 projection of the final norm's BF16 rows (the
            # checkpoint's weights, a sum of stated order per element), then
            # x <- x + dt * v in FP32 (or, the stochastic schedule,
            # x <- (a x + b v) + sigma eps) and its BF16 rounding for the
            # next step's projection. The trace takes the step's input state
            # and its velocity first.
            iso = W["iso"]
            noise = B["diffusion_noise"].ptr.value
            self._check(fvk.shared_linear_ordered(
                x_normed, iso["action_out_w"], iso["action_out_b"], iso["velocity"],
                ds, DEC_D, ACTION_DIM, self.ORDERED_LANES, True, stream), "action_out")
            rows = ds * ACTION_DIM * 4                   # bytes of one FP32 state
            if self._iso_trace:
                fvk.gpu_copy(iso["trace_x"] + step * rows, iso["state"], rows, stream)
                fvk.gpu_copy(iso["trace_v"] + step * rows, iso["velocity"], rows, stream)
            if self._iso_sde:
                coef = iso["schedule"] + step * 3 * 4    # [a, b, sigma] of the step
                self._check(fvk.shared_affine_step(
                    iso["state"], iso["velocity"], iso["step_noise"] + step * rows, coef, coef + 4, coef + 8,
                    iso["state"], noise, ds * ACTION_DIM, stream), "sde step")
            else:
                step_size = float(np.float32(-1.0) / np.float32(self.num_steps))
                self._check(fvk.shared_euler_step(
                    iso["state"], iso["velocity"], step_size, iso["state"], noise,
                    ds * ACTION_DIM, stream), "euler step")
        elif self.sde:
            # The stochastic update keeps its own kernel.
            gemm.bf16_nn(x_normed, W["decoder_action_out_proj_w"],
                         B["decoder_action_buf"].ptr.value, ds, ACTION_DIM, DEC_D, stream=stream)
            self._bias_add_bf16(B["decoder_action_buf"].ptr.value,
                                W["decoder_action_out_proj_b"], ds, ACTION_DIM, stream)
            if self.denoise_trace:
                self._record_denoise_step(
                    step, B["diffusion_noise"], B["decoder_action_buf"], ds, stream)
            eps_ptr, sigma_ptr = self._sde_step_ptrs(step, ds)
            self._check(fvk.pi05_sde_residual_add(
                B["diffusion_noise"].ptr.value, B["decoder_action_buf"].ptr.value,
                eps_ptr, sigma_ptr, ds * ACTION_DIM, stream), "sde update")
        else:
            trace_x = trace_delta = 0
            if self.denoise_trace:
                off = step * ds * ACTION_DIM * 2
                trace_x = B["denoise_trace_x"].ptr.value + off
                trace_delta = B["denoise_trace_delta"].ptr.value + off
            self._check(fvk.pi05_dec_fused_action_out_residual(
                x_normed, W["decoder_action_out_proj_w"], W["decoder_action_out_proj_b"],
                B["decoder_action_buf"].ptr.value, B["diffusion_noise"].ptr.value,
                trace_x, trace_delta, ds, stream), "action_out")

    def _ran(self, rc: int, what: str) -> bool:
        """Whether a chunked pass ran: False when it refused its operands
        before launching anything, an error for any other failure."""
        if rc == self.REFUSED:
            return False
        self._check(rc, what)
        return True

    @staticmethod
    def _check(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"fused Pi0.5 lowering: {what} failed with status {rc}")
