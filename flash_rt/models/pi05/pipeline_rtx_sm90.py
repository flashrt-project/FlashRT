"""FlashRT -- Pi0.5 RTX pipeline bound to Hopper (SM90).

The semantic pipeline is :class:`~flash_rt.models.pi05.pipeline_rtx.Pi05Pipeline`
on its BF16 path; nothing about the model is redefined here. Two things
are bound for the target.

GEMM algorithms. The shared pipeline times the library's candidate
algorithms for every GEMM shape at graph capture and keeps the fastest, a
per-process choice that moves the summation order between processes. Here
the library's default algorithms are kept, so a process reproduces another
bit for bit; ``FLASHRT_PI05_SM90_GEMM_TIMING=1`` restores the timing.

The action expert's denoising loop, lowered onto fewer launches when the
build has the fused BF16 passes (``-DFLASHRT_ENABLE_PI05_FUSED_BF16=ON``):

  * the gated residual and the adaptive norm that follow a projection run
    as one kernel, bit-identical to the two kernels it replaces;
  * gate and up are one library GEMM over ``[K, 2H]`` weights, read by the
    merged GeGLU kernel;
  * the action input projection with its bias and first norm, and the
    output projection with its bias and the Euler update, are one kernel
    each.

The GEMMs stay the library's BF16 GEMMs and attention stays the backend's.
The lowering is taken when the frontend supplies the merged gate/up weights
(``weights["dec_gate_up"]``) and refused by name when the build cannot
serve it; without them the action expert is the shared pipeline's.
"""

from __future__ import annotations

import os

from flash_rt.models.pi05.pipeline_rtx import (
    ACTION_DIM, DEC_D, DEC_H, DEC_HD, DEC_L, DEC_NH, DEC_NKV,
    Pi05Pipeline,
)


class Pi05PipelineSm90(Pi05Pipeline):
    """Pi05Pipeline with the action expert's elementwise stages fused."""

    DECODER_KERNELS = (
        "pi05_dec_fused_residual_ada_norm",
        "pi05_dec_fused_action_in_norm",
        "pi05_dec_fused_action_out_residual",
    )
    GEMM_TIMING_ENV = "FLASHRT_PI05_SM90_GEMM_TIMING"

    def __init__(self, gemm, fvk, attn_backend, weights, **kwargs):
        super().__init__(gemm, fvk, attn_backend, weights, **kwargs)
        self._dec_fused = self._init_decoder_fused()

    def _init_decoder_fused(self) -> bool:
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
        return True

    def autotune_gemms(self) -> None:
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

    def transformer_decoder(self, stream: int = 0, rtc_prefix_len: int = 0) -> None:
        if not self._dec_fused:
            super().transformer_decoder(stream, rtc_prefix_len)
            return
        fvk, gemm, W, B = self.fvk, self.gemm, self.weights, self.bufs
        enc_seq, ds = self.encoder_seq_len, self.chunk_size
        ones = self._rms_ones_dec.ptr.value
        x = B["decoder_x"].ptr.value
        x_normed = B["x_normed_buf"].ptr.value
        gate = B["gate_buf"].ptr.value
        merged = B["decoder_gate_merged"].ptr.value
        hidden = B["decoder_hidden"].ptr.value
        for step in range(self.num_steps):
            self._copy_rtc_prefix(rtc_prefix_len, stream)
            # Action input projection + bias into the residual stream and
            # layer 0's attention norm.
            self._check(fvk.pi05_dec_fused_action_in_norm(
                B["diffusion_noise"].ptr.value,
                W["decoder_action_in_proj_w"], W["decoder_action_in_proj_b"],
                x, ones, self._style_slice_ptr("decoder_style_attn", step, 0),
                x_normed, gate, ds, 1e-6, stream), "action_in")
            for i in range(DEC_L):
                # QKV projection -> RoPE + K/V cache append.
                gemm.bf16_nn(x_normed, W["decoder_attn_qkv_w"][i], B["decoder_QKV"].ptr.value,
                             ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D, stream=stream)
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
                self._check(fvk.pi05_dec_fused_residual_ada_norm(
                    x_normed, x, gate, ones, self._style_slice_ptr("decoder_style_ffn", step, i),
                    x_normed, gate, ds, DEC_D, 1e-6, stream), "o norm")
                # gate | up in one GEMM -> GeGLU.
                gemm.bf16_nn(x_normed, W["dec_gate_up"][i], merged, ds, 2 * DEC_H, DEC_D, stream=stream)
                fvk.gate_geglu_merged(merged, hidden, ds, DEC_H, stream=stream)
                # down -> gated residual + the next layer's attention norm,
                # or the final norm after the last layer.
                gemm.bf16_nn(hidden, W["decoder_ffn_down_w"][i], x_normed,
                             ds, DEC_D, DEC_H, stream=stream)
                style = (self._style_slice_ptr("decoder_style_attn", step, i + 1) if i < DEC_L - 1
                         else self._style_slice_ptr("decoder_style_final", step))
                self._check(fvk.pi05_dec_fused_residual_ada_norm(
                    x_normed, x, gate, ones, style, x_normed, gate, ds, DEC_D, 1e-6, stream),
                    "down norm")
            if self.sde:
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
            self._copy_rtc_prefix(rtc_prefix_len, stream)

    @staticmethod
    def _check(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"SM90 action-expert {what} failed: cudaError {rc}")
