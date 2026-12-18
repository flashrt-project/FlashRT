"""The Pi0.5 NVFP4 decoder as one persistent kernel: see
csrc/kernels/pi05/pi05_mega_decoder_sm120.cu."""
from __future__ import annotations

import ctypes as C
import math

import numpy as np

# Match HostArgs in pi05_mega_decoder_sm120.cuh. Check before indexing the
# ctypes arrays, since the C++ validation only runs after filling them.
_MAX_LAYERS = 64
_MAX_SCALES = 1024


class _HostLayer(C.Structure):
    _fields_ = [(n, C.c_uint64) for n in (
        "w_qkv", "sf_qkv", "w_o", "sf_o", "w_gu", "sf_gu", "w_down", "sf_down",
        "k_write", "v_write", "k_base", "v_base",
        "wgs_qkv", "wgs_o", "wgs_gu", "wgs_down")]


class _HostScale(C.Structure):
    _fields_ = [(n, C.c_uint64) for n in ("gs_qkv", "gs_o", "gs_gu", "gs_down")]


class _HostArgs(C.Structure):
    _fields_ = [(n, C.c_int32) for n in ("M", "steps", "layers", "kv_len", "dec_key0", "reserved")] + \
               [("scale", C.c_float), ("eps", C.c_float)] + \
               [(n, C.c_uint64) for n in (
                   "noise", "action", "w_in", "b_in", "w_out", "b_out", "act_large", "act_sf_large",
                   "Q", "scratch", "rope", "style_attn", "style_ffn", "style_final", "devpos", "seqused")] + \
               [("layer", _HostLayer * _MAX_LAYERS), ("scale_ptr", _HostScale * _MAX_SCALES)]


class MegaDecoderUnavailable(RuntimeError):
    """This build, GPU or pipeline cannot run the kernel; the skinny kernels still can."""


def eligible(pipe, rtc_prefix_len: int = 0) -> bool:
    """Whether the kernel implements this run. Everything else keeps the skinny kernels:
    calibration passes, RTC prefixes, the SDE sampler, denoise traces, CFG and batched
    pipelines, chunks past 16 rows, and other K splits of the GEMMs (they set the order
    of the FP32 sums, which the kernel reproduces for the default tiles)."""
    from flash_rt.models.pi05.pipeline_rtx import DEC_L, Pi05Pipeline
    return (type(pipe) is Pi05Pipeline
            and rtc_prefix_len == 0
            and pipe.use_fp8_decoder and pipe.fp8_calibrated
            and getattr(pipe, "_skinny", False) and getattr(pipe, "_dec_fp4", False)
            and getattr(pipe, "_skinny_attn", False)
            and pipe._dec_fp4_cfg == pipe._DEC_FP4_CFG_SMALL_ROWS
            and not pipe.sde and not pipe.denoise_trace
            and 1 <= pipe.chunk_size <= 16
            and DEC_L <= _MAX_LAYERS and 1 <= pipe.num_steps <= _MAX_SCALES // DEC_L)


class MegaDecoder:
    """Replaces ``Pi05Pipeline.transformer_decoder`` for the runs in ``eligible``.

    Must be created outside graph capture. A graph then records one node instead of 1,820.
    """

    def __init__(self, pipe):
        from flash_rt.models.pi05 import pipeline_rtx as P
        self._fvk = pipe.fvk
        self._handle = 0
        if not hasattr(self._fvk, "pi05_mega_create"):
            raise MegaDecoderUnavailable(
                "this build has no pi05_mega kernel: it needs GPU_ARCH=120 with "
                "FLASHRT_ENABLE_PI05_SKINNY=ON and FLASHRT_ENABLE_PI05_NVFP4=ON")
        if C.sizeof(_HostArgs) != self._fvk.pi05_mega_args_size():
            raise RuntimeError("pi05_mega: the Python and C++ argument structs differ")
        ones = pipe._rms_ones_dec.download_new((P.DEC_D,), np.uint16)
        if not (ones == 0x3F80).all():
            raise MegaDecoderUnavailable("the decoder norm weight is expected to be all ones")
        B, W, ap = pipe.bufs, pipe.weights, pipe._attn_ptrs
        Wq = W["dec_nvfp4"]
        a = _HostArgs()
        a.M, a.steps, a.layers = pipe.chunk_size, pipe.num_steps, P.DEC_L
        a.kv_len = pipe.encoder_seq_len + pipe.chunk_size
        a.scale = 1.0 / math.sqrt(P.DEC_HD)
        a.eps = 1e-6
        fixed = pipe._fixed_shape
        a.dec_key0 = 0 if fixed else pipe.encoder_seq_len
        a.noise, a.action = B["diffusion_noise"].ptr.value, B["decoder_action_buf"].ptr.value
        a.w_in, a.b_in = W["decoder_action_in_proj_w"], W["decoder_action_in_proj_b"]
        a.w_out, a.b_out = W["decoder_action_out_proj_w"], W["decoder_action_out_proj_b"]
        a.act_large, a.act_sf_large = B["dec_act_fp8_large"].ptr.value, B["dec_act_sf_large"].ptr.value
        a.Q, a.scratch = ap["dec_Q"], pipe._skinny_attn_scratch.ptr.value
        a.rope = B["decoder_rope_weights"].ptr.value
        a.style_attn = B["decoder_style_attn"].ptr.value
        a.style_ffn = B["decoder_style_ffn"].ptr.value
        a.style_final = B["decoder_style_final"].ptr.value
        a.devpos = pipe.attn.dec_devpos.data_ptr() if fixed else 0
        a.seqused = pipe.attn.dec_seqused.data_ptr() if fixed else 0
        for i in range(a.layers):
            L = a.layer[i]
            names = {k: f"decoder_{v}_w_{i}" for k, v in
                     (("qkv", "attn_qkv"), ("o", "attn_o"), ("gu", "ffn_gate_up"), ("down", "ffn_down"))}
            for k, name in names.items():
                w, sf, wgs = Wq[name]
                setattr(L, f"w_{k}", w)
                setattr(L, f"sf_{k}", sf)
                setattr(L, f"wgs_{k}", wgs)
            L.k_write, L.v_write = pipe._enc_kv_layer_ptrs(i, offset_tokens=a.dec_key0)
            L.k_base, L.v_base = pipe._enc_kv_layer_ptrs(i, 0)
        # Activation scales are calibrated per denoising step.
        for s in range(a.steps):
            for i in range(a.layers):
                e = a.scale_ptr[s * a.layers + i]
                e.gs_qkv = pipe._fp8_static_scale_ptr(f"decoder_attn_qkv_w_{i}", step=s)
                e.gs_o = pipe._fp8_static_scale_ptr(f"decoder_attn_o_w_{i}", step=s)
                e.gs_gu = pipe._fp8_static_scale_ptr(f"decoder_ffn_gate_up_w_{i}", step=s)
                e.gs_down = pipe._fp8_static_scale_ptr(f"decoder_ffn_down_w_{i}", step=s)
        self._handle, self.info = self._fvk.pi05_mega_create(C.addressof(a))
        if not self._handle:
            raise MegaDecoderUnavailable(self.info)

    def launch(self, stream: int = 0) -> None:
        """One whole decoder run."""
        rc = self._fvk.pi05_mega_launch(self._handle, int(stream))
        if rc != 0:
            raise RuntimeError(f"pi05_mega_launch failed: cudaError {rc}")

    def check(self) -> int:
        """Waits that timed out since the last call, resetting the kernel if there were any.

        After a timeout every run returns NaN until this has been called. The kernel must
        not be running.
        """
        n = self._fvk.pi05_mega_check(self._handle)
        if n < 0:
            raise RuntimeError("pi05_mega_check failed")
        return n

    def close(self) -> None:
        if self._handle:
            self._fvk.pi05_mega_destroy(self._handle)
            self._handle = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
