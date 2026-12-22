"""SM120a SigLIP and Gemma operators for the Pi0.5 mega mode.

A pipeline owns the library handle and dispatch statistics. No process-wide
configuration or device pointers are used. The reference path handles an
unsupported input (-1). CUDA launch failures propagate to the caller.
"""
from __future__ import annotations

import ctypes as C
import logging
from pathlib import Path
import sys

logger = logging.getLogger(__name__)

_P, _I, _IP = C.c_void_p, C.c_int, C.POINTER(C.c_int)
_LIBRARY = Path(__file__).resolve().parents[2] / "libflash_rt_pi05_mega_prefix.so"
_SIGNATURES = {
    "pi05_mega_gemma_gate_up": [_P] * 9 + [_I] * 3 + [_IP, _P],
    "pi05_mega_gemma_qkv_rope": [_P] * 8 + [_I] * 3 + [_IP, _P],
    "pi05_mega_gemma_rope_vec": [_P] * 5 + [_I, _P],
    "pi05_mega_siglip_attention": [_P, _I] + [_P] * 4 + [_I] * 4 + [C.c_float, _I, _I, _IP, _P],
    "pi05_mega_siglip_gemm": [_P] * 9 + [_I] * 5 + [_IP, _P],
    "pi05_mega_siglip_residual": [_P] * 7 + [_I] * 3 + [_IP, _P],
    "pi05_mega_siglip_final_layernorm_fp8": [_P] * 5 + [_I, _I, C.c_float, _P, _P],
}


def _device_info(cudart):
    device = _I()
    rc = cudart.cudaGetDevice(C.byref(device))
    if rc:
        raise RuntimeError(f"cudaGetDevice failed with CUDA error {rc}")

    def attribute(key):
        out = _I()
        rc = cudart.cudaDeviceGetAttribute(C.byref(out), key, device.value)
        if rc:
            raise RuntimeError(f"cudaDeviceGetAttribute({key}) failed with CUDA error {rc}")
        return out.value

    # cudaDevAttrComputeCapabilityMajor, Minor and MultiProcessorCount.
    return (attribute(75), attribute(76)), attribute(16)


def gu_variant(rows, sms):
    """Split the last tile pair only if doing so avoids a partial wave of CTAs."""
    groups = rows // 128
    return int(0 < (128 * groups) % sms <= groups)


class PrefixOperators:
    @classmethod
    def create(cls, cudart):
        """Resolve all launchers before warmup and graph capture."""
        if sys.platform != "linux":
            logger.warning("Pi0.5 specialized prefix requires Linux. Using the reference prefix.")
            return None
        capability, sms = _device_info(cudart)
        if capability != (12, 0):
            logger.warning("Pi0.5 specialized prefix requires SM120. Using the reference prefix on %s.", capability)
            return None
        try:
            lib = C.CDLL(str(_LIBRARY))
            for name, signature in _SIGNATURES.items():
                launcher = getattr(lib, name)
                launcher.argtypes = signature
                launcher.restype = _I
        except (OSError, AttributeError) as exc:
            logger.warning("Pi0.5 prefix library unavailable (%s). Using the reference prefix.", exc)
            return None
        return cls(lib, sms)

    def __init__(self, lib, sms):
        self._lib = lib
        self._sms = sms
        self._warned = set()
        self._calls = {}

    def info(self):
        """Python dispatch counts including warmup and capture, excluding CUDA Graph replay."""
        calls = [dict(op=op, kernel=kernel, rows=rows, launches=n)
                 for (op, kernel, rows), n in sorted(self._calls.items())]
        return dict(sms=self._sms, calls=calls,
                    fallbacks=sorted(f"{op}@{rows}" for op, rows in self._warned))

    def _fallback(self, op, rows, why):
        if (op, rows) not in self._warned:
            self._warned.add((op, rows))
            logger.warning("Pi0.5 prefix %s keeps reference kernels at %d rows (%s)", op, rows, why)
        return False

    def record(self, op, kernel, rows):
        key = (op, kernel, rows)
        self._calls[key] = self._calls.get(key, 0) + 1

    def _result(self, rc, op, kernel, rows, layer):
        if rc == -1:
            return self._fallback(op, rows, "unsupported shape or alignment")
        if rc:
            raise RuntimeError(f"Pi0.5 prefix {op} layer {layer} launch failed with CUDA error {rc}")
        self.record(op, kernel, rows)
        return True

    def gemma_gu(self, pipe, i, m, x4, x4sf, w, sf, h4, h4sf, stream):
        """Write GeGLU output and scales directly in the compact NVFP4 layout."""
        variant = gu_variant(m, self._sms)
        name = "pi05_mega_gemma_gate_up_split_last_pair" if variant else "pi05_mega_gemma_gate_up_pairs"
        scales = [pipe._ffn_fp4_s(("enc", i, key)) for key in ("gate", "up", "nc")]
        rc = self._lib.pi05_mega_gemma_gate_up(x4, x4sf, w, sf, h4, h4sf, *scales, m, variant, 0, None, stream)
        return self._result(rc, "Ggu", name, m, i)

    def gemma_rope_vec(self, i, qkv, rope, q, k, v, rows, stream):
        rc = self._lib.pi05_mega_gemma_rope_vec(qkv, rope, q, k, v, rows, stream)
        return self._result(rc, "Grv", "pi05_mega_gemma_rope_v8", rows, i)

    def gemma_kv_last(self, pipe, i, rows, act_fp8, act_scale, stream):
        """The final layer needs only K and V unless the prefix is exported."""
        name = f"encoder_attn_qkv_w_{i}"
        if pipe.fp8_layout == "kn":
            name += "__nk"
        if name not in pipe.weights["fp8"]:
            return self._fallback("Gkv", rows, "missing transposed QKV weight")
        w, scale = pipe._weight_fp8(name)
        k, v = pipe._enc_kv_layer_ptrs(i, offset_tokens=0)
        rope = pipe.bufs["encoder_rope_weights"].ptr.value
        rc = self._lib.pi05_mega_gemma_qkv_rope(act_fp8, w, pipe._attn_ptrs["enc_Q"], act_scale, scale,
                                         rope, k, v, rows, 2048, 2, None, stream)
        return self._result(rc, "Gkv", "pi05_mega_gemma_qkv_rope_kv32", rows, i)

    def vis_qkv(self, i, m, x4, x4sf, w, sf, bias, out, alpha, stream):
        rc = self._lib.pi05_mega_siglip_gemm(x4, x4sf, w, sf, bias, out, None, alpha, None,
                                   m, 3456, 1152, 0, 0, None, stream)
        return self._result(rc, "Vqk", "pi05_mega_siglip_qkv_t128", m, i)

    def vis_attn(self, i, m, qkv, out, views, stream):
        """Write BF16 for the existing NVFP4 quantizer."""
        if views <= 0 or m % views:
            return self._fallback("Vab", m, "invalid view layout")
        rc = self._lib.pi05_mega_siglip_attention(qkv, 3 * 1152, out, None, None, None, views,
                                   m // views, 16, 72, 72 ** -0.5, 1, 0, None, stream)
        return self._result(rc, "Vab", "pi05_mega_siglip_attention_h1w4_bf16", m, i)

    def vis_res(self, op, i, m, x4, x4sf, w, sf, bias, x, alpha, k, stream):
        rc = self._lib.pi05_mega_siglip_residual(x4, x4sf, w, sf, bias, x, alpha, m, k, 0, None, stream)
        return self._result(rc, op, "pi05_mega_siglip_residual_t64", m, i)

    def vis_up(self, i, mp, x4, x4sf, w, sf, bias, h4, h4sf, alpha, nc, hp, stream):
        rc = self._lib.pi05_mega_siglip_gemm(x4, x4sf, w, sf, bias, h4, h4sf, alpha, nc,
                                   mp, hp, 1152, 1, 0, None, stream)
        return self._result(rc, "Vup", "pi05_mega_siglip_up_t128", mp, i)

    def vis_final_ln_fp8(self, x, w, b, out8, rows, eps, scale, stream):
        rc = self._lib.pi05_mega_siglip_final_layernorm_fp8(x, w, b, None, out8, rows, 1152, eps, scale, stream)
        return self._result(rc, "Vfl", "pi05_mega_siglip_layernorm_fp8", rows, -1)
