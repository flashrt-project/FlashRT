"""Jetson AGX Thor (SM 11.0) build of the hybrid decoder kernel library.

The kernels are the ``csrc/hybrid_sm120`` sources (C ABI in ``csrc/hybrid_sm120/hybrid_sm120.h``) plus the Thor-only
sources in ``csrc/hybrid_sm110``, compiled for ``sm_110a`` into ``libflashrt_hybrid_sm110.so`` (CMake target
``flashrt_hybrid_sm110``: ``-DGPU_ARCH=110 -DFLASHRT_ENABLE_HYBRID_SM110=ON``). The one SM 12-only kernel, the W4A4
rows GEMM on the warp-level block-scaled MMA (``frt_hy_rows_fp4``), is built but refuses this device; Thor runs 9..16
NVFP4 rows on cuBLASLt (``LinearOptions.fp4_rows = 0``).

The ctypes layer is shared: :func:`bind` loads this build into :mod:`flash_rt.hardware.blackwell.hybrid_sm120`, whose
``Linear`` / scratch classes and ``call`` then run on it. Bind before constructing anything that calls the library.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

LIB_NAME = "libflashrt_hybrid_sm110.so"
BACKEND = "sm110"


def library_path() -> str:
    """The library this module binds: env FLASHRT_HYBRID_SM110_LIB, else the one in the flash_rt package directory."""
    return os.environ.get("FLASHRT_HYBRID_SM110_LIB") or str(hy.LIB_DIR / LIB_NAME)


def available() -> bool:
    return Path(library_path()).is_file()


def require_device(device=None):
    """Raise unless `device` is an SM 11.0 GPU (Jetson AGX Thor): the library is built for sm_110a only."""
    cap = torch.cuda.get_device_capability(device)
    if cap != (11, 0):
        raise RuntimeError(f"{LIB_NAME} runs on SM 11.0 (Jetson AGX Thor); this device is SM {cap[0]}.{cap[1]}")


def bind(device=None):
    """Check the device, load the sm_110a build into the shared ctypes layer and return that module. One
    architecture per process (hybrid_sm120.load / claim): with another backend's library bound this raises and changes
    nothing, and after it a model of another backend is refused."""
    if torch.cuda.get_device_capability(device) == (10, 0):   # SM 10.0 (B200): its own build of these sources
        from flash_rt.hardware.blackwell import hybrid_sm100
        return hybrid_sm100.bind(device)
    require_device(device)
    path = library_path()
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Build it with -DGPU_ARCH=110 -DFLASHRT_ENABLE_HYBRID_SM110=ON (CMake target "
            f"flashrt_hybrid_sm110), or name it in FLASHRT_HYBRID_SM110_LIB.")
    if hy._LIB is None or hy.bound_backend() != BACKEND or getattr(hy._LIB, "_name", None) != path:
        hy.load(path, backend=BACKEND)
    if not getattr(hy._LIB, "_thor_bound", False):
        _bind_thor(hy._LIB)
        hy._LIB._thor_bound = True
    return hy


def _bind_thor(lib):
    """Signatures of the Thor-only entries (csrc/hybrid_sm110)."""
    P, I = ctypes.c_void_p, ctypes.c_int
    lib.frt_hy_gdn_recur_wyf.argtypes = [P, P, I, P, I, I, P, P, P, P, I, I, I, P, P, P, I]
    lib.frt_hy_gdn_recur_wyf.restype = I
    lib.frt_hy_gdn_wyf_ws_bytes.argtypes = [I, I]
    lib.frt_hy_gdn_wyf_ws_bytes.restype = ctypes.c_size_t
    lib.frt_hy_camera_patches.argtypes = [P, I, I, I, I, P, P, I, I, P, P, I, I, P, P, I, I, P, I]
    lib.frt_hy_camera_patches.restype = I
    lib.frt_hy_lt_gemm_mx8out.argtypes = [P, P, P, P]
    lib.frt_hy_lt_gemm_mx8out.restype = I
    F = ctypes.c_float
    lib.frt_hy_attn_prep_rows.argtypes = [P, I, P, P, P, P, P, P, P, P, P, I, I, I, I, I, F, I, P, P, I]
    lib.frt_hy_gdn_conv_run_rs.argtypes = [P, I, P, P, P, P, P, I, I, I, I, P, I]
    lib.frt_hy_gdn_conv_run_rs.restype = I
    lib.frt_hy_gated_norm_rs.argtypes = [P, P, I, P, P, P, I, I, F, P, I]
    lib.frt_hy_gated_norm_rs.restype = I
    lib.frt_hy_attn_gate_rs.argtypes = [P, P, I, P, P, I, I, I, P, I]
    lib.frt_hy_attn_gate_rs.restype = I
    lib.frt_hy_gated_norm_rs_mx8.argtypes = [P, P, I, P, P, I, I, F, P, P, P, P, P, P, I]
    lib.frt_hy_gated_norm_rs_mx8.restype = I
    lib.frt_hy_attn_gate_rs_mx8.argtypes = [P, P, I, P, I, I, I, P, P, P, P, P, P, I]
    lib.frt_hy_attn_gate_rs_mx8.restype = I
    lib.frt_hy_layernorm_mx8_rows.argtypes = [P, I, P, I, P, P, I, I, F, P, P, P, I]
    lib.frt_hy_layernorm_mx8_rows.restype = I
    lib.frt_hy_mx8_exp_mismatches.argtypes = [P, P]
    lib.frt_hy_mx8_exp_mismatches.restype = I
    lib.frt_hy_attn_prep_rows.restype = I
    lib.frt_hy_gu_swiglu_fp4.argtypes = [P, P, P, P, P, P, P, P, P, P, P, P, P, I, I, I, P, I]
    lib.frt_hy_gu_swiglu_fp4.restype = I
    hy._PDL_LAST.add("frt_hy_gu_swiglu_fp4")
    lib.frt_hy_gemm_res_rowscale.argtypes = [P, P, P, P, P, P, P, I, I, I, I, P, I]
    lib.frt_hy_gemm_res_rowscale.restype = I
    hy._PDL_LAST.add("frt_hy_gemm_res_rowscale")
    lib.frt_hy_gemm_mx8_bias_rope.argtypes = [P, P, P, P, P, P, P, P, I, I, I, I, I, I, I, P, I]
    lib.frt_hy_gemm_mx8_bias_rope.restype = I
    hy._PDL_LAST.add("frt_hy_gemm_mx8_bias_rope")
    lib.frt_hy_gemm_mx8_bias_res.argtypes = [P, P, P, P, P, P, I, I, I, I, I, P, I]
    lib.frt_hy_gemm_mx8_bias_res.restype = I
    hy._PDL_LAST.add("frt_hy_gemm_mx8_bias_res")
    lib.frt_hy_gemm_bf16_bias.argtypes = [P, P, P, P, I, I, I, P, I]
    lib.frt_hy_gemm_bf16_bias.restype = I
    hy._PDL_LAST.add("frt_hy_gemm_bf16_bias")
    for name, args in (("frt_hy_gemm_bf16_bias_tile", [P, P, P, P, I, I, I, I, I, P, I]),
                       ("frt_hy_gemm_bf16_bias_gelu", [P, P, P, P, I, I, I, I, I, P, I]),
                       ("frt_hy_gemm_bf16_bias_res", [P, P, P, P, I, P, I, I, I, I, I, P, I]),
                       ("frt_hy_gemm_bf16_bias_rope", [P, P, P, P, P, P, I, I, I, I, I, I, I, P, I]),
                       ("frt_hy_layernorm_res_rows", [P, I, P, I, P, P, P, I, I, I, F, P, I])):
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = I
        hy._PDL_LAST.add(name)
    lib.frt_hy_gelu_bf16_values.argtypes = [P, P]
    lib.frt_hy_gelu_bf16_values.restype = I
    lib.frt_hy_bf16_addsub_mismatches.argtypes = [P, P]
    lib.frt_hy_bf16_addsub_mismatches.restype = I
    lib.frt_hy_silu_bf16_mismatches.argtypes = [P, P]
    lib.frt_hy_silu_bf16_mismatches.restype = I
    lib.frt_hy_silu_table_fill.argtypes = [P, P]
    lib.frt_hy_silu_table_fill.restype = I
    lib.frt_hy_set_silu_table.argtypes = [P]
    lib.frt_hy_set_silu_table.restype = None


_SILU_TAB = {}


def use_silu_table(on: bool = True, device="cuda"):
    """The long-row gated norms take their FP32 SiLU of a BF16 z from a 65536-entry table (frt_hy_silu_table_fill:
    the values the expression gives, one lookup instead of expf + an IEEE division); process-wide, the table lives
    as long as the process. off: the expression."""
    hy = bind(device)
    if not on:
        hy.lib().frt_hy_set_silu_table(None)
        return
    dev = torch.device(device)
    t = _SILU_TAB.get(dev)
    if t is None:
        t = _SILU_TAB[dev] = torch.empty(65536, dtype=torch.float32, device=dev)
        rc = hy.lib().frt_hy_silu_table_fill(t.data_ptr(), torch.cuda.current_stream(dev).cuda_stream)
        if rc:
            raise RuntimeError(f"frt_hy_silu_table_fill failed ({rc})")
        torch.cuda.synchronize(dev)
    hy.lib().frt_hy_set_silu_table(t.data_ptr())


def bias_rope_perm(rope_heads: int, head_dim: int, n_out: int) -> torch.Tensor:
    """Row order of a [n_out, K] weight (and its bias) for frt_hy_gemm_mx8_bias_rope: entry p is the original output
    column of permuted column p. The first rope_heads * head_dim columns (q heads, then k heads) are permuted so that
    each 32 columns hold 16 whole RoPE pairs (j, j + head_dim / 2): p = 32 * (g // 16) + 16 * t + g % 16 for pair
    g = head * head_dim / 2 + j and half t; the rest keep their order."""
    hh = head_dim // 2
    n_rope = rope_heads * head_dim
    if head_dim % 8 or (rope_heads * hh) % 16 or n_rope > n_out:
        raise ValueError("bias_rope_perm: head_dim % 8 == 0 and 16 | rope_heads * head_dim / 2 required")
    p = torch.arange(n_rope)
    g = 16 * (p // 32) + p % 16
    t = (p % 32) // 16
    orig = (g // hh) * head_dim + t * hh + g % hh
    return torch.cat([orig, torch.arange(n_rope, n_out)])
