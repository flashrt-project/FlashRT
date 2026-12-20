"""SM 8.0 (A100 / A800) build of the hybrid decoder kernel library.

The kernels are the ``csrc/hybrid_sm120`` sources (C ABI in ``csrc/hybrid_sm120/hybrid_sm120.h``) plus the SM80-only
sources in ``csrc/hybrid_sm80``, compiled for ``sm_80`` into ``libflashrt_hybrid_sm80.so`` (CMake target
``flashrt_hybrid_sm80``: ``-DGPU_ARCH=80 -DFLASHRT_ENABLE_HYBRID_SM80=ON``).

What SM 8.0 lacks decides the paths:

* no FP8 / FP4 tensor-core formats and no FP8 / FP4 conversions: activations stay BF16 everywhere. A weight is read
  exactly as the checkpoint stores it: up to 16 rows by the rows GEMM (dequantized in registers), longer rows through
  its exact BF16 image on the BF16 tensor cores (``LinearOptions.fp8_long = "w8a16"``, ``nvfp4_long = "w4a16"``).
  The entries that quantize activations are refused here by name (their kernels are built as traps), the two
  that quantize on request when asked to;
* no programmatic dependent launch: every kernel is launched plainly (``hy.PDL = 0``).

The ctypes layer is shared: :func:`bind` loads this build into :mod:`flash_rt.hardware.blackwell.hybrid_sm120`, whose
``Linear`` / scratch classes and ``call`` then run on it. Bind before constructing anything that calls the library.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

LIB_NAME = "libflashrt_hybrid_sm80.so"

# entries whose kernels convert to FP8 / FP4 (activation quantization for the block-scaled GEMMs)
QUANT_ENTRIES = (
    "frt_hy_lt_quant", "frt_hy_lt_quant_static", "frt_hy_silu_mul_quant_static", "frt_hy_quant_mx8",
    "frt_hy_norm_quant", "frt_hy_layernorm_mx8", "frt_hy_quant_rows_fp4", "frt_hy_quant_rows_fp4_static",
    "frt_hy_norm_quant_rows_fp4_static", "frt_hy_silu_quant_rows_fp4_static")


# entries that quantize only when given an operand buffer: (name, index of that argument)
QUANT_OPTIONAL = (("frt_hy_layernorm", 9), ("frt_hy_act_quant", 6))
_NO_FP8 = "SM 8.0 has no FP8 / FP4 conversion (activations stay BF16 on this target)"


def library_path() -> str:
    """The library this module binds: env FLASHRT_HYBRID_SM80_LIB, else the one in the flash_rt package directory."""
    return os.environ.get("FLASHRT_HYBRID_SM80_LIB") or str(hy.LIB_DIR / LIB_NAME)


def available() -> bool:
    return Path(library_path()).is_file()


def require_device(device=None):
    """Raise unless `device` is an SM 8.0 GPU (A100 / A800): the library is built and tuned for sm_80."""
    cap = torch.cuda.get_device_capability(device)
    if cap != (8, 0):
        raise RuntimeError(f"{LIB_NAME} runs on SM 8.0 (A100 / A800); this device is SM {cap[0]}.{cap[1]}")


def _refused(name: str):
    def f(*_):
        raise RuntimeError(f"{name}: {_NO_FP8}")
    return f


def _refused_with_operand(name: str, fn, arg: int):
    def f(*a):
        if a[arg]:
            raise RuntimeError(f"{name} with a quantized operand: {_NO_FP8}")
        return fn(*a)
    return f


def bind(device=None):
    """Check the device, load the sm_80 build into the shared ctypes layer and return that module."""
    require_device(device)
    path = library_path()
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Build it with -DGPU_ARCH=80 -DFLASHRT_ENABLE_HYBRID_SM80=ON (CMake target "
            f"flashrt_hybrid_sm80), or name it in FLASHRT_HYBRID_SM80_LIB.")
    if hy._LIB is None or getattr(hy._LIB, "_name", None) != path:
        hy.load(path)
    if not getattr(hy._LIB, "_sm80_bound", False):
        for name in QUANT_ENTRIES:
            setattr(hy._LIB, name, _refused(name))
        for name, arg in QUANT_OPTIONAL:
            setattr(hy._LIB, name, _refused_with_operand(name, getattr(hy._LIB, name), arg))
        hy._LIB._sm80_bound = True
    hy.PDL = 0
    return hy


def unit_scales(pw: "hy.PackedWeight"):
    """The block scales of an NVFP4 weight in the units layout [N / 16][K / 64][16 rows][4] the decode gate|up kernel
    reads (``frt_hy_rows_gu``), without the A-fragment copy of the codes that only the rows FP4 GEMM reads."""
    if pw.fmt != hy.NVFP4 or pw.units_sf is not None:
        return pw
    if pw.N % 16 or pw.K % 64:
        raise ValueError("unit_scales: N % 16 == 0 and K % 64 == 0")
    sf = hy.from_blocked(pw.sf, pw.N, pw.K // 16)
    pw.units_sf = sf.view(pw.N // 16, 16, pw.K // 64, 4).permute(0, 2, 1, 3).contiguous().view(-1)
    return pw


def bf16_image(pw: "hy.PackedWeight"):
    """Make the exact BF16 image the long-row path multiplies (it makes it on first use otherwise)."""
    if getattr(pw, "bf16", None) is None:
        if pw.fmt == hy.FP8:
            pw.bf16 = pw.data.view(torch.float8_e4m3fn).to(torch.bfloat16)
        elif pw.fmt == hy.NVFP4:
            pw.bf16 = hy.nvfp4_bf16(pw)
    return pw


def prepare_long(lin: "hy.Linear"):
    """bf16_image of every quantized weight of a Linear."""
    for g in lin.parts:
        bf16_image(g.w)
    return lin
