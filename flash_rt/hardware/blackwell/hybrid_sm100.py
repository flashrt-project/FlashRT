"""SM 10.0 (B200) build of the hybrid decoder kernel library.

The kernels are the ``csrc/hybrid_sm120`` sources (C ABI in ``csrc/hybrid_sm120/hybrid_sm120.h``), the tcgen05
sources of ``csrc/hybrid_sm110`` and those of ``csrc/hybrid_sm100``, compiled for ``sm_100a`` into
``libflashrt_hybrid_sm100.so`` (``csrc/hybrid_sm100/build.sh``).

The ctypes layer is shared: :func:`bind` loads this build into :mod:`flash_rt.hardware.blackwell.hybrid_sm120`, whose
``Linear`` / scratch classes and ``call`` then run on it. Bind before constructing anything that calls the library.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

LIB_NAME = "libflashrt_hybrid_sm100.so"
BACKEND = "sm100"


def library_path() -> str:
    """The library this module binds: env FLASHRT_HYBRID_SM100_LIB, else the one in the flash_rt package directory."""
    return os.environ.get("FLASHRT_HYBRID_SM100_LIB") or str(hy.LIB_DIR / LIB_NAME)


def available() -> bool:
    return Path(library_path()).is_file()


def require_device(device=None):
    """Raise unless `device` is an SM 10.0 GPU (B200): the library is built for sm_100a only."""
    cap = torch.cuda.get_device_capability(device)
    if cap != (10, 0):
        raise RuntimeError(f"{LIB_NAME} runs on SM 10.0 (B200); this device is SM {cap[0]}.{cap[1]}")


def bind(device=None):
    """Check the device, load the sm_100a build into the shared ctypes layer and return that module. One
    architecture per process (hybrid_sm120.load / claim)."""
    from flash_rt.hardware.thor import hybrid_sm110

    require_device(device)
    path = library_path()
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} not found. Build it with csrc/hybrid_sm100/build.sh, or name it in "
                                f"FLASHRT_HYBRID_SM100_LIB.")
    if hy._LIB is None or hy.bound_backend() != BACKEND or getattr(hy._LIB, "_name", None) != path:
        hy.load(path, backend=BACKEND)
    if not getattr(hy._LIB, "_thor_bound", False):
        hybrid_sm110._bind_thor(hy._LIB)      # the tcgen05 entries of csrc/hybrid_sm110, built here for sm_100a
        hy._LIB._thor_bound = True
        _bind_sm100(hy._LIB)
    return hy


def _bind_sm100(lib):
    """The entries of csrc/hybrid_sm100. The W4A4 rows GEMM and its weight copy are tcgen05 kernels with the
    interface of frt_hy_rows_fp4 / frt_hy_repack_fp4 (whose warp-level MMA this card does not have): the shared
    layer's calls of those two names run them here."""
    P, I = ctypes.c_void_p, ctypes.c_int
    lib.frt_hy_rows_fp4_umma.argtypes = [P, P]
    lib.frt_hy_rows_fp4_umma.restype = I
    lib.frt_hy_repack_fp4_umma.argtypes = [P] * 4 + [I, I, P]
    lib.frt_hy_repack_fp4_umma.restype = I
    lib.frt_hy_rows_fp4 = lib.frt_hy_rows_fp4_umma
    lib.frt_hy_repack_fp4 = lib.frt_hy_repack_fp4_umma
    lib.frt_hy_rows_mx8_umma.argtypes = [P, P, P, I, I, I, P, I, I, P, P, P, P, I]   # LinearOptions.fp8_rows
    lib.frt_hy_rows_mx8_umma.restype = I
