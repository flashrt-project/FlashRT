"""ctypes binding of libflashrt_hybrid_sm120 (C ABI in csrc/hybrid_sm120/hybrid_sm120.h).

Every entry takes device pointers (ints) and a CUDA stream handle; nothing here allocates on the device except
the weight packing helpers and the scratch classes.
"""
from __future__ import annotations

import contextlib
import contextvars
import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch

NVFP4, FP8, BF16 = 0, 1, 2
EPI_BF16, EPI_F32, EPI_ADD = 0, 1, 2
COMMIT, PEEK, FOLD = 0, 1, 2

# where CMake writes the shared libraries (the flash_rt package directory)
LIB_DIR = Path(__file__).resolve().parents[2]
_LIB = None
_BACKEND = None   # the architecture the bound library is built for: "sm120" here, another binding module's own name
PDL = int(os.environ.get("FRT_HY_PDL", "1"))   # 0: launch every kernel without programmatic dependent launch
_PDL_LAST = set()


def library_path() -> str:
    """The library this module binds: env FLASHRT_HYBRID_SM120_LIB, else the one in the flash_rt package directory."""
    return os.environ.get("FLASHRT_HYBRID_SM120_LIB") or str(LIB_DIR / "libflashrt_hybrid_sm120.so")


def available() -> bool:
    """True if the library file is there (built with -DFLASHRT_ENABLE_HYBRID_SM120=ON)."""
    return Path(library_path()).is_file()


def require_device(device=None):
    """Raise unless `device` is an SM 12.0 GPU: the library is built for sm_120a only."""
    cap = torch.cuda.get_device_capability(device)
    if cap != (12, 0):
        raise RuntimeError(f"libflashrt_hybrid_sm120 runs on SM 12.0 GPUs (RTX 50 series, RTX PRO Blackwell); "
                           f"this device is SM {cap[0]}.{cap[1]}")
    if _LIB is not None and _BACKEND != "sm120":
        raise _conflict("sm120")


def bound_backend() -> str | None:
    """The architecture the bound library is built for (None: nothing is bound yet)."""
    return _BACKEND


def _conflict(backend: str) -> RuntimeError:
    return RuntimeError(
        f"this process runs the hybrid library built for {_BACKEND} ({getattr(_LIB, '_name', '?')}); a {backend} "
        f"model cannot be bound next to it. The library handle and its launch settings are the process's: one "
        f"architecture per process (a worker process per card).")


def claim(backend: str = "sm120"):
    """A model built for `backend` is about to use the bound library: load this module's library when nothing is
    bound (backend "sm120"; another backend binds its own through its binding module), refuse when a library of
    another backend is bound. Nothing of the bound library changes on a refusal."""
    if _LIB is None:
        if backend != "sm120":
            raise RuntimeError(f"no {backend} hybrid library is bound: bind it through its own module first")
        load(library_path())
    elif _BACKEND != backend:
        raise _conflict(backend)


def lib() -> ctypes.CDLL:
    if _LIB is None:
        load(library_path())
    return _LIB if _FILL is None else _FILLED


_FILL = None        # stack_filled(): (word, kilobytes)


class _StackFilled:
    """The bound library, every entry called with the host stack below it filled first (stack_filled)."""

    def __getattr__(self, name):
        f = getattr(_LIB, name)
        if _FILL is None or not name.startswith("frt_hy_") or name == "frt_hy_stack_fill":
            return f
        fill = _LIB.frt_hy_stack_fill

        def entry(*a):
            if _FILL is not None:       # (an entry kept beyond stack_filled() is the plain one again)
                fill(*_FILL)
            return f(*a)
        return entry


_FILLED = _StackFilled()


@contextlib.contextmanager
def stack_filled(word: int, kilobytes: int = 64):
    """While inside, every entry of the library reached through lib() runs with `kilobytes` of the host stack below
    it holding `word` (frt_hy_stack_fill): what a launch leaves unset in its parameters -- the padding of a structure,
    a vendor kernel's unused fields -- is then that word instead of whatever the stack held. Two captures of the same
    work under two words differ exactly in those bytes (GraphRebind's `unset`). Yields whether the library has the
    entry (False: nothing is filled)."""
    global _FILL
    fill = getattr(lib(), "frt_hy_stack_fill", None)
    if fill is None:
        yield False
        return
    fill.argtypes, fill.restype = [ctypes.c_uint64, ctypes.c_int], ctypes.c_int
    prev, _FILL = _FILL, (int(word), int(kilobytes))
    try:
        yield True
    finally:
        _FILL = prev


def load(path: str, backend: str = "sm120") -> ctypes.CDLL:
    """Bind (or re-bind) the library at `path`; later calls use it (variants are compared by re-capturing).
    backend: the architecture it is built for. Re-binding is for variants of one backend: a library of another
    backend is refused while one is bound (the models that run on the bound one keep it)."""
    global _LIB, _BACKEND
    if _LIB is not None and _BACKEND != backend:
        raise _conflict(backend)
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Build it with -DGPU_ARCH=120 -DFLASHRT_ENABLE_HYBRID_SM120=ON (CMake target "
            f"flashrt_hybrid_sm120) or csrc/hybrid_sm120/build.sh, or name it in FLASHRT_HYBRID_SM120_LIB.")
    _LIB = ctypes.CDLL(path)
    _BACKEND = backend
    _LIB.frt_hy_rows_gemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    sig = {
        "frt_hy_embed": [P, P, P, I, I, I, P, I],
        "frt_hy_embed_skip": [P, P, P, I, I, I, I, P, I],
        "frt_hy_embed_cached": [P, P, P, P, P, I, I, I, I, P, I],
        "frt_hy_put_host": [P, P, I, P, I],
        "frt_hy_layernorm": [P, I, I, I, P, P, F, P, I, P, P, I, P, I],
        "frt_hy_act_quant": [P, I, I, I, I, I, P, P, P, I],
        "frt_hy_rotary_2d": [P, I, I, I, I, P, P, P, I],
        "frt_hy_rmsnorm": [P, I, P, P, I, I, I, F, F, P, I],
        "frt_hy_rmsnorm_strided": [P, I, P, P, I, I, I, F, F, P, I],
        "frt_hy_silu_mul": [P, I, P, I, I, I, P, I],
        "frt_hy_silu_mul_scaled": [P, I, P, P, I, I, I, P, I],
        "frt_hy_rmsnorm_rows": [P, I, P, P, I, I, I, F, F, P, I],
        "frt_hy_silu_mul_rows": [P, I, P, P, I, I, I, P, I],
        "frt_hy_layernorm_res": [P, I, P, I, P, P, P, I, I, I, F, P, I],
        "frt_hy_rope2d_qk": [P, I, I, I, P, P, P, I],
        "frt_hy_gdn_recur_wy16": [P, P, I, P, I, I, P, P, P, P, I, I, I, P, P, I],
        "frt_hy_gdn_conv_run": [P, I, P, P, P, I, P, I, I, I, I, I, P, I],
        "frt_hy_attn_gate": [P, P, I, P, I, I, I, P, I],
        "frt_hy_attn_prep": [P, I, P, P, P, P, P, P, P, P, P, I, I, I, I, I, F, P, I],
        "frt_hy_gated_norm": [P, P, I, P, P, I, I, F, P, I],
        "frt_hy_argmax": [P, I, I, I, P, P, P, P, I, P, I],
        "frt_hy_gdn_conv": [P, I, P, P, P, P, I, I, P, I, I, I, P, I],
        "frt_hy_gdn_recur": [P, P, I, P, I, I, P, P, P, P, I, P, I, I, I, P, I],
        "frt_hy_gdn_conv_lazy": [P, I, P, P, P, P, I, I, I, I, P, I, P, P, I],
        "frt_hy_gdn_recur_lazy": [P, P, I, P, I, I, P, P, P, P, I, I, I, P, P, P, P, P, I, P, I, P, I],
        "frt_hy_gdn_conv1": [P, I, P, P, P, P, I, I, I, P, I],
        "frt_hy_attn_rows": [P, P, P, P, P, P, P, I, I, I, I, I, I, I, F, P, I],
        "frt_hy_attn_rows_gated": [P, P, P, P, P, P, P, I, I, I, I, I, I, I, F, P, I, P, I],
        "frt_hy_attn_ring": [P, P, P, P, P, P, P, I, I, I, I, I, I, I, I, I, F, P, I],
        "frt_hy_attn_ring_causal": [P, P, P, P, P, P, P, I, I, I, I, I, I, I, I, I, F, P, I],
    }
    sig["frt_hy_df_conv"] = [P, I, P, I, I, P, P, P, P, P, I, I, I, F, P, I]
    sig["frt_hy_df_qk"] = [P, I, I, I, P, P, P, P, P, P, P, I, I, I, I, I, P, F, P, I]
    sig["frt_hy_df_topk"] = [P, I, I, I, P, P, P, P, P, P, P, P, I, F, P, P, P, I]
    sig["frt_hy_df_topk_v2"] = [P, I, I, I, P, P, P, P, P, P, P, P, I, F, P, P, P, P, I]
    sig["frt_hy_df_round_prep"] = [P, P, P, I, ctypes.c_int64, ctypes.c_int64, P, I]
    sig["frt_hy_df_round_accept"] = [P, P, I, ctypes.c_int64, ctypes.c_int64, P, P, P, P, P, P, I]
    sig["frt_hy_df_round_advance"] = [P, P, P, P, P, I]
    sig["frt_hy_spec_accept"] = [P, P, P, I, P, ctypes.c_longlong, P, P, P, P, P, P, P, P, P, I, P, I]
    sig["frt_hy_lt_quant"] = [I, P, I, I, I, P, P, P, P, P, P, P, I]
    sig["frt_hy_quant_mx8"] = [P, I, I, I, P, P, P, I]
    sig["frt_hy_attn_prefill"] = [P, I, P, P, P, I, P, P, P, I, I, I, I, I, I, F, P, I]
    sig["frt_hy_vit_attn72"] = [P, I, P, I, I, I, F, P, P, P, I, P, I]
    sig["frt_hy_rows_gu"] = [P, P, P, I, I, I, I, F, F, P, P, I, P, I]
    sig["frt_hy_rows_gu_norm"] = [P, P, P, I, I, I, I, F, F, P, P, I, P, F, F, P, I]
    sig["frt_hy_topk_sample_guard"] = [P, I, I, P, P, P, P, P, P, P, P, I, P, P, I]
    sig["frt_hy_route_guard"] = [P, I, P, I, P, ctypes.c_int64, P, P, P, P, P, P, I]
    sig["frt_hy_cert_argmax"] = [P, P, I, I, P, P, I]
    sig["frt_hy_text_sample"] = [P, I, I, I, I, P, P, P, I, P, P, P, P, P, I]
    _LIB.frt_hy_text_sample_max_k.restype = ctypes.c_int
    _LIB.frt_hy_text_sample_scratch.argtypes = [I, I]
    _LIB.frt_hy_text_sample_scratch.restype = ctypes.c_longlong
    _LIB.frt_hy_cert_state_ints.restype = ctypes.c_int
    sig["frt_hy_layernorm_mx8"] = [P, I, P, I, P, P, I, I, F, P, P, P, I]
    sig["frt_hy_rope2d_qk_rows"] = [P, I, I, I, P, P, P, I]
    sig["frt_hy_norm_quant"] = [I, P, P, I, P, I, P, F, F, I, I, P, P, P, P, P, P, P, I]
    sig["frt_hy_quant_rows_fp4"] = [P, I, I, I, P, P, P, P, I]
    sig["frt_hy_quant_rows_fp4_static"] = [P, I, I, I, P, P, P, P, P, I]
    sig["frt_hy_norm_quant_rows_fp4_static"] = [P, I, I, I, P, F, F, P, I, P, P, P, P, P, I]
    sig["frt_hy_silu_quant_rows_fp4_static"] = [P, I, P, I, I, P, P, P, P, P, I]
    sig["frt_hy_lt_quant_static"] = [P, I, I, I, P, P, P, P, P, P, P, I]
    sig["frt_hy_silu_mul_quant_static"] = [P, I, P, I, I, P, P, P, P, P, P, P, I]
    sig["frt_hy_rowscale_out"] = [P, I, I, P, P, I, I, P, I]
    sig["frt_hy_rowscale_bf16"] = [P, I, I, I, P, P, I]
    _LIB.frt_hy_rows_gemm_norm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float,
                                           ctypes.c_void_p]
    _LIB.frt_hy_rows_gemm_norm.restype = ctypes.c_int
    _LIB.frt_hy_rows_gemm_silu.argtypes = [ctypes.c_void_p] * 3
    _LIB.frt_hy_rows_gemm_silu.restype = ctypes.c_int
    _LIB.frt_hy_rows_gemm_swiglu.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_float, ctypes.c_float, ctypes.c_void_p]
    _LIB.frt_hy_rows_gemm_swiglu.restype = ctypes.c_int
    _LIB.frt_hy_rows_fp4.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_rows_fp4.restype = ctypes.c_int
    _LIB.frt_hy_repack_fp4.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _LIB.frt_hy_repack_fp4.restype = ctypes.c_int
    LL = ctypes.c_longlong
    sig["frt_hy_gdn_fold_layers"] = [P, LL, I, P, LL, I, P, LL, I, I, P, P, P, P, LL, I, P, I, P, I, I, I, I, P, I]
    _LIB.frt_hy_gdn_chunked.argtypes = [P, P, I, P, I, I, P, P, P, P, I, I, I, P, ctypes.c_longlong, P, I]
    _LIB.frt_hy_gdn_chunked.restype = ctypes.c_int
    _PDL_LAST.add("frt_hy_gdn_chunked")
    _LIB.frt_hy_gdn_chunked_scratch.argtypes = [I, I, I]
    _LIB.frt_hy_gdn_chunked_scratch.restype = ctypes.c_longlong
    _LIB.frt_hy_lt_gemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_lt_gemm.restype = ctypes.c_int
    _LIB.frt_hy_lt_table.argtypes = [ctypes.c_char_p]
    _LIB.frt_hy_lt_table.restype = ctypes.c_int
    _LIB.frt_hy_lt_table_use.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_lt_table_use.restype = None
    _LIB.frt_hy_lt_candidates.argtypes = [ctypes.c_void_p, I, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_lt_candidates.restype = ctypes.c_int
    _LIB.frt_hy_gdn_wy_ws_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    _LIB.frt_hy_gdn_wy_ws_bytes.restype = ctypes.c_size_t
    for name, args in sig.items():
        f = getattr(_LIB, name)
        f.argtypes = args
        f.restype = ctypes.c_int
        _PDL_LAST.add(name)
    if LT_TABLE:
        set_lt_table(LT_TABLE)
    return _LIB


# the algorithms of the long rows' cuBLASLt products, by shape (set_lt_table): the file this names is read when the
# library is bound; empty: the vendor heuristic's choice, as without a table
LT_TABLE = os.environ.get("FRT_HY_LT_TABLE", "")


def set_lt_table(path) -> int:
    """frt_hy_lt_gemm takes the algorithms the file at path names per (format, N, K, output kind, rows) instead of the
    heuristic's first one; None: no table. A file, not a measurement at start: every process that reads it runs the
    same algorithms. An entry the installed cuBLASLt does not take is reported on stderr and that product keeps the
    heuristic's choice (lt_table_use counts them). Returns the entries read. Set it before CUDA graphs are captured:
    a graph keeps the kernels it was captured with."""
    text = Path(path).read_text() if path else ""
    n = lib().frt_hy_lt_table(text.encode())
    if n < 0:
        raise ValueError(f"{path}: line {-n} is not an algorithm table entry")
    if path and not n:
        raise ValueError(f"{path}: no algorithm table entries")
    return n


def lt_table_use() -> tuple:
    """(products planned with the table's algorithm, products whose entry was refused) since the table was set."""
    used, refused = ctypes.c_longlong(), ctypes.c_longlong()
    lib().frt_hy_lt_table_use(ctypes.byref(used), ctypes.byref(refused))
    return used.value, refused.value


LT_ATTRS = ("algo", "tile", "stages", "splitk", "reduction", "swizzle", "inner", "cluster")


def lt_candidates(a: "LtGemmArgs", most: int = 32) -> tuple:
    """(cuBLASLt version, [(descriptor words, attributes)]): the heuristic's list for the product a describes."""
    words, attrs, ver = (ctypes.c_ulonglong * (8 * most))(), (ctypes.c_int * (8 * most))(), ctypes.c_longlong()
    n = lib().frt_hy_lt_candidates(ctypes.byref(a), most, words, attrs, ctypes.byref(ver))
    if n < 0:
        raise RuntimeError(f"frt_hy_lt_candidates failed ({-n})")
    return ver.value, [(tuple(words[8 * i:8 * i + 8]), dict(zip(LT_ATTRS, attrs[8 * i:8 * i + 8]))) for i in range(n)]


def lt_table_line(fmt: int, N: int, K: int, kind: int, lo: int, hi: int, version: int, words, note: str = "") -> str:
    """One entry of an algorithm table. kind: 1 FP32 output + 2 accumulate + 4 bias (8: bias and GELU)."""
    return " ".join(["algo", *map(str, (fmt, N, K, kind, lo, hi, version)), *(f"{w:016x}" for w in words)]
                    + ([f"| {note}"] if note else []))




def call(name: str, *args):
    """Call a C entry; raise on a non-zero return."""
    if not PDL and name in _PDL_LAST:
        args = args[:-1] + (0,)
    rc = getattr(lib(), name)(*args)
    if rc:
        raise RuntimeError(f"{name} failed ({rc})")


def stream_handle(stream=None) -> int:
    s = stream if stream is not None else torch.cuda.current_stream()
    return s.cuda_stream


class RowsGemmArgs(ctypes.Structure):
    _fields_ = [("format", ctypes.c_int), ("w", ctypes.c_void_p), ("sf", ctypes.c_void_p), ("x", ctypes.c_void_p),
                ("ldx", ctypes.c_int), ("N", ctypes.c_int), ("K", ctypes.c_int), ("R", ctypes.c_int),
                ("y", ctypes.c_void_p), ("ldy", ctypes.c_int), ("epilogue", ctypes.c_int),
                ("seg_end", ctypes.c_int * 4), ("seg_scale", ctypes.c_float * 4), ("pdl", ctypes.c_int),
                ("row_scale", ctypes.c_void_p), ("tpb", ctypes.c_int), ("pf", ctypes.c_void_p),
                ("pf_bytes", ctypes.c_longlong), ("pf2", ctypes.c_void_p), ("pf2_bytes", ctypes.c_longlong),
                ("kb", ctypes.c_int), ("ws", ctypes.c_void_p), ("ws_floats", ctypes.c_longlong),
                ("cnt", ctypes.c_void_p)]


class RowsFp4Args(ctypes.Structure):
    _fields_ = [("units", ctypes.c_void_p), ("units_sf", ctypes.c_void_p), ("xq", ctypes.c_void_p),
                ("xsf", ctypes.c_void_p), ("xgs", ctypes.c_void_p), ("R", ctypes.c_int), ("N", ctypes.c_int),
                ("K", ctypes.c_int), ("y", ctypes.c_void_p), ("ldy", ctypes.c_int), ("epilogue", ctypes.c_int),
                ("seg_end", ctypes.c_int * 4), ("seg_scale", ctypes.c_float * 4), ("pdl", ctypes.c_int),
                ("row_scale", ctypes.c_void_p)]


class GdnStepArgs(ctypes.Structure):
    """frt_hy_gdn_step_args (csrc/hybrid_sm120/gdn_step.cu)."""
    _P, _I = ctypes.c_void_p, ctypes.c_int
    _fields_ = [("x", _P), ("z", _P), ("ab", _P), ("ldx", _I), ("ldab", _I), ("ab_lo", _I), ("R", _I), ("kh", _I),
                ("vh", _I), ("mode", _I), ("state_early", _I), ("conv_w", _P), ("conv_state", _P), ("rec_state", _P),
                ("neg_exp_a", _P), ("dt_bias", _P), ("norm_w", _P), ("eps", ctypes.c_float), ("qk", _P), ("v", _P),
                ("ldv", _I), ("mix", _P), ("gated", _P), ("operand", _I), ("op_row", _I), ("op_rows", _I), ("gs", _P),
                ("xq", _P), ("xsf", _P), ("xgs", _P), ("pdl", _I)]


def gdn_step(stream: int, **kw):
    """The state step of a DeltaNet layer for R <= 16 rows (frt_hy_gdn_step: the bytes of frt_hy_gdn_conv,
    frt_hy_gdn_recur and frt_hy_gated_norm in one launch; SM 9.0 and later). kw: GdnStepArgs' fields, tensors by
    their address."""
    if not PDL:
        kw["pdl"] = 0
    a = GdnStepArgs(**kw)
    f = lib().frt_hy_gdn_step
    f.argtypes, f.restype = [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int
    rc = f(ctypes.byref(a), stream)
    if rc:
        raise RuntimeError(f"frt_hy_gdn_step failed ({rc})")


class LtGemmArgs(ctypes.Structure):
    _fields_ = [("format", ctypes.c_int), ("w", ctypes.c_void_p), ("w_sf", ctypes.c_void_p), ("x", ctypes.c_void_p),
                ("ldx", ctypes.c_int), ("x_sf", ctypes.c_void_p), ("alpha", ctypes.c_void_p), ("M", ctypes.c_int),
                ("N", ctypes.c_int), ("K", ctypes.c_int), ("y", ctypes.c_void_p), ("ldy", ctypes.c_int),
                ("out_f32", ctypes.c_int), ("accumulate", ctypes.c_int), ("bias", ctypes.c_void_p),
                ("ws", ctypes.c_void_p), ("ws_bytes", ctypes.c_longlong), ("alpha_vec", ctypes.c_void_p),
                ("gelu", ctypes.c_int), ("split_k", ctypes.c_int)]


def to_blocked(sf: torch.Tensor) -> torch.Tensor:
    """Block scales [R, C] (one byte per 16 elements) -> the 128 x 4 tiled layout of cuBLASLt / CUTLASS
    (rows padded to 128, columns to 4 with zeros): tiles row-major, inside a tile [r % 32][r // 32 % 4][c % 4]."""
    R, C = sf.shape
    Rp, Cp = (R + 127) // 128 * 128, (C + 3) // 4 * 4
    p = torch.zeros(Rp, Cp, dtype=torch.uint8, device=sf.device)
    p[:R, :C] = sf.view(torch.uint8)
    t = p.view(Rp // 128, 128, Cp // 4, 4).permute(0, 2, 1, 3)
    return t.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1).contiguous()


ROW_BYTES = {NVFP4: lambda K: K // 2, FP8: lambda K: K, BF16: lambda K: 2 * K}


class PackedWeight:
    """A weight [N, K] in the checkpoint layout: row-major bytes (NVFP4 [N, K/2], low nibble = even column, block
    scales [N, K/16] E4M3 in the 128 x 4 tiled layout; FP8 [N, K]; BF16 [N, K]). Output rows form up to 4 segments
    [seg_end[i-1], seg_end[i]); a segment's scale (FP32 multiplier of the accumulator) is a scalar, or None for
    per-row scales (row_scale [N] then covers every row, the scalar segments broadcast)."""

    def __init__(self, fmt, data, sf, N, K, segments, row_scale=None):
        self.fmt, self.data, self.sf, self.N, self.K = fmt, data, sf, N, K
        self.segments = list(segments)            # [(end, scale or None)]
        if len(self.segments) > 4 or self.segments[-1][0] != N:
            raise ValueError("PackedWeight: 1..4 segments ending at N")
        if row_scale is None and any(sc is None for _, sc in self.segments):
            raise ValueError("PackedWeight: per-row segment without row_scale")
        if fmt == NVFP4 and any(e % 128 for e, _ in self.segments[:-1]):
            raise ValueError("PackedWeight: NVFP4 segment boundaries must be multiples of 128 rows")
        self.row_scale = row_scale
        self.act_scale = None   # NVFP4: calibrated activation global scale (device FP32 [1]) for the long-row W4A4
        self.units = self.units_sf = None   # NVFP4: rows-FP4 copy (A-fragment units), see make_units
        self.rowbytes = ROW_BYTES[fmt](K)
        self.kb_tiles = (K // 16 + 3) // 4
        # optional (first_row, BF16 [n, K]): on the long-row path output rows first_row .. first_row + n of a
        # per-row segment come from a BF16 product instead, the segment's other rows are zero (two-term encodings
        # whose BF16 source is exact and small)
        self.dense_rows = None
        # optional PackedWeight the rows GEMM (<= 16 rows) streams instead of this one (e.g. an NVFP4 image of an FP8
        # weight: fewer bytes per decode pass, other values); the long-row paths keep this weight
        self.rows_copy = None

    @property
    def seg_end(self) -> list:
        e = [end for end, _ in self.segments]
        return e + [1 << 30] * (4 - len(e))

    @property
    def seg_scale(self) -> list:
        sc = [1.0 if s is None else float(s) for _, s in self.segments]
        return sc + [sc[-1]] * (4 - len(sc))

    @property
    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size() + (self.sf.numel() if self.sf is not None else 0)


def from_blocked(t: torch.Tensor, R: int, C: int) -> torch.Tensor:
    """Inverse of to_blocked: tiled block scales -> [R, C] uint8."""
    Rp, Cp = (R + 127) // 128 * 128, (C + 3) // 4 * 4
    x = t.view(-1, 32, 4, 4).transpose(1, 2).reshape(Rp // 128, Cp // 4, 128, 4).permute(0, 2, 1, 3)
    return x.reshape(Rp, Cp)[:R, :C].contiguous()


def gather_rows(pw: PackedWeight, rows: torch.Tensor) -> PackedWeight:
    """A single-segment weight restricted to output rows `rows` (in that order), as a new packed weight."""
    if len(pw.segments) != 1 or pw.row_scale is not None:
        raise ValueError("gather_rows: single-segment weights with a scalar scale")
    rows = rows.to(pw.data.device, torch.long)
    data = pw.data.view(pw.N, pw.rowbytes)[rows]
    sf = to_blocked(from_blocked(pw.sf, pw.N, pw.K // 16)[rows]) if pw.fmt == NVFP4 else None
    if pw.fmt == BF16:
        data = data.view(torch.bfloat16)
    n = rows.numel()
    return PackedWeight(pw.fmt, data.reshape(-1).view(torch.uint8) if pw.fmt != BF16 else data.reshape(-1), sf, n,
                        pw.K, [(n, pw.segments[0][1])])


def _flat(w: torch.Tensor) -> torch.Tensor:
    return w.contiguous().view(torch.uint8).reshape(-1)


def pack_segments(fmt: int, parts: list) -> PackedWeight:
    """Concatenate weights along N (same K, same format) into one weight with per-segment scales.
    parts: list of (w, sf or None, scale float); NVFP4 w [n, K/2] uint8 + sf [n, K/16]; FP8 [n, K]; BF16 [n, K]."""
    pad = (-sum(p[0].shape[0] for p in parts)) % 16   # rows GEMM tiles are 16 output rows: zero rows past N
    if pad and fmt == NVFP4:
        raise ValueError("pack_segments: NVFP4 weights need N % 16 == 0")
    w0 = parts[0][0]
    ws = torch.cat([p[0] for p in parts] + ([torch.zeros(pad, w0.shape[1], dtype=w0.dtype, device=w0.device)]
                                            if pad else []), 0)
    sf = to_blocked(torch.cat([p[1] for p in parts], 0)) if fmt == NVFP4 else None
    K = ws.shape[1] * (2 if fmt == NVFP4 else 1)
    rows = [w.shape[0] for w, _, _ in parts]
    rows[-1] += pad
    if any(isinstance(sc, torch.Tensor) for _, _, sc in parts):   # per-row scales (e.g. Ora's FP8 row_scale)
        if fmt == NVFP4:
            raise ValueError("pack_segments: per-row scales on NVFP4 weights")
        rs = torch.cat([sc.float().reshape(-1) if isinstance(sc, torch.Tensor) else
                        torch.full((w.shape[0],), float(sc), dtype=torch.float32, device=ws.device)
                        for w, _, sc in parts] +
                       [torch.ones(pad, dtype=torch.float32, device=ws.device)]).contiguous()
        return PackedWeight(fmt, _flat(ws), None, ws.shape[0], K, [(ws.shape[0], None)], row_scale=rs)
    ends, n = [], 0
    for r, (_, _, sc) in zip(rows, parts):
        n += r
        if ends and ends[-1][1] == float(sc):   # equal scales: one segment (one long-row GEMM call)
            ends[-1] = (n, float(sc))
        else:
            ends.append((n, float(sc)))
    return PackedWeight(fmt, _flat(ws), sf, ws.shape[0], K, ends)


def make_units(pw: PackedWeight, w_linear_sf: torch.Tensor | None = None):
    """The A-fragment copy of an NVFP4 weight for the rows FP4 GEMM (W4A4 on the tensor cores at <= 16 rows; about
    the size of the weight): checkpoint layout data + linear block scales (tiled scales are untiled)."""
    if pw.fmt != NVFP4 or pw.units is not None:
        return pw
    sf = w_linear_sf if w_linear_sf is not None else from_blocked(pw.sf, pw.N, pw.K // 16)
    pw.units = torch.empty(pw.N * pw.K // 2, dtype=torch.uint8, device=pw.data.device)
    pw.units_sf = torch.empty(pw.N * pw.K // 16, dtype=torch.uint8, device=pw.data.device)
    rc = lib().frt_hy_repack_fp4(pw.data.data_ptr(), sf.contiguous().data_ptr(), pw.units.data_ptr(),
                                 pw.units_sf.data_ptr(), pw.N, pw.K, torch.cuda.current_stream().cuda_stream)
    if rc == 3:   # a shape the bound target's rows FP4 kernel does not take: the weight stays on the weight-only rows GEMM
        pw.units = pw.units_sf = None
    elif rc:
        raise RuntimeError(f"frt_hy_repack_fp4 failed ({rc})")
    return pw


def pack_fp8_rows(w: torch.Tensor) -> PackedWeight:
    """BF16 [N, K] -> FP8 E4M3 with one FP32 scale per output row (max |w| / 448)."""
    wf = w.float()
    scale = (wf.abs().amax(1) / 448.0).clamp(min=1e-12)
    q = (wf / scale[:, None]).to(torch.float8_e4m3fn)
    N, K = w.shape
    return PackedWeight(FP8, _flat(q), None, N, K, [(N, None)], row_scale=scale.contiguous())


def rows_view(pw: PackedWeight, first_row: int) -> PackedWeight:
    """Rows first_row .. N-1 of a per-row-scaled or single-scalar-segment weight, without copying (NVFP4: 128-row
    aligned, so the block scales are whole tiles)."""
    n = pw.N - first_row
    data = pw.data[first_row * pw.rowbytes:]
    if pw.row_scale is not None and pw.fmt != NVFP4 and first_row % 16 == 0:
        return PackedWeight(pw.fmt, data, None, n, pw.K, [(n, None)], row_scale=pw.row_scale[first_row:])
    if pw.row_scale is None and len(pw.segments) == 1 and first_row % (128 if pw.fmt == NVFP4 else 16) == 0:
        sf = pw.sf[(first_row // 128) * pw.kb_tiles * 512:] if pw.fmt == NVFP4 else None
        return PackedWeight(pw.fmt, data, sf, n, pw.K, [(n, pw.segments[0][1])])
    raise ValueError("rows view: per-row-scaled FP8 / BF16 (16-row aligned) or one scalar segment "
                     "(NVFP4: 128-row aligned)")


_E2M1_MID = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)   # midpoints between E2M1 magnitudes 0 .5 1 1.5 2 3 4 6


def pack_nvfp4_segments(ws: list) -> PackedWeight:
    """BF16 weights [n_i, K] -> one NVFP4 weight, one global scale per part (segments; parts of 128-row multiples
    so the tiled block scales concatenate)."""
    packed = [pack_nvfp4(w) for w in ws]
    K = packed[0].K
    if any(p.K != K for p in packed) or any(p.N % 128 for p in packed[:-1]):
        raise ValueError("pack_nvfp4_segments: same K, 128-row parts")
    data = torch.cat([p.data for p in packed])
    sf = to_blocked(torch.cat([from_blocked(p.sf, p.N, K // 16) for p in packed]))
    segs, n = [], 0
    for p in packed:
        n += p.N
        segs.append((n, p.segments[0][1]))
    return PackedWeight(NVFP4, data, sf, n, K, segs)


def pack_nvfp4(w: torch.Tensor) -> PackedWeight:
    """BF16 [N, K] -> NVFP4: global scale amax / (448 * 6), E4M3 scales per 16 elements, E2M1 codes rounded to
    nearest (ties to the even code, as cvt.rn.e2m1)."""
    N, K = w.shape
    gs = max(w.abs().max().float().item() / (448.0 * 6.0), 1e-30)
    packed = torch.empty(N, K // 2, dtype=torch.uint8, device=w.device)
    sf = torch.empty(N, K // 16, dtype=torch.float8_e4m3fn, device=w.device)
    for r0 in range(0, N, 4096):   # row chunks: bounded FP32 temporaries
        blk = w[r0:r0 + 4096].float().view(-1, K // 16, 16)
        s_ = (blk.abs().amax(-1) / 6.0 / gs).to(torch.float8_e4m3fn)
        d = s_.float() * gs
        a = (blk / torch.where(d > 0, d, torch.ones_like(d))[..., None]).abs()
        code = torch.zeros_like(a, dtype=torch.uint8)
        for i, m in enumerate(_E2M1_MID):   # even codes take the tie (inclusive bound), odd codes not
            code += (a > m) if i % 2 == 0 else (a >= m)
        code |= ((blk < 0) & (code > 0)).to(torch.uint8) << 3
        code = code.view(-1, K)
        packed[r0:r0 + 4096] = code[:, 0::2] | (code[:, 1::2] << 4)
        sf[r0:r0 + 4096] = s_
    return PackedWeight(NVFP4, _flat(packed), to_blocked(sf.view(torch.uint8)), N, K, [(N, gs)])


def nvfp4_rows_copy(pw: PackedWeight, rows_chunk: int = 4096) -> PackedWeight:
    """NVFP4 image of a per-row-scaled FP8 weight (code * row_scale, dequantized in FP32) for the rows path
    (PackedWeight.rows_copy): pack_nvfp4's encoding (one global scale, E4M3 scales per 16, E2M1 rounded to nearest).
    Value-changing: the decode products move by the FP4 rounding of the weight."""
    if pw.fmt != FP8 or pw.row_scale is None or pw.dense_rows is not None:
        raise ValueError("nvfp4_rows_copy: a plain per-row-scaled FP8 weight")
    N, K = pw.N, pw.K
    q = pw.data.view(torch.float8_e4m3fn).view(N, K)
    w = torch.empty(N, K, dtype=torch.float32, device=pw.data.device)
    for r0 in range(0, N, rows_chunk):
        w[r0:r0 + rows_chunk] = q[r0:r0 + rows_chunk].float() * pw.row_scale[r0:r0 + rows_chunk, None]
    out = pack_nvfp4(w)
    del w
    return out


def fp8_two_term(w: torch.Tensor):
    """BF16 [N, K] -> (hi, lo) E4M3 [N, K] and per-row scales: w ~= hi * s_hi + lo * s_lo, error ~ BF16 rounding."""
    wf = w.float()
    s_hi = (wf.abs().amax(1) / 448.0).clamp(min=1e-30)
    hi = (wf / s_hi[:, None]).to(torch.float8_e4m3fn)
    r = wf - hi.float() * s_hi[:, None]
    s_lo = (r.abs().amax(1) / 448.0).clamp(min=1e-30)
    lo = (r / s_lo[:, None]).to(torch.float8_e4m3fn)
    return hi, lo, s_hi, s_lo


TPB = int(os.environ.get("FRT_HY_TPB", "0"))   # rows GEMM: 16-row tiles per block (1, 2, 4; 0 = by shape)
PREFETCH_MB = float(os.environ.get("FRT_HY_PREFETCH_MB", "8"))   # rows GEMM: L2 prefetch of the next weight (0: off)
# rows attention: about this many splits per kv head across the SMs (key-group kernel; 0: fixed 256-key splits)
ATTN_SPLITS_PER_SM = float(os.environ.get("FRT_HY_ATTN_SPLITS_PER_SM", "0.5"))


_SMS = {}


def attn_target_splits(kv_heads: int) -> int:
    if ATTN_SPLITS_PER_SM <= 0:
        return 0
    dev = torch.cuda.current_device()
    if dev not in _SMS:
        _SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return max(1, int(round(_SMS[dev] * ATTN_SPLITS_PER_SM / kv_heads)))


# rows GEMM launched with programmatic dependent launch, every call: off. Early-placed GEMM blocks (while the previous
# kernel still holds SMs) cost more than the overlapped prologue gains (cycle 15.6 -> 16.5-18.5 ms, 2026-12-18);
# per Linear by row count: LinearOptions.gemm_pdl_rows.
GEMM_PDL = int(os.environ.get("FRT_HY_GEMM_PDL", "0"))


@dataclass
class LinearOptions:
    """Per-model choices of a Linear's paths. The defaults are the base paths: the weight-only rows GEMM up to 16
    rows, cuBLASLt beyond with per-tensor dynamic activation scales (NVFP4) or MXFP8 activations (FP8). A frontend
    whose reference numerics differ, or that measured a fusion on its shapes, opts in (Ora: models/ora/program_rtx.py).
    """
    # NVFP4 at fp4_rows..16 rows: W4A4 on the rows FP4 GEMM (the weight gets its A-fragment copy, see make_units);
    # 0: off
    fp4_rows: int = 0
    # FP8 at fp8_rows..16 rows: W8A8 with MXFP8 activations (frt_hy_quant_mx8, the long-row operand) on the bound
    # target's tensor-core rows GEMM (frt_hy_rows_mx8_umma: SM 10.0); 0: off (the weight-only rows GEMM)
    fp8_rows: int = 0
    # NVFP4 at this many rows or more: cuBLASLt W4A4 (17: beyond the rows path only)
    lt_nvfp4_from: int = 17
    # NVFP4 activations of the W4A4 paths: "static" takes the weight's calibrated act_scale when it has one (W4A4 as
    # exported), "dynamic" amax / (448 * 6) of the tensor
    nvfp4_act: str = "dynamic"
    # long-row FP8 weights: "w8a8" quantizes activations (MXFP8, FP8 tensor cores); "w8a16" keeps BF16 activations
    # and multiplies the exact BF16 image of the FP8 codes (a BF16 copy of the weight)
    fp8_long: str = "w8a8"
    # long-row NVFP4 weights: "w4a4" quantizes activations (FP4 tensor cores); "w4a16" keeps BF16 activations and
    # multiplies the exact BF16 image of code x block scale (a BF16 copy of the weight, nvfp4_bf16; the global scales
    # stay in alpha): the weight-only reading of the rows GEMM, for targets without FP4 tensor cores
    nvfp4_long: str = "w4a4"
    # long rows, per-row-scaled weights, BF16 epilogue: BF16 product scaled in place (one more BF16 rounding than the
    # FP32 product + frt_hy_rowscale_out)
    rowscale_bf16: bool = False
    # cuBLASLt: narrow outputs over many rows take the first split-K algorithm (1) or the heuristic's second result
    # (2: Thor, see frt_hy_lt_gemm_args.split_k); 0: the first result
    lt_split_k: int = 0
    rows_gu: bool = False       # decode gate|up + SiLU in one kernel (rows_gu.cu; bitwise the rows GEMM + SiLU)
    # one decode row: its input RMSNorm inside the projection kernel (rows_gemm_n.cu: bitwise the rows GEMM with K in
    # one block)
    rows_norm: bool = False
    # short NVFP4 rows (<= 16 chunks of K, N >= 16384): 1 tile per block at R <= 4, 2 at R <= 8 (else the kernel's rule)
    tpb_short: bool = False
    kb: int | None = None       # rows GEMM K split across blocks (1: off; 0: by shape; None: module KB)
    # rows GEMMs of at most this many rows launch with programmatic dependent launch: their weight streaming starts
    # under the previous kernel's tail (decode rows; at 16 rows the early blocks cost more). 0: GEMM_PDL decides
    gemm_pdl_rows: int = 0
    # rows calls of at most this many rows stream a weight's rows_copy when it has one (PackedWeight.rows_copy)
    rows_copy_max_rows: int = 16
    # MLP down projections over BF16 weights at this many rows or fewer (<= 16) make their SwiGLU activation inside
    # the rows GEMM (frt_hy_rows_gemm_silu: the values of the activation kernel + the GEMM); 0: the activation kernel
    rows_silu: int = 0
    # MLP gate|up projections over BF16 weights at this many rows or fewer (<= 16) write the activation from their
    # epilogue (frt_hy_rows_gemm_swiglu: the values of the rows GEMM + the activation kernel); 0: the activation kernel
    rows_swiglu: int = 0
    # BF16 weights at this many rows or more, up to the rows limit: the bound target's rows kernel with a CTA cluster
    # per output tile where it has one (SM 10.0, hybrid_sm100.Linear; another order of the FP32 sums than the shared
    # rows GEMM's); 0: the shared rows GEMM
    bf16_cluster_rows: int = 0


KB = int(os.environ.get("FRT_HY_KB", "0"))   # rows GEMM: K split across blocks (1: off; 0: by shape)
_ROWS_WS = {}


def rows_workspace(device=None):
    """Workspace of the rows GEMM's K split across blocks: FP32 partial sums and per-tile-group counters (zero
    between calls). One per device: rows GEMMs of a device run in stream order (one at a time)."""
    dev = torch.device(device or "cuda")
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _ROWS_WS:
        _ROWS_WS[key] = (torch.empty(1 << 20, dtype=torch.float32, device=dev),
                         torch.zeros(1 << 16, dtype=torch.int32, device=dev))
    return _ROWS_WS[key]


_ROWS_COPY_ON = [True]   # process default: rows calls may stream PackedWeight.rows_copy (set_rows_copy)
_ROWS_COPY_SCOPE = contextvars.ContextVar("frt_hy_rows_copy_scope", default=None)   # rows_copy_scope's setting


def rows_copy_on() -> bool:
    """Whether rows calls issued here stream the weights' rows_copy images: the innermost rows_copy_scope of this
    thread (context), else the process default (set_rows_copy)."""
    on = _ROWS_COPY_SCOPE.get()
    return _ROWS_COPY_ON[0] if on is None else on


def _use_copy(w: PackedWeight, R: int, opt: "LinearOptions") -> bool:
    return w.rows_copy is not None and rows_copy_on() and R <= opt.rows_copy_max_rows


def set_rows_copy(on: bool):
    """The process default of whether rows calls stream the weights' rows_copy images (on; rows_copy_scope overrides
    it in its own thread); read when a call is issued, so a graph keeps what held while it was captured."""
    _ROWS_COPY_ON[0] = bool(on)


class rows_copy_scope:
    """with rows_copy_scope(on): ... -- the rows calls this thread (context) issues in the block stream the images or
    not; the previous setting holds again after the block, also on an exception. The setting is the thread's own: a
    scope in another thread, entered or left meanwhile, neither sees nor undoes it."""

    def __init__(self, on: bool):
        self.on = bool(on)
        self._tokens = []

    def __enter__(self):
        self._tokens.append(_ROWS_COPY_SCOPE.set(self.on))
        return self

    def __exit__(self, *exc):
        _ROWS_COPY_SCOPE.reset(self._tokens.pop())
        return False


class RowsGemm:
    """Rows GEMM call (R <= 16) for one packed weight."""

    def __init__(self, w: PackedWeight, opt: LinearOptions | None = None):
        self.w = w
        self.opt = opt or LinearOptions()
        self.next = None   # PackedWeight read next (prefetched into L2 after this GEMM's main loop)

    def _tpb(self, R: int) -> int:
        """Tiles per block where the kernel's shape rule is off (opt.tpb_short; measured on Ora's weights, one call
        per layer): short NVFP4 rows (<= 16 chunks, e.g. [24576, 4096]) stream best with 1 tile per block at R <= 4
        (38.8 vs 43.8 us at R = 1), 2 tiles at R 5..8 (45.1 vs 48.0 us at R = 8). 0: the kernel's rule."""
        w = self.w
        if self.opt.tpb_short and w.fmt == NVFP4 and w.K // 256 <= 16 and w.N // 16 >= 1024:
            return 1 if R <= 4 else 2
        return 0

    def call_norm(self, x: int, ldx: int, y: int, ldy: int, R: int, norm, epilogue=EPI_BF16, stream=None, pdl=1):
        """frt_hy_rmsnorm of the R rows at x (norm = (weight, eps, offset)) + this GEMM, one kernel (R <= 4)."""
        a = self._args(x, ldx, y, ldy, R, epilogue, pdl)
        nw, eps, offset = norm
        rc = lib().frt_hy_rows_gemm_norm(ctypes.byref(a), nw.data_ptr(), ctypes.c_float(eps), ctypes.c_float(offset),
                                         stream_handle(stream))
        if rc:
            raise RuntimeError(f"frt_hy_rows_gemm_norm failed ({rc})")

    def call_silu(self, gu: int, ldg: int, pqs, y: int, ldy: int, R: int, epilogue=EPI_BF16, stream=None, pdl=1):
        """frt_hy_silu_mul (pqs: _scaled) of gu [R][2 K] = [gate | up] + this GEMM with K in one block, one kernel."""
        a = self._args(gu, ldg, y, ldy, R, epilogue, pdl)
        a.kb = 1
        rc = lib().frt_hy_rows_gemm_silu(ctypes.byref(a), pqs.data_ptr() if pqs is not None else None,
                                         stream_handle(stream))
        if rc:
            raise RuntimeError(f"frt_hy_rows_gemm_silu failed ({rc})")

    def swiglu_tpb(self, R: int) -> int:
        """Tiles per block of an R-row call with K in one block (frt_hy_rows_gemm's rule)."""
        t0 = TPB or self._tpb(R)
        if t0 in (1, 2, 4):
            return t0
        w = self.w
        tiles, chunks = w.N // 16, w.rowbytes // 128
        return next((t for t in (4, 2) if tiles // t >= 256 and chunks // (8 // t) >= 5), 1)

    def call_swiglu(self, x: int, ldx: int, pqs, act: int, lda: int, R: int, norm=None, stream=None, pdl=1):
        """This gate|up GEMM (norm = (weight, eps, offset): of the normed rows) with K in one block + frt_hy_silu_mul
        (pqs: _scaled) of its BF16 output into act [R][I], one kernel."""
        a = self._args(x, ldx, act, lda, R, EPI_BF16, pdl)
        a.kb = 1
        nw, eps, offset = norm if norm is not None else (None, 0.0, 0.0)
        rc = lib().frt_hy_rows_gemm_swiglu(ctypes.byref(a), pqs.data_ptr() if pqs is not None else None,
                                           nw.data_ptr() if nw is not None else None, eps, offset, stream_handle(stream))
        if rc:
            raise RuntimeError(f"frt_hy_rows_gemm_swiglu failed ({rc})")

    def _w(self, R: int) -> PackedWeight:
        # the weight an R-row call streams: rows_copy up to opt.rows_copy_max_rows rows (while rows copies are on,
        # see rows_copy_scope), else the weight
        w = self.w
        return w.rows_copy if _use_copy(w, R, self.opt) else w

    def _args(self, x, ldx, y, ldy, R, epilogue, pdl):
        a = RowsGemmArgs()
        w = self._w(R)
        a.format, a.w = w.fmt, w.data.data_ptr()
        a.sf = w.sf.data_ptr() if w.sf is not None else None
        a.x, a.ldx, a.N, a.K, a.R = x, ldx, w.N, w.K, R
        a.y, a.ldy, a.epilogue = y, ldy, epilogue
        for i, (e, sc) in enumerate(zip(w.seg_end, w.seg_scale)):
            a.seg_end[i], a.seg_scale[i] = e, sc
        a.pdl = pdl if (PDL and (GEMM_PDL or R <= self.opt.gemm_pdl_rows)) else 0
        a.row_scale = w.row_scale.data_ptr() if w.row_scale is not None else None
        a.tpb = TPB or self._tpb(R)
        return a

    def __call__(self, x: int, ldx: int, y: int, ldy: int, R: int, epilogue=EPI_BF16, stream=None, pdl=1):
        a = self._args(x, ldx, y, ldy, R, epilogue, pdl)
        w = self.w
        a.kb = KB if self.opt.kb is None else self.opt.kb
        ws, cnt = rows_workspace(w.data.device)
        a.ws, a.ws_floats, a.cnt = ws.data_ptr(), ws.numel(), cnt.data_ptr()
        nx = self.next
        if nx is not None and _use_copy(nx, R, self.opt):
            nx = nx.rows_copy
        if nx is not None and PREFETCH_MB > 0:
            nd = min(nx.data.numel() * nx.data.element_size(), int(PREFETCH_MB * (1 << 20)))
            a.pf, a.pf_bytes = nx.data.data_ptr(), nd
            if nx.sf is not None:   # the scales of the rows covered
                a.pf2, a.pf2_bytes = nx.sf.data_ptr(), min(nx.sf.numel(), nd // 8 + 4096)
        rc = lib().frt_hy_rows_gemm(ctypes.byref(a), stream_handle(stream))
        if rc:
            raise RuntimeError(f"frt_hy_rows_gemm failed ({rc})")


class _Fp4Scratch:
    def __init__(self, max_k: int, device):
        self.xq = torch.empty(16 * max_k // 2, dtype=torch.uint8, device=device)
        self.xsf = torch.empty(16 * max_k // 16, dtype=torch.uint8, device=device)
        self.xgs = torch.empty(16, dtype=torch.float32, device=device)


_FP4S: dict = {}


class _Mx8Scratch:
    """The MXFP8 operand of up to 16 rows of K (frt_hy_quant_mx8): codes [16][K], block scales 128 x 4 tiled."""

    def __init__(self, k: int, device):
        self.xq = torch.empty(16 * k, dtype=torch.uint8, device=device)
        self.xsf = torch.zeros(128 * ((k // 16 + 3) // 4 * 4), dtype=torch.uint8, device=device)


_MX8S: dict = {}


def _mx8_scratch(K: int, device) -> _Mx8Scratch:
    key = (str(device), K)
    s = _MX8S.get(key)
    if s is None:
        s = _MX8S[key] = _Mx8Scratch(K, device)
    return s


class RowsOperand(NamedTuple):
    """A rows call's activation operand for a producer to write (Linear.rows_operand): kind 1 MXFP8 (_Mx8Scratch), 2
    NVFP4 on the static global scale gs (_Fp4Scratch) -- frt_hy_gdn_step_args.operand."""
    kind: int
    xq: torch.Tensor
    xsf: torch.Tensor
    gs: "torch.Tensor | None" = None
    xgs: "torch.Tensor | None" = None


def _fp4_scratch(K: int, device) -> _Fp4Scratch:
    key = (str(device), K)
    s = _FP4S.get(key)
    if s is None:
        s = _FP4S[key] = _Fp4Scratch(K, device)
    return s


class PrefillScratch:
    """Scratch of the long-row path (cuBLASLt): per-tensor quantized activations, their block scales, the
    per-segment multipliers and an FP32 product for per-row-scaled segments."""

    def __init__(self, max_rows: int, max_k: int, max_rowscaled_n: int, device="cuda"):
        mp = (max_rows + 127) // 128 * 128
        self.xq = torch.empty(max_rows * max_k, dtype=torch.uint8, device=device)
        self.xsf = torch.zeros(mp * ((max_k // 16 + 3) // 4 * 4), dtype=torch.uint8, device=device)
        self.rmax = torch.empty(max_rows, dtype=torch.float32, device=device)
        self.xscale = torch.empty(1, dtype=torch.float32, device=device)
        self.alpha = torch.empty(4, dtype=torch.float32, device=device)
        self.acc = torch.empty(max_rows * max_rowscaled_n, dtype=torch.float32, device=device)
        self.ones = torch.ones(4, dtype=torch.float32, device=device)
        # unit UE8M0 block scales (127 = 2^0) for FP8 weights run as MXFP8: the content is the same in any layout,
        # so one buffer serves every FP8 weight up to this size
        self.unit_sf = torch.full((8 << 20,), 127, dtype=torch.uint8, device=device)
        self.max_rows, self.max_k, self.max_rowscaled_n = max_rows, max_k, max_rowscaled_n


class Linear:
    """A fused group of packed weights sharing one input (output columns concatenated in order).

    R <= ROWS_MAX rows: the rows GEMM (weight-only, exact dequantization, FP32 accumulate).
    Longer: cuBLASLt on the same weights, activations quantized per tensor to the weight's format (NVFP4 / FP8;
    BF16 weights take BF16 activations); scalar segments get their multiplier through alpha, per-row segments go
    through an FP32 product and frt_hy_rowscale_out."""

    ROWS_MAX = 16

    def __init__(self, packed: list, max_rows: int = 16, scratch: PrefillScratch | None = None, device="cuda",
                 opt: LinearOptions | None = None):
        self.opt = opt = opt or LinearOptions()
        if opt.fp4_rows:
            for p in packed:
                make_units(p)
        self.parts = [RowsGemm(p, opt) for p in packed]
        self.defer_rowscale = False   # long rows, per-row-scaled BF16 output: leave the scale to the readers
        self.N = sum(p.N for p in packed)
        self.K = packed[0].K
        self.scratch = scratch

    @property
    def nbytes(self) -> int:
        return sum(g.w.nbytes for g in self.parts)

    def then(self, nxt: "Linear | None"):
        """Declare the Linear that runs next on the rows path: the start of its first weight is prefetched into L2
        at the end of this one (parts inside a Linear chain the same way)."""
        for a, b in zip(self.parts, self.parts[1:]):
            a.next = b.w
        self.parts[-1].next = nxt.parts[0].w if nxt is not None else None

    def rows_gu_ok(self, R: int) -> bool:
        """rows_gu applies (opt.rows_gu): one NVFP4 weight [gate | up] of scalar segments (two split at N / 2, or one
        when the scales are equal) with its units copy, R <= 8."""
        if len(self.parts) != 1 or R > 8 or not self.opt.rows_gu:
            return False
        pw = self.parts[0].w
        segs = pw.segments
        split = (len(segs) == 2 and segs[0][0] * 2 == pw.N) or len(segs) == 1
        return not (pw.fmt != NVFP4 or pw.units_sf is None or pw.row_scale is not None or not split
                    or any(sc is None for _, sc in segs) or pw.K % 256 or pw.K // 256 > 16)

    def rows_gu(self, x: torch.Tensor, R: int, pqs, act: torch.Tensor, stream=None, norm=None):
        """Decode-size gate|up straight into the MLP activation (frt_hy_rows_gu: the rows GEMM's gate / up values and
        the SiLU of silu_mul_scale, one kernel); requires rows_gu_ok(R). norm = (weight, eps, offset), R <= 4: x is
        the residual stream and the kernel applies frt_hy_rmsnorm itself (frt_hy_rows_gu_norm, same values)."""
        pw = self.parts[0].w
        s = stream or torch.cuda.current_stream()
        I = pw.N // 2
        sg, su = pw.segments[0][1], pw.segments[-1][1]   # gate / up scales
        if norm is not None:
            nw, eps, offset = norm
            call("frt_hy_rows_gu_norm", pw.data.data_ptr(), pw.units_sf.data_ptr(), x.data_ptr(), x.stride(0), R, I,
                 pw.K, ctypes.c_float(sg), ctypes.c_float(su),
                 pqs.data_ptr() if pqs is not None else None, act.data_ptr(), act.stride(0), nw.data_ptr(),
                 ctypes.c_float(eps), ctypes.c_float(offset), s.cuda_stream, 1)
            return
        call("frt_hy_rows_gu", pw.data.data_ptr(), pw.units_sf.data_ptr(), x.data_ptr(), x.stride(0), R, I, pw.K,
             ctypes.c_float(sg), ctypes.c_float(su),
             pqs.data_ptr() if pqs is not None else None, act.data_ptr(), act.stride(0), s.cuda_stream, 1)

    def norm_ok(self, R: int) -> bool:
        """call_norm applies (opt.rows_norm): one row (the kernel takes R <= 4, but from 2 rows the per-row block
        reductions and the larger shared-memory copy cost more than the norm launch: qkvz at R = 3 36.3 vs 34.7 us),
        rows GEMM path (A16 weight-only), K <= 5120."""
        o = self.opt
        return o.rows_norm and R == 1 and all(
            p.w.K <= 5120 and not self._fp4_rows(p.w, R) and not self._fp8_rows(p.w, R)
            and not (p.w.fmt == NVFP4 and R >= o.lt_nvfp4_from) for p in self.parts)

    def _fp4_rows(self, pw: PackedWeight, R: int) -> bool:
        """This R-row call of pw runs W4A4 on the rows FP4 GEMM."""
        o = self.opt
        return bool(o.fp4_rows) and o.fp4_rows <= R <= self.ROWS_MAX and pw.fmt == NVFP4 and pw.units is not None

    def _fp8_rows(self, pw: PackedWeight, R: int) -> bool:
        """This R-row call of pw runs W8A8 (MXFP8 activations) on the tensor-core rows GEMM."""
        o = self.opt
        return bool(o.fp8_rows) and o.fp8_rows <= R <= self.ROWS_MAX and pw.fmt == FP8 and pw.K % 128 == 0

    def _static(self, pw: PackedWeight) -> bool:
        """pw's NVFP4 activations take its calibrated global scale."""
        return pw.fmt == NVFP4 and pw.act_scale is not None and self.opt.nvfp4_act == "static"

    def call_norm(self, h: torch.Tensor, y: torch.Tensor, R: int, norm, epi: int = EPI_BF16, stream=None):
        """y = this linear of rmsnorm(h) (norm = (weight, eps, offset)), the norm inside each part's kernel;
        requires norm_ok(R)."""
        s = stream or torch.cuda.current_stream()
        col = 0
        for gm in self.parts:
            yy = y[:, col:col + gm.w.N]
            gm.call_norm(h.data_ptr(), h.stride(0), yy.data_ptr(), yy.stride(0), R, norm, epi, stream=s)
            col += gm.w.N

    def swiglu_ok(self, R: int) -> bool:
        """call_swiglu applies (opt.rows_swiglu): one BF16 weight [gate | up] whose rows GEMM keeps K in one block and
        has more than one tile per block."""
        o = self.opt
        if R > min(o.rows_swiglu, self.ROWS_MAX) or len(self.parts) != 1 or (KB if o.kb is None else o.kb) != 1:
            return False
        pw = self.parts[0].w
        return pw.fmt == BF16 and pw.K % 64 == 0 and pw.N % 32 == 0 and self.parts[0].swiglu_tpb(R) > 1

    def call_swiglu(self, x: torch.Tensor, pqs, act: torch.Tensor, R: int, norm=None, stream=None):
        """act = the SwiGLU activation (times pqs per column) of this gate|up linear of x; norm = (weight, eps, offset):
        of rmsnorm(x), where norm_ok(R). Requires swiglu_ok(R)."""
        self.parts[0].call_swiglu(x.data_ptr(), x.stride(0), pqs, act.data_ptr(), act.stride(0), R, norm,
                                  stream or torch.cuda.current_stream())

    def silu_ok(self, R: int) -> bool:
        """call_silu applies (opt.rows_silu): BF16 weights whose rows GEMM keeps K in one block."""
        o = self.opt
        return R <= min(o.rows_silu, self.ROWS_MAX) and (KB if o.kb is None else o.kb) == 1 and all(
            p.w.fmt == BF16 and p.w.K % 64 == 0 for p in self.parts)

    def call_silu(self, gu: torch.Tensor, pqs, y: torch.Tensor, R: int, epi: int = EPI_BF16, stream=None):
        """y = this linear of bf16(bf16(silu(gate)) * up) (times pqs per column) of gu [R, 2 K] = [gate | up], the
        activation inside each part's kernel; requires silu_ok(R)."""
        s = stream or torch.cuda.current_stream()
        col = 0
        for gm in self.parts:
            yy = y[:, col:col + gm.w.N]
            gm.call_silu(gu.data_ptr(), gu.stride(0), pqs, yy.data_ptr(), yy.stride(0), R, epi, stream=s)
            col += gm.w.N

    def __call__(self, x: torch.Tensor, y: torch.Tensor, R: int, epi: int = EPI_BF16, stream=None):
        s = stream or torch.cuda.current_stream()
        col = 0
        quantized = mx8 = None
        for gm in self.parts:
            pw = gm.w
            yy = y[:, col:col + pw.N]
            if self._fp8_rows(pw, R):
                if mx8 is None:
                    mx8 = _mx8_scratch(pw.K, x.device)
                    call("frt_hy_quant_mx8", x.data_ptr(), x.stride(0), R, pw.K, mx8.xq.data_ptr(), mx8.xsf.data_ptr(),
                         s.cuda_stream, 1)
                _rows_mx8(pw, mx8, yy, R, epi, s)
            elif self._fp4_rows(pw, R):
                if quantized is None:
                    quantized = _fp4_scratch(pw.K, x.device)
                    if self._static(pw):     # W4A4 as exported (calibrated global)
                        call("frt_hy_quant_rows_fp4_static", x.data_ptr(), x.stride(0), R, pw.K, pw.act_scale.data_ptr(),
                             quantized.xq.data_ptr(), quantized.xsf.data_ptr(), quantized.xgs.data_ptr(),
                             s.cuda_stream, 1)
                    else:
                        call("frt_hy_quant_rows_fp4", x.data_ptr(), x.stride(0), R, pw.K, quantized.xq.data_ptr(),
                             quantized.xsf.data_ptr(), quantized.xgs.data_ptr(), s.cuda_stream, 1)
                _rows_fp4(pw, quantized, yy, R, epi, s)
            elif R <= self.ROWS_MAX and not (pw.fmt == NVFP4 and R >= self.opt.lt_nvfp4_from):
                gm(x.data_ptr(), x.stride(0), yy.data_ptr(), yy.stride(0), R, epi, stream=s)
            else:
                self._long(pw, x, yy, R, epi, s)
            col += pw.N

    def fp4_static_ok(self, R: int) -> bool:
        """This R-row call is one W4A4 rows_fp4 GEMM on a static (calibrated) activation scale."""
        if len(self.parts) != 1:
            return False
        pw = self.parts[0].w
        return self._fp4_rows(pw, R) and self._static(pw)

    def fp4_operand(self, x_device) -> "_Fp4Scratch":
        """The quantized-activation scratch this weight's rows_fp4 call reads (fill it, then call_quantized)."""
        return _fp4_scratch(self.parts[0].w.K, x_device)

    def call_quantized(self, y: torch.Tensor, R: int, epi: int = EPI_BF16, stream=None):
        """rows_fp4 on the operand already in fp4_operand(); requires fp4_static_ok(R)."""
        s = stream or torch.cuda.current_stream()
        pw = self.parts[0].w
        _rows_fp4(pw, _fp4_scratch(pw.K, y.device), y, R, epi, s)

    def swiglu_fp4_ok(self, down: "Linear", R: int) -> bool:
        """This [gate | up] writes the operand down.call_quantized reads itself (call_swiglu_fp4: a target's kernel)."""
        return False

    def rows_operand(self, R: int, device) -> "RowsOperand | None":
        """Where a producer can write this R-row call's activation operand itself (then call_operand): the call is one
        W8A8 rows GEMM, or one W4A4 rows GEMM on a static scale -- whether or not its kernel could also make the
        operand from the rows; else None."""
        pw = self.parts[0].w
        if len(self.parts) != 1:
            return None
        if self._fp8_rows(pw, R):
            q = _mx8_scratch(pw.K, device)
            return RowsOperand(1, q.xq, q.xsf)
        if self._fp4_rows(pw, R) and self._static(pw):
            q = _fp4_scratch(pw.K, device)
            return RowsOperand(2, q.xq, q.xsf, pw.act_scale, q.xgs)
        return None

    def call_operand(self, y: torch.Tensor, R: int, epi: int = EPI_BF16, stream=None):
        """The rows GEMM on the operand a producer wrote into rows_operand(R)."""
        pw = self.parts[0].w
        if self._fp8_rows(pw, R):
            _rows_mx8(pw, _mx8_scratch(pw.K, y.device), y, R, epi, stream or torch.cuda.current_stream())
        else:
            self.call_quantized(y, R, epi, stream)

    def mlp_down(self, gu: torch.Tensor, pqs: torch.Tensor, y: torch.Tensor, R: int, epi: int, stream=None) -> bool:
        """The down projection of R > 16 rows straight from the gate|up product gu: the activation
        bf16(silu(g) * u * pqs) is quantized to the static NVFP4 operand in one kernel (never stored in BF16), then
        the GEMM. False (nothing done) when this weight does not take that operand."""
        pw = self.parts[0].w if len(self.parts) == 1 else None
        if pw is None or not self._static(pw) or R <= self.ROWS_MAX or self.scratch is None:
            return False
        s = stream or torch.cuda.current_stream()
        d = self.scratch
        seg = (ctypes.c_float * 4)(*pw.seg_scale)
        call("frt_hy_silu_mul_quant_static", gu.data_ptr(), gu.stride(0), pqs.data_ptr(), R, pw.K,
             pw.act_scale.data_ptr(), d.xq.data_ptr(), d.xsf.data_ptr(), d.xscale.data_ptr(), seg, d.alpha.data_ptr(),
             s.cuda_stream, 1)
        self._long(pw, None, y, R, epi, s, quantized=True)
        return True

    def operand(self):
        """(format, global scale tensor or None, seg scales) of the long-row operand this weight takes, when a
        producer can write it straight into the scratch (one packed weight, FP8 MXFP8 or static NVFP4); else None."""
        if len(self.parts) != 1 or self.scratch is None:
            return None
        pw = self.parts[0].w
        if pw.fmt == FP8 and self.opt.fp8_long != "w8a16":
            return FP8, None, pw.seg_scale
        if self._static(pw):
            return NVFP4, pw.act_scale, pw.seg_scale
        return None

    def long_prequant(self, y: torch.Tensor, R: int, epi: int, stream=None, operand=None):
        """R > 16 rows whose operand (operand()) is already in the scratch, or in `operand` (device pointers of the
        quantized activations, their block scales and the per-segment multipliers, laid out as the scratch's)."""
        self._long(self.parts[0].w, None, y, R, epi, stream or torch.cuda.current_stream(), quantized=True,
                   operand=operand)

    def long_acc(self, x: torch.Tensor, R: int, stream=None):
        """R > 16 rows of a one-segment per-row-scaled weight into the FP32 scratch product (no row scales):
        returns (product [R, N] FP32, row scales [N]) for a consumer that applies them."""
        pw = self.parts[0].w
        if len(self.parts) != 1 or pw.row_scale is None or len(pw.segments) != 1 or pw.fmt != FP8 \
                or self.opt.fp8_long == "w8a16":
            raise ValueError("long_acc: one-segment per-row-scaled FP8 weights only")
        self._long(pw, x, None, R, EPI_ADD, stream or torch.cuda.current_stream(), acc_only=True)
        return self.scratch.acc[: R * pw.N].view(R, pw.N), pw.row_scale

    def _long(self, pw: PackedWeight, x: torch.Tensor, y: torch.Tensor, R: int, epi: int, s, quantized=False,
              acc_only=False, operand=None):
        d = self.scratch
        if d is None:
            raise RuntimeError("Linear: rows > 16 need a PrefillScratch")
        if R > d.max_rows or pw.K > d.max_k:
            raise ValueError(f"long-row path: {R} rows x K {pw.K} exceeds the scratch")
        el = y.element_size() if y is not None else 2
        if pw.fmt == FP8 and self.opt.fp8_long == "w8a16":
            if getattr(pw, "bf16", None) is None:
                pw.bf16 = pw.data.view(torch.float8_e4m3fn).to(torch.bfloat16)
            pw = _Bf16View(pw)
        elif pw.fmt == NVFP4 and self.opt.nvfp4_long == "w4a16":
            if getattr(pw, "bf16", None) is None:
                pw.bf16 = nvfp4_bf16(pw)
            pw = _Bf16View(pw)
        if pw.fmt == BF16:
            xp, ldx, xsf, alpha = x.data_ptr(), x.stride(0), None, d.ones
            alpha_of = lambda i, sc: _const_alpha(d, sc)
        else:
            seg = (ctypes.c_float * 4)(*pw.seg_scale)
            if quantized:   # d.xq / d.xsf / d.alpha already hold this input (mlp_down)
                pass
            elif self._static(pw):
                call("frt_hy_lt_quant_static", x.data_ptr(), x.stride(0), R, pw.K, pw.act_scale.data_ptr(),
                     d.xq.data_ptr(), d.xsf.data_ptr(), d.xscale.data_ptr(), seg, d.alpha.data_ptr(), s.cuda_stream, 1)
            else:
                call("frt_hy_lt_quant", pw.fmt, x.data_ptr(), x.stride(0), R, pw.K, d.rmax.data_ptr(), d.xq.data_ptr(),
                     d.xsf.data_ptr(), d.xscale.data_ptr(), seg, d.alpha.data_ptr(), s.cuda_stream, 1)
            xp, ldx, xsf = d.xq.data_ptr(), pw.K, d.xsf.data_ptr()
            alpha_of = lambda i, sc: d.alpha.data_ptr() + 4 * i
            if operand is not None:
                xp, xsf, al = operand
                alpha_of = lambda i, sc: al + 4 * i
        start = 0
        for i, (end, sc) in enumerate(pw.segments):
            n = end - start
            a = LtGemmArgs()
            a.format, a.w = pw.fmt, pw.data.data_ptr() + start * pw.rowbytes
            if pw.fmt == NVFP4:
                a.w_sf = pw.sf.data_ptr() + (start // 128) * pw.kb_tiles * 512
            elif pw.fmt == FP8:
                if ((n + 127) // 128 * 128) * ((pw.K // 32 + 3) // 4 * 4) > d.unit_sf.numel():
                    raise ValueError("long-row path: FP8 weight exceeds the unit block-scale buffer")
                a.w_sf = d.unit_sf.data_ptr()
            else:
                a.w_sf = None
            a.x, a.ldx, a.x_sf = xp, ldx, xsf
            a.alpha = alpha_of(i, 1.0 if sc is None else sc)
            a.M, a.N, a.K = R, n, pw.K
            a.split_k = int(self.opt.lt_split_k)
            if sc is None and pw.dense_rows is not None and start <= pw.dense_rows[0] < end:
                r0, wd = pw.dense_rows
                t = torch.mm(x[:R], wd.t())
                if epi == EPI_ADD:
                    y[:R, r0:r0 + wd.shape[0]] += t
                else:
                    y[:R, r0:r0 + wd.shape[0]].copy_(t)
                    y[:R, start:r0].zero_()
                    y[:R, r0 + wd.shape[0]:end].zero_()
            elif sc is None and self.opt.rowscale_bf16 and epi == EPI_BF16 and not acc_only:   # BF16, scaled in place
                a.y, a.ldy = y.data_ptr() + start * el, y.stride(0)
                a.out_f32, a.accumulate = 0, 0
                _lt(a, s)
                if not self.defer_rowscale:   # else the output's readers form bf16(y * rs) on load (a target's choice)
                    call("frt_hy_rowscale_bf16", y.data_ptr() + start * el, y.stride(0), R, n,
                         pw.row_scale.data_ptr() + 4 * start, s.cuda_stream, 1)
            elif sc is None:   # per-row scales: FP32 product, then scale rows into y
                if n * R > d.acc.numel():
                    raise ValueError("long-row path: per-row segment exceeds the FP32 scratch")
                a.y, a.ldy, a.out_f32, a.accumulate = d.acc.data_ptr(), n, 1, 0
                _lt(a, s)
                if acc_only:
                    start = end
                    continue
                mode = 2 if epi == EPI_F32 else int(epi == EPI_ADD)
                call("frt_hy_rowscale_out", d.acc.data_ptr(), R, n, pw.row_scale.data_ptr() + 4 * start,
                     y.data_ptr() + start * el, y.stride(0), mode, s.cuda_stream, 1)
            else:
                a.y, a.ldy = y.data_ptr() + start * el, y.stride(0)
                a.out_f32, a.accumulate = int(epi == EPI_F32), int(epi == EPI_ADD)
                _lt(a, s)
            start = end


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def nvfp4_bf16(pw: PackedWeight) -> torch.Tensor:
    """The BF16 image of an NVFP4 weight without its segment scales, flat [N * K]: code value x E4M3 block scale,
    exact (2 x 4 significant bits)."""
    N, K = pw.N, pw.K
    dev = pw.data.device
    lut = torch.tensor(_E2M1_VALUES + tuple(-v for v in _E2M1_VALUES), dtype=torch.bfloat16, device=dev)
    sf = from_blocked(pw.sf, N, K // 16).view(torch.float8_e4m3fn)
    out = torch.empty(N, K, dtype=torch.bfloat16, device=dev)
    data = pw.data.view(N, K // 2)
    for r0 in range(0, N, 2048):   # row chunks: bounded temporaries
        b = data[r0:r0 + 2048]
        codes = torch.stack([b & 15, b >> 4], -1).view(b.shape[0], K // 16, 16).long()
        out[r0:r0 + 2048] = (lut[codes] * sf[r0:r0 + 2048].to(torch.bfloat16)[..., None]).view(-1, K)
    return out.view(-1)


class _Bf16View:
    """A quantized weight seen through its exact BF16 copy (same segments, segment scales and row scales)."""

    def __init__(self, pw: PackedWeight):
        self.fmt, self.data, self.sf, self.N, self.K = BF16, pw.bf16, None, pw.N, pw.K
        self.segments, self.row_scale, self.act_scale = pw.segments, pw.row_scale, None
        self.rowbytes, self.kb_tiles, self.seg_scale = 2 * pw.K, 0, pw.seg_scale
        self.dense_rows = None


def _rows_mx8(pw: PackedWeight, q: _Mx8Scratch, y: torch.Tensor, R: int, epi: int, s):
    rc = lib().frt_hy_rows_mx8_umma(
        pw.data.data_ptr(), q.xq.data_ptr(), q.xsf.data_ptr(), R, pw.N, pw.K, y.data_ptr(), y.stride(0), epi,
        (ctypes.c_int * 4)(*pw.seg_end), (ctypes.c_float * 4)(*pw.seg_scale),
        pw.row_scale.data_ptr() if pw.row_scale is not None else None, s.cuda_stream, 1)
    if rc:
        raise RuntimeError(f"frt_hy_rows_mx8_umma failed ({rc})")


# the certificate head's kernels as dependent launches (0: they start when the kernel before them has finished)
CERT_PDL = 1
# rows FP4 GEMMs on a given operand as dependent launches; a target whose kernel gains by it sets this when it binds
ROWS_FP4_PDL = 0


def _rows_fp4(pw: PackedWeight, q: _Fp4Scratch, y: torch.Tensor, R: int, epi: int, s):
    a = RowsFp4Args()
    a.units, a.units_sf = pw.units.data_ptr(), pw.units_sf.data_ptr()
    a.xq, a.xsf, a.xgs = q.xq.data_ptr(), q.xsf.data_ptr(), q.xgs.data_ptr()
    a.R, a.N, a.K = R, pw.N, pw.K
    a.y, a.ldy, a.epilogue = y.data_ptr(), y.stride(0), epi
    for i, (e, sc) in enumerate(zip(pw.seg_end, pw.seg_scale)):
        a.seg_end[i], a.seg_scale[i] = e, sc
    a.pdl = ROWS_FP4_PDL if PDL else 0
    a.row_scale = pw.row_scale.data_ptr() if pw.row_scale is not None else None
    rc = lib().frt_hy_rows_fp4(ctypes.byref(a), s.cuda_stream)
    if rc:
        raise RuntimeError(f"frt_hy_rows_fp4 failed ({rc})")


def _lt(a: LtGemmArgs, s):
    rc = lib().frt_hy_lt_gemm(ctypes.byref(a), s.cuda_stream)
    if rc:
        raise RuntimeError(f"frt_hy_lt_gemm failed ({rc})")


_CONSTS: dict = {}


def _const_alpha(d: PrefillScratch, value: float) -> int:
    """Device pointer to a float constant (BF16 weights: segment scale as alpha)."""
    key = (d.ones.device, float(value))
    t = _CONSTS.get(key)
    if t is None:
        t = _CONSTS[key] = torch.full((1,), float(value), dtype=torch.float32, device=d.ones.device)
    return t.data_ptr()


class CertHeadArgs(ctypes.Structure):
    _fields_ = [("q", ctypes.c_void_p), ("cst", ctypes.c_void_p), ("w", ctypes.c_void_p), ("scale", ctypes.c_float),
                ("K", ctypes.c_int), ("nc", ctypes.c_int), ("ncp", ctypes.c_int), ("n_text", ctypes.c_int),
                ("extra_id", ctypes.c_int), ("x16", ctypes.c_void_p), ("nrm", ctypes.c_void_p),
                ("ub", ctypes.c_void_p), ("list", ctypes.c_void_p), ("state", ctypes.c_void_p),
                ("exact_blocks", ctypes.c_int), ("q4", ctypes.c_void_p), ("s4", ctypes.c_void_p),
                ("cst4", ctypes.c_void_p), ("ub2", ctypes.c_void_p), ("list2", ctypes.c_void_p)]


class CertHead:
    """Greedy argmax of R <= 16 rows over a BF16 head restricted to ids [0, n_text) and extra_id (ties to the
    lowest id, -0 == +0): bitwise the masked argmax of bf16(frt_hy_rows_gemm logits), reading an int8 copy of the
    allowed rows plus the BF16 rows of the candidates its error bound cannot exclude (frt_hy_cert_argmax).
    The copy (1 byte per weight) and the per-row bound constants are made here once, in FP64, rounded up."""
    entry = "frt_hy_cert_argmax"   # the C entry of a call (a target may name its own: hybrid_sm100.cert_head_tma)
    G_REF = 2.0 ** -10   # the reference rows GEMM's FP32 accumulation bound (see cert_head.cu)

    def __init__(self, pw: PackedWeight, n_text: int, extra_id: int, device="cuda", exact_blocks: int = 0,
                 two_stage: bool = False, opt: LinearOptions | None = None):
        """opt: the options of the head's Linear (the reference rows GEMM)."""
        if pw.fmt != BF16 or len(pw.segments) != 1 or pw.row_scale is not None or pw.K % 512:
            raise ValueError("CertHead: one BF16 segment, K a multiple of 512")
        # the exact stage repeats rows_gemm_kernel<BF16, NT, 4> with K in one block: the head's rows GEMM must run so
        o = opt or LinearOptions()
        kb = KB if o.kb is None else o.kb
        if (TPB not in (0, 4) or RowsGemm(pw, o)._tpb(16) or kb != 1 or pw.N // 16 // 4 < 256
                or pw.K * 2 // 128 // 2 < 5):
            raise ValueError("CertHead: the head's rows GEMM must run 4 tiles per block and K in one block (kb 1)")
        K = pw.K
        W = pw.data.view(torch.bfloat16).view(pw.N, K)
        nc = n_text + 1
        ncp = (nc + 63) // 64 * 64
        ids = torch.cat([torch.arange(n_text, device=device), torch.tensor([extra_id], device=device)])
        self.q = torch.zeros(ncp, K, dtype=torch.int8, device=device)
        cst = torch.zeros(ncp, 4, dtype=torch.float64, device=device)
        with torch.no_grad():
            for c0 in range(0, nc, 8192):
                c1 = min(nc, c0 + 8192)
                w = W[ids[c0:c1]].double()
                sc = (w.abs().amax(1) / 127).float()
                sc = torch.where(sc > 0, sc, torch.ones_like(sc)).double()
                q = torch.round(w / sc[:, None]).clamp(-127, 127)
                wq = q * sc[:, None]
                cst[c0:c1, 0] = sc
                cst[c0:c1, 1] = (w - wq).norm(dim=1) + self.G_REF * w.norm(dim=1)
                cst[c0:c1, 2] = wq.norm(dim=1)
                self.q[c0:c1] = q.to(torch.int8)
            up = lambda c: torch.where(c.float().double() < c, torch.nextafter(c.float(), torch.full_like(c.float(), float("inf"))), c.float())
            c32 = up(cst)
            self.q4 = self.s4 = self.cst4 = None
            if two_stage:
                self.q4 = torch.zeros(ncp, K // 2, dtype=torch.uint8, device=device)
                self.s4 = torch.zeros(ncp, K // 16, dtype=torch.float16, device=device)
                cst4 = torch.zeros(ncp, 4, dtype=torch.float64, device=device)
                shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int64, device=device)
                for c0 in range(0, nc, 8192):
                    c1 = min(nc, c0 + 8192)
                    w = W[ids[c0:c1]].float()
                    n = c1 - c0
                    wb = w.view(n, K // 16, 16)
                    sc = (wb.abs().amax(2) / 7).half()                          # FP16, then up to 8 significant bits
                    bits = sc.view(torch.int16).to(torch.int32)
                    bits = torch.where((bits & 7) != 0, (bits | 7) + 1, bits)  # round the magnitude up (positive)
                    sc = bits.to(torch.int16).view(torch.float16)
                    scf = sc.float()
                    q = torch.where(scf[..., None] > 0, torch.round(wb / scf[..., None].clamp(min=1e-30)),
                                    torch.zeros_like(wb)).clamp(-8, 7)
                    w4 = (q.half() * sc[..., None]).double().view(n, K)        # the FP16 products the kernel forms
                    cst4[c0:c1, 0] = 1.0
                    cst4[c0:c1, 1] = (w.double() - w4).norm(dim=1) + self.G_REF * w.double().norm(dim=1)
                    cst4[c0:c1, 2] = w4.norm(dim=1)
                    self.s4[c0:c1] = sc
                    nib = (q.to(torch.int64) + 8).view(n, K // 256, 4, 8, 8)    # [chunk][lane][word][element]
                    word = (nib << shifts).sum(-1).to(torch.int32)               # [n][chunk][lane][word]
                    self.q4[c0:c1] = word.contiguous().view(torch.uint8).view(n, K // 2)
                self.cst4 = up(cst4).contiguous()
        self.cst = c32.contiguous()
        self.w = pw
        self.x16 = torch.zeros(16, K, dtype=torch.float16, device=device)
        self.nrm = torch.zeros(64, dtype=torch.float32, device=device)
        self.ub = torch.zeros(16, ncp, dtype=torch.float16, device=device)
        self.list = torch.zeros(ncp, dtype=torch.int32, device=device)
        self.state = torch.zeros(lib().frt_hy_cert_state_ints(), dtype=torch.int32, device=device)
        self.state[:32] = 0x007FFFFF
        self.ub2 = torch.zeros(16, ncp, dtype=torch.float16, device=device) if two_stage else None
        self.list2 = torch.zeros(ncp, dtype=torch.int32, device=device) if two_stage else None
        self.am = torch.zeros(16, dtype=torch.int64, device=device)
        if not exact_blocks:
            exact_blocks = 2 * torch.cuda.get_device_properties(device).multi_processor_count
        self.args = CertHeadArgs(self.q.data_ptr(), self.cst.data_ptr(), pw.data.data_ptr(), float(pw.seg_scale[0]),
                                 K, nc, ncp, n_text, extra_id, self.x16.data_ptr(), self.nrm.data_ptr(),
                                 self.ub.data_ptr(), self.list.data_ptr(), self.state.data_ptr(), exact_blocks,
                                 *(t.data_ptr() if t is not None else None
                                   for t in (self.q4, self.s4, self.cst4, self.ub2, self.list2)))

    @property
    def last_count(self) -> int:
        """Candidates of the last call (device read)."""
        return int(self.state[35])

    @property
    def last_count_a(self) -> int:
        """Two-stage: rows the int4 stage kept in the last call (device read)."""
        return int(self.state[37])

    def __call__(self, x: torch.Tensor, R: int, am: torch.Tensor | None = None, stream=None) -> torch.Tensor:
        out = self.am if am is None else am
        if not self.args.q and self.entry == CertHead.entry:
            raise RuntimeError("CertHead: the row-major copy this entry reads was released (hybrid_sm100.cert_head_tma)")
        call(self.entry, ctypes.addressof(self.args), x.data_ptr(), x.stride(0), R, out.data_ptr(),
             stream_handle(stream), CERT_PDL)
        return out[:R]
