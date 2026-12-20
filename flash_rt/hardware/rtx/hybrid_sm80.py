"""SM 8.0 (A100 / A800) build of the hybrid decoder kernel library.

The kernels are the ``csrc/hybrid_sm120`` sources (C ABI in ``csrc/hybrid_sm120/hybrid_sm120.h``) plus the SM80-only
sources in ``csrc/hybrid_sm80``, compiled for ``sm_80`` into ``libflashrt_hybrid_sm80.so`` (CMake target
``flashrt_hybrid_sm80``: ``-DGPU_ARCH=80 -DFLASHRT_ENABLE_HYBRID_SM80=ON``).

What SM 8.0 lacks decides the paths:

* no FP8 / FP4 tensor-core formats and no FP8 / FP4 conversions: activations stay BF16 everywhere. A weight is read
  exactly as the checkpoint stores it: up to 16 rows by the rows GEMM (dequantized in registers), longer rows through
  its exact BF16 image on the BF16 tensor cores (``LinearOptions.fp8_long = "w8a16"``, ``nvfp4_long = "w4a16"``;
  :class:`Linear` runs them on the SM80 GEMM, ``csrc/hybrid_sm80/gemm_bf16.cu``).
  The entries that quantize activations are refused here by name (their kernels are built as traps), the two
  that quantize on request when asked to;
* no programmatic dependent launch: every kernel is launched plainly (``hy.PDL = 0``).

The ctypes layer is shared: :func:`bind` loads this build into :mod:`flash_rt.hardware.blackwell.hybrid_sm120`, whose
``Linear`` / scratch classes and ``call`` then run on it. Bind before constructing anything that calls the library.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

LIB_NAME = "libflashrt_hybrid_sm80.so"
# long rows on the SM80 GEMM (csrc/hybrid_sm80/gemm_bf16.cu); 0: cuBLASLt on the same BF16 images
GEMM = int(os.environ.get("FRT_SM80_GEMM", "1"))
# its block tile, 10 * mw + nw (64 mw rows x 32 nw columns); 0: by shape
GEMM_TILE = int(os.environ.get("FRT_SM80_GEMM_TILE", "0"))
# prefill attention on the SM80 kernel (csrc/hybrid_sm80/attn_prefill.cu: 32 query rows per block); 0: the library's
ATTN = int(os.environ.get("FRT_SM80_ATTN", "1"))
# operands of the long rows: "s8" (INT8 x INT8 on the INT8 tensor cores, twice the rate: weights per output row,
# activations per row in two groups -- the 32 channels of largest magnitude of the call, and the rest) or "bf16" (the
# exact image x BF16 activations). One mode per process: set_long_rows before the weights are prepared.
LONG_MODES = ("s8", "bf16")
LONG = os.environ.get("FRT_SM80_LONG", "s8")
if LONG not in LONG_MODES:
    raise ValueError(f"FRT_SM80_LONG={LONG!r}: one of {LONG_MODES}")
_LONG_USED = False   # a weight was prepared in the current mode


def set_long_rows(mode: str | None):
    """The operands of the long rows from here on ("s8" or "bf16"; None keeps the current mode). The mode is the
    process's: weights are prepared for it when a model loads, so it cannot change after that."""
    global LONG
    if mode is None or mode == LONG:
        return
    if mode not in LONG_MODES:
        raise ValueError(f"long rows: {mode!r} is not one of {LONG_MODES}")
    if _LONG_USED:
        raise RuntimeError(f"long rows: weights of this process were prepared for {LONG!r}")
    LONG = mode

def long_mode() -> str:
    """The long-row mode of this process."""
    return LONG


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


BACKEND = "sm80"


def bind(device=None):
    """Check the device, load the sm_80 build into the shared ctypes layer and return that module.

    The ctypes layer (its library handle, the PDL switch) is one per process, so a process runs one architecture:
    with the SM 12.0 library already bound this raises and changes nothing (hy.load refuses the other backend), and
    after it an SM 12.0 model is refused the same way (hy.claim)."""
    require_device(device)
    path = library_path()
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Build it with -DGPU_ARCH=80 -DFLASHRT_ENABLE_HYBRID_SM80=ON (CMake target "
            f"flashrt_hybrid_sm80), or name it in FLASHRT_HYBRID_SM80_LIB.")
    if hy._LIB is None or hy.bound_backend() != BACKEND or getattr(hy._LIB, "_name", None) != path:
        hy.load(path, backend=BACKEND)     # (raises when another backend's library is bound: before any change here)
    if not getattr(hy._LIB, "_sm80_bound", False):
        for name in QUANT_ENTRIES:
            setattr(hy._LIB, name, _refused(name))
        for name, arg in QUANT_OPTIONAL:
            setattr(hy._LIB, name, _refused_with_operand(name, getattr(hy._LIB, name), arg))
        _bind_sm80(hy._LIB)
        hy._LIB._sm80_bound = True
    hy.PDL = 0
    return hy


def _bind_sm80(lib):
    """Signatures of the SM80-only entries (csrc/hybrid_sm80/hybrid_sm80.h)."""
    P, I = ctypes.c_void_p, ctypes.c_int
    lib.frt_hy_gemm_bf16.argtypes = [P, P]
    lib.frt_hy_gemm_bf16.restype = I
    lib.frt_hy_gemm_plan.argtypes = [I, I, I, I, I, P]
    lib.frt_hy_gemm_plan.restype = I
    lib.frt_hy_gemm_s8.argtypes = [P, P]
    lib.frt_hy_gemm_s8.restype = I
    lib.frt_hy_s8_select.argtypes = [P, I, I, I, P, P, P, P]
    lib.frt_hy_s8_select.restype = I
    lib.frt_hy_s8_quant.argtypes = [P, I, I, I, P, P, P, I, P, P, P, P]
    lib.frt_hy_s8_quant.restype = I
    lib.frt_hy_s8_outlier_weights.argtypes = [P, I, P, P, P, P, P]
    lib.frt_hy_s8_outlier_weights.restype = I
    lib.frt_hy_s8_outlier_weights_packed.argtypes = [P, P, I, I, P, P, P, P, P]
    lib.frt_hy_s8_outlier_weights_packed.restype = I
    lib.frt_hy_attn_prefill_sm80.argtypes = [P, I, P, P, P, I, P, P, P, I, I, I, I, I, I, ctypes.c_float, P, I]
    lib.frt_hy_attn_prefill_sm80.restype = I


class GemmBf16Args(ctypes.Structure):
    _fields_ = [("w", ctypes.c_void_p), ("x", ctypes.c_void_p), ("ldx", ctypes.c_int), ("M", ctypes.c_int),
                ("N", ctypes.c_int), ("K", ctypes.c_int), ("y", ctypes.c_void_p), ("ldy", ctypes.c_int),
                ("scale", ctypes.c_void_p), ("epilogue", ctypes.c_int), ("tile", ctypes.c_int),
                ("bias", ctypes.c_void_p)]


def gemm_bf16(w: torch.Tensor, x: torch.Tensor, y: torch.Tensor, M: int, N: int, K: int, scale=None,
              epilogue: int = hy.EPI_BF16, tile: int = 0, stream=None, bias=None):
    """y[:M, :N] = epilogue(x[:M, :K] . w[N, K]^T) on the SM80 GEMM: w a BF16 image (flat or [N, K]), scale FP32 [N]
    or None, one FP32 accumulator per output. bias (BF16 [N]): a linear layer, acc + bias."""
    a = GemmBf16Args(w.data_ptr(), x.data_ptr(), x.stride(0), M, N, K, y.data_ptr(), y.stride(0),
                     scale.data_ptr() if scale is not None else None, epilogue, tile or GEMM_TILE,
                     bias.data_ptr() if bias is not None else None)
    rc = hy.lib().frt_hy_gemm_bf16(ctypes.byref(a), hy.stream_handle(stream))
    if rc:
        raise RuntimeError(f"frt_hy_gemm_bf16 failed ({rc})")


class GemmS8Args(ctypes.Structure):
    _fields_ = [("wq", ctypes.c_void_p), ("ws", ctypes.c_void_p), ("xq", ctypes.c_void_p), ("xs", ctypes.c_void_p),
                ("ldx", ctypes.c_int), ("M", ctypes.c_int), ("N", ctypes.c_int), ("K", ctypes.c_int),
                ("wo", ctypes.c_void_p), ("wos", ctypes.c_void_p), ("xo", ctypes.c_void_p), ("xos", ctypes.c_void_p),
                ("y", ctypes.c_void_p), ("ldy", ctypes.c_int), ("epilogue", ctypes.c_int), ("tile", ctypes.c_int)]


S8_GROUP = 32   # channels of the second activation group of the INT8 long rows


class S8Scratch:
    """Buffers of the INT8 long-row operands of one call (the activations of up to max_rows x max_k, the second
    group's weights of up to max_n output rows); one per device, calls run in stream order."""

    def __init__(self, max_rows: int, max_k: int, max_n: int, device="cuda"):
        z = lambda n, dt: torch.zeros(n, dtype=dt, device=device)
        self.xq = z(max_rows * max_k, torch.uint8)
        self.xs, self.xos = z(max_rows, torch.float32), z(max_rows, torch.float32)
        self.xo = z(max_rows * S8_GROUP, torch.uint8)
        self.cmax = z(max_k, torch.int32)
        self.idx = z(S8_GROUP, torch.int32)
        self.flag = z(max_k, torch.uint8)
        self.wo = z(max_n * S8_GROUP, torch.uint8)
        self.wos = z(max_n, torch.float32)
        self.max_rows, self.max_k, self.max_n = max_rows, max_k, max_n


_S8: dict = {}


def s8_scratch(R: int, K: int, N: int, device) -> S8Scratch:
    key = str(device)
    d = _S8.get(key)
    if d is None or R > d.max_rows or K > d.max_k or N > d.max_n:
        d = _S8[key] = S8Scratch(max(R, 1024, d.max_rows if d else 0), max(K, 32768, d.max_k if d else 0),
                                 max(N, 32768, d.max_n if d else 0), device)
    return d


def s8_image(pw: "hy.PackedWeight"):
    """The INT8 long-row operands of a weight, made once from its exact BF16 image: codes [N][K] with one scale per
    output row (max |w| / 127, times the weight's own segment / row scale -> s8_ws) and what the second group's
    weights are read from, in K-major order: the weight's own codes (NVFP4 [K / 2][N] with the block scales
    [K / 16][N]; FP8 [K][N]), or the image [K][N] of a BF16 weight. The image of a quantized weight is not kept."""
    if getattr(pw, "s8_q", None) is None:
        N, K = pw.N, pw.K
        kept = getattr(pw, "bf16", None)
        img = (pw.data.view(torch.bfloat16) if pw.fmt == hy.BF16 else kept if kept is not None
               else bf16_image_of(pw)).view(N, K)
        q = torch.empty(N, K, dtype=torch.int8, device=img.device)
        ws = torch.empty(N, dtype=torch.float32, device=img.device)
        for r0 in range(0, N, 2048):   # row chunks: bounded FP32 temporaries
            w = img[r0:r0 + 2048].float()
            mx = w.abs().amax(1)
            c127 = torch.full_like(mx, 127.0)   # tensor / tensor: IEEE division, as the kernels divide
            inv = torch.where(mx > 0, c127 / mx, torch.zeros_like(mx))
            q[r0:r0 + 2048] = torch.round(w * inv[:, None]).clamp(-127, 127).to(torch.int8)
            ws[r0:r0 + 2048] = mx / c127
        pw.s8_q = q.view(-1)
        pw.s8_ws = (ws * scale_vector(pw)).contiguous()
        pw.s8_st = None
        if pw.fmt == hy.NVFP4:
            pw.s8_wt = pw.data.view(N, K // 2).t().contiguous()
            pw.s8_st = hy.from_blocked(pw.sf, N, K // 16).t().contiguous()
        elif pw.fmt == hy.FP8:
            pw.s8_wt = pw.data.view(N, K).t().contiguous()
        else:
            pw.s8_wt = img.t().contiguous()
    return pw


def s8_operands(x: torch.Tensor, R: int, K: int, d: S8Scratch, stream=None):
    """The INT8 activations of rows x[:R, :K] into the scratch: the 32 channels of largest magnitude selected, both
    groups quantized per row."""
    s = hy.stream_handle(stream)
    lib = hy.lib()
    rc = lib.frt_hy_s8_select(x.data_ptr(), x.stride(0), R, K, d.cmax.data_ptr(), d.idx.data_ptr(), d.flag.data_ptr(),
                              s)
    rc = rc or lib.frt_hy_s8_quant(x.data_ptr(), x.stride(0), R, K, d.flag.data_ptr(), d.idx.data_ptr(),
                                   d.xq.data_ptr(), K, d.xs.data_ptr(), d.xo.data_ptr(), d.xos.data_ptr(), s)
    if rc:
        raise RuntimeError(f"frt_hy_s8_select / frt_hy_s8_quant failed ({rc})")


def gemm_s8(pw: "hy.PackedWeight", d: S8Scratch, y: torch.Tensor, R: int, epilogue: int = hy.EPI_BF16,
            tile: int = 0, stream=None):
    """y[:R, :N] = epilogue of the INT8 product of the operands in the scratch (s8_operands) with pw's INT8 image
    and, for the second group, the weights of the selected channels."""
    s = hy.stream_handle(stream)
    lib = hy.lib()
    rc = lib.frt_hy_s8_outlier_weights_packed(pw.s8_wt.data_ptr(), pw.s8_st.data_ptr() if pw.s8_st is not None else None,
                                              pw.fmt, pw.N, d.idx.data_ptr(), scale_vector(pw).data_ptr(),
                                              d.wo.data_ptr(), d.wos.data_ptr(), s)
    if rc:
        raise RuntimeError(f"frt_hy_s8_outlier_weights_packed failed ({rc})")
    a = GemmS8Args(pw.s8_q.data_ptr(), pw.s8_ws.data_ptr(), d.xq.data_ptr(), d.xs.data_ptr(), pw.K, R, pw.N, pw.K,
                   d.wo.data_ptr(), d.wos.data_ptr(), d.xo.data_ptr(), d.xos.data_ptr(), y.data_ptr(), y.stride(0),
                   epilogue, tile or GEMM_TILE)
    rc = lib.frt_hy_gemm_s8(ctypes.byref(a), s)
    if rc:
        raise RuntimeError(f"frt_hy_gemm_s8 failed ({rc})")


def scale_vector(pw: "hy.PackedWeight") -> torch.Tensor:
    """FP32 [N]: the multiplier of the FP32 accumulator per output row of a packed weight (its segment scales, or its
    per-row scales), made once."""
    v = getattr(pw, "scale_vec", None)
    if v is None:
        if pw.row_scale is not None:
            v = pw.row_scale.float().contiguous()
        else:
            v = torch.empty(pw.N, dtype=torch.float32, device=pw.data.device)
            start = 0
            for end, sc in pw.segments:
                v[start:end] = float(sc)
                start = end
        pw.scale_vec = v
    return v


class Linear(hy.Linear):
    """hy.Linear with its long rows on the SM80 GEMM: one call per packed weight over the exact BF16 image, the
    segment / per-row scales applied to the FP32 accumulator and the result rounded as the rows GEMM rounds it
    (FRT_HY_EPI_BF16 once; FRT_HY_EPI_ADD y = bf16(y + bf16(acc * scale))): long rows and rows of 16 or fewer differ by
    FP32 summation order only. Calls the kernel does not take (FP32 output, K not a multiple of 64, dense rows) stay
    on cuBLASLt."""

    def _long(self, pw, x, y, R, epi, s, **kw):
        if (not GEMM or kw.get("quantized") or kw.get("acc_only") or x is None or epi == hy.EPI_F32
                or pw.dense_rows is not None or pw.K % 64 or pw.N % 8 or x.data_ptr() % 16 or x.stride(0) % 8
                or y.data_ptr() % 16 or y.stride(0) % 8):
            return super()._long(pw, x, y, R, epi, s, **kw)
        d = self.scratch
        if d is not None and (R > d.max_rows or pw.K > d.max_k):
            raise ValueError(f"long-row path: {R} rows x K {pw.K} exceeds the scratch")
        if LONG == "s8" and pw.K % 128 == 0:   # INT8 tensor cores, two activation groups
            q = s8_scratch(R, pw.K, pw.N, x.device)
            s8_operands(x, R, pw.K, q, s)
            gemm_s8(s8_image(pw), q, y, R, epi, stream=s)
            return
        w = pw.data if pw.fmt == hy.BF16 else bf16_image(pw).bf16
        gemm_bf16(w, x, y, R, pw.N, pw.K, scale_vector(pw), epi, stream=s)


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


def bf16_image_of(pw: "hy.PackedWeight") -> torch.Tensor:
    """The exact BF16 image of a quantized weight, flat [N * K] (not stored on the weight)."""
    if pw.fmt == hy.FP8:
        return pw.data.view(torch.float8_e4m3fn).to(torch.bfloat16)
    if pw.fmt == hy.NVFP4:
        return hy.nvfp4_bf16(pw)
    raise ValueError("bf16_image_of: a quantized weight")


def bf16_image(pw: "hy.PackedWeight"):
    """Make the exact BF16 image the long-row path multiplies (it makes it on first use otherwise)."""
    if getattr(pw, "bf16", None) is None and pw.fmt != hy.BF16:
        pw.bf16 = bf16_image_of(pw)
    return pw


def prepare_long(lin: "hy.Linear"):
    """What the long-row path of every weight of a Linear multiplies, made at load: the INT8 operands in the s8 mode
    (the weights it takes), the exact BF16 image otherwise."""
    global _LONG_USED
    _LONG_USED = True
    for g in lin.parts:
        scale_vector(g.w)
        if LONG == "s8" and g.w.K % 128 == 0:
            s8_image(g.w)
        else:
            bf16_image(g.w)
    return lin
