"""SM 9.0 (H100 / H200) build of the hybrid decoder kernel library.

``libflashrt_hybrid_sm90.so`` is the ``csrc/hybrid_sm120`` and ``csrc/hybrid_sm80`` sources compiled for ``sm_90a``
plus the SM90-only sources in ``csrc/hybrid_sm90`` (C ABI ``csrc/hybrid_sm90/hybrid_sm90.h``; CMake target
``flashrt_hybrid_sm90``: ``-DGPU_ARCH=90 -DFLASHRT_ENABLE_HYBRID_SM90=ON``).

SM 9.0 against SM 8.0 (:mod:`flash_rt.hardware.rtx.hybrid_sm80`, whose paths and long-row modes this target takes
over): warpgroup MMA (wgmma: 981 TFLOP/s in BF16 and 2027 TOP/s in INT8 on an H100, against 660 / 1344 through
mma.sync), bulk copies between global and shared memory (TMA), programmatic dependent launch, the FP8 tensor-core
format and conversions. No FP4 format and no block-scaled GEMMs: the entries that quantize activations for those
stay refused, as on SM 8.0.

The ctypes layer is shared: :func:`bind` loads this build into :mod:`flash_rt.hardware.blackwell.hybrid_sm120`.
One architecture per process.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.hardware.rtx import hybrid_sm80 as s80

LIB_NAME = "libflashrt_hybrid_sm90.so"
BACKEND = "sm90"
# long rows on the SM90 GEMM (csrc/hybrid_sm90/gemm.cu: wgmma + TMA); 0: the SM80 kernel (mma.sync + cp.async)
GEMM = int(os.environ.get("FRT_SM90_GEMM", "1"))
# its block tile, 1000 * groups + columns (64 * groups rows x columns); 0: by shape
GEMM_TILE = int(os.environ.get("FRT_SM90_GEMM_TILE", "0"))
# operands of the long rows: hybrid_sm80's "s8" and "bf16", and "fp8": an FP8 weight's own codes (E4M3, a scale per
# output row) against activations quantized to E4M3 per row, on the FP8 tensor cores (W8A8 with dynamic per-row
# activation scales: the arithmetic of the official SGLang FP8 path); the weights that are not FP8 (the NVFP4 MLPs of
# the mixed checkpoint) take the "s8" operands. One mode per process.
LONG_MODES = s80.LONG_MODES + ("fp8",)
LONG_DEFAULT = os.environ.get("FRT_SM90_LONG", "fp8")
if LONG_DEFAULT not in LONG_MODES:
    raise ValueError(f"FRT_SM90_LONG={LONG_DEFAULT!r}: one of {LONG_MODES}")
_FP8_LONG = False     # the "fp8" mode is on (underneath it hybrid_sm80 runs "s8" for the other weights)
# rows of 16 or fewer over FP8 weights through the FP16 tensor-core format (csrc/hybrid_sm90/rows_f16.cu: one
# instruction per two codes instead of seven); 0: the library's rows GEMM (the codes dequantized to BF16)
ROWS_F16 = int(os.environ.get("FRT_SM90_ROWS_F16", "1"))
# programmatic dependent launch (SM 9.0 has it): a kernel's static prologue runs under its predecessor's tail
PDL = int(os.environ.get("FRT_SM90_PDL", "1"))
# ... also on the long rows (prefill); 0 (default): there the kernels are launched plainly (measured slower with it)
PDL_LONG = int(os.environ.get("FRT_SM90_PDL_LONG", "0"))


def library_path() -> str:
    """The library this module binds: env FLASHRT_HYBRID_SM90_LIB, else the one in the flash_rt package directory."""
    return os.environ.get("FLASHRT_HYBRID_SM90_LIB") or str(hy.LIB_DIR / LIB_NAME)


def available() -> bool:
    return Path(library_path()).is_file()


def require_device(device=None):
    """Raise unless `device` is an SM 9.0 GPU (H100 / H200): the library is built for sm_90a."""
    cap = torch.cuda.get_device_capability(device)
    if cap != (9, 0):
        raise RuntimeError(f"{LIB_NAME} runs on SM 9.0 (H100 / H200); this device is SM {cap[0]}.{cap[1]}")


_NO_FP4 = "SM 9.0 has no FP4 format and no block-scaled GEMM (activations stay BF16 / INT8 on this target)"


def _refused(name: str):
    def f(*_):
        raise RuntimeError(f"{name}: {_NO_FP4}")
    return f


def _refused_with_operand(name: str, fn, arg: int):
    def f(*a):
        if a[arg]:
            raise RuntimeError(f"{name} with a quantized operand: {_NO_FP4}")
        return fn(*a)
    return f


def bind(device=None):
    """Check the device, load the sm_90a build into the shared ctypes layer and return that module. One architecture
    per process: with another backend's library bound this raises and changes nothing (hy.load refuses it)."""
    require_device(device)
    path = library_path()
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Build it with -DGPU_ARCH=90 -DFLASHRT_ENABLE_HYBRID_SM90=ON (CMake target "
            f"flashrt_hybrid_sm90) or csrc/hybrid_sm90/build.sh, or name it in FLASHRT_HYBRID_SM90_LIB.")
    if hy._LIB is None or hy.bound_backend() != BACKEND or getattr(hy._LIB, "_name", None) != path:
        hy.load(path, backend=BACKEND)     # (raises when another backend's library is bound: before any change here)
    if not getattr(hy._LIB, "_sm90_bound", False):
        for name in s80.QUANT_ENTRIES:       # the operands of the block-scaled GEMMs: no consumer here
            setattr(hy._LIB, name, _refused(name))
        for name, arg in s80.QUANT_OPTIONAL:
            setattr(hy._LIB, name, _refused_with_operand(name, getattr(hy._LIB, name), arg))
        s80._bind_sm80(hy._LIB)
        _bind_sm90(hy._LIB)
        hy._LIB._sm90_bound = True
    hy.PDL = PDL
    return hy


def _bind_sm90(lib):
    """Signatures of the SM90-only entries (csrc/hybrid_sm90/hybrid_sm90.h)."""
    P, I = ctypes.c_void_p, ctypes.c_int
    for name in ("frt_hy_gemm90_bf16", "frt_hy_gemm90_s8", "frt_hy_gemm90_e4m3"):
        getattr(lib, name).argtypes = [P, P]
        getattr(lib, name).restype = I
    lib.frt_hy_gemm90_plan.argtypes = [I, I, I, I, P]
    lib.frt_hy_gemm90_plan.restype = I
    lib.frt_hy_e4m3_quant_rows.argtypes = [P, I, I, I, P, I, P, P]
    lib.frt_hy_e4m3_quant_rows.restype = I
    lib.frt_hy_rows_f16.argtypes = [P, P]
    lib.frt_hy_rows_f16.restype = I
    lib.frt_hy_rows_f16_norm.argtypes = [P, P, ctypes.c_float, ctypes.c_float, P]
    lib.frt_hy_rows_f16_norm.restype = I
    lib.frt_hy_rows_f16_gu.argtypes = [P, P, P, I, I, I, I, P, P, I, P, I]
    lib.frt_hy_rows_f16_gu.restype = I
    lib.frt_hy_rows_f16_gu_norm.argtypes = [P, P, P, I, I, I, I, P, P, I, P, ctypes.c_float, ctypes.c_float, P, I]
    lib.frt_hy_rows_f16_gu_norm.restype = I


def long_mode() -> str:
    """The long-row mode of this process: "s8", "bf16" or "fp8"."""
    return "fp8" if _FP8_LONG else s80.LONG


def set_long_rows(mode: str | None):
    """The operands of the long rows from here on: "fp8" (default; env FRT_SM90_LONG), "s8" or "bf16". None: the
    default, unless a mode was set before. The mode is the process's: it cannot change after weights were
    prepared."""
    global _FP8_LONG
    if mode is None:
        if s80._LONG_USED or _FP8_LONG:
            return
        mode = LONG_DEFAULT
    if mode == long_mode() and (mode != "s8" or s80._LONG_USED):
        return
    if mode not in LONG_MODES:
        raise ValueError(f"long rows: {mode!r} is not one of {LONG_MODES}")
    if s80._LONG_USED:
        raise RuntimeError(f"long rows: weights of this process were prepared for {long_mode()!r}")
    s80.set_long_rows("s8" if mode == "fp8" else mode)
    _FP8_LONG = mode == "fp8"


def fp8_rows_ok(pw: "hy.PackedWeight") -> bool:
    """The FP8 long-row GEMM takes this weight: E4M3 codes row by row, K a multiple of 128."""
    return pw.fmt == hy.FP8 and pw.K % 128 == 0 and pw.dense_rows is None


def prepare_long(lin: "hy.Linear"):
    """What the long-row path of every weight of a Linear multiplies, made at load (hybrid_sm80.prepare_long); in
    the "fp8" mode an FP8 weight needs nothing but its row scales -- its codes are the operand -- and the others
    get their "s8" operands."""
    if not _FP8_LONG:
        return s80.prepare_long(lin)
    s80._LONG_USED = True
    for g in lin.parts:
        s80.scale_vector(g.w)
        if fp8_rows_ok(g.w):
            continue
        if g.w.K % 128 == 0:
            s80.s8_image(g.w)
        else:
            s80.bf16_image(g.w)
    return lin


def gemm_e4m3(pw: "hy.PackedWeight", x: torch.Tensor, d: "s80.S8Scratch", y: torch.Tensor, R: int,
              epilogue: int = hy.EPI_BF16, tile: int = 0, stream=None):
    """y[:R, :N] = epilogue of x[:R] quantized to E4M3 per row (into the scratch) times pw's E4M3 codes, on the FP8
    tensor cores; the row scales of both sides multiply the FP32 accumulator."""
    s = hy.stream_handle(stream)
    lib = hy.lib()
    rc = lib.frt_hy_e4m3_quant_rows(x.data_ptr(), x.stride(0), R, pw.K, d.xq.data_ptr(), pw.K, d.xs.data_ptr(), s)
    if rc:
        raise RuntimeError(f"frt_hy_e4m3_quant_rows failed ({rc})")
    a = s80.GemmS8Args(pw.data.data_ptr(), s80.scale_vector(pw).data_ptr(), d.xq.data_ptr(), d.xs.data_ptr(), pw.K, R,
                       pw.N, pw.K, None, None, None, None, y.data_ptr(), y.stride(0), epilogue, tile or GEMM_TILE)
    rc = lib.frt_hy_gemm90_e4m3(ctypes.byref(a), s)
    if rc:
        raise RuntimeError(f"frt_hy_gemm90_e4m3 failed ({rc})")


def gemm_bf16(w: torch.Tensor, x: torch.Tensor, y: torch.Tensor, M: int, N: int, K: int, scale=None,
              epilogue: int = hy.EPI_BF16, tile: int = 0, stream=None, bias=None):
    """hybrid_sm80.gemm_bf16 on the SM90 GEMM (the same values bit for bit); a call that kernel does not take
    (alignment) runs the SM80 one."""
    if GEMM:
        a = s80.GemmBf16Args(w.data_ptr(), x.data_ptr(), x.stride(0), M, N, K, y.data_ptr(), y.stride(0),
                             scale.data_ptr() if scale is not None else None, epilogue, tile or GEMM_TILE,
                             bias.data_ptr() if bias is not None else None)
        rc = hy.lib().frt_hy_gemm90_bf16(ctypes.byref(a), hy.stream_handle(stream))
        if rc == 0:
            return
        if rc != 1:
            raise RuntimeError(f"frt_hy_gemm90_bf16 failed ({rc})")
    s80.gemm_bf16(w, x, y, M, N, K, scale, epilogue, stream=stream, bias=bias)


def gemm_s8(pw: "hy.PackedWeight", d: "s80.S8Scratch", y: torch.Tensor, R: int, epilogue: int = hy.EPI_BF16,
            tile: int = 0, stream=None):
    """hybrid_sm80.gemm_s8 on the SM90 GEMM (the same values bit for bit)."""
    if not GEMM:
        return s80.gemm_s8(pw, d, y, R, epilogue, stream=stream)
    s = hy.stream_handle(stream)
    lib = hy.lib()
    rc = lib.frt_hy_s8_outlier_weights_packed(pw.s8_wt.data_ptr(), pw.s8_st.data_ptr() if pw.s8_st is not None else None,
                                              pw.fmt, pw.N, d.idx.data_ptr(), s80.scale_vector(pw).data_ptr(),
                                              d.wo.data_ptr(), d.wos.data_ptr(), s)
    if rc:
        raise RuntimeError(f"frt_hy_s8_outlier_weights_packed failed ({rc})")
    a = s80.GemmS8Args(pw.s8_q.data_ptr(), pw.s8_ws.data_ptr(), d.xq.data_ptr(), d.xs.data_ptr(), pw.K, R, pw.N, pw.K,
                       d.wo.data_ptr(), d.wos.data_ptr(), d.xo.data_ptr(), d.xos.data_ptr(), y.data_ptr(), y.stride(0),
                       epilogue, tile or GEMM_TILE)
    rc = lib.frt_hy_gemm90_s8(ctypes.byref(a), s)
    if rc == 1:
        a.tile = 0
        rc = lib.frt_hy_gemm_s8(ctypes.byref(a), s)
    if rc:
        raise RuntimeError(f"frt_hy_gemm90_s8 failed ({rc})")


class RowsGemm(hy.RowsGemm):
    """hy.RowsGemm of an FP8 weight through the FP16 tensor-core format (frt_hy_rows_f16, frt_hy_rows_f16_norm): the
    library kernels with the codes converted to FP16 in one instruction per two. The activations are converted to
    FP16 as well: exact for magnitudes in [2^-17, 65504] (then the outputs are the library kernels' bit for bit),
    rounded below, saturated above."""

    def call_norm(self, x: int, ldx: int, y: int, ldy: int, R: int, norm, epilogue=hy.EPI_BF16, stream=None, pdl=1):
        a = self._args(x, ldx, y, ldy, R, epilogue, pdl)
        nw, eps, offset = norm
        rc = hy.lib().frt_hy_rows_f16_norm(ctypes.byref(a), nw.data_ptr(), ctypes.c_float(eps),
                                           ctypes.c_float(offset), hy.stream_handle(stream))
        if rc:
            raise RuntimeError(f"frt_hy_rows_f16_norm failed ({rc})")

    def __call__(self, x: int, ldx: int, y: int, ldy: int, R: int, epilogue=hy.EPI_BF16, stream=None, pdl=1):
        a = self._args(x, ldx, y, ldy, R, epilogue, pdl)
        w = self.w
        a.kb = hy.KB if self.opt.kb is None else self.opt.kb
        ws, cnt = hy.rows_workspace(w.data.device)
        a.ws, a.ws_floats, a.cnt = ws.data_ptr(), ws.numel(), cnt.data_ptr()
        nx = self.next
        if nx is not None and hy.PREFETCH_MB > 0:
            nd = min(nx.data.numel() * nx.data.element_size(), int(hy.PREFETCH_MB * (1 << 20)))
            a.pf, a.pf_bytes = nx.data.data_ptr(), nd
            if nx.sf is not None:
                a.pf2, a.pf2_bytes = nx.sf.data_ptr(), min(nx.sf.numel(), nd // 8 + 4096)
        rc = hy.lib().frt_hy_rows_f16(ctypes.byref(a), hy.stream_handle(stream))
        if rc:
            raise RuntimeError(f"frt_hy_rows_f16 failed ({rc})")


class Linear(s80.Linear):
    """hybrid_sm80.Linear with its long rows on the SM90 GEMM: the same operands, modes ("s8" / "bf16",
    hybrid_sm80.set_long_rows) and values; and the "fp8" mode (set_long_rows here). Rows of 16 or fewer over an FP8
    weight go through the FP16 tensor-core format (RowsGemm above; ROWS_F16)."""

    def __init__(self, packed: list, max_rows: int = 16, scratch=None, device="cuda", opt=None):
        super().__init__(packed, max_rows, scratch, device=device, opt=opt)
        if ROWS_F16:
            self.parts = [RowsGemm(g.w, g.opt) if g.w.fmt == hy.FP8 else g for g in self.parts]

    def _gu_f16(self, R: int) -> bool:
        """The FP16 gate | up kernel takes this call: one FP8 weight [gate | up] with row scales, R <= 8."""
        if not (ROWS_F16 and self.opt.rows_gu) or len(self.parts) != 1 or R > 8:
            return False
        pw = self.parts[0].w
        return (pw.fmt == hy.FP8 and pw.row_scale is not None and pw.dense_rows is None and pw.N % 16 == 0
                and pw.K % 128 == 0 and pw.K >= 1024)

    def rows_gu_ok(self, R: int) -> bool:
        return self._gu_f16(R) or super().rows_gu_ok(R)

    def rows_gu(self, x: torch.Tensor, R: int, pqs, act: torch.Tensor, stream=None, norm=None):
        """hy.Linear.rows_gu; an FP8 gate | up weight runs frt_hy_rows_f16_gu / frt_hy_rows_f16_gu_norm (norm: R <= 4,
        K <= 5120 -- else the norm kernel first)."""
        if not self._gu_f16(R):
            return super().rows_gu(x, R, pqs, act, stream, norm)
        pw = self.parts[0].w
        st = hy.stream_handle(stream)
        lib = hy.lib()
        I, rs = pw.N // 2, s80.scale_vector(pw)
        pq = pqs.data_ptr() if pqs is not None else None
        pdl = 1 if hy.PDL else 0
        if norm is not None:
            nw, eps, offset = norm
            rc = lib.frt_hy_rows_f16_gu_norm(pw.data.data_ptr(), rs.data_ptr(), x.data_ptr(), x.stride(0), R, I, pw.K,
                                             pq, act.data_ptr(), act.stride(0), nw.data_ptr(), ctypes.c_float(eps),
                                             ctypes.c_float(offset), st, pdl)
        else:
            rc = lib.frt_hy_rows_f16_gu(pw.data.data_ptr(), rs.data_ptr(), x.data_ptr(), x.stride(0), R, I, pw.K, pq,
                                        act.data_ptr(), act.stride(0), st, pdl)
        if rc:
            raise RuntimeError(f"frt_hy_rows_f16_gu failed ({rc})")

    def _long(self, pw, x, y, R, epi, s, **kw):
        if (not s80.GEMM or kw.get("quantized") or kw.get("acc_only") or x is None or epi == hy.EPI_F32
                or pw.dense_rows is not None or pw.K % 64 or pw.N % 8 or x.data_ptr() % 16 or x.stride(0) % 8
                or y.data_ptr() % 16 or y.stride(0) % 8):
            return super()._long(pw, x, y, R, epi, s, **kw)
        d = self.scratch
        if d is not None and (R > d.max_rows or pw.K > d.max_k):
            raise ValueError(f"long-row path: {R} rows x K {pw.K} exceeds the scratch")
        if _FP8_LONG and fp8_rows_ok(pw) and pw.data.data_ptr() % 16 == 0:
            gemm_e4m3(pw, x, s80.s8_scratch(R, pw.K, pw.N, x.device), y, R, epi, stream=s)
            return
        if s80.LONG == "s8" and pw.K % 128 == 0:
            q = s80.s8_scratch(R, pw.K, pw.N, x.device)
            s80.s8_operands(x, R, pw.K, q, s)
            gemm_s8(s80.s8_image(pw), q, y, R, epi, stream=s)
            return
        w = pw.data if pw.fmt == hy.BF16 else s80.bf16_image(pw).bf16
        gemm_bf16(w, x, y, R, pw.N, pw.K, s80.scale_vector(pw), epi, stream=s)
