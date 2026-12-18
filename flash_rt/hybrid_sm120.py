"""ctypes binding of libflashrt_hybrid_sm120 (C ABI in csrc/hybrid_sm120/hybrid_sm120.h).

Every entry takes device pointers (ints) and a CUDA stream handle; nothing here allocates on the device except
the weight repacking helpers, which return new tensors.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

NVFP4, FP8, BF16 = 0, 1, 2
EPI_BF16, EPI_F32, EPI_ADD = 0, 1, 2
COMMIT, PEEK, FOLD = 0, 1, 2
UNIT_K = {NVFP4: 64, FP8: 32, BF16: 16}

_LIB = None
PDL = int(os.environ.get("FRT_HY_PDL", "1"))   # 0: launch every kernel without programmatic dependent launch
_PDL_LAST = set()


def lib() -> ctypes.CDLL:
    if _LIB is None:
        load(os.environ.get("FLASHRT_HYBRID_SM120_LIB") or str(Path(__file__).with_name("libflashrt_hybrid_sm120.so")))
    return _LIB


def load(path: str) -> ctypes.CDLL:
    """Bind (or re-bind) the library at `path`; later calls use it (variants are compared by re-capturing)."""
    global _LIB
    _LIB = ctypes.CDLL(path)
    _LIB.frt_hy_rows_gemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_repack.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    sig = {
        "frt_hy_unpack": [I, P, P, P, I, I, P],
        "frt_hy_embed": [P, P, P, I, I, I, P, I],
        "frt_hy_rmsnorm": [P, I, P, P, I, I, I, F, F, P, I],
        "frt_hy_silu_mul": [P, I, P, I, I, I, P, I],
        "frt_hy_attn_gate": [P, P, I, P, I, I, I, P, I],
        "frt_hy_attn_prep": [P, I, P, P, P, P, P, P, P, P, P, I, I, I, I, I, F, P, I],
        "frt_hy_gated_norm": [P, P, I, P, P, I, I, F, P, I],
        "frt_hy_argmax": [P, I, I, I, P, P, P, P, I, P, I],
        "frt_hy_gdn_conv": [P, I, P, P, P, P, I, I, P, I, I, I, P, I],
        "frt_hy_gdn_recur": [P, P, I, P, I, I, P, P, P, P, I, P, I, I, I, P, I],
        "frt_hy_attn_rows": [P, P, P, P, P, P, P, I, I, I, I, I, I, F, P, I],
        "frt_hy_attn_ring": [P, P, P, P, P, P, P, I, I, I, I, I, I, I, I, F, P, I],
    }
    sig["frt_hy_quant_rows"] = [I, P, I, I, I, P, P, P, P, I]
    sig["frt_hy_df_conv"] = [P, I, P, I, I, P, P, P, P, P, I, I, I, F, P, I]
    sig["frt_hy_df_qk"] = [P, I, I, I, P, P, P, P, P, P, P, I, I, I, I, I, P, F, P, I]
    sig["frt_hy_df_topk"] = [P, I, I, I, P, P, P, P, P, P, P, P, I, F, P, I]
    _LIB.frt_hy_lp_gemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_lp_gemm.restype = ctypes.c_int
    for name, args in sig.items():
        f = getattr(_LIB, name)
        f.argtypes = args
        f.restype = ctypes.c_int
        if name not in ("frt_hy_unpack",):
            _PDL_LAST.add(name)
    return _LIB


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
                ("units_per_split", ctypes.c_int), ("y", ctypes.c_void_p), ("ldy", ctypes.c_int),
                ("epilogue", ctypes.c_int), ("partial", ctypes.c_void_p), ("counters", ctypes.c_void_p),
                ("seg_end", ctypes.c_int * 4), ("seg_scale", ctypes.c_float * 4), ("pdl", ctypes.c_int),
                ("row_scale", ctypes.c_void_p)]


class LpGemmArgs(ctypes.Structure):
    _fields_ = [("format", ctypes.c_int), ("w", ctypes.c_void_p), ("sf", ctypes.c_void_p), ("xq", ctypes.c_void_p),
                ("xsf", ctypes.c_void_p), ("xgs", ctypes.c_void_p), ("M", ctypes.c_int), ("N", ctypes.c_int),
                ("K", ctypes.c_int), ("y", ctypes.c_void_p), ("ldy", ctypes.c_int), ("epilogue", ctypes.c_int),
                ("seg_end", ctypes.c_int * 4), ("seg_scale", ctypes.c_float * 4), ("row_scale", ctypes.c_void_p),
                ("pdl", ctypes.c_int)]


class PackedWeight:
    """A weight [N, K] in rows-GEMM units, with its per-segment scales (FP32 multipliers of the accumulator)."""

    def __init__(self, fmt, data, sf, N, K, seg_end, seg_scale, row_scale=None):
        self.fmt, self.data, self.sf, self.N, self.K = fmt, data, sf, N, K
        self.seg_end, self.seg_scale = list(seg_end), list(seg_scale)
        self.row_scale = row_scale

    @property
    def nbytes(self) -> int:
        return self.data.numel() + (self.sf.numel() if self.sf is not None else 0)


def repack(fmt: int, w: torch.Tensor, sf: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Checkpoint layout -> units. NVFP4: w [N, K/2] uint8, sf [N, K/16] E4M3; FP8: [N, K]; BF16: [N, K]."""
    N = w.shape[0]
    K = w.shape[1] * (2 if fmt == NVFP4 else 1)
    if N % 16 or K % UNIT_K[fmt]:
        raise ValueError(f"repack: [{N}, {K}] not a multiple of [16, {UNIT_K[fmt]}]")
    w = w.contiguous()
    dst = torch.empty(w.numel() * w.element_size(), dtype=torch.uint8, device=w.device)
    dsf = None
    if fmt == NVFP4:
        sf = sf.contiguous()
        dsf = torch.empty(sf.numel(), dtype=torch.uint8, device=w.device)
    rc = lib().frt_hy_repack(fmt, w.data_ptr(), sf.data_ptr() if sf is not None else None, dst.data_ptr(),
                             dsf.data_ptr() if dsf is not None else None, N, K, stream_handle())
    if rc:
        raise RuntimeError(f"frt_hy_repack failed ({rc})")
    return dst, dsf


def pack_segments(fmt: int, parts: list) -> PackedWeight:
    """Concatenate weights along N (same K, same format) into one packed weight with per-segment scales.
    parts: list of (w, sf or None, scale float)."""
    if len(parts) > 4:
        raise ValueError("at most 4 segments")
    ws = torch.cat([p[0] for p in parts], 0)
    sfs = torch.cat([p[1] for p in parts], 0) if fmt == NVFP4 else None
    data, sf = repack(fmt, ws, sfs)
    ends, scales, n = [], [], 0
    for w, _, s in parts:
        n += w.shape[0]
        ends.append(n)
        scales.append(float(s))
    while len(ends) < 4:
        ends.append(1 << 30)
        scales.append(scales[-1])
    K = ws.shape[1] * (2 if fmt == NVFP4 else 1)
    return PackedWeight(fmt, data, sf, ws.shape[0], K, ends, scales)


def pack_fp8_rows(w: torch.Tensor) -> PackedWeight:
    """BF16 [N, K] -> FP8 E4M3 units with one FP32 scale per output row (max |w| / 448)."""
    wf = w.float()
    scale = (wf.abs().amax(1) / 448.0).clamp(min=1e-12)
    q = (wf / scale[:, None]).to(torch.float8_e4m3fn)
    data, _ = repack(FP8, q.view(torch.uint8))
    N, K = w.shape
    return PackedWeight(FP8, data, None, N, K, [1 << 30] * 4, [1.0] * 4, row_scale=scale.contiguous())


def fp8_two_term(w: torch.Tensor):
    """BF16 [N, K] -> (hi, lo) E4M3 [N, K] and per-row scales: w ~= hi * s_hi + lo * s_lo, error ~ BF16 rounding."""
    wf = w.float()
    s_hi = (wf.abs().amax(1) / 448.0).clamp(min=1e-30)
    hi = (wf / s_hi[:, None]).to(torch.float8_e4m3fn)
    r = wf - hi.float() * s_hi[:, None]
    s_lo = (r.abs().amax(1) / 448.0).clamp(min=1e-30)
    lo = (r / s_lo[:, None]).to(torch.float8_e4m3fn)
    return hi, lo, s_hi, s_lo


class RowsGemm:
    """Rows GEMM call for one packed weight, with its split-K scratch."""

    def __init__(self, w: PackedWeight, max_rows: int, split_k: int | None = None, device="cuda"):
        self.w = w
        uk = UNIT_K[w.fmt]
        units = w.K // uk
        # default: the v2 kernel (block per 16-row tile, K split across its warps); split_k > 0: v1 split-K blocks
        if split_k is None:
            split_k = int(os.environ.get("FRT_HY_ROWS_SPLIT", "0"))
        self.units_per_split = split_k if split_k > 0 else 0
        if self.units_per_split == 0:
            self.splits = 1
            self.partial = None
            self.counters = torch.zeros(1, dtype=torch.int32, device=device)
            return
        self.splits = (units + self.units_per_split - 1) // self.units_per_split
        self.partial = (torch.empty(self.splits * max_rows * w.N, dtype=torch.float32, device=device)
                        if self.splits > 1 else None)
        self.counters = torch.zeros((w.N + 127) // 128, dtype=torch.int32, device=device)

    def __call__(self, x: int, ldx: int, y: int, ldy: int, R: int, epilogue=EPI_BF16, stream=None, pdl=1):
        a = RowsGemmArgs()
        a.format, a.w = self.w.fmt, self.w.data.data_ptr()
        a.sf = self.w.sf.data_ptr() if self.w.sf is not None else None
        a.x, a.ldx, a.N, a.K, a.R = x, ldx, self.w.N, self.w.K, R
        a.units_per_split = self.units_per_split
        a.y, a.ldy, a.epilogue = y, ldy, epilogue
        a.partial = self.partial.data_ptr() if self.partial is not None else None
        a.counters = self.counters.data_ptr()
        for i in range(4):
            a.seg_end[i] = self.w.seg_end[i]
            a.seg_scale[i] = self.w.seg_scale[i]
        a.pdl = pdl if PDL else 0
        a.row_scale = self.w.row_scale.data_ptr() if self.w.row_scale is not None else None
        rc = lib().frt_hy_rows_gemm(ctypes.byref(a), stream_handle(stream))
        if rc:
            raise RuntimeError(f"frt_hy_rows_gemm failed ({rc})")


class DenseScratch:
    """Scratch of long-row products: quantized activations for the tensor-core path (NVFP4 / FP8 weights) and
    unpacked BF16 weights for BF16 weights (or when the low-precision path is turned off)."""

    def __init__(self, elems: int, device="cuda", max_rows: int = 1024, max_k: int = 17408, unpack_elems: int = 0):
        self.buf = torch.empty(max(unpack_elems, 1), dtype=torch.bfloat16, device=device)
        self.zero = torch.zeros((), dtype=torch.bfloat16, device=device)
        self.xq = torch.empty(max_rows * max_k, dtype=torch.uint8, device=device)
        self.xsf = torch.empty(max_rows * max_k // 16, dtype=torch.uint8, device=device)
        self.xgs = torch.empty(max_rows, dtype=torch.float32, device=device)
        self.max_rows, self.max_k = max_rows, max_k
        self.low_precision = True


class Linear:
    """A fused group of packed weights sharing one input (output columns concatenated in order).

    R <= ROWS_MAX rows: the rows GEMM (weight-only, exact dequantization, FP32 accumulate).
    Longer: unpack each weight to BF16 and multiply on cuBLAS, scales applied to the FP32 accumulator
    (segment scales through alpha; row scales folded into the unpacked weight)."""

    ROWS_MAX = 16

    def __init__(self, packed: list, max_rows: int = 16, dense: DenseScratch | None = None, device="cuda"):
        self.parts = [RowsGemm(p, max_rows, device=device) for p in packed]
        self.N = sum(p.N for p in packed)
        self.K = packed[0].K
        self.dense = dense

    @property
    def nbytes(self) -> int:
        return sum(g.w.nbytes for g in self.parts)

    def __call__(self, x: torch.Tensor, y: torch.Tensor, R: int, epi: int = EPI_BF16, stream=None):
        s = stream or torch.cuda.current_stream()
        col = 0
        for gm in self.parts:
            pw = gm.w
            yy = y[:, col:col + pw.N]
            if R <= self.ROWS_MAX:
                gm(x.data_ptr(), x.stride(0), yy.data_ptr(), yy.stride(0), R, epi, stream=s)
            elif pw.fmt != BF16 and self.dense.low_precision:
                self._lowp(pw, x, yy, R, epi, s, quantized=(col > 0 and self.parts[0].w.fmt == pw.fmt))
            else:
                self._dense(pw, x[:R], yy[:R], epi, s)
            col += pw.N

    def _lowp(self, pw, x, y, R, epi, s, quantized=False):
        d = self.dense
        if R > d.max_rows or pw.K > d.max_k:
            raise ValueError(f"low-precision path: {R} rows x K {pw.K} exceeds the scratch")
        if not quantized:
            call("frt_hy_quant_rows", pw.fmt, x.data_ptr(), x.stride(0), R, pw.K, d.xq.data_ptr(), d.xsf.data_ptr(),
                 d.xgs.data_ptr(), s.cuda_stream, 1)
        a = LpGemmArgs()
        a.format, a.w = pw.fmt, pw.data.data_ptr()
        a.sf = pw.sf.data_ptr() if pw.sf is not None else None
        a.xq, a.xsf, a.xgs = d.xq.data_ptr(), d.xsf.data_ptr(), d.xgs.data_ptr()
        a.M, a.N, a.K = R, pw.N, pw.K
        a.y, a.ldy, a.epilogue = y.data_ptr(), y.stride(0), epi
        for i in range(4):
            a.seg_end[i] = pw.seg_end[i]
            a.seg_scale[i] = pw.seg_scale[i]
        a.row_scale = pw.row_scale.data_ptr() if pw.row_scale is not None else None
        a.pdl = PDL
        rc = lib().frt_hy_lp_gemm(ctypes.byref(a), s.cuda_stream)
        if rc:
            raise RuntimeError(f"frt_hy_lp_gemm failed ({rc})")

    def _dense(self, pw, X, Y, epi, s):
        if self.dense is None:
            raise RuntimeError("Linear: rows > 16 need a DenseScratch")
        call("frt_hy_unpack", pw.fmt, pw.data.data_ptr(), pw.sf.data_ptr() if pw.sf is not None else None,
             self.dense.buf.data_ptr(), pw.N, pw.K, s.cuda_stream)
        W = self.dense.buf[: pw.N * pw.K].view(pw.N, pw.K)
        if pw.row_scale is not None:
            W.copy_((W.float() * pw.row_scale[:, None]).to(torch.bfloat16))
            segs = [(pw.N, 1.0)]
        else:
            segs = list(zip(pw.seg_end, pw.seg_scale))
        start = 0
        for end, sc in segs:
            end = min(end, pw.N)
            if end <= start:
                break
            t = torch.addmm(self.dense.zero, X, W[start:end].t(), beta=0.0, alpha=sc)
            if epi == EPI_ADD:
                Y[:, start:end].add_(t)
            elif epi == EPI_F32:
                Y[:, start:end].copy_(t.float())
            else:
                Y[:, start:end].copy_(t)
            start = end
