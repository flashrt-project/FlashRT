"""ctypes binding of libflashrt_hybrid_sm120 (C ABI in csrc/hybrid_sm120/hybrid_sm120.h).

Every entry takes device pointers (ints) and a CUDA stream handle; nothing here allocates on the device except
the weight packing helpers and the scratch classes.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

NVFP4, FP8, BF16 = 0, 1, 2
EPI_BF16, EPI_F32, EPI_ADD = 0, 1, 2
COMMIT, PEEK, FOLD = 0, 1, 2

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
    P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    sig = {
        "frt_hy_embed": [P, P, P, I, I, I, P, I],
        "frt_hy_embed_skip": [P, P, P, I, I, I, I, P, I],
        "frt_hy_embed_cached": [P, P, P, P, P, I, I, I, I, P, I],
        "frt_hy_rmsnorm": [P, I, P, P, I, I, I, F, F, P, I],
        "frt_hy_silu_mul": [P, I, P, I, I, I, P, I],
        "frt_hy_silu_mul_scaled": [P, I, P, P, I, I, I, P, I],
        "frt_hy_layernorm": [P, I, P, I, P, P, P, I, I, I, F, P, I],
        "frt_hy_rope2d_qk": [P, I, I, I, P, P, P, I],
        "frt_hy_gdn_recur_chunked": [P, P, I, P, I, I, P, P, P, P, I, I, I, P, P, I],
        "frt_hy_gdn_recur_long": [P, P, I, P, I, I, P, P, P, P, I, I, I, I, P, I],
        "frt_hy_gdn_recur_mma": [P, P, I, P, I, I, P, P, P, P, I, I, I, P, P, I],
        "frt_hy_gdn_recur_wy": [P, P, I, P, I, I, P, P, P, P, I, I, I, P, P, I],
        "frt_hy_gdn_recur_wy16": [P, P, I, P, I, I, P, P, P, P, I, I, I, P, P, I],
        "frt_hy_gdn_conv_run": [P, I, P, P, P, I, P, I, I, I, I, I, P, I],
        "frt_hy_attn_gate": [P, P, I, P, I, I, I, P, I],
        "frt_hy_attn_prep": [P, I, P, P, P, P, P, P, P, P, P, I, I, I, I, I, F, P, I],
        "frt_hy_gated_norm": [P, P, I, P, P, I, I, F, P, I],
        "frt_hy_argmax": [P, I, I, I, P, P, P, P, I, P, I],
        "frt_hy_gdn_conv": [P, I, P, P, P, P, I, I, P, I, I, I, P, I],
        "frt_hy_gdn_recur": [P, P, I, P, I, I, P, P, P, P, I, P, I, I, I, P, I],
        "frt_hy_attn_rows": [P, P, P, P, P, P, P, I, I, I, I, I, I, F, P, I],
        "frt_hy_attn_ring": [P, P, P, P, P, P, P, I, I, I, I, I, I, I, I, F, P, I],
        "frt_hy_attn_ring_causal": [P, P, P, P, P, P, P, I, I, I, I, I, I, I, I, F, P, I],
    }
    sig["frt_hy_df_conv"] = [P, I, P, I, I, P, P, P, P, P, I, I, I, F, P, I]
    sig["frt_hy_df_qk"] = [P, I, I, I, P, P, P, P, P, P, P, I, I, I, I, I, P, F, P, I]
    sig["frt_hy_df_topk"] = [P, I, I, I, P, P, P, P, P, P, P, P, I, F, P, I]
    sig["frt_hy_df_topk_v"] = [P, I, I, I, P, P, P, P, P, P, P, P, I, F, P, P, I]
    sig["frt_hy_df_topk_v2"] = [P, I, I, I, P, P, P, P, P, P, P, P, I, F, P, P, P, I]
    sig["frt_hy_df_round_prep"] = [P, P, P, I, ctypes.c_int64, ctypes.c_int64, P, I]
    sig["frt_hy_df_round_accept"] = [P, P, I, ctypes.c_int64, ctypes.c_int64, P, P, P, P, P, P, I]
    sig["frt_hy_df_round_advance"] = [P, P, P, P, P, I]
    sig["frt_hy_lt_quant"] = [I, P, I, I, I, P, P, P, P, P, P, P, I]
    sig["frt_hy_quant_mx8"] = [P, I, I, I, P, P, P, I]
    sig["frt_hy_vit_attn_hd72"] = [P, I, P, I, I, I, F, I, P, I]
    sig["frt_hy_attn_prefill"] = [P, I, P, P, P, I, P, P, P, I, I, I, I, I, I, F, P, I]
    sig["frt_hy_vit_attn72"] = [P, I, P, I, I, I, F, P, P, P, I, P, I]
    sig["frt_hy_rows_gu"] = [P, P, P, I, I, I, I, F, F, P, P, I, P, I]
    sig["frt_hy_rows_gu_norm"] = [P, P, P, I, I, I, I, F, F, P, P, I, P, F, F, P, I]
    sig["frt_hy_topk_sample_guard"] = [P, I, I, P, P, P, P, P, P, P, P, I, P, P, I]
    sig["frt_hy_gdn_recur_wy16_gn"] = [P, P, I, P, I, I, P, P, P, I, I, I, P, P, I, P, P, F, P, I]
    sig["frt_hy_route_guard"] = [P, I, P, I, P, ctypes.c_int64, P, P, P, P, P, P, I]
    sig["frt_hy_cert_argmax"] = [P, P, I, I, P, P, I]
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
    _LIB.frt_hy_rows_gemm_tn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_rows_gemm_tn.restype = ctypes.c_int
    _LIB.frt_hy_rows_gemm_ef.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_rows_gemm_ef.restype = ctypes.c_int
    _LIB.frt_hy_rows_gemm_norm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float,
                                           ctypes.c_void_p]
    _LIB.frt_hy_rows_gemm_norm.restype = ctypes.c_int
    _LIB.frt_hy_rows_fp4.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_rows_fp4.restype = ctypes.c_int
    _LIB.frt_hy_repack_fp4.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _LIB.frt_hy_repack_fp4.restype = ctypes.c_int
    _LIB.frt_hy_lt_gemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_lt_gemm.restype = ctypes.c_int
    _LIB.frt_hy_gdn_chunk_ws_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    _LIB.frt_hy_gdn_chunk_ws_bytes.restype = ctypes.c_size_t
    _LIB.frt_hy_gdn_wy_ws_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    _LIB.frt_hy_gdn_wy_ws_bytes.restype = ctypes.c_size_t
    for name, args in sig.items():
        f = getattr(_LIB, name)
        f.argtypes = args
        f.restype = ctypes.c_int
        _PDL_LAST.add(name)
    return _LIB


# timing experiments only: entries named here are not run (results are wrong), e.g. FRT_HY_DBG_SKIP=frt_hy_rmsnorm
_DBG_SKIP = set(filter(None, os.environ.get("FRT_HY_DBG_SKIP", "").split(",")))


def call(name: str, *args):
    """Call a C entry; raise on a non-zero return."""
    if _DBG_SKIP and name in _DBG_SKIP:
        return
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
                ("row_scale", ctypes.c_void_p), ("tpb", ctypes.c_int)]


class TailNormArgs(ctypes.Structure):
    _fields_ = [("w", ctypes.c_void_p), ("out", ctypes.c_void_p), ("ldo", ctypes.c_int), ("H", ctypes.c_int),
                ("eps", ctypes.c_float), ("offset", ctypes.c_float), ("counter", ctypes.c_void_p)]


class RowsFp4Args(ctypes.Structure):
    _fields_ = [("units", ctypes.c_void_p), ("units_sf", ctypes.c_void_p), ("xq", ctypes.c_void_p),
                ("xsf", ctypes.c_void_p), ("xgs", ctypes.c_void_p), ("R", ctypes.c_int), ("N", ctypes.c_int),
                ("K", ctypes.c_int), ("y", ctypes.c_void_p), ("ldy", ctypes.c_int), ("epilogue", ctypes.c_int),
                ("seg_end", ctypes.c_int * 4), ("seg_scale", ctypes.c_float * 4), ("pdl", ctypes.c_int),
                ("row_scale", ctypes.c_void_p)]


class LtGemmArgs(ctypes.Structure):
    _fields_ = [("format", ctypes.c_int), ("w", ctypes.c_void_p), ("w_sf", ctypes.c_void_p), ("x", ctypes.c_void_p),
                ("ldx", ctypes.c_int), ("x_sf", ctypes.c_void_p), ("alpha", ctypes.c_void_p), ("M", ctypes.c_int),
                ("N", ctypes.c_int), ("K", ctypes.c_int), ("y", ctypes.c_void_p), ("ldy", ctypes.c_int),
                ("out_f32", ctypes.c_int), ("accumulate", ctypes.c_int), ("alpha_vec", ctypes.c_void_p),
                ("bias", ctypes.c_void_p), ("gelu", ctypes.c_int)]


def from_blocked(t: torch.Tensor, R: int, C: int) -> torch.Tensor:
    """Inverse of to_blocked: the 128 x 4 tiled block scales -> [R, C]."""
    Rp, Cp = (R + 127) // 128 * 128, (C + 3) // 4 * 4
    x = t.view(-1, 32, 4, 4).transpose(1, 2).reshape(Rp // 128, Cp // 4, 128, 4).permute(0, 2, 1, 3)
    return x.reshape(Rp, Cp)[:R, :C].contiguous()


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
        ends.append((n, float(sc)))
    pw = PackedWeight(fmt, _flat(ws), sf, ws.shape[0], K, ends)
    if fmt == NVFP4:
        make_units(pw, torch.cat([p[1] for p in parts], 0).view(torch.uint8))
    return pw


# NVFP4 weights also get an A-fragment copy for the rows FP4 GEMM (W4A4 on the tensor cores at <= 16 rows)
FP4_UNITS = int(os.environ.get("FRT_HY_FP4_UNITS", "1"))


def make_units(pw: PackedWeight, w_linear_sf: torch.Tensor | None = None):
    """Rows-FP4 units of an NVFP4 weight (checkpoint layout data + linear scales; tiled scales are untiled)."""
    if pw.fmt != NVFP4 or not FP4_UNITS:
        return pw
    sf = w_linear_sf if w_linear_sf is not None else from_blocked(pw.sf, pw.N, pw.K // 16)
    pw.units = torch.empty(pw.N * pw.K // 2, dtype=torch.uint8, device=pw.data.device)
    pw.units_sf = torch.empty(pw.N * pw.K // 16, dtype=torch.uint8, device=pw.data.device)
    rc = lib().frt_hy_repack_fp4(pw.data.data_ptr(), sf.contiguous().data_ptr(), pw.units.data_ptr(),
                                 pw.units_sf.data_ptr(), pw.N, pw.K, torch.cuda.current_stream().cuda_stream)
    if rc:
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
    """Rows first_row .. N-1 of a per-row-scaled weight, without copying."""
    if first_row % 16 or pw.fmt == NVFP4 or pw.row_scale is None:
        raise ValueError("rows view: FP8 / BF16 per-row-scaled weight, 16-row aligned")
    return PackedWeight(pw.fmt, pw.data[first_row * pw.rowbytes:], None, pw.N - first_row, pw.K,
                        [(pw.N - first_row, None)], row_scale=pw.row_scale[first_row:])


def fp8_two_term(w: torch.Tensor):
    """BF16 [N, K] -> (hi, lo) E4M3 [N, K] and per-row scales: w ~= hi * s_hi + lo * s_lo, error ~ BF16 rounding."""
    wf = w.float()
    s_hi = (wf.abs().amax(1) / 448.0).clamp(min=1e-30)
    hi = (wf / s_hi[:, None]).to(torch.float8_e4m3fn)
    r = wf - hi.float() * s_hi[:, None]
    s_lo = (r.abs().amax(1) / 448.0).clamp(min=1e-30)
    lo = (r / s_lo[:, None]).to(torch.float8_e4m3fn)
    return hi, lo, s_hi, s_lo


# long-row NVFP4 activations: "static" uses a weight's calibrated act_scale when it has one (W4A4 as exported),
# "dynamic" always takes amax / (448 * 6) of the tensor
NVFP4_ACT = os.environ.get("FRT_HY_NVFP4_ACT", "static")
# long-row FP8 weights: "w8a8" quantizes activations (MXFP8, FP8 tensor cores); "w8a16" keeps BF16 activations and
# multiplies the exact BF16 image of the FP8 codes (BF16 tensor cores, a BF16 copy of the weight; the W8A16
# arithmetic of runtimes that dequantize FP8 rows)
FP8_LONG = os.environ.get("FRT_HY_FP8_LONG", "w8a8")
# NVFP4 weights with at least this many rows run W4A4 through cuBLASLt (FP4 tensor cores) instead of the rows GEMM
LT_NVFP4_FROM = int(os.environ.get("FRT_HY_LT_NVFP4_FROM", "16"))
TPB = int(os.environ.get("FRT_HY_TPB", "0"))   # rows GEMM: 16-row tiles per block (1, 2, 4; 0 = by shape)
# rows GEMM launched with programmatic dependent launch: off. Early-placed GEMM blocks (while the previous kernel
# still holds SMs) cost more than the overlapped prologue gains (cycle 15.6 -> 16.5-18.5 ms, 2026-12-18).
GEMM_PDL = int(os.environ.get("FRT_HY_GEMM_PDL", "0"))
# rows GEMM weights read as L2 evict-first (they stream once per pass; the recurrent / KV state they would evict is
# reused every pass)
ROWS_EF = int(os.environ.get("FRT_HY_ROWS_EF", "0"))
ROWS_TN = int(os.environ.get("FRT_HY_ROWS_TN", "0"))   # experiments: rows GEMMs through the rows_gemm_tn copy
# decode-size gate|up straight into the MLP activation (rows_gu.cu, bitwise the rows GEMM + SiLU at R <= 4)
ROWS_GU = int(os.environ.get("FRT_HY_ROWS_GU", "1"))
# decode projections behind an RMSNorm take the residual stream and normalize it themselves (rows_gemm_n.cu)
ROWS_NORM = int(os.environ.get("FRT_HY_ROWS_NORM", "1"))
# long rows, per-row-scaled weights: scales as the cuBLASLt alpha vector (BF16 out) instead of FP32 out + rowscale_out
# (off: cuBLASLt 12.8 has no algorithm for an alpha vector with block-scaled FP8)
LT_ROWSCALE = int(os.environ.get("FRT_HY_LT_ROWSCALE", "0"))
# long rows, per-row-scaled weights, BF16 epilogue: BF16 GEMM output scaled in place (one more BF16 rounding than the
# FP32 product + frt_hy_rowscale_out; ~0.6 ms less per 959-row prefill). R class.
ROWSCALE_BF16 = int(os.environ.get("FRT_HY_ROWSCALE_BF16", "1"))


class RowsGemm:
    """Rows GEMM call (R <= 16) for one packed weight."""

    def __init__(self, w: PackedWeight):
        self.w = w

    def _tpb(self, R: int) -> int:
        """Tiles per block where the kernel's shape rule is off (measured on the real weights, one call per layer):
        short NVFP4 rows (<= 16 chunks, e.g. [24576, 4096]) stream best with 1 tile per block at R <= 4
        (38.8 vs 43.8 us at R = 1), 2 tiles at R 5..8 (45.1 vs 48.0 us at R = 8). 0: the kernel's rule."""
        w = self.w
        if w.fmt == NVFP4 and w.K // 256 <= 16 and w.N // 16 >= 1024:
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

    def _args(self, x, ldx, y, ldy, R, epilogue, pdl):
        a = RowsGemmArgs()
        w = self.w
        a.format, a.w = w.fmt, w.data.data_ptr()
        a.sf = w.sf.data_ptr() if w.sf is not None else None
        a.x, a.ldx, a.N, a.K, a.R = x, ldx, w.N, w.K, R
        a.y, a.ldy, a.epilogue = y, ldy, epilogue
        for i, (e, sc) in enumerate(zip(w.seg_end, w.seg_scale)):
            a.seg_end[i], a.seg_scale[i] = e, sc
        a.pdl = pdl if (PDL and GEMM_PDL) else 0
        a.row_scale = w.row_scale.data_ptr() if w.row_scale is not None else None
        a.tpb = TPB or self._tpb(R)
        return a

    def __call__(self, x: int, ldx: int, y: int, ldy: int, R: int, epilogue=EPI_BF16, stream=None, pdl=1, tail=None):
        """tail: TailNormArgs -> after this EPI_ADD GEMM, RMSNorm of the R rows of y into tail.out (frt_hy_rows_gemm_tn)."""
        a = RowsGemmArgs()
        w = self.w
        a.format, a.w = w.fmt, w.data.data_ptr()
        a.sf = w.sf.data_ptr() if w.sf is not None else None
        a.x, a.ldx, a.N, a.K, a.R = x, ldx, w.N, w.K, R
        a.y, a.ldy, a.epilogue = y, ldy, epilogue
        for i, (e, sc) in enumerate(zip(w.seg_end, w.seg_scale)):
            a.seg_end[i], a.seg_scale[i] = e, sc
        a.pdl = pdl if (PDL and GEMM_PDL) else 0
        a.row_scale = w.row_scale.data_ptr() if w.row_scale is not None else None
        a.tpb = TPB or self._tpb(R)
        if ROWS_EF:
            rc = lib().frt_hy_rows_gemm_ef(ctypes.byref(a), ctypes.byref(tail) if tail is not None else None,
                                          stream_handle(stream))
        elif tail is not None or ROWS_TN:
            rc = lib().frt_hy_rows_gemm_tn(ctypes.byref(a), ctypes.byref(tail) if tail is not None else None,
                                          stream_handle(stream))
        else:
            rc = lib().frt_hy_rows_gemm(ctypes.byref(a), stream_handle(stream))
        if rc:
            raise RuntimeError(f"frt_hy_rows_gemm failed ({rc})")


# NVFP4 with FP4_ROWS..16 rows (verification) runs W4A4 on the rows FP4 GEMM when the weight has units; fewer rows keep
# the weight-only A16 rows GEMM (as fast there, and closer to BF16)
FP4_ROWS = int(os.environ.get("FRT_HY_FP4_ROWS", "9"))


class _Fp4Scratch:
    def __init__(self, max_k: int, device):
        self.xq = torch.empty(16 * max_k // 2, dtype=torch.uint8, device=device)
        self.xsf = torch.empty(16 * max_k // 16, dtype=torch.uint8, device=device)
        self.xgs = torch.empty(16, dtype=torch.float32, device=device)


_FP4S: dict = {}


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

    def __init__(self, packed: list, max_rows: int = 16, scratch: PrefillScratch | None = None, device="cuda"):
        self.parts = [RowsGemm(p) for p in packed]
        self.N = sum(p.N for p in packed)
        self.K = packed[0].K
        self.scratch = scratch

    @property
    def nbytes(self) -> int:
        return sum(g.w.nbytes for g in self.parts)

    def rows_gu_ok(self, R: int) -> bool:
        """rows_gu applies: one NVFP4 weight of two scalar segments [gate | up] with its units copy, R <= 8."""
        if len(self.parts) != 1 or R > 8 or not ROWS_GU:
            return False
        pw = self.parts[0].w
        segs = pw.segments
        return not (pw.fmt != NVFP4 or pw.units_sf is None or pw.row_scale is not None or len(segs) != 2
                    or segs[0][0] * 2 != pw.N or segs[1][0] != pw.N or segs[0][1] is None or segs[1][1] is None
                    or pw.K % 256 or pw.K // 256 > 16)

    def rows_gu(self, x: torch.Tensor, R: int, pqs, act: torch.Tensor, stream=None, norm=None):
        """Decode-size gate|up straight into the MLP activation (frt_hy_rows_gu: the rows GEMM's gate / up values and
        the SiLU of silu_mul_scale, one kernel); requires rows_gu_ok(R). norm = (weight, eps, offset), R <= 4: x is
        the residual stream and the kernel applies frt_hy_rmsnorm itself (frt_hy_rows_gu_norm, same values)."""
        pw = self.parts[0].w
        s = stream or torch.cuda.current_stream()
        I = pw.N // 2
        if norm is not None:
            nw, eps, offset = norm
            call("frt_hy_rows_gu_norm", pw.data.data_ptr(), pw.units_sf.data_ptr(), x.data_ptr(), x.stride(0), R, I,
                 pw.K, ctypes.c_float(pw.seg_scale[0]), ctypes.c_float(pw.seg_scale[1]),
                 pqs.data_ptr() if pqs is not None else None, act.data_ptr(), act.stride(0), nw.data_ptr(),
                 ctypes.c_float(eps), ctypes.c_float(offset), s.cuda_stream, 1)
            return
        call("frt_hy_rows_gu", pw.data.data_ptr(), pw.units_sf.data_ptr(), x.data_ptr(), x.stride(0), R, I, pw.K,
             ctypes.c_float(pw.seg_scale[0]), ctypes.c_float(pw.seg_scale[1]),
             pqs.data_ptr() if pqs is not None else None, act.data_ptr(), act.stride(0), s.cuda_stream, 1)

    def norm_ok(self, R: int) -> bool:
        """call_norm applies: one row (the kernel takes R <= 4, but from 2 rows the per-row block reductions and the
        larger shared-memory copy cost more than the norm launch: qkvz at R = 3 36.3 vs 34.7 us), rows GEMM path
        (A16 weight-only), K <= 5120."""
        return bool(ROWS_NORM) and R == 1 and all(
            p.w.K <= 5120 and not (FP4_ROWS and FP4_ROWS <= R and p.w.fmt == NVFP4 and p.w.units is not None)
            and not (p.w.fmt == NVFP4 and R >= LT_NVFP4_FROM) for p in self.parts)

    def call_norm(self, h: torch.Tensor, y: torch.Tensor, R: int, norm, epi: int = EPI_BF16, stream=None):
        """y = this linear of rmsnorm(h) (norm = (weight, eps, offset)), the norm inside each part's kernel;
        requires norm_ok(R)."""
        s = stream or torch.cuda.current_stream()
        col = 0
        for gm in self.parts:
            yy = y[:, col:col + gm.w.N]
            gm.call_norm(h.data_ptr(), h.stride(0), yy.data_ptr(), yy.stride(0), R, norm, epi, stream=s)
            col += gm.w.N

    def tail_ok(self, R: int) -> bool:
        """This weight's R-row call can carry an RMSNorm tail (one part on the rows GEMM, residual-add epilogue)."""
        if len(self.parts) != 1 or R > self.ROWS_MAX:
            return False
        pw = self.parts[0].w
        if FP4_ROWS and FP4_ROWS <= R and pw.fmt == NVFP4 and pw.units is not None:
            return False
        return not (pw.fmt == NVFP4 and R >= LT_NVFP4_FROM)

    def call_tail(self, x: torch.Tensor, y: torch.Tensor, R: int, tail, stream=None):
        """EPI_ADD into y, then RMSNorm of y's R rows per tail (TailNormArgs); requires tail_ok(R)."""
        s = stream or torch.cuda.current_stream()
        self.parts[0](x.data_ptr(), x.stride(0), y.data_ptr(), y.stride(0), R, EPI_ADD, stream=s, tail=tail)

    def __call__(self, x: torch.Tensor, y: torch.Tensor, R: int, epi: int = EPI_BF16, stream=None):
        s = stream or torch.cuda.current_stream()
        col = 0
        quantized = None
        for gm in self.parts:
            pw = gm.w
            yy = y[:, col:col + pw.N]
            if FP4_ROWS and FP4_ROWS <= R <= self.ROWS_MAX and pw.fmt == NVFP4 and pw.units is not None:
                if quantized is None:
                    quantized = _fp4_scratch(pw.K, x.device)
                    if pw.act_scale is not None and NVFP4_ACT == "static":     # W4A4 as exported (calibrated global)
                        call("frt_hy_quant_rows_fp4_static", x.data_ptr(), x.stride(0), R, pw.K, pw.act_scale.data_ptr(),
                             quantized.xq.data_ptr(), quantized.xsf.data_ptr(), quantized.xgs.data_ptr(),
                             s.cuda_stream, 1)
                    else:
                        call("frt_hy_quant_rows_fp4", x.data_ptr(), x.stride(0), R, pw.K, quantized.xq.data_ptr(),
                             quantized.xsf.data_ptr(), quantized.xgs.data_ptr(), s.cuda_stream, 1)
                _rows_fp4(pw, quantized, yy, R, epi, s)
            elif R <= self.ROWS_MAX and not (pw.fmt == NVFP4 and R >= LT_NVFP4_FROM):
                gm(x.data_ptr(), x.stride(0), yy.data_ptr(), yy.stride(0), R, epi, stream=s)
            else:
                self._long(pw, x, yy, R, epi, s)
            col += pw.N

    def fp4_static_ok(self, R: int) -> bool:
        """This R-row call is one W4A4 rows_fp4 GEMM on a static (calibrated) activation scale."""
        if len(self.parts) != 1 or not (FP4_ROWS and FP4_ROWS <= R <= self.ROWS_MAX):
            return False
        pw = self.parts[0].w
        return pw.fmt == NVFP4 and pw.units is not None and pw.act_scale is not None and NVFP4_ACT == "static"

    def fp4_operand(self, x_device) -> "_Fp4Scratch":
        """The quantized-activation scratch this weight's rows_fp4 call reads (fill it, then call_quantized)."""
        return _fp4_scratch(self.parts[0].w.K, x_device)

    def call_quantized(self, y: torch.Tensor, R: int, epi: int = EPI_BF16, stream=None):
        """rows_fp4 on the operand already in fp4_operand(); requires fp4_static_ok(R)."""
        s = stream or torch.cuda.current_stream()
        pw = self.parts[0].w
        _rows_fp4(pw, _fp4_scratch(pw.K, y.device), y, R, epi, s)

    def mlp_down(self, gu: torch.Tensor, pqs: torch.Tensor, y: torch.Tensor, R: int, epi: int, stream=None) -> bool:
        """The down projection of R > 16 rows straight from the gate|up product gu: the activation
        bf16(silu(g) * u * pqs) is quantized to the static NVFP4 operand in one kernel (never stored in BF16), then
        the GEMM. False (nothing done) when this weight does not take that operand."""
        pw = self.parts[0].w if len(self.parts) == 1 else None
        if (pw is None or pw.fmt != NVFP4 or pw.act_scale is None or NVFP4_ACT != "static" or R <= self.ROWS_MAX
                or self.scratch is None):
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
        if pw.fmt == FP8 and FP8_LONG != "w8a16":
            return FP8, None, pw.seg_scale
        if pw.fmt == NVFP4 and pw.act_scale is not None and NVFP4_ACT == "static":
            return NVFP4, pw.act_scale, pw.seg_scale
        return None

    def long_prequant(self, y: torch.Tensor, R: int, epi: int, stream=None):
        """R > 16 rows whose operand (operand()) is already in the scratch."""
        self._long(self.parts[0].w, None, y, R, epi, stream or torch.cuda.current_stream(), quantized=True)

    def long_acc(self, x: torch.Tensor, R: int, stream=None):
        """R > 16 rows of a one-segment per-row-scaled weight into the FP32 scratch product (no row scales):
        returns (product [R, N] FP32, row scales [N]) for a consumer that applies them."""
        pw = self.parts[0].w
        if len(self.parts) != 1 or pw.row_scale is None or len(pw.segments) != 1 or pw.fmt != FP8 \
                or FP8_LONG == "w8a16":
            raise ValueError("long_acc: one-segment per-row-scaled FP8 weights only")
        self._long(pw, x, None, R, EPI_ADD, stream or torch.cuda.current_stream(), acc_only=True)
        return self.scratch.acc[: R * pw.N].view(R, pw.N), pw.row_scale

    def _long(self, pw: PackedWeight, x: torch.Tensor, y: torch.Tensor, R: int, epi: int, s, quantized=False,
              acc_only=False):
        d = self.scratch
        if d is None:
            raise RuntimeError("Linear: rows > 16 need a PrefillScratch")
        if R > d.max_rows or pw.K > d.max_k:
            raise ValueError(f"long-row path: {R} rows x K {pw.K} exceeds the scratch")
        el = y.element_size() if y is not None else 2
        if pw.fmt == FP8 and FP8_LONG == "w8a16":
            if getattr(pw, "bf16", None) is None:
                pw.bf16 = pw.data.view(torch.float8_e4m3fn).to(torch.bfloat16)
            pw = _Bf16View(pw)
        if pw.fmt == BF16:
            xp, ldx, xsf, alpha = x.data_ptr(), x.stride(0), None, d.ones
            alpha_of = lambda i, sc: _const_alpha(d, sc)
        else:
            seg = (ctypes.c_float * 4)(*pw.seg_scale)
            if quantized:   # d.xq / d.xsf / d.alpha already hold this input (mlp_down)
                pass
            elif pw.fmt == NVFP4 and pw.act_scale is not None and NVFP4_ACT == "static":
                call("frt_hy_lt_quant_static", x.data_ptr(), x.stride(0), R, pw.K, pw.act_scale.data_ptr(),
                     d.xq.data_ptr(), d.xsf.data_ptr(), d.xscale.data_ptr(), seg, d.alpha.data_ptr(), s.cuda_stream, 1)
            else:
                call("frt_hy_lt_quant", pw.fmt, x.data_ptr(), x.stride(0), R, pw.K, d.rmax.data_ptr(), d.xq.data_ptr(),
                     d.xsf.data_ptr(), d.xscale.data_ptr(), seg, d.alpha.data_ptr(), s.cuda_stream, 1)
            xp, ldx, xsf = d.xq.data_ptr(), pw.K, d.xsf.data_ptr()
            alpha_of = lambda i, sc: d.alpha.data_ptr() + 4 * i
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
            if sc is None and LT_ROWSCALE and epi != EPI_F32 and not acc_only:   # per-row scales in the epilogue
                a.alpha_vec = pw.row_scale.data_ptr() + 4 * start
                a.y, a.ldy = y.data_ptr() + start * el, y.stride(0)
                a.out_f32, a.accumulate = 0, int(epi == EPI_ADD)
                _lt(a, s)
            elif sc is None and ROWSCALE_BF16 and epi == EPI_BF16 and not acc_only:   # BF16 product, scaled in place
                a.y, a.ldy = y.data_ptr() + start * el, y.stride(0)
                a.out_f32, a.accumulate = 0, 0
                _lt(a, s)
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


class _Bf16View:
    """A per-row-scaled FP8 weight seen through its exact BF16 copy (same segments and row scales)."""

    def __init__(self, pw: PackedWeight):
        self.fmt, self.data, self.sf, self.N, self.K = BF16, pw.bf16, None, pw.N, pw.K
        self.segments, self.row_scale, self.act_scale = pw.segments, pw.row_scale, None
        self.rowbytes, self.kb_tiles, self.seg_scale = 2 * pw.K, 0, pw.seg_scale


def _rows_fp4(pw: PackedWeight, q: _Fp4Scratch, y: torch.Tensor, R: int, epi: int, s):
    a = RowsFp4Args()
    a.units, a.units_sf = pw.units.data_ptr(), pw.units_sf.data_ptr()
    a.xq, a.xsf, a.xgs = q.xq.data_ptr(), q.xsf.data_ptr(), q.xgs.data_ptr()
    a.R, a.N, a.K = R, pw.N, pw.K
    a.y, a.ldy, a.epilogue = y.data_ptr(), y.stride(0), epi
    for i, (e, sc) in enumerate(zip(pw.seg_end, pw.seg_scale)):
        a.seg_end[i], a.seg_scale[i] = e, sc
    a.pdl = 0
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
    G_REF = 2.0 ** -10   # the reference rows GEMM's FP32 accumulation bound (see cert_head.cu)

    def __init__(self, pw: PackedWeight, n_text: int, extra_id: int, device="cuda", exact_blocks: int = 0,
                 two_stage: bool = False):
        if pw.fmt != BF16 or len(pw.segments) != 1 or pw.row_scale is not None or pw.K % 512:
            raise ValueError("CertHead: one BF16 segment, K a multiple of 512")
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
        self.nrm = torch.zeros(48, dtype=torch.float32, device=device)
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
        call("frt_hy_cert_argmax", ctypes.addressof(self.args), x.data_ptr(), x.stride(0), R, out.data_ptr(),
             stream_handle(stream), 1)
        return out[:R]

