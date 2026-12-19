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

# where CMake writes the shared libraries (the flash_rt package directory)
LIB_DIR = Path(__file__).resolve().parents[2]
_LIB = None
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


def lib() -> ctypes.CDLL:
    if _LIB is None:
        load(library_path())
    return _LIB


def load(path: str) -> ctypes.CDLL:
    """Bind (or re-bind) the library at `path`; later calls use it (variants are compared by re-capturing)."""
    global _LIB
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} not found. Build it with -DGPU_ARCH=120 -DFLASHRT_ENABLE_HYBRID_SM120=ON (CMake target "
            f"flashrt_hybrid_sm120) or csrc/hybrid_sm120/build.sh, or name it in FLASHRT_HYBRID_SM120_LIB.")
    _LIB = ctypes.CDLL(path)
    _LIB.frt_hy_rows_gemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    sig = {
        "frt_hy_embed": [P, P, P, I, I, I, P, I],
        "frt_hy_put_host": [P, P, I, P, I],
        "frt_hy_layernorm": [P, I, I, I, P, P, F, P, I, P, P, I, P, I],
        "frt_hy_act_quant": [P, I, I, I, I, I, P, P, P, I],
        "frt_hy_rotary_2d": [P, I, I, I, I, P, P, P, I],
        "frt_hy_rmsnorm": [P, I, P, P, I, I, I, F, F, P, I],
        "frt_hy_silu_mul": [P, I, P, I, I, I, P, I],
        "frt_hy_attn_gate": [P, P, I, P, I, I, I, P, I],
        "frt_hy_attn_prep": [P, I, P, P, P, P, P, P, P, P, P, I, I, I, I, I, F, P, I],
        "frt_hy_gated_norm": [P, P, I, P, P, I, I, F, P, I],
        "frt_hy_argmax": [P, I, I, I, P, P, P, P, I, P, I],
        "frt_hy_gdn_conv": [P, I, P, P, P, P, I, I, P, I, I, I, P, I],
        "frt_hy_gdn_recur": [P, P, I, P, I, I, P, P, P, P, I, P, I, I, I, P, I],
        "frt_hy_gdn_conv_lazy": [P, I, P, P, P, P, I, I, I, I, P, I, P, P, I],
        "frt_hy_gdn_recur_lazy": [P, P, I, P, I, I, P, P, P, P, I, I, I, P, P, P, P, P, I, P, I, P, I],
        "frt_hy_attn_rows": [P, P, P, P, P, P, P, I, I, I, I, I, I, I, F, P, I],
        "frt_hy_attn_rows_gated": [P, P, P, P, P, P, P, I, I, I, I, I, I, I, F, P, I, P, I],
        "frt_hy_attn_ring": [P, P, P, P, P, P, P, I, I, I, I, I, I, I, I, I, F, P, I],
    }
    sig["frt_hy_df_conv"] = [P, I, P, I, I, P, P, P, P, P, I, I, I, F, P, I]
    sig["frt_hy_df_qk"] = [P, I, I, I, P, P, P, P, P, P, P, I, I, I, I, I, P, F, P, I]
    sig["frt_hy_df_topk"] = [P, I, I, I, P, P, P, P, P, P, P, P, I, F, P, P, P, I]
    sig["frt_hy_spec_accept"] = [P, P, P, I, P, ctypes.c_longlong, P, P, P, P, P, P, P, P, P, I, P, I]
    sig["frt_hy_lt_quant"] = [I, P, I, I, I, P, P, P, P, P, P, P, I]
    sig["frt_hy_rowscale_out"] = [P, I, I, P, P, I, I, P, I]
    LL = ctypes.c_longlong
    sig["frt_hy_gdn_fold_layers"] = [P, LL, I, P, LL, I, P, LL, I, I, P, P, P, P, LL, I, P, I, P, I, I, I, I, P, I]
    _LIB.frt_hy_gdn_chunked.argtypes = [P, P, I, P, I, I, P, P, P, P, I, I, I, P, ctypes.c_longlong, P, I]
    _LIB.frt_hy_gdn_chunked.restype = ctypes.c_int
    _PDL_LAST.add("frt_hy_gdn_chunked")
    _LIB.frt_hy_gdn_chunked_scratch.argtypes = [I, I, I]
    _LIB.frt_hy_gdn_chunked_scratch.restype = ctypes.c_longlong
    _LIB.frt_hy_lt_gemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _LIB.frt_hy_lt_gemm.restype = ctypes.c_int
    for name, args in sig.items():
        f = getattr(_LIB, name)
        f.argtypes = args
        f.restype = ctypes.c_int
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
                ("y", ctypes.c_void_p), ("ldy", ctypes.c_int), ("epilogue", ctypes.c_int),
                ("seg_end", ctypes.c_int * 4), ("seg_scale", ctypes.c_float * 4), ("pdl", ctypes.c_int),
                ("row_scale", ctypes.c_void_p), ("tpb", ctypes.c_int), ("pf", ctypes.c_void_p),
                ("pf_bytes", ctypes.c_longlong), ("pf2", ctypes.c_void_p), ("pf2_bytes", ctypes.c_longlong),
                ("kb", ctypes.c_int), ("ws", ctypes.c_void_p), ("ws_floats", ctypes.c_longlong),
                ("cnt", ctypes.c_void_p)]


class LtGemmArgs(ctypes.Structure):
    _fields_ = [("format", ctypes.c_int), ("w", ctypes.c_void_p), ("w_sf", ctypes.c_void_p), ("x", ctypes.c_void_p),
                ("ldx", ctypes.c_int), ("x_sf", ctypes.c_void_p), ("alpha", ctypes.c_void_p), ("M", ctypes.c_int),
                ("N", ctypes.c_int), ("K", ctypes.c_int), ("y", ctypes.c_void_p), ("ldy", ctypes.c_int),
                ("out_f32", ctypes.c_int), ("accumulate", ctypes.c_int), ("bias", ctypes.c_void_p),
                ("ws", ctypes.c_void_p), ("ws_bytes", ctypes.c_longlong)]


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
        self.rowbytes = ROW_BYTES[fmt](K)
        self.kb_tiles = (K // 16 + 3) // 4
        # optional (first_row, BF16 [n, K]): on the long-row path output rows first_row .. first_row + n of a
        # per-row segment come from a BF16 product instead, the segment's other rows are zero (two-term encodings
        # whose BF16 source is exact and small)
        self.dense_rows = None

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
    ws = torch.cat([p[0] for p in parts], 0)
    sf = to_blocked(torch.cat([p[1] for p in parts], 0)) if fmt == NVFP4 else None
    ends, n = [], 0
    for w, _, sc in parts:
        n += w.shape[0]
        if ends and ends[-1][1] == float(sc):   # equal scales: one segment (one long-row GEMM call)
            ends[-1] = (n, float(sc))
        else:
            ends.append((n, float(sc)))
    K = ws.shape[1] * (2 if fmt == NVFP4 else 1)
    return PackedWeight(fmt, _flat(ws), sf, ws.shape[0], K, ends)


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


# rows GEMM launched with programmatic dependent launch: off. Early-placed GEMM blocks (while the previous kernel
# still holds SMs) cost more than the overlapped prologue gains (cycle 15.6 -> 16.5-18.5 ms, 2026-12-18).
GEMM_PDL = int(os.environ.get("FRT_HY_GEMM_PDL", "0"))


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


class RowsGemm:
    """Rows GEMM call (R <= 16) for one packed weight."""

    def __init__(self, w: PackedWeight):
        self.w = w
        self.next = None   # PackedWeight read next (prefetched into L2 after this GEMM's main loop)

    def __call__(self, x: int, ldx: int, y: int, ldy: int, R: int, epilogue=EPI_BF16, stream=None, pdl=1):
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
        a.tpb = TPB
        a.kb = KB
        ws, cnt = rows_workspace(w.data.device)
        a.ws, a.ws_floats, a.cnt = ws.data_ptr(), ws.numel(), cnt.data_ptr()
        nx = self.next
        if nx is not None and PREFETCH_MB > 0:
            nd = min(nx.data.numel() * nx.data.element_size(), int(PREFETCH_MB * (1 << 20)))
            a.pf, a.pf_bytes = nx.data.data_ptr(), nd
            if nx.sf is not None:   # the scales of the rows covered
                a.pf2, a.pf2_bytes = nx.sf.data_ptr(), min(nx.sf.numel(), nd // 8 + 4096)
        rc = lib().frt_hy_rows_gemm(ctypes.byref(a), stream_handle(stream))
        if rc:
            raise RuntimeError(f"frt_hy_rows_gemm failed ({rc})")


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

    def then(self, nxt: "Linear | None"):
        """Declare the Linear that runs next on the rows path: the start of its first weight is prefetched into L2
        at the end of this one (parts inside a Linear chain the same way)."""
        for a, b in zip(self.parts, self.parts[1:]):
            a.next = b.w
        self.parts[-1].next = nxt.parts[0].w if nxt is not None else None

    def __call__(self, x: torch.Tensor, y: torch.Tensor, R: int, epi: int = EPI_BF16, stream=None):
        s = stream or torch.cuda.current_stream()
        col = 0
        for gm in self.parts:
            pw = gm.w
            yy = y[:, col:col + pw.N]
            if R <= self.ROWS_MAX:
                gm(x.data_ptr(), x.stride(0), yy.data_ptr(), yy.stride(0), R, epi, stream=s)
            else:
                self._long(pw, x, yy, R, epi, s)
            col += pw.N

    def _long(self, pw: PackedWeight, x: torch.Tensor, y: torch.Tensor, R: int, epi: int, s):
        d = self.scratch
        if d is None:
            raise RuntimeError("Linear: rows > 16 need a PrefillScratch")
        if R > d.max_rows or pw.K > d.max_k:
            raise ValueError(f"long-row path: {R} rows x K {pw.K} exceeds the scratch")
        el = y.element_size()
        if pw.fmt == BF16:
            xp, ldx, xsf, alpha = x.data_ptr(), x.stride(0), None, d.ones
            alpha_of = lambda i, sc: _const_alpha(d, sc)
        else:
            seg = (ctypes.c_float * 4)(*pw.seg_scale)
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
            if sc is None and pw.dense_rows is not None and start <= pw.dense_rows[0] < end:
                r0, wd = pw.dense_rows
                t = torch.mm(x[:R], wd.t())
                if epi == EPI_ADD:
                    y[:R, r0:r0 + wd.shape[0]] += t
                else:
                    y[:R, r0:r0 + wd.shape[0]].copy_(t)
                    y[:R, start:r0].zero_()
                    y[:R, r0 + wd.shape[0]:end].zero_()
            elif sc is None:   # per-row scales: FP32 product, then scale rows into y
                if n * R > d.acc.numel():
                    raise ValueError("long-row path: per-row segment exceeds the FP32 scratch")
                a.y, a.ldy, a.out_f32, a.accumulate = d.acc.data_ptr(), n, 1, 0
                _lt(a, s)
                mode = 2 if epi == EPI_F32 else int(epi == EPI_ADD)
                call("frt_hy_rowscale_out", d.acc.data_ptr(), R, n, pw.row_scale.data_ptr() + 4 * start,
                     y.data_ptr() + start * el, y.stride(0), mode, s.cuda_stream, 1)
            else:
                a.y, a.ldy = y.data_ptr() + start * el, y.stride(0)
                a.out_f32, a.accumulate = int(epi == EPI_F32), int(epi == EPI_ADD)
                _lt(a, s)
            start = end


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
