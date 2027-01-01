"""SM 10.0 (B200) build of the hybrid decoder kernel library.

The kernels are the ``csrc/hybrid_sm120`` sources (C ABI in ``csrc/hybrid_sm120/hybrid_sm120.h``), the tcgen05
sources of ``csrc/hybrid_sm110`` and those of ``csrc/hybrid_sm100``, compiled for ``sm_100a`` into
``libflashrt_hybrid_sm100.so`` (``csrc/hybrid_sm100/build.sh``).

The ctypes layer is shared: :func:`bind` loads this build into :mod:`flash_rt.hardware.blackwell.hybrid_sm120`, whose
``Linear`` / scratch classes and ``call`` then run on it. Bind before constructing anything that calls the library.
"""
from __future__ import annotations

import ctypes
import dataclasses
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
        if LT_TABLE and not hy.LT_TABLE:      # (a file named in FRT_HY_LT_TABLE takes its place)
            builtin_lt_table(device)
    return hy


def builtin_lt_table(device=None) -> int:
    """The long rows' cuBLASLt algorithms recorded on this card with the installed cuBLASLt version (lt_tables.py: the
    fastest of those with the heuristic's output bits), when there is such a table. Returns the entries set."""
    from flash_rt.hardware.blackwell import lt_tables

    try:
        version = hy._LIB.cublasLtGetVersion      # (found through the library's own dependency)
    except AttributeError:
        return 0
    version.restype = ctypes.c_size_t
    d = torch.cuda.get_device_properties(torch.cuda.current_device() if device is None else device)
    text = lt_tables.table_for((d.major, d.minor), d.multi_processor_count, version())
    return hy._LIB.frt_hy_lt_table(text.encode()) if text else 0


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
    lib.frt_hy_rows_umma.argtypes = [P, P]
    lib.frt_hy_rows_umma.restype = I
    if UMMA_CLUSTER_ELECT:   # the same kernels issued the other way, under the names the calls below use
        for name in ("frt_hy_rows_umma_cl", "frt_hy_rows_umma_cl_knob", "frt_hy_rows_fp4_umma_cl", "frt_hy_rows_mx8_umma_cl"):
            setattr(lib, name, getattr(lib, name + "_elect"))
    lib.frt_hy_rows_umma_cl.argtypes = [P, P]                  # csrc/hybrid_sm100/rows_umma_cl.cu
    lib.frt_hy_rows_umma_cl.restype = I
    lib.frt_hy_rows_umma_cl_knob.argtypes = [I, I]
    lib.frt_hy_rows_umma_cl_knob.restype = I
    lib.frt_hy_rows_umma_cl_e4m3.argtypes = [P, P]             # csrc/hybrid_sm100/rows_umma_cl_e4m3.cu
    lib.frt_hy_rows_umma_cl_e4m3.restype = I
    lib.frt_hy_rows_umma_cl_e4m3_knob.argtypes = [I, I]
    lib.frt_hy_rows_umma_cl_e4m3_knob.restype = I
    for bit, name, cl in ((1, "frt_hy_rows_fp4", "frt_hy_rows_fp4_umma_cl"),
                          (2, "frt_hy_rows_mx8_umma", "frt_hy_rows_mx8_umma_cl")):
        if UMMA_CLUSTER & bit:   # this format's calls take the kernel with a cluster per tile
            f = getattr(lib, cl)
            f.argtypes, f.restype = getattr(lib, name).argtypes, I
            setattr(lib, name, f)
    lib.frt_hy_rows_umma_cl_knob(6, UMMA_CLUSTER_MIN_ROWS)   # FRT_HY_UMMA_CL_MIN_ROWS
    hy.ROWS_FP4_PDL = UMMA_GIVEN_PDL
    hy.CERT_PDL = CERT_PDL
    lib.frt_hy_copy_rows.argtypes = [P, I, P, I, I, I, P, I]   # csrc/hybrid_sm100/copy_rows.cu
    lib.frt_hy_copy_rows.restype = I
    lib.frt_hy_attn_rows_tma.argtypes = [P, P]                 # csrc/hybrid_sm100/attn_rows_tma.cu
    lib.frt_hy_attn_rows_tma.restype = I
    lib.frt_hy_sincos_bf16_mismatches.argtypes = [P, I, I, P, P]
    lib.frt_hy_sincos_bf16_mismatches.restype = I
    for name in ("frt_hy_cert_argmax_tma", "frt_hy_cert_argmax_i8"):   # csrc/hybrid_sm100/cert_head_tma.cu
        getattr(lib, name).argtypes = [P, P, I, I, P, P, I]
        getattr(lib, name).restype = I
        hy._PDL_LAST.add(name)
    lib.frt_hy_put_host_seq.argtypes = [P, P, I, P, P, I]          # csrc/hybrid_sm100/round_ops.cu
    lib.frt_hy_put_host_seq.restype = I
    lib.frt_hy_df_block_begin.argtypes = [P] * 8 + [ctypes.c_float, P, P, P, I, I, P, I]
    lib.frt_hy_df_block_begin.restype = I
    lib.frt_hy_df_topk_v3.argtypes = [P, I, I, I] + [P] * 8 + [I, ctypes.c_float, P, P, P, P, I]   # draft_select.cu
    lib.frt_hy_df_topk_v3.restype = I
    hy._PDL_LAST.update(("frt_hy_put_host_seq", "frt_hy_df_block_begin", "frt_hy_df_topk_v3"))
    lib.frt_hy_gdn_long_umma.argtypes = [P, P]                 # csrc/hybrid_sm100/long_rows.h
    lib.frt_hy_gdn_long_umma.restype = I
    lib.frt_hy_gdn_long_umma_ws_bytes.argtypes = [I, I, I]
    lib.frt_hy_gdn_long_umma_ws_bytes.restype = ctypes.c_size_t
    F = ctypes.c_float
    lib.frt_hy_attn_prep_long.argtypes = [P, I] + [P] * 9 + [I] * 5 + [F, P, P, I]
    lib.frt_hy_attn_prep_long.restype = I
    lib.frt_hy_gated_norm_long.argtypes = [P, P, I, P, P, P, I, I, F, P, I]
    lib.frt_hy_gated_norm_long.restype = I
    lib.frt_hy_gated_norm_long_mx8.argtypes = [P, P, I, P, P, I, I, F] + [P] * 5 + [P, I]
    lib.frt_hy_gated_norm_long_mx8.restype = I
    lib.frt_hy_silu_f32_mismatches.argtypes = [P, P]
    lib.frt_hy_silu_f32_mismatches.restype = I
    hy._PDL_LAST.update(("frt_hy_attn_prep_long", "frt_hy_gated_norm_long", "frt_hy_gated_norm_long_mx8"))
    # flash_rt/core/cuda_graph_rebind.py: a graph's kernel nodes set to new parameters in one call
    lib.frt_hy_graph_set_nodes.argtypes = [P, P, ctypes.c_size_t, P, P, ctypes.c_size_t]
    lib.frt_hy_graph_set_nodes.restype = I


class RowsUmmaArgs(ctypes.Structure):
    """frt_hy_rows_umma_args (csrc/hybrid_sm100/rows_umma.h)."""
    _P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    _fields_ = [("format", _I), ("w", _P), ("w_sf", _P), ("R", _I), ("N", _I), ("K", _I), ("mode", _I), ("x", _P),
                ("ldx", _I), ("norm_w", _P), ("eps", _F), ("offset", _F), ("xn", _P), ("ldn", _I), ("pqs", _P),
                ("gs", _P), ("xq", _P), ("xsf", _P), ("xgs", _P), ("y", _P), ("ldy", _I), ("epilogue", _I),
                ("seg_end", _I * 4), ("seg_scale", _F * 4), ("row_scale", _P), ("pdl", _I)]


class AttnRowsTmaArgs(ctypes.Structure):
    """frt_hy_attn_rows_tma_args (csrc/hybrid_sm100/attn_rows_tma.h)."""
    _P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    _fields_ = [("q", _P), ("qkv", _P), ("ldq", _I), ("k_off", _I), ("v_off", _I), ("q_norm", _P), ("k_norm", _P),
                ("k", _P), ("v", _P), ("slots", _I), ("base", _P), ("pos3", _P), ("pos", _P), ("inv_freq", _P),
                ("rot", _I), ("eps", _F), ("out", _P), ("gate", _P), ("ldg", _I), ("o_part", _P), ("ml_part", _P),
                ("R", _I), ("heads", _I), ("kv_heads", _I), ("D", _I), ("chunk", _I), ("max_splits", _I), ("scale", _F),
                ("window", _I), ("causal", _I), ("pdl", _I)]


class GdnLongUmmaArgs(ctypes.Structure):
    """frt_hy_gdn_long_umma_args (csrc/hybrid_sm100/long_rows.h)."""
    _P, _I = ctypes.c_void_p, ctypes.c_int
    _fields_ = [("x", _P), ("ldx", _I), ("rs", _P), ("conv_w", _P), ("conv_state", _P), ("ab", _P), ("ldab", _I),
                ("ab_lo", _I), ("ab_rs", _P), ("neg_exp_a", _P), ("dt_bias", _P), ("rec_state", _P), ("out", _P),
                ("ws", _P), ("R", _I), ("kh", _I), ("vh", _I), ("vb", _I), ("stage", _I), ("pdl", _I)]


def gdn_long_umma(stream: int, pdl: int = 1, **kw):
    """R committed rows of a DeltaNet layer from the input projection's rows on, in two launches on tcgen05: the values
    of frt_hy_gdn_conv_run_rs + frt_hy_gdn_recur_wyf, both states advanced. Fields as in GdnLongUmmaArgs, tensors by
    their address; ws: gdn_long_umma_ws_bytes(R, kh, vh)."""
    a = GdnLongUmmaArgs(pdl=pdl if hy.PDL else 0, **kw)
    rc = hy.lib().frt_hy_gdn_long_umma(ctypes.byref(a), stream)
    if rc:
        raise RuntimeError(f"frt_hy_gdn_long_umma failed ({rc})")


def gdn_long_umma_ws_bytes(R: int, kh: int, vh: int) -> int:
    return int(hy.lib().frt_hy_gdn_long_umma_ws_bytes(R, kh, vh))


def cert_head_tma(cert, int_products: bool = False, boxed: bool = False, keep_rows: bool = False):
    """hy.CertHead `cert` on this target's kernels (the int8 copy streamed by TMA; the same tokens): FP16 products
    (frt_hy_cert_argmax_tma) or integer ones with x in two int8 terms (frt_hy_cert_argmax_i8). Returns cert; one with an
    int4 stage keeps its own entry. boxed: the copy is stored in the order the kernel streams it (256 rows x 128 columns
    at a time, contiguous); the row-major copy is released unless keep_rows. Without it there is no way back: the shared
    entry and boxed=False read the rows, and are refused once they are gone. Graphs captured before keep what they had."""
    if cert is not None and cert.q4 is None:
        if not boxed and cert.q is None:
            raise RuntimeError("cert_head_tma: the row-major copy was released (boxed without keep_rows)")
        cert.entry = "frt_hy_cert_argmax_i8" if int_products else "frt_hy_cert_argmax_tma"
        if boxed and getattr(cert, "q_boxes", None) is None:
            q = cert.q
            n, K = q.shape
            tiles = (n + 255) // 256
            cert.q_boxes = torch.zeros(tiles * 256 * K, dtype=torch.int8, device=q.device)
            for a in range(0, tiles, 64):
                part = q[a * 256:(a + 64) * 256]
                t = (part.shape[0] + 255) // 256
                full = torch.zeros(t * 256, K, dtype=torch.int8, device=q.device)
                full[:part.shape[0]] = part
                cert.q_boxes[a * 256 * K:(a + t) * 256 * K] = full.view(t, 256, K // 128, 128).transpose(1, 2).reshape(-1)
        cert.args.s4 = cert.q_boxes.data_ptr() if boxed else None
        if boxed and not keep_rows:
            cert.q = cert.args.q = None
    return cert


def drafter_block_begin(D, embed_map=None, embed_cache=None):
    """draft()'s first step (the block's rows, their first norm, the anchor's position) of an Ora DFlash 2 drafter D as
    one kernel, frt_hy_df_block_begin: the same values. embed_map / embed_cache: the device copy of some embedding
    rows (OraRtx._embed_hot)."""
    B, H, dev = D.B, D.H, D.dev
    w = D.layers[0]["in_norm"]
    mask = D.mask_embedding.reshape(1, H).contiguous()
    normed = torch.empty_like(mask)                       # the norm of the mask rows: always the same row
    hy.call("frt_hy_rmsnorm_strided", mask.data_ptr(), H, w.data_ptr(), normed.data_ptr(), H, 1, H, D.eps, 0.0,
            torch.cuda.current_stream(dev).cuda_stream, 0)

    def begin():
        hy.call("frt_hy_df_block_begin", D.anchor.data_ptr(), D.anchor_pos.data_ptr(),
                embed_map.data_ptr() if embed_map is not None else None,
                embed_cache.data_ptr() if embed_cache is not None else None, D.embed.data_ptr(), mask.data_ptr(),
                normed.data_ptr(), w.data_ptr(), D.eps, D.x.data_ptr(), D.hb.data_ptr(), D.pos32.data_ptr(), B, H,
                torch.cuda.current_stream().cuda_stream, 1)
    return begin


def attn_rows_tma(stream: int, window: int = -1, pdl: int = 1, **kw):
    """frt_hy_attn_rows_tma: the rows attention of frt_hy_attn_prep + frt_hy_attn_rows_gated (qkv: the projection's
    output) or of frt_hy_attn_ring(_causal) (window >= 0) with the same values. Fields as in AttnRowsTmaArgs."""
    a = AttnRowsTmaArgs(window=window, pdl=pdl if hy.PDL else 0, **kw)
    rc = hy.lib().frt_hy_attn_rows_tma(ctypes.byref(a), stream)
    if rc:
        raise RuntimeError(f"frt_hy_attn_rows_tma failed ({rc})")


# where frt_hy_rows_umma takes its activation operand from (FRT_HY_UMMA_*)
UMMA_Q, UMMA_BF16, UMMA_NORM, UMMA_SILU = 0, 1, 2, 3


def rows_umma(pw, y: torch.Tensor, R: int, epi: int, stream, mode: int, x: torch.Tensor | None = None, norm=None,
              xn: torch.Tensor | None = None, pqs: torch.Tensor | None = None, q=None, pdl: int = 1):
    """One tcgen05 rows GEMM of pw (NVFP4 with its units copy, or FP8) into y [R, N]. The activation operand: q (the
    quantized scratch, mode UMMA_Q) or made in the kernel from BF16 rows x (UMMA_BF16), from their RMSNorm
    (UMMA_NORM, norm = (weight, eps, offset); xn: the normed rows are also written there) or from the SwiGLU of
    x = [gate | up] times pqs (UMMA_SILU) -- NVFP4 on the weight's calibrated act_scale, FP8 as MXFP8."""
    a = RowsUmmaArgs()
    a.format, a.R, a.N, a.K, a.mode = pw.fmt, R, pw.N, pw.K, mode
    if pw.fmt == hy.NVFP4:
        a.w, a.w_sf = pw.units.data_ptr(), pw.units_sf.data_ptr()
        if mode != UMMA_Q:
            a.gs = pw.act_scale.data_ptr()
    else:
        a.w = pw.data.data_ptr()
    if mode == UMMA_Q:
        a.xq, a.xsf = q.xq.data_ptr(), q.xsf.data_ptr()
        if pw.fmt == hy.NVFP4:
            a.xgs = q.xgs.data_ptr()
    else:
        a.x, a.ldx = x.data_ptr(), x.stride(0)
    if mode == UMMA_NORM:
        nw, eps, offset = norm
        a.norm_w, a.eps, a.offset = nw.data_ptr(), eps, offset
        if xn is not None:
            a.xn, a.ldn = xn.data_ptr(), xn.stride(0)
    if mode == UMMA_SILU:
        a.pqs = pqs.data_ptr()
    a.y, a.ldy, a.epilogue = y.data_ptr(), y.stride(0), epi
    for i, (e, sc) in enumerate(zip(pw.seg_end, pw.seg_scale)):
        a.seg_end[i], a.seg_scale[i] = e, sc
    a.row_scale = pw.row_scale.data_ptr() if pw.row_scale is not None else None
    a.pdl = pdl
    rc = hy.lib().frt_hy_rows_umma(ctypes.byref(a), stream.cuda_stream)
    if rc:
        raise RuntimeError(f"frt_hy_rows_umma failed ({rc})")


class RowsUmmaClArgs(ctypes.Structure):
    """frt_hy_rows_umma_cl_args (csrc/hybrid_sm100/rows_umma_cl.h)."""
    _P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    _fields_ = [("format", _I), ("w", _P), ("w_sf", _P), ("R", _I), ("N", _I), ("K", _I), ("xq", _P), ("xsf", _P),
                ("xgs", _P), ("ldx", _I), ("y", _P), ("ldy", _I), ("epilogue", _I), ("seg_end", _I * 4),
                ("seg_scale", _F * 4), ("row_scale", _P), ("ctas", _I), ("pqs", _P), ("gs", _P), ("oq", _P),
                ("osf", _P), ("ogs", _P), ("ldo", _I), ("pdl", _I)]


UMMA_CL_SWIGLU_FP4, UMMA_CL_SWIGLU_BF16 = 16, 17   # FRT_HY_UMMA_CL_SWIGLU_*


def rows_umma_cl(pw, q, y, R: int, epi: int, stream, ctas: int = 0, swiglu=None, pdl: int = 1):
    """One tcgen05 rows GEMM with a CTA cluster per output tile (frt_hy_rows_umma_cl) of pw and the rows q into
    y [R, N]: the quantized scratch for an NVFP4 (with its units copy) or FP8 weight, the BF16 rows [R, K] themselves
    for a BF16 weight; ctas: blocks per tile (0: by the shape). swiglu: pw is [gate | up] and the kernel writes the
    next product's operand in place of y -- (pqs, the next weight's act_scale, its quantized scratch): NVFP4
    (frt_hy_silu_quant_rows_fp4_static's values); (pqs or None, None, BF16 rows [R, N / 2]): BF16
    (frt_hy_silu_mul_scaled's or frt_hy_silu_mul's)."""
    a = RowsUmmaClArgs()
    a.format, a.R, a.N, a.K, a.ctas, a.pdl = pw.fmt, R, pw.N, pw.K, ctas, pdl
    if pw.fmt == hy.BF16:
        a.w, a.xq, a.ldx = pw.data.data_ptr(), q.data_ptr(), q.stride(0)
    else:
        a.xq, a.xsf = q.xq.data_ptr(), q.xsf.data_ptr()
    if pw.fmt == hy.NVFP4:
        a.w, a.w_sf, a.xgs = pw.units.data_ptr(), pw.units_sf.data_ptr(), q.xgs.data_ptr()
    elif pw.fmt == hy.FP8:
        a.w = pw.data.data_ptr()
    if swiglu is not None and swiglu[1] is None:
        pqs, _, o = swiglu
        a.epilogue, a.oq, a.ldo = UMMA_CL_SWIGLU_BF16, o.data_ptr(), o.stride(0)
        a.pqs = pqs.data_ptr() if pqs is not None else None
    elif swiglu is not None:
        pqs, gs, o = swiglu
        a.epilogue, a.pqs, a.gs = UMMA_CL_SWIGLU_FP4, pqs.data_ptr(), gs.data_ptr()
        a.oq, a.osf, a.ogs = o.xq.data_ptr(), o.xsf.data_ptr(), o.xgs.data_ptr()
    else:
        a.y, a.ldy, a.epilogue = y.data_ptr(), y.stride(0), epi
    for i, (e, sc) in enumerate(zip(pw.seg_end, pw.seg_scale)):
        a.seg_end[i], a.seg_scale[i] = e, sc
    a.row_scale = pw.row_scale.data_ptr() if pw.row_scale is not None else None
    rc = hy.lib().frt_hy_rows_umma_cl(ctypes.byref(a), stream.cuda_stream)
    if rc:
        raise RuntimeError(f"frt_hy_rows_umma_cl failed ({rc})")


class RowsUmmaClE4m3Args(ctypes.Structure):
    """frt_hy_rows_umma_cl_e4m3_args (csrc/hybrid_sm100/rows_umma_cl_e4m3.h)."""
    _P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    _fields_ = [("w", _P), ("x", _P), ("ldx", _I), ("R", _I), ("N", _I), ("K", _I), ("norm_w", _P), ("eps", _F),
                ("offset", _F), ("y", _P), ("ldy", _I), ("epilogue", _I), ("seg_end", _I * 4), ("seg_scale", _F * 4),
                ("row_scale", _P), ("ctas", _I), ("pdl", _I)]


E4M3_NORM_ROWS = 4   # FRT_HY_UMMA_E4M3_NORM_ROWS


def rows_umma_cl_e4m3(pw, x: int, ldx: int, y: int, ldy: int, R: int, epi: int, stream, ctas: int = 0, norm=None,
                      pdl: int = 1):
    """One tcgen05 rows GEMM of an FP8 weight pw with BF16 rows (frt_hy_rows_umma_cl_e4m3): the product of the shared
    rows GEMM, its FP32 sums in another order. x [R, ldx], y [R, ldy]: device addresses, as hy.RowsGemm takes them;
    ctas: blocks per output tile (0: by the shape); norm = (weight, eps, offset): of the rows' RMSNorm
    (frt_hy_rmsnorm_strided's values, R <= E4M3_NORM_ROWS)."""
    a = RowsUmmaClE4m3Args()
    a.w, a.x, a.ldx, a.R, a.N, a.K = pw.data.data_ptr(), x, ldx, R, pw.N, pw.K
    if norm is not None:
        a.norm_w, a.eps, a.offset = norm[0].data_ptr(), norm[1], norm[2]
    a.y, a.ldy, a.epilogue, a.ctas, a.pdl = y, ldy, epi, ctas, pdl
    for i, (e, sc) in enumerate(zip(pw.seg_end, pw.seg_scale)):
        a.seg_end[i], a.seg_scale[i] = e, sc
    a.row_scale = pw.row_scale.data_ptr() if pw.row_scale is not None else None
    rc = hy.lib().frt_hy_rows_umma_cl_e4m3(ctypes.byref(a), hy.stream_handle(stream))
    if rc:
        raise RuntimeError(f"frt_hy_rows_umma_cl_e4m3 failed ({rc})")


# the long rows' cuBLASLt products: 1: the algorithms recorded on this card with the installed cuBLASLt version, when
# lt_tables.py has them (the values of the vendor heuristic's choice, a B200's 1069-row observation of the unquantized
# release 11.6 -> 10.9 ms of products); 0: the heuristic's choice. FRT_HY_LT_TABLE (a file) takes its place
LT_TABLE = int(os.environ.get("FRT_SM100_LT_TABLE", "1"))
# On for NVFP4 weights (1) by default; against frt_hy_rows_umma another split of a tile's K, so another order of the
# FP32 sums (on the W4A4 products of the checkpoint the two gave the same bits): the tcgen05 rows
# calls of NVFP4 weights (1) and of FP8 weights (2) take their operand from the quantization kernels and run with a CTA
# cluster per output tile (csrc/hybrid_sm100/rows_umma_cl.cu); which calls are tcgen05 rows calls stays with
# LinearOptions.fp4_rows / fp8_rows and UMMA_MAX_ROWS. 4: so do the calls of up to 16 rows of BF16 weights, on the BF16
# rows as they are, in place of the shared rows GEMM; without this bit a model asks for them from a number of rows on
# (LinearOptions.bf16_cluster_rows). The bits add up. Read when the library is bound
UMMA_CLUSTER = int(os.environ.get("FRT_SM100_UMMA_CLUSTER", "1"))
# ... from this many rows on; the calls of fewer rows keep the kernels they have with UMMA_CLUSTER = 0. 1 (every call) or
# 13 and more (a verification round's): a limit in between splits the row counts of the shared passes (1..4 in an action
# turn, 3, 6, 9 or 12 in a tail) over two kernels, and a session's rows then have other bits in company than alone
UMMA_CLUSTER_MIN_ROWS = int(os.environ.get("FRT_SM100_UMMA_CLUSTER_MIN_ROWS", "1"))
# the cluster kernel's copies and MMAs issued by an elected lane of a warp that walks as a whole, without the loops over the
# lanes the compiler wraps them in otherwise (csrc/hybrid_sm100/rows_umma_cl_elect.cu; the same values): every NVFP4
# product 0.4 to 0.7 us shorter on a B200 (gate|up 12.2 -> 11.5 us, out 5.5 -> 4.9 at one row), an action turn 8.11 -> 7.97
# ms. 0: issued by lane 0. Read when the library is bound
UMMA_CLUSTER_ELECT = bool(int(os.environ.get("FRT_SM100_UMMA_CLUSTER_ELECT", "1")))
# frt_hy_rows_umma on a given NVFP4 operand as a dependent launch (same values; 0: as the shared layer launches its own
# rows kernel, after the operand's kernel has finished)
UMMA_GIVEN_PDL = int(os.environ.get("FRT_SM100_UMMA_GIVEN_PDL", "0"))
# with UMMA_CLUSTER's NVFP4 bit: gate|up's epilogue writes down's NVFP4 operand (the values of the SwiGLU + quantization
# kernel between the two, which is then not launched)
UMMA_SWIGLU = bool(int(os.environ.get("FRT_SM100_UMMA_SWIGLU", "1")))
# ... up to this many rows: an action turn gains (8.76 -> 8.48 ms); at 16 rows a verification round gains too once the
# certificate head waits for the kernel before it (CERT_PDL = 0; with the head as dependent launches the round loses
# what the epilogue saves: 4.38 -> 4.49 ms)
UMMA_SWIGLU_MAX_ROWS = int(os.environ.get("FRT_SM100_UMMA_SWIGLU_MAX_ROWS", "16"))
# A verification round's certificate head after the kernel before it has finished (0) or as dependent launches (1; same
# values). As dependent launches its long kernel starts while the last layer's product still holds SMs and keeps the
# placement it gets: 347 to 479 us by what runs before it, 340 when it waits. With the epilogue above at 16 rows a round
# takes 3.61 -> 3.51 ms
CERT_PDL = int(os.environ.get("FRT_SM100_CERT_PDL", "0"))
# VALUE-CHANGING (the order of the FP32 sums): the FP8 weights of the rows calls that keep BF16 activations (the
# projections of the NVFP4 pair, every weight of the FP8 pair) on tcgen05 with a CTA cluster per output tile
# (csrc/hybrid_sm100/rows_umma_cl_e4m3.cu) in place of the shared rows GEMM; 0: that GEMM. On a B200 a qkvz product of 16
# rows 20.9 -> 13.2 us, a verification round 3.61 -> 3.44 ms. A call that streams a weight's NVFP4 image
# (PackedWeight.rows_copy: the action passes) keeps it; FRT_ORA_DECODE_FP4=0 makes no images, and those calls run here
# on the checkpoint's own FP8 weights
UMMA_E4M3 = bool(int(os.environ.get("FRT_SM100_UMMA_E4M3", "1")))
# ... from this many rows on. 1 (the default): every row count, and with it the action passes, which then run on the
# checkpoint's own FP8 weights (ora_sm100_options makes no NVFP4 images of them): an action turn 8.11 -> 7.51 ms with
# the NVFP4 pair, 13.6 -> 9.1 ms with the FP8 pair. Against the tree without the kernel, teacher-forced on 48 held-out
# turns, the action slots' top-1 agrees on 0.651 (a 2^-9 perturbation of the tower's output: 0.547) and the text rows'
# on 0.952 (0.948); in the official closed loop, three tasks x ten seeds, 24 of 30 episodes succeed against 22 of 30.
# 13: the verification rounds and the drafter's 16-row calls alone (routes and action slots keep their bits). A value
# in between would put a session's own tail and a shared one on two kernels
UMMA_E4M3_MIN_ROWS = int(os.environ.get("FRT_SM100_UMMA_E4M3_MIN_ROWS", "1"))
# ... with the RMSNorm before it inside the kernel up to this many rows (at most E4M3_NORM_ROWS; the same values)
UMMA_E4M3_NORM = int(os.environ.get("FRT_SM100_UMMA_E4M3_NORM", "4"))
# the activation operand of the W4A4 (static scale) and W8A8 rows calls is made inside the GEMM kernel (same values as
# the quantization kernels before it); 0: those kernels, then the GEMM on their operand
INLINE = bool(int(os.environ.get("FRT_SM100_UMMA_INLINE", "1")))
# The tcgen05 rows GEMMs take calls of at most this many rows: the action turn's (one row; 2..4 when sessions share
# it) and the tail's (3 rows; 6, 9 or 12 when sessions share it -- a row has the bits of its own 3-row call only
# from the same kernel, and the official isolation test fails where the shared tails take another) and a verification
# round's 16 (12: the round keeps the long-row path, cuBLASLt W4A4).
UMMA_MAX_ROWS = int(os.environ.get("FRT_SM100_UMMA_MAX_ROWS", "16"))
# ... and make the operand inside the kernel up to this many rows: with more, a block spends more on the rows'
# operand than the kernel before it would (a 16-row verification round: 9.2 ms against 5.0 ms on the long-row path)
INLINE_MAX_ROWS = int(os.environ.get("FRT_SM100_UMMA_INLINE_MAX_ROWS", "8"))


# The rows GEMMs over BF16 weights (the unquantized release: the shared kernel, weight and activation as stored) are
# not dependent launches on this card. Launched while the kernel before them still runs, their blocks take the SMs'
# slots early and an action turn of four one-row passes over the 13.8 GB of decoder weights takes 23.3 ms; launched
# after it, 15.3 ms (the kernels alone: 2.7 ms a pass either way). 1: dependent launches, as LinearOptions says
BF16_ROWS_PDL = int(os.environ.get("FRT_SM100_BF16_ROWS_PDL", "0"))


class RowsE4m3(hy.RowsGemm):
    """hy.RowsGemm of an FP8 weight with the calls UMMA_E4M3 names on frt_hy_rows_umma_cl_e4m3."""

    def takes(self, R: int) -> bool:
        return (UMMA_E4M3 and UMMA_E4M3_MIN_ROWS <= R <= hy.Linear.ROWS_MAX and self.w.K % 128 == 0
                and not hy._use_copy(self.w, R, self.opt))

    def __call__(self, x, ldx, y, ldy, R, epilogue=hy.EPI_BF16, stream=None, pdl=1):
        if not self.takes(R) or x % 16 or ldx % 8:
            return super().__call__(x, ldx, y, ldy, R, epilogue, stream, pdl)
        rows_umma_cl_e4m3(self.w, x, ldx, y, ldy, R, epilogue, stream, pdl=pdl if hy.PDL else 0)

    def call_norm(self, x, ldx, y, ldy, R, norm, epilogue=hy.EPI_BF16, stream=None, pdl=1):
        if not self.takes(R) or R > E4M3_NORM_ROWS or x % 16 or ldx % 8 or norm[0].data_ptr() % 16:
            return super().call_norm(x, ldx, y, ldy, R, norm, epilogue, stream, pdl)
        rows_umma_cl_e4m3(self.w, x, ldx, y, ldy, R, epilogue, stream, norm=norm, pdl=pdl if hy.PDL else 0)


class Linear(hy.Linear):
    """hy.Linear on SM 10.0: the rows calls that quantize their activations (LinearOptions.fp4_rows with the
    checkpoint's static scales, LinearOptions.fp8_rows) are one kernel each, with the operand -- and the RMSNorm or
    SwiGLU before it -- made by the GEMM's blocks for the columns they multiply (frt_hy_rows_umma)."""

    def __init__(self, packed: list, *args, **kwargs):
        super().__init__(packed, *args, **kwargs)
        self.parts = [RowsE4m3(g.w, g.opt) if g.w.fmt == hy.FP8 else g for g in self.parts]
        if not BF16_ROWS_PDL:
            for gm in self.parts:
                if gm.w.fmt == hy.BF16:
                    gm.opt = dataclasses.replace(gm.opt, gemm_pdl_rows=0)

    def _fp4_rows(self, pw, R: int) -> bool:
        return R <= UMMA_MAX_ROWS and super()._fp4_rows(pw, R)

    def _fp8_rows(self, pw, R: int) -> bool:
        return R <= UMMA_MAX_ROWS and super()._fp8_rows(pw, R)

    def _inline(self, R: int) -> bool:
        if R >= UMMA_CLUSTER_MIN_ROWS and any(UMMA_CLUSTER & (1 if p.w.fmt == hy.NVFP4 else 2) for p in self.parts):
            return False   # the cluster kernel takes a given operand
        return INLINE and R <= INLINE_MAX_ROWS and all(
            self._fp8_rows(p.w, R) or (self._fp4_rows(p.w, R) and self._static(p.w)) for p in self.parts)

    def _each(self, y, R, epi, stream, mode, **kw):
        s = stream or torch.cuda.current_stream()
        col = 0
        for gm in self.parts:
            rows_umma(gm.w, y[:, col:col + gm.w.N], R, epi, s, mode, **kw)
            col += gm.w.N

    def _bf16_cluster(self, R: int) -> bool:
        lo = UMMA_CLUSTER_MIN_ROWS if UMMA_CLUSTER & 4 else self.opt.bf16_cluster_rows   # (0: the model did not ask)
        return 0 < lo <= R <= self.ROWS_MAX and all(p.w.fmt == hy.BF16 and p.w.K % 64 == 0 for p in self.parts)

    def __call__(self, x, y, R, epi=hy.EPI_BF16, stream=None):
        if self._bf16_cluster(R) and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0:
            s, col = stream or torch.cuda.current_stream(), 0
            for gm in self.parts:
                rows_umma_cl(gm.w, x, y[:, col:col + gm.w.N], R, epi, s)
                col += gm.w.N
            return
        if not self._inline(R):
            return super().__call__(x, y, R, epi, stream)
        self._each(y, R, epi, stream, UMMA_BF16, x=x)

    def norm_ok(self, R: int) -> bool:
        if self._bf16_cluster(R):   # the norm on its own kernel, then the rows
            return False
        if self._inline(R):
            return all(p.w.K <= 5120 for p in self.parts)
        if all(isinstance(p, RowsE4m3) and p.takes(R) and not self._fp8_rows(p.w, R) for p in self.parts):
            return self.opt.rows_norm and R <= min(UMMA_E4M3_NORM, E4M3_NORM_ROWS) and all(
                p.w.K <= 5120 for p in self.parts)
        return super().norm_ok(R)

    # The activation inside a product (LinearOptions.rows_swiglu, rows_silu) is a form of the shared rows GEMM, up to a
    # number of rows. Where the cluster kernel takes this weight's products those forms would put a session's three tail
    # rows on the one kernel and the six to twelve of a shared tail on the other, whose sums run in another order: the
    # cluster kernel's own epilogue takes rows_swiglu's place (the bits of its product and the activation kernel, so the
    # limit is a choice of speed alone), and the activation in front of down stays the activation kernel's.
    def swiglu_ok(self, R: int) -> bool:
        if self._bf16_cluster(R):
            return R <= self.opt.rows_swiglu and len(self.parts) == 1 and self.parts[0].w.N % 256 == 0
        return super().swiglu_ok(R)

    def call_swiglu(self, x, pqs, act, R, norm=None, stream=None):
        if not self._bf16_cluster(R):
            return super().call_swiglu(x, pqs, act, R, norm, stream)
        if norm is not None:
            raise ValueError("call_swiglu: the cluster kernel takes normed rows (norm_ok)")
        rows_umma_cl(self.parts[0].w, x, None, R, 0, stream or torch.cuda.current_stream(), swiglu=(pqs, None, act))

    def silu_ok(self, R: int) -> bool:
        return not self._bf16_cluster(R) and super().silu_ok(R)

    def call_norm(self, h, y, R, norm, epi=hy.EPI_BF16, stream=None):
        if not self._inline(R):
            return super().call_norm(h, y, R, norm, epi, stream)
        self._each(y, R, epi, stream, UMMA_NORM, x=h, norm=norm)

    def rows_gu_ok(self, R: int) -> bool:
        return not self._inline(R) and super().rows_gu_ok(R)

    def fp4_static_ok(self, R: int) -> bool:   # the operand kernels of that path are inside the GEMM here
        return not self._inline(R) and super().fp4_static_ok(R)

    def swiglu_fp4_ok(self, down, R: int) -> bool:
        """call_swiglu_fp4 applies: this is [gate | up] and `down` reads its activation, both W4A4 at R rows on their
        static scales, with the cluster kernel and UMMA_SWIGLU on."""
        return (UMMA_SWIGLU and bool(UMMA_CLUSTER & 1) and UMMA_CLUSTER_MIN_ROWS <= R <= UMMA_SWIGLU_MAX_ROWS
                and self.fp4_static_ok(R) and down.fp4_static_ok(R)
                and self.parts[0].w.N == 2 * down.parts[0].w.K)

    def call_swiglu_fp4(self, down, pqs, R: int, stream=None):
        """[gate | up] of the operand in fp4_operand() straight into the operand down.call_quantized reads: the values
        of call_quantized into BF16 rows, then frt_hy_silu_quant_rows_fp4_static; requires swiglu_fp4_ok(down, R)."""
        pw, dw = self.parts[0].w, down.parts[0].w
        rows_umma_cl(pw, self.fp4_operand(pw.data.device), None, R, 0, stream or torch.cuda.current_stream(),
                     swiglu=(pqs, dw.act_scale, down.fp4_operand(dw.data.device)))

    def call_operand(self, y, R, epi=hy.EPI_BF16, stream=None):   # both formats launched dependent
        q = (hy._mx8_scratch if self._fp8_rows(self.parts[0].w, R) else hy._fp4_scratch)(self.K, y.device)
        self._each(y, R, epi, stream, UMMA_Q, q=q)

    def mlp_down(self, gu, pqs, y, R, epi, stream=None) -> bool:
        """hy.Linear.mlp_down; at R <= 16 rows the down projection takes bf16(silu(g) * u * pqs) of gu inside its
        kernel."""
        if R > self.ROWS_MAX or not self._inline(R):
            return super().mlp_down(gu, pqs, y, R, epi, stream)
        self._each(y, R, epi, stream, UMMA_SILU, x=gu, pqs=pqs)
        return True
