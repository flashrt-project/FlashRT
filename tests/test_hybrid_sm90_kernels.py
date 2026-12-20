"""The hybrid library on SM 9.0 (H100 / H200) against the sm_90a build (libflashrt_hybrid_sm90.so):

- the kernel tests the SM 8.0 build runs (tests/test_hybrid_sm80_kernels.py: the hybrid library's own tests and the
  SM80 long-row kernels), here on the same sources compiled for sm_90a;
- the SM90 long-row GEMM (csrc/hybrid_sm90/gemm.cu: warpgroup MMA, operands and output by TMA) against the SM80
  kernel: the same bits, INT8 and BF16, at every tile, with ragged edges, and nothing written outside the output.
"""
import functools

import pytest
import torch

from flash_rt.hardware.rtx import hybrid_sm80, hybrid_sm90

ON_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0) and hybrid_sm90.available()
if ON_SM90:
    hybrid_sm90.bind()

import test_hybrid_sm80_kernels as _t80  # noqa: E402

_NEEDS_FP4 = ("SM 9.0 has no FP4 format", "frt_hy_lt_gemm failed (27)", "frt_hy_rows_fp4 failed (2)")


def _on_sm90(fn):
    @functools.wraps(fn)
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except RuntimeError as e:
            if any(s in str(e) for s in _NEEDS_FP4):
                pytest.skip("needs the FP4 format or a block-scaled GEMM (not on SM 9.0)")
            raise
    return run


_SM80_ONLY = ("test_rows_fp4_refuses_sm80", "test_quantizers_refused_by_name")
for _k, _v in vars(_t80).items():
    if _k.startswith("test_") and callable(_v) and _k not in _SM80_ONLY:
        globals()[_k] = _on_sm90(_v)
    elif hasattr(_v, "_pytestfixturefunction") or type(_v).__name__ == "FixtureFunctionDefinition":
        globals()[_k] = _v

pytestmark = pytest.mark.skipif(not ON_SM90, reason="needs an SM 9.0 GPU and libflashrt_hybrid_sm90.so")


def test_rows_fp4_refuses_sm90():
    """The warp-level block-scaled MMA does not exist on SM 9.0: the rows FP4 GEMM returns 2 instead of launching."""
    import ctypes
    hy = hybrid_sm90.bind()
    a = hy.RowsFp4Args()
    a.R, a.N, a.K = 1, 16, 64
    assert hy.lib().frt_hy_rows_fp4(ctypes.byref(a), None) == 2


def test_quantizers_refused_by_name():
    hy = hybrid_sm90.bind()
    for name in hybrid_sm80.QUANT_ENTRIES:
        with pytest.raises(RuntimeError, match="SM 9.0 has no FP4 format"):
            hy.call(name)


def _tiles(M):
    """0 (by shape) and every tile whose groups cover the rows' case."""
    return [0, 1128, 1256, 2192, 2256, 3128, 3192, 3256]


@pytest.mark.parametrize("M,N,K", [(17, 4096, 4096), (100, 136, 256), (920, 4096, 12288), (1024, 12352, 4096),
                                   (333, 10240, 1152 + 128), (64, 24576, 4096), (193, 520, 64), (1, 8, 64)])
def test_gemm90_bf16_is_the_sm80_gemm(M, N, K):
    """One FP32 accumulator per output, k ascending in 16-element steps: wgmma sums a step as mma.sync does, so the
    SM90 GEMM gives the SM80 GEMM's bits at every tile, with scale, bias and both epilogues; rows and columns past
    the output are left as they were."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    w, x = _t80._operands(M, N, K)
    g = torch.Generator(device="cuda").manual_seed(M * N + K)
    sc = torch.rand(N, device="cuda", generator=g) + 0.5
    bias = torch.randn(N, device="cuda", generator=g).to(torch.bfloat16)
    base = torch.randn(M + 2, N + 8, device="cuda", generator=g).to(torch.bfloat16)
    for scale, b, epi in ((sc, None, hy.EPI_BF16), (None, bias, hy.EPI_BF16), (sc, None, hy.EPI_ADD),
                          (None, bias, hy.EPI_ADD), (None, None, hy.EPI_BF16)):
        ref = base.clone()
        hybrid_sm80.gemm_bf16(w, x, ref, M, N, K, scale, epi, bias=b)
        for tile in _tiles(M):
            y = base.clone()
            hybrid_sm90.gemm_bf16(w, x, y, M, N, K, scale, epi, tile, bias=b)
            assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), (tile, epi)


@pytest.mark.parametrize("M,N,K", [(17, 1024, 4096), (920, 4096, 12288), (333, 2048, 256), (200, 24576, 4096),
                                   (917, 12352, 4096), (65, 264, 128), (129, 8, 384)])
@pytest.mark.parametrize("two", [True, False])
def test_gemm90_s8_is_the_sm80_gemm(M, N, K, two):
    """INT8: exact integer sums and the SM80 kernel's FP32 epilogue operation by operation -- the same bits at every
    tile, with and without the second group, both epilogues; nothing written outside the output."""
    import ctypes
    hy, w, x, pw = _t80._s8_inputs(M, N, K, M + N + K + 1)
    d = hybrid_sm80.s8_scratch(M, K, N, "cuda")
    hybrid_sm80.s8_operands(x, M, K, d)
    hybrid_sm80.s8_image(pw)
    lib = hy.lib()
    rc = lib.frt_hy_s8_outlier_weights_packed(pw.s8_wt.data_ptr(), pw.s8_st.data_ptr() if pw.s8_st is not None else None,
                                              pw.fmt, pw.N, d.idx.data_ptr(), hybrid_sm80.scale_vector(pw).data_ptr(),
                                              d.wo.data_ptr(), d.wos.data_ptr(), None)
    assert rc == 0
    base = torch.randn(M + 2, N + 8, device="cuda").to(torch.bfloat16)

    def run(entry, y, epi, tile):
        a = hybrid_sm80.GemmS8Args(pw.s8_q.data_ptr(), pw.s8_ws.data_ptr(), d.xq.data_ptr(), d.xs.data_ptr(), pw.K, M,
                                   pw.N, pw.K, d.wo.data_ptr() if two else None, d.wos.data_ptr(),
                                   d.xo.data_ptr() if two else None, d.xos.data_ptr(), y.data_ptr(), y.stride(0), epi,
                                   tile)
        assert entry(ctypes.byref(a), None) == 0

    for epi in (hy.EPI_BF16, hy.EPI_ADD):
        ref = base.clone()
        run(lib.frt_hy_gemm_s8, ref, epi, 0)
        for tile in _tiles(M):
            y = base.clone()
            run(lib.frt_hy_gemm90_s8, y, epi, tile)
            assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), (tile, epi)


def test_gemm90_falls_back():
    """A call the SM90 kernel does not take (an output whose rows are not a multiple of 16 bytes apart) runs the SM80
    kernel: the same result either way."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    import ctypes
    M, N, K = 40, 256, 256
    w, x = _t80._operands(M, N, K)
    a = hybrid_sm80.GemmBf16Args(w.data_ptr(), x.data_ptr(), x.stride(0), M, N + 4, K, 0, N, None, hy.EPI_BF16, 0, None)
    assert hy.lib().frt_hy_gemm90_bf16(ctypes.byref(a), None) == 1      # N % 8 != 0: refused, nothing launched
    y, ref = (torch.zeros(M, N, dtype=torch.bfloat16, device="cuda") for _ in range(2))
    hybrid_sm90.gemm_bf16(w, x, y, M, N, K)
    hybrid_sm80.gemm_bf16(w, x, ref, M, N, K)
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("M,N,K,fmt,tile", [(917, 24576, 4096, 1, 3256), (917, 4096, 12288, 1, 2256),
                                            (917, 12352, 4096, 2, 3256), (917, 4096, 4096, 2, 2256),
                                            (3192, 1152, 4352, 0, 2256), (3192, 4352, 1152, 0, 3192),
                                            (40, 4096, 4096, 1, None), (100, 3456, 1152, 0, None)])
def test_gemm90_plan(M, N, K, fmt, tile):
    """The tile of a shape: the least waves x block time on this card (formats 0 BF16, 1 INT8, 2 FP8). On an H100
    (132 SMs): 917 x 24576 keeps 192 x 256; 917 x 4096 takes 128 x 256 (128 blocks fill the SMs, 80 of 192 x 256 do
    not); the tower's 3192 x 4352 takes 192 x 192 (3 waves of smaller blocks). Never more groups than rows."""
    import ctypes
    hy = hybrid_sm90.bind()
    blocks = ctypes.c_int()
    t = hy.lib().frt_hy_gemm90_plan(M, N, K, fmt, ctypes.byref(blocks))
    groups, cols = t // 1000, t % 1000
    assert groups in (1, 2, 3) and cols in (128, 192, 256) and 64 * (groups - 1) < M
    assert blocks.value == -(-M // (64 * groups)) * -(-N // cols)
    if tile is not None and torch.cuda.get_device_properties(0).multi_processor_count == 132:
        assert t == tile


def _fp8_inputs(M, N, K, seed, outlier=0.0):
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    x = torch.randn(M + 2, K, device="cuda", generator=g)
    if outlier:
        x[:, 5] *= outlier
    if M > 2:
        x[2] = 0                                   # a zero row
    return hy, hy.pack_fp8_rows(w), x.to(torch.bfloat16)


def _e4m3_reference(x):
    """frt_hy_e4m3_quant_rows in PyTorch: per row m = max |x|, xs = m / 448, xq = e4m3(x * (448 / m))."""
    xf = x.float()
    mx = xf.abs().amax(1)
    inv = torch.where(mx > 0, torch.full_like(mx, 448.0) / mx, torch.zeros_like(mx))
    return (xf * inv[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn), mx / torch.full_like(mx, 448.0)


@pytest.mark.parametrize("M,K", [(1, 16), (17, 4096), (920, 12288), (333, 1280)])
def test_e4m3_quant_rows(M, K):
    """The FP8 activations of the "fp8" long rows: one scale per row from its maximum, round to nearest even,
    saturating -- bit for bit the PyTorch form, a zero row included."""
    hy, _, x = _fp8_inputs(M, 16, K, M + K, outlier=300.0)
    xq = torch.full((M + 1, K + 16), 77, dtype=torch.uint8, device="cuda")
    xs = torch.full((M + 1,), 7.0, device="cuda")
    assert hy.lib().frt_hy_e4m3_quant_rows(x.data_ptr(), x.stride(0), M, K, xq.data_ptr(), xq.stride(0), xs.data_ptr(),
                                           None) == 0
    q, s = _e4m3_reference(x[:M])
    assert torch.equal(xq[:M, :K], q.view(torch.uint8)) and torch.equal(xs[:M], s)
    assert (xq[M:] == 77).all() and (xq[:, K:] == 77).all() and xs[M] == 7.0


@pytest.mark.parametrize("M,N,K", [(17, 1024, 4096), (920, 4096, 12288), (333, 2048, 256), (200, 24576, 4096),
                                   (65, 264, 128)])
def test_gemm90_e4m3(M, N, K):
    """frt_hy_gemm90_e4m3: the weight's own E4M3 codes against E4M3 activations on the FP8 tensor cores, times both
    row scales. The same bits at every tile (one accumulator per output, k ascending); against the FP64 product of
    the same operands within a thousandth for operands of one magnitude; FRT_HY_EPI_ADD adds it as the rows GEMM
    does; nothing written outside the output."""
    import ctypes
    hy, pw, x = _fp8_inputs(M, N, K, M + N + K)
    d = hybrid_sm80.s8_scratch(M, K, N, "cuda")
    base = torch.randn(M + 2, N + 8, device="cuda").to(torch.bfloat16)
    y = base.clone()
    hybrid_sm90.gemm_e4m3(pw, x, d, y, M, hy.EPI_BF16)
    q, s = _e4m3_reference(x[:M])
    assert torch.equal(d.xq[:M * K].view(M, K), q.view(torch.uint8))
    sc = hybrid_sm80.scale_vector(pw)
    rows = min(M, 48)
    exact = (q[:rows].double() @ pw.data.view(torch.float8_e4m3fn).view(N, K).double().t()) \
        * (s[:rows, None] * sc[None]).double()
    assert ((y[:rows, :N].double() - exact).pow(2).sum() / exact.pow(2).sum()).sqrt().item() < 4e-3   # (+ BF16 rounding)
    assert torch.equal(y[M:], base[M:]) and torch.equal(y[:, N:], base[:, N:])
    for tile in (1128, 2192, 3256, 2256):
        yt = base.clone()
        hybrid_sm90.gemm_e4m3(pw, x, d, yt, M, hy.EPI_BF16, tile)
        assert torch.equal(yt.view(torch.int16), y.view(torch.int16)), tile
    y2 = base.clone()
    hybrid_sm90.gemm_e4m3(pw, x, d, y2, M, hy.EPI_ADD)
    assert torch.equal(y2[:M, :N], (base[:M, :N].float() + y[:M, :N].float()).to(torch.bfloat16))
    assert torch.equal(y2[M:], base[M:]) and torch.equal(y2[:, N:], base[:, N:])
    a = hybrid_sm80.GemmS8Args(pw.data.data_ptr(), sc.data_ptr(), d.xq.data_ptr(), d.xs.data_ptr(), K, M, N, K,
                               d.wo.data_ptr(), d.wos.data_ptr(), d.xo.data_ptr(), d.xos.data_ptr(), y.data_ptr(),
                               y.stride(0), hy.EPI_BF16, 0)
    assert hy.lib().frt_hy_gemm90_e4m3(ctypes.byref(a), None) == 1          # a second group: not this kernel's


def test_e4m3_step_precision():
    """What the FP8 tensor cores keep inside one 32-element step (measured on an H100; recorded here so that a card
    that sums differently shows up): a product about 2^13 times smaller than the step's largest is dropped, the same
    products in another step are summed exactly."""
    import ctypes
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    E = torch.float8_e4m3fn

    def run(x, w):
        K = x.numel()
        xq = x.to(E).view(1, K).contiguous()
        wq = torch.zeros(8, K, dtype=E, device="cuda")
        wq[0] = w.to(E)
        y = torch.zeros(1, 8, dtype=torch.bfloat16, device="cuda")
        one = torch.ones(8, device="cuda")
        a = hybrid_sm80.GemmS8Args(wq.data_ptr(), one.data_ptr(), xq.data_ptr(), one.data_ptr(), K, 1, 8, K, None,
                                   None, None, None, y.data_ptr(), 8, hy.EPI_BF16, 0)
        assert hy.lib().frt_hy_gemm90_e4m3(ctypes.byref(a), None) == 0
        return float(y[0, 0])

    def case(big, small, where):
        x, w = (torch.zeros(128, device="cuda") for _ in range(2))
        x[0] = big; w[0] = big; x[1] = big; w[1] = -big          # two large products that cancel
        x[where] = small; w[where] = 1.0                           # 30 small ones
        return run(x, w)

    same, other = slice(2, 32), slice(32, 62)
    assert case(64.0, 1.0, same) == 30.0 and case(8.0, 2 ** -6, same) == 30 * 2 ** -6      # 2^12 below: kept
    assert case(448.0, 1.0, other) == 30.0 and case(448.0, 2 ** -9, other) == 30 * 2 ** -9  # another step: exact
    if torch.cuda.get_device_properties(0).multi_processor_count == 132:                    # H100 / H200
        assert case(448.0, 1.0, same) == 0.0 and case(64.0, 0.25, same) == 0.0              # 2^14 below: dropped


def test_fp8_long_rows():
    """hybrid_sm90.Linear in the "fp8" mode: an FP8 weight's long rows are frt_hy_gemm90_e4m3 on its own codes, an
    NVFP4 weight's the INT8 operands (hybrid_sm80's "s8"); nothing but the row scales is made for the FP8 weight."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    was80, was90 = hybrid_sm80.LONG, hybrid_sm90._FP8_LONG
    hybrid_sm80.LONG, hybrid_sm90._FP8_LONG = "s8", True
    try:
        assert hybrid_sm90.long_mode() == "fp8"
        M, N, K = 40, 512, 1024
        _, pw, x = _fp8_inputs(M, N, K, 5, outlier=100.0)
        opt = hy.LinearOptions(nvfp4_long="w4a16", fp8_long="w8a16", lt_split_k=-1, lt_nvfp4_from=17)
        lin = hybrid_sm90.prepare_long(hybrid_sm90.Linear([pw], 16, hy.PrefillScratch(64, K, N), opt=opt))
        assert getattr(pw, "s8_q", None) is None and getattr(pw, "bf16", None) is None
        y, ref = (torch.zeros(M, N, dtype=torch.bfloat16, device="cuda") for _ in range(2))
        lin(x, y, M, hy.EPI_BF16)
        hybrid_sm90.gemm_e4m3(pw, x, hybrid_sm80.s8_scratch(M, K, N, "cuda"), ref, M, hy.EPI_BF16)
        assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
        g = torch.Generator(device="cuda").manual_seed(6)
        p4 = hy.pack_nvfp4((torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16))
        lin4 = hybrid_sm90.prepare_long(hybrid_sm90.Linear([p4], 16, hy.PrefillScratch(64, K, N), opt=opt))
        assert getattr(p4, "s8_q", None) is not None
        d = hybrid_sm80.s8_scratch(M, K, N, "cuda")
        lin4(x, y, M, hy.EPI_BF16)
        hybrid_sm80.s8_operands(x, M, K, d)
        hybrid_sm80.gemm_s8(p4, d, ref, M, hy.EPI_BF16)
        assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
    finally:
        hybrid_sm80.LONG, hybrid_sm90._FP8_LONG = was80, was90


def test_long_row_modes_sm90():
    """SM 9.0 adds "fp8" to the SM 8.0 modes; one mode per process, fixed once weights were prepared."""
    assert hybrid_sm90.LONG_MODES == ("s8", "bf16", "fp8") and hybrid_sm90.long_mode() in hybrid_sm90.LONG_MODES
    hybrid_sm90.set_long_rows(hybrid_sm90.long_mode())     # the current mode: nothing to change
    with pytest.raises(ValueError):
        hybrid_sm90.set_long_rows("fp4")


def _fp16_rows(rows, K, seed):
    """BF16 activations whose magnitudes are FP16 values ([2^-17, 65504] or zero), one channel far above the rest."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, K, device="cuda", generator=g) * torch.exp(0.7 * torch.randn(K, device="cuda", generator=g))
    x[:, 3] *= 500.0
    x = x.to(torch.bfloat16)
    a = x.float().abs()
    x = torch.where((a < 2.0 ** -17) & (a > 0), torch.zeros_like(x), x)
    return x.float().clamp(-65504, 65504).to(torch.bfloat16)


@pytest.mark.parametrize("N,K", [(4096, 4096), (24576, 4096), (4096, 12288), (1008, 1280), (16, 128)])
def test_rows_f16_is_the_rows_gemm(N, K):
    """FP8 weights through the FP16 tensor-core format: while every activation is an FP16 value the rows GEMM's
    bits -- every row count (1..16: both tile shapes and the K split), every epilogue, and the norm-fused form."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    g = torch.Generator(device="cuda").manual_seed(N + K)
    pw = hy.pack_fp8_rows((torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16))
    opt = hy.LinearOptions()
    new, old = hybrid_sm90.RowsGemm(pw, opt), hy.RowsGemm(pw, opt)
    x = _fp16_rows(16, K, N)
    for R in (1, 2, 4, 5, 8, 9, 16):
        for epi in (hy.EPI_BF16, hy.EPI_ADD, hy.EPI_F32):
            base = torch.randn(R + 1, N + 8, device="cuda", generator=g).to(
                torch.float32 if epi == hy.EPI_F32 else torch.bfloat16)
            y1, y0 = base.clone(), base.clone()
            new(x.data_ptr(), x.stride(0), y1.data_ptr(), y1.stride(0), R, epi)
            old(x.data_ptr(), x.stride(0), y0.data_ptr(), y0.stride(0), R, epi)
            assert torch.equal(y1.view(-1).view(torch.uint8), y0.view(-1).view(torch.uint8)), (R, epi)
    if K <= 5120:
        nw = (torch.rand(K, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
        h = (torch.randn(4, K, device="cuda", generator=g) * 3).to(torch.bfloat16)
        for R in (1, 2, 4):
            y1, y0 = (torch.zeros(R, N, dtype=torch.bfloat16, device="cuda") for _ in range(2))
            new.call_norm(h.data_ptr(), h.stride(0), y1.data_ptr(), y1.stride(0), R, (nw, 1e-6, 0.0))
            old.call_norm(h.data_ptr(), h.stride(0), y0.data_ptr(), y0.stride(0), R, (nw, 1e-6, 0.0))
            assert torch.equal(y1.view(torch.int16), y0.view(torch.int16)), R


def test_rows_f16_outside_fp16():
    """An activation that is not an FP16 value: below 2^-17 it is rounded to a multiple of 2^-24 (the outputs move by
    less than FP32 rounding does), above 65504 it saturates there (finite, not the product)."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    N, K = 1024, 1024
    g = torch.Generator(device="cuda").manual_seed(3)
    pw = hy.pack_fp8_rows((torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16))
    opt = hy.LinearOptions()
    new, old = hybrid_sm90.RowsGemm(pw, opt), hy.RowsGemm(pw, opt)
    x = _fp16_rows(2, K, 4)
    x[0, 7], x[0, 9], x[1, 5] = 1e-9, -1e-6, 3e5
    y1, y0 = (torch.zeros(2, N, dtype=torch.float32, device="cuda") for _ in range(2))
    new(x.data_ptr(), x.stride(0), y1.data_ptr(), y1.stride(0), 2, hy.EPI_F32)
    old(x.data_ptr(), x.stride(0), y0.data_ptr(), y0.stride(0), 2, hy.EPI_F32)
    assert ((y1[0] - y0[0]).abs().max() / y0[0].abs().max()).item() < 1e-6
    assert torch.isfinite(y1).all() and not torch.equal(y1[1], y0[1])
    # what the kernel multiplied: 65504 (not a BF16 value) in place of 3e5 -- the row without that activation plus
    # 65504 times its column of the weight
    rest, unit = x.clone(), torch.zeros_like(x)
    rest[1, 5], unit[1, 5] = 0.0, 1.0
    yr, yu = (torch.zeros(2, N, dtype=torch.float32, device="cuda") for _ in range(2))
    old(rest.data_ptr(), rest.stride(0), yr.data_ptr(), yr.stride(0), 2, hy.EPI_F32)
    old(unit.data_ptr(), unit.stride(0), yu.data_ptr(), yu.stride(0), 2, hy.EPI_F32)
    want = yr[1] + 65504.0 * yu[1]
    assert ((y1[1] - want).abs().max() / want.abs().max()).item() < 1e-5
    assert ((y0[1] - want).abs().max() / want.abs().max()).item() > 0.1


@pytest.mark.parametrize("I,K", [(12288, 4096), (1024, 1024), (2048, 5120), (512, 8192)])
def test_rows_f16_gu(I, K):
    """The decode gate | up projection of an FP8 weight straight into the MLP activation (frt_hy_rows_f16_gu): the
    rows GEMM at one tile per block followed by frt_hy_silu_mul(_scaled), bit for bit; with the norm in front
    (frt_hy_rows_f16_gu_norm): frt_hy_rmsnorm_strided first."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    g = torch.Generator(device="cuda").manual_seed(I + K)
    pw = hy.pack_fp8_rows((torch.randn(2 * I, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16))
    opt = hy.LinearOptions(kb=1, rows_gu=True)
    lin, ref = hybrid_sm90.Linear([pw], 16, None, opt=opt), hy.RowsGemm(pw, opt)
    pqs = (torch.rand(I, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
    x = _fp16_rows(8, K, I)
    sh = torch.cuda.current_stream().cuda_stream
    was, hy.TPB = hy.TPB, 1
    try:
        for R in (1, 2, 4, 5, 8):
            assert lin.rows_gu_ok(R)
            for q in (None, pqs):
                gu = torch.zeros(R, 2 * I, dtype=torch.bfloat16, device="cuda")
                ref(x.data_ptr(), x.stride(0), gu.data_ptr(), gu.stride(0), R, hy.EPI_BF16)
                a0, a1 = (torch.zeros(R, I, dtype=torch.bfloat16, device="cuda") for _ in range(2))
                if q is None:
                    hy.call("frt_hy_silu_mul", gu.data_ptr(), gu.stride(0), a0.data_ptr(), I, R, I, sh, 0)
                else:
                    hy.call("frt_hy_silu_mul_scaled", gu.data_ptr(), gu.stride(0), q.data_ptr(), a0.data_ptr(), I, R, I,
                            sh, 0)
                lin.rows_gu(x, R, q, a1)
                assert torch.equal(a0.view(torch.int16), a1.view(torch.int16)), (R, q is not None)
        assert not lin.rows_gu_ok(9)
        if K <= 5120:
            nw = (torch.rand(K, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
            h = (torch.randn(4, K, device="cuda", generator=g) * 3).to(torch.bfloat16)
            for R in (1, 3, 4):
                xn = torch.zeros(R, K, dtype=torch.bfloat16, device="cuda")
                hy.call("frt_hy_rmsnorm_strided", h.data_ptr(), K, nw.data_ptr(), xn.data_ptr(), K, R, K, 1e-6, 1.0,
                        sh, 0)
                a0, a1 = (torch.zeros(R, I, dtype=torch.bfloat16, device="cuda") for _ in range(2))
                lin.rows_gu(xn, R, pqs, a0)
                lin.rows_gu(h, R, pqs, a1, norm=(nw, 1e-6, 1.0))
                assert torch.equal(a0.view(torch.int16), a1.view(torch.int16)), R
    finally:
        hy.TPB = was
