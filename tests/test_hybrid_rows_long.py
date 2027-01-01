"""The long-row forms of the state operations that store BF16 (csrc/hybrid_sm120/rows_long.cu, and the readers of
csrc/hybrid_sm110/rowscale_consumers.cu without row scales) against the kernels they stand for, bit for bit, at a
prefill's row counts and the decoder's widths."""
import pytest
import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy120

BF16 = torch.bfloat16
CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
ROWS = [17, 917, 1069, 2138]


def _bind():
    if CAP == (12, 0):
        return hy120 if hy120.available() else None
    if CAP == (11, 0):
        from flash_rt.hardware.thor import hybrid_sm110 as m
    elif CAP == (10, 0):
        from flash_rt.hardware.blackwell import hybrid_sm100 as m
    else:
        return None
    return m.bind() if m.available() else None


pytestmark = pytest.mark.skipif(CAP not in ((10, 0), (11, 0), (12, 0)), reason="needs an SM 10.0, 11.0 or 12.0 GPU")


@pytest.fixture(scope="module")
def hy():
    m = _bind()
    if m is None:
        pytest.skip("the hybrid library of this card is not built")
    return m


def _gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def _rows(R, C, g, scale=1.0):
    """Rows with the spread of a residual stream: a scale per row and a few columns a hundred times the others."""
    x = torch.randn(R, C, device="cuda", generator=g) * scale
    x *= torch.exp(torch.randn(R, 1, device="cuda", generator=g))
    x[:, :: 511] *= 100
    return x.to(BF16)


def _same(a, b):
    torch.cuda.synchronize()
    na, nb = torch.isnan(a), torch.isnan(b)
    eq = (a.view(torch.int16) == b.view(torch.int16)) | (na & nb)
    assert bool(eq.all()), f"{int((~eq).sum())} of {eq.numel()} values differ"


def _s():
    return torch.cuda.current_stream().cuda_stream


@pytest.mark.parametrize("R", ROWS)
@pytest.mark.parametrize("H,pad", [(4096, 0), (4096, 64), (2048, 0), (5120, 0)])
@pytest.mark.parametrize("offset", [1.0, 0.0])
def test_rmsnorm_rows(hy, R, H, pad, offset):
    g = _gen(R + H + pad)
    x = _rows(R, H + pad, g, 3.0)
    x[R // 2] = 0                                                      # a row of zeros: eps alone
    w = (torch.randn(H, device="cuda", generator=g) * 0.3).to(BF16)
    a, b = (torch.full((R + 1, H + pad), 7.0, dtype=BF16, device="cuda") for _ in range(2))
    for fn, out in (("frt_hy_rmsnorm_strided", a), ("frt_hy_rmsnorm_rows", b)):
        hy.call(fn, x.data_ptr(), H + pad, w.data_ptr(), out.data_ptr(), H + pad, R, H, 1e-6, offset, _s(), 0)
    _same(a, b)                                                        # (the padding and the row after: untouched)
    assert bool((b[R] == 7).all())


@pytest.mark.parametrize("R", ROWS)
@pytest.mark.parametrize("I", [12288, 256, 2304, 17408])
@pytest.mark.parametrize("scaled", [False, True])
def test_silu_mul_rows(hy, R, I, scaled):
    g = _gen(R + I)
    gu = _rows(R, 2 * I, g, 4.0)
    sc = (torch.rand(I, device="cuda", generator=g) * 2).to(BF16)
    a, b = (torch.full((R + 1, I), 7.0, dtype=BF16, device="cuda") for _ in range(2))
    if scaled:
        hy.call("frt_hy_silu_mul_scaled", gu.data_ptr(), 2 * I, sc.data_ptr(), a.data_ptr(), I, R, I, _s(), 0)
    else:
        hy.call("frt_hy_silu_mul", gu.data_ptr(), 2 * I, a.data_ptr(), I, R, I, _s(), 0)
    hy.call("frt_hy_silu_mul_rows", gu.data_ptr(), 2 * I, sc.data_ptr() if scaled else None, b.data_ptr(), I, R, I,
            _s(), 0)
    _same(a, b)
    assert bool((b[R] == 7).all())


def test_silu_mul_rows_every_gate(hy):
    """Every BF16 gate value (infinities and NaNs too) against 16 up values."""
    I, n = 4096, 16
    gate = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16).view(BF16).view(16, I)
    gate = gate.repeat(n, 1)
    up = (torch.randn(gate.shape, device="cuda", generator=_gen(5)) * 2).to(BF16)
    up[:16] = 1
    gu = torch.cat([gate, up], 1).contiguous()
    a, b = (torch.empty(16 * n, I, dtype=BF16, device="cuda") for _ in range(2))
    hy.call("frt_hy_silu_mul", gu.data_ptr(), 2 * I, a.data_ptr(), I, 16 * n, I, _s(), 0)
    hy.call("frt_hy_silu_mul_rows", gu.data_ptr(), 2 * I, None, b.data_ptr(), I, 16 * n, I, _s(), 0)
    _same(a, b)


@pytest.mark.skipif(CAP == (12, 0), reason="a kernel of csrc/hybrid_sm110")
@pytest.mark.parametrize("R", ROWS)
@pytest.mark.parametrize("table", [False, True])
def test_gated_norm_without_row_scales(hy, R, table):
    from flash_rt.hardware.thor import hybrid_sm110
    vh, C, N = 32, 8192, 8192 + 32 * 128
    g = _gen(R)
    y, o = _rows(R, N, g, 2.0), _rows(R, vh * 128, g)
    w = torch.randn(128, device="cuda", generator=g).to(BF16)
    a, b = (torch.empty(R, vh * 128, dtype=BF16, device="cuda") for _ in range(2))
    hy.call("frt_hy_gated_norm", o.data_ptr(), y.data_ptr() + 2 * C, N, w.data_ptr(), a.data_ptr(), R, vh, 1e-6, _s(), 0)
    hybrid_sm110.use_silu_table(table)
    try:
        hy.call("frt_hy_gated_norm_rs", o.data_ptr(), y.data_ptr() + 2 * C, N, None, w.data_ptr(), b.data_ptr(), R, vh,
                1e-6, _s(), 0)
        torch.cuda.synchronize()
    finally:
        hybrid_sm110.use_silu_table(False)
    _same(a, b)


@pytest.mark.skipif(CAP == (12, 0), reason="a kernel of csrc/hybrid_sm110")
@pytest.mark.parametrize("R", ROWS)
def test_conv_run_without_row_scales(hy, R):
    kh, vh = 16, 32
    C = (2 * kh + vh) * 128
    N = C + vh * 128
    g = _gen(R + 1)
    y = _rows(R, N, g)
    w = (torch.randn(C, 4, device="cuda", generator=g) * 0.5).to(BF16)
    st0 = torch.randn(3, C, device="cuda", generator=g).to(BF16)
    outs = []
    for rs in (False, True):
        st = st0.clone()
        qk = torch.empty(R, 2 * kh * 128, dtype=BF16, device="cuda")
        vb = torch.empty(R, vh * 128, dtype=BF16, device="cuda")
        if rs:
            hy.call("frt_hy_gdn_conv_run_rs", y.data_ptr(), N, None, w.data_ptr(), st.data_ptr(), qk.data_ptr(),
                    vb.data_ptr(), vh * 128, R, C, kh, _s(), 0)
        else:
            hy.call("frt_hy_gdn_conv_run", y.data_ptr(), N, w.data_ptr(), st.data_ptr(), qk.data_ptr(), 1, vb.data_ptr(),
                    vh * 128, R, C, kh, hy.COMMIT, _s(), 0)
        outs.append((qk, vb, st))
    for a, b in zip(*outs):
        _same(a, b)


def test_refused_shapes(hy):
    x = torch.zeros(4, 8192, dtype=BF16, device="cuda")
    p, s = x.data_ptr(), _s()
    for args in ((p, 4096, p, p, 4096, 0, 4096), (p, 4096, p, p, 4096, 2, 4000), (p, 4100, p, p, 4096, 2, 4096),
                 (p + 2, 4096, p, p, 4096, 2, 4096)):
        with pytest.raises(RuntimeError):
            hy.call("frt_hy_rmsnorm_rows", *args, 1e-6, 1.0, s, 0)
    for args in ((p, 4096, None, p, 2048, 0, 2048), (p, 4096, None, p, 2048, 2, 2040), (p + 4, 4096, None, p, 2048, 2, 2048)):
        with pytest.raises(RuntimeError):
            hy.call("frt_hy_silu_mul_rows", *args, s, 0)
