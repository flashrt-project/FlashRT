"""The rows GEMMs over BF16 weights with the SwiGLU activation inside -- in front of the down product
(csrc/hybrid_sm120/rows_gemm_silu.cu) or in the epilogue of the gate|up product (rows_gemm_swiglu.cu) -- against the
activation kernel and the rows GEMMs they stand for, bit for bit."""
import pytest
import torch

from test_hybrid_rows_long import CAP, _bind, _gen, _rows, _s, _same

BF16 = torch.bfloat16
pytestmark = pytest.mark.skipif(CAP not in ((10, 0), (11, 0), (12, 0)), reason="needs an SM 10.0, 11.0 or 12.0 GPU")


@pytest.fixture(scope="module")
def hy():
    m = _bind()
    if m is None:
        pytest.skip("the hybrid library of this card is not built")
    return m


_W = {}


def _linear(hy, N, K, segs=1, row_scale=False):
    key = (N, K, segs, row_scale)
    if key not in _W:
        w = (torch.randn(N, K, device="cuda", generator=_gen(N + K)) * K ** -0.5).to(BF16)
        rs = torch.rand(N, device="cuda", generator=_gen(1)) + 0.5
        n = N // segs
        parts = [(w[i * n:(i + 1) * n], None, rs[i * n:(i + 1) * n] if row_scale else 1.0 + 0.3 * i) for i in range(segs)]
        o = hy.LinearOptions(kb=1, rows_silu=16, rows_swiglu=16, rows_norm=True)
        _W[key] = hy.Linear([hy.pack_segments(hy.BF16, parts)], device="cuda", opt=o)
    return _W[key]


def _pair(hy, lin, gu, pqs, R, epi, ldy):
    """(activation kernel + GEMM, the one kernel) on the same rows and the same residual."""
    K, N = lin.K, lin.N
    dt = torch.float32 if epi == hy.EPI_F32 else BF16
    y0 = torch.randn(R + 1, ldy, device="cuda", generator=_gen(9)).to(dt)
    act = torch.empty(R, K, dtype=BF16, device="cuda")
    if pqs is None:
        hy.call("frt_hy_silu_mul", gu.data_ptr(), gu.stride(0), act.data_ptr(), K, R, K, _s(), 0)
    else:
        hy.call("frt_hy_silu_mul_scaled", gu.data_ptr(), gu.stride(0), pqs.data_ptr(), act.data_ptr(), K, R, K, _s(), 0)
    a, b = y0.clone(), y0.clone()
    lin(act, a[:, :N], R, epi)
    lin.call_silu(gu, pqs, b[:, :N], R, epi)
    torch.cuda.synchronize()
    assert torch.equal(b[R], y0[R]) and torch.equal(b[:, N:], y0[:, N:])
    return a, b


@pytest.mark.parametrize("R", list(range(1, 17)))
@pytest.mark.parametrize("scaled", [False, True])
def test_the_down_projection(hy, R, scaled):
    """The decoder's shape (one tile per block), the residual add."""
    lin = _linear(hy, 4096, 12288)
    g = _gen(R)
    gu = _rows(R, 24576, g, 3.0)
    pqs = (torch.rand(12288, device="cuda", generator=g) * 2).to(BF16) if scaled else None
    a, b = _pair(hy, lin, gu, pqs, R, hy.EPI_ADD, 4096)
    assert torch.equal(a, b)


@pytest.mark.parametrize("R", [1, 2, 3, 4, 8, 9, 12, 16])
@pytest.mark.parametrize("N,K,segs,row_scale", [(16, 64, 1, False), (48, 832, 1, False), (8192, 4096, 2, False),
                                                (16384, 2560, 1, False), (4112, 1088, 1, True)])
@pytest.mark.parametrize("epi", [0, 1, 2])
def test_other_shapes(hy, R, N, K, segs, row_scale, epi):
    """Two and four tiles per block, chunk counts that do not divide by the warps, segment and row scales, each
    epilogue, strides wider than the rows."""
    lin = _linear(hy, N, K, segs, row_scale)
    gu = _rows(R, 2 * K + 64, _gen(R + K), 2.0)
    a, b = _pair(hy, lin, gu, None, R, epi, N + 16)
    assert torch.equal(a, b)


def test_every_gate(hy):
    """Every finite BF16 gate through an identity weight."""
    K = 4096
    w = torch.eye(K, dtype=BF16, device="cuda")
    lin = hy.Linear([hy.pack_segments(hy.BF16, [(w, None, 1.0)])], device="cuda", opt=hy.LinearOptions(kb=1, rows_silu=16))
    gate = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16).view(BF16).view(16, K).clone()
    gate[~torch.isfinite(gate)] = 0
    up = (torch.randn(16, K, device="cuda", generator=_gen(2)) * 2).to(BF16)
    for R in (1, 2, 4, 8, 16):
        for r0 in range(0, 16, R):
            a, b = _pair(hy, lin, torch.cat([gate, up], 1)[r0:r0 + R].contiguous(), None, R, hy.EPI_BF16, K)
            _same(a, b)


@pytest.mark.parametrize("R", [1, 3, 4, 16])
def test_repeats(hy, R):
    """The same call 200 times beside a second stream's work: the same bits."""
    lin = _linear(hy, 4096, 12288)
    gu = _rows(R, 24576, _gen(R + 50), 3.0)
    y = torch.empty(200, R, 4096, dtype=BF16, device="cuda")
    noise = torch.randn(4096, 4096, device="cuda")
    side = torch.cuda.Stream()
    for i in range(200):
        if i % 20 == 0:
            with torch.cuda.stream(side):
                noise = noise.roll(1, 0)
        lin.call_silu(gu, None, y[i], R, hy.EPI_BF16)
    torch.cuda.synchronize()
    assert bool((y == y[:1]).all())


@pytest.mark.parametrize("R", list(range(1, 17)))
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("N,K,segs,row_scale", [(24576, 4096, 1, False), (16384, 4160, 2, False), (8224, 2560, 1, True)])
def test_the_gate_up_projection(hy, R, scaled, N, K, segs, row_scale):
    """[gate | up] + activation against the one kernel (four and two tiles per block, tiles that do not fill the last
    block, segment and row scales); up to 4 rows also with the RMSNorm in front."""
    lin, I = _linear(hy, N, K, segs, row_scale), N // 2
    assert lin.swiglu_ok(R)
    g = _gen(R + N)
    x, nw = _rows(R, K + 64, g, 1.5), (torch.randn(K, device="cuda", generator=g) * 0.2).to(BF16)
    pqs = (torch.rand(I, device="cuda", generator=g) * 2).to(BF16) if scaled else None
    for norm in (None, (nw, 1e-6, 1.0)) if R <= 4 else (None,):
        gu = torch.empty(R, N, dtype=BF16, device="cuda")
        a, b = (torch.full((R + 1, I + 8), 7.0, dtype=BF16, device="cuda") for _ in range(2))
        if norm is None:
            lin(x, gu, R)
        else:
            lin.parts[0].call_norm(x.data_ptr(), x.stride(0), gu.data_ptr(), N, R, norm)
        if scaled:
            hy.call("frt_hy_silu_mul_scaled", gu.data_ptr(), N, pqs.data_ptr(), a.data_ptr(), I + 8, R, I, _s(), 0)
        else:
            hy.call("frt_hy_silu_mul", gu.data_ptr(), N, a.data_ptr(), I + 8, R, I, _s(), 0)
        lin.call_swiglu(x, pqs, b, R, norm)
        torch.cuda.synchronize()
        assert bool(torch.isfinite(a).all()) and float(a[:R, :I].abs().max()) > 0.5
        assert torch.equal(a, b)


def test_what_it_refuses(hy):
    lin = _linear(hy, 4096, 12288)
    assert lin.silu_ok(1) and lin.silu_ok(16) and not lin.silu_ok(17)
    off = hy.Linear([lin.parts[0].w], device="cuda", opt=hy.LinearOptions(kb=1))
    split = hy.Linear([lin.parts[0].w], device="cuda", opt=hy.LinearOptions(kb=0, rows_silu=16))
    assert not off.silu_ok(1) and not split.silu_ok(1)
    fp8 = hy.Linear([hy.pack_fp8_rows(torch.randn(16, 128, device="cuda").to(BF16))], device="cuda",
                    opt=hy.LinearOptions(kb=1, rows_silu=16))
    assert not fp8.silu_ok(1)
    gu, y = torch.zeros(16, 24576, dtype=BF16, device="cuda"), torch.zeros(16, 4096, dtype=BF16, device="cuda")
    assert not lin.swiglu_ok(1)                       # one tile per block: the pair does not fit
    with pytest.raises(RuntimeError):
        lin.call_swiglu(torch.zeros(1, 12288, dtype=BF16, device="cuda"), None, torch.zeros(1, 2048, dtype=BF16, device="cuda"), 1)
    p = lin.parts[0]
    for args in ((gu.data_ptr(), 24568, None, y.data_ptr(), 4096, 1), (gu.data_ptr(), 24576, None, y.data_ptr(), 4096, 17),
                 (gu.data_ptr() + 2, 24576, None, y.data_ptr(), 4096, 1)):
        with pytest.raises(RuntimeError):
            p.call_silu(*args)
