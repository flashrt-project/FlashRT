"""The tcgen05 rows GEMM of FP8 weights with BF16 activations (libflashrt_hybrid_sm100,
csrc/hybrid_sm100/rows_umma_cl_e4m3.cu): against an FP64 product of the same operands and next to the shared rows GEMM,
every epilogue, 1..16 rows, 1..8 blocks per tile; what its two halves of an activation hold. A row's bits do not depend
on the other rows, on how many there are, on the pacing knobs or on the launch (eager, captured, back to back, behind a
join of other streams). The norm inside against the norm kernel before it, bit for bit. The switch in hybrid_sm100.Linear."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

from test_hybrid_sm100_rows_umma import _e4m3, hy  # noqa: E402,F401

BF16, F32, F64 = torch.bfloat16, torch.float32, torch.float64
KNOBS = dict(stages=0, per_sm=1, smem=2, early=3, commit=4, issuers=5)
SHAPES = [(12288, 4096), (12352, 4096), (4096, 4096)]   # qkvz, qkvz with a|b, out
ROWS = [1, 3, 4, 8, 9, 12, 16]


def _s100():
    from flash_rt.hardware.blackwell import hybrid_sm100
    return hybrid_sm100


class knobs:
    def __init__(self, hy, **kw):
        self.f, self.kw = hy.lib().frt_hy_rows_umma_cl_e4m3_knob, kw

    def __enter__(self):
        self.old = {k: self.f(KNOBS[k], v) for k, v in self.kw.items()}

    def __exit__(self, *exc):
        for k, v in self.old.items():
            self.f(KNOBS[k], v)


def _gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def _weight(hy, N, K, gen, scale="rows"):
    """A weight as the checkpoint has them: E4M3 codes of normal rows scaled to 448, FP32 scale per output row."""
    w = torch.randn(N, K, device="cuda", generator=gen) * 0.03
    rs = (w.abs().amax(1) / 448).clamp(min=1e-12)
    q = (w / rs[:, None]).to(torch.float8_e4m3fn).view(torch.uint8)
    if scale == "rows":
        return hy.PackedWeight(hy.FP8, hy._flat(q), None, N, K, [(N, None)], row_scale=rs.contiguous())
    segs = [(N, 1e-4)] if scale == "one" else [(N // 2, 1e-4), (N, 3e-4)]
    return hy.PackedWeight(hy.FP8, hy._flat(q), None, N, K, segs)


def _rows(R, K, gen, kind="columns"):
    x = torch.randn(R, K, device="cuda", generator=gen)
    if kind == "columns":      # a scale per column, as hidden rows have them
        x = x * torch.exp(torch.randn(K, device="cuda", generator=gen))
    elif kind == "outliers":   # one column in 200 a thousand times the others, some zeros
        x = torch.where(torch.rand(K, device="cuda", generator=gen) < 0.005, x * 1000, x)
        x = torch.where(torch.rand(R, K, device="cuda", generator=gen) < 0.1, torch.zeros_like(x), x)
    return x.to(BF16)


def _wscale(pw):
    if pw.row_scale is not None:
        return pw.row_scale.to(F64)
    ws, lo = torch.empty(pw.N, dtype=F64, device="cuda"), 0
    for end, sc in pw.segments:
        ws[lo:end] = torch.tensor(sc, dtype=F32).to(F64)
        lo = end
    return ws


def _ref(pw, x):
    wd = _e4m3(pw.data.view(pw.N, pw.K))
    xd, ws = x.to(F64), _wscale(pw)
    return (xd @ wd.T) * ws[None], (xd.abs() @ wd.abs().T) * ws[None]


def _run(hy, pw, x, R, epi, ctas=0, h0=None, pad=0, norm=None):
    y = torch.zeros(R, pw.N + pad, dtype=F32 if epi == hy.EPI_F32 else BF16, device="cuda") if h0 is None else h0.clone()
    _s100().rows_umma_cl_e4m3(pw, x.data_ptr(), x.stride(0), y.data_ptr(), y.stride(0), R, epi, torch.cuda.current_stream(),
                              ctas=ctas, norm=norm)
    torch.cuda.synchronize()
    return y


def _shared(hy, pw, x, R, epi):
    """The shared rows GEMM's (mma.sync)."""
    y = torch.zeros(R, pw.N, dtype=F32 if epi == hy.EPI_F32 else BF16, device="cuda")
    hy.RowsGemm(pw, hy.LinearOptions(kb=1))(x.data_ptr(), x.stride(0), y.data_ptr(), y.stride(0), R, epi)
    torch.cuda.synchronize()
    return y


def _err(y, ref, mag):
    return ((y.to(F64) - ref).abs() / (mag + 1e-30)).max().item()


def _check(hy, pw, x, R, gen, ctas=0):
    N = pw.N
    ref, mag = _ref(pw, x[:, :pw.K])
    y = _run(hy, pw, x, R, hy.EPI_F32, ctas, pad=8)
    assert _err(y[:, :N], ref, mag) < 2e-6
    assert not y[:, N:].any()
    h0 = (torch.randn(R, N, device="cuda", generator=gen) * 3).to(BF16)
    assert torch.equal(_run(hy, pw, x, R, hy.EPI_BF16, ctas), y[:, :N].to(BF16))
    assert torch.equal(_run(hy, pw, x, R, hy.EPI_ADD, ctas, h0=h0), (h0.to(F32) + y[:, :N].to(BF16).to(F32)).to(BF16))
    return y[:, :N], ref, mag


@pytest.mark.parametrize("N,K", SHAPES + [(128, 128), (24576, 4096), (4096, 12288), (2944, 8192), (200, 2048)])
@pytest.mark.parametrize("R", ROWS)
@pytest.mark.parametrize("scale", ["rows", "one"])
def test_product(hy, N, K, R, scale):
    gen = _gen(N + K + R)
    pw = _weight(hy, N, K, gen, scale)
    x = _rows(R, K + 8, gen)                      # a row stride wider than K
    y, ref, mag = _check(hy, pw, x, R, gen)
    if N % 16 == 0:
        z = _shared(hy, pw, x, R, hy.EPI_F32)
        assert _err(y, z.to(F64), mag) < 2e-6
        if K >= 2048:                             # as near to the reference as the shared kernel
            assert _err(y, ref, mag) < 2 * _err(z, ref, mag) + 1e-7


@pytest.mark.parametrize("N,K", SHAPES)
@pytest.mark.parametrize("R", [1, 16])
def test_product_of_rows_with_outliers_and_zeros(hy, N, K, R):
    gen = _gen(N + R)
    _check(hy, _weight(hy, N, K, gen), _rows(R, K, gen, "outliers"), R, gen)


@pytest.mark.parametrize("ctas", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("R", [2, 16])
def test_blocks_per_tile(hy, ctas, R):
    gen = _gen(ctas + R)
    _check(hy, _weight(hy, 2048, 4096, gen, "segments"), _rows(R, 4096, gen), R, gen, ctas)


@pytest.mark.parametrize("R", [1, 5, 16])
def test_what_the_two_halves_of_an_activation_hold(hy, R):
    """W = 1 gives the activation back: in a block of 32 columns whose largest value is below 2^(E + 1), every value of at
    least 2^(E - 13) exactly, a smaller one to 2^(E - 21)."""
    K, gen = 4096, _gen(R)
    pw = hy.PackedWeight(hy.FP8, hy._flat(torch.eye(K, dtype=torch.uint8, device="cuda") * 0x38), None, K, K, [(K, 1.0)])
    bits = torch.randint(0, 1 << 16, (R, K), device="cuda", generator=gen, dtype=torch.int32)
    # any sign and significand, exponents over 24 binades in a block, blocks over 2^+-60
    e = 127 + torch.randint(-60, 60, (R, K // 32), device="cuda", generator=gen).repeat_interleave(32, 1)
    e = e - torch.randint(0, 24, (R, K), device="cuda", generator=gen)
    spread = (bits & 0x807F) | (e << 7)
    spread[:, 64:96] = 0                           # a block of zeros
    spread[:, 96:128] = bits[:, 96:128] & 0x807F   # a block of subnormals and zeros
    x = torch.where(spread >= 1 << 15, spread - (1 << 16), spread).to(torch.int16).view(BF16)
    y = _run(hy, pw, x, R, hy.EPI_F32).to(F64)
    xd = x.to(F64)
    # exact powers of two (the device's log2 and pow round some of them)
    two_to = lambda e: torch.ldexp(torch.ones_like(xd), e)
    E = ((spread >> 7) & 255).view(R, -1, 32).amax(-1).repeat_interleave(32, 1) - 127
    E = E.clamp(min=-116)                          # (the scales reach no further down)
    big = xd.abs() >= two_to(E - 13)
    assert big.float().mean() > 0.5 and torch.equal(y[big], xd[big])
    assert ((y - xd).abs() <= two_to(E - 21)).all()
    assert (y[:, 64:96] == 0).all()


def test_all_bf16_values_of_eight_binades_come_back(hy):
    """Every sign, significand and exponent of a block whose values span eight binades: the same value back."""
    K = 4096
    pw = hy.PackedWeight(hy.FP8, hy._flat(torch.eye(K, dtype=torch.uint8, device="cuda") * 0x38), None, K, K, [(K, 1.0)])
    b = torch.arange(1024, device="cuda", dtype=torch.int32)
    b = torch.cat([b, b | 0x8000]).repeat(2)[torch.randperm(K, generator=torch.Generator().manual_seed(3)).cuda()]
    x = torch.stack([b + ((120 + d) << 7) for d in (-90, 0, 90)])
    x = torch.where(x >= 1 << 15, x - (1 << 16), x).to(torch.int16).view(BF16)
    y = _run(hy, pw, x, 3, hy.EPI_F32)
    assert torch.equal(y, x.to(F32))


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("R", [3, 16])
def test_a_row_that_is_not_finite_gives_nan_and_leaves_the_others(hy, bad, R):
    gen = _gen(3)
    pw, x = _weight(hy, 4096, 4096, gen), _rows(R, 4096, gen)
    good = _run(hy, pw, x, R, hy.EPI_F32)
    keep = [r for r in range(R) if r != 1]
    for col in (776, 777):                         # either half of a 32-bit word
        xb = x.clone()
        xb[1, col] = bad
        y = _run(hy, pw, xb, R, hy.EPI_F32)
        assert torch.isnan(y[1]).all()
        assert torch.equal(y[keep], good[keep])


@pytest.mark.parametrize("N,K", SHAPES + [(24576, 4096), (4096, 12288)])
def test_rows_are_independent_of_each_other_of_their_place_and_number(hy, N, K):
    gen = _gen(N + K)
    pw, x = _weight(hy, N, K, gen), _rows(16, K, gen)
    full = _run(hy, pw, x, 16, hy.EPI_F32)
    for R in ROWS + [2, 6]:                                          # (1 .. 4 and 3, 6, 9, 12: the shared passes)
        assert torch.equal(_run(hy, pw, x[:R].contiguous(), R, hy.EPI_F32), full[:R]), R
    for k in (1, 7, 8, 15):                                          # a row alone, and at place k of 16
        assert torch.equal(_run(hy, pw, x[k:k + 1].contiguous(), 1, hy.EPI_F32), full[k:k + 1]), k
    for k in (0, 3, 6, 9, 12):                                       # a session's three rows, and among five sessions'
        assert torch.equal(_run(hy, pw, x[k:k + 3].contiguous(), 3, hy.EPI_F32), full[k:k + 3]), k
    perm = torch.randperm(16, generator=torch.Generator().manual_seed(1)).cuda()
    assert torch.equal(_run(hy, pw, x[perm], 16, hy.EPI_F32), full[perm])
    other = _rows(16, K, gen, "outliers")
    other[5] = x[5]
    assert torch.equal(_run(hy, pw, other, 16, hy.EPI_F32)[5], full[5])


@pytest.mark.parametrize("N,K,ctas", [(12352, 4096, 0), (4096, 4096, 0), (24576, 4096, 0), (4096, 12288, 0), (2048, 4096, 3)])
def test_pacing_knobs_keep_the_bits(hy, N, K, ctas):
    gen = _gen(N + K + 1)
    pw = _weight(hy, N, K, gen)
    for R in (3, 16):
        x = _rows(R, K, gen)
        ref = _run(hy, pw, x, R, hy.EPI_F32, ctas)
        ran = 0
        for kw in (dict(stages=1), dict(stages=2), dict(stages=3, commit=1), dict(stages=6), dict(smem=50), dict(per_sm=3),
                   dict(early=0), dict(early=1), dict(early=2, commit=1), dict(commit=1)):
            with knobs(hy, **kw):
                try:
                    y = _run(hy, pw, x, R, hy.EPI_F32, ctas)
                except RuntimeError as e:   # the block's buffers do not fit the smaller share of the shared memory
                    assert "failed (1)" in str(e) and ("smem" in kw or "per_sm" in kw)
                    continue
            ran += 1
            assert torch.equal(y, ref), (R, kw)
        assert ran >= 8


@pytest.mark.parametrize("N,K", SHAPES)
@pytest.mark.parametrize("R", [1, 2, 3, 4])
def test_norm_inside_is_the_norm_kernel_then_the_product(hy, N, K, R):
    gen = _gen(N + R)
    pw = _weight(hy, N, K, gen)
    h = (_rows(R, K + 16, gen) * 3).to(BF16)
    nw = (torch.randn(K, device="cuda", generator=gen) * 0.2).to(BF16)
    for offset in (1.0, 0.0):
        xn = torch.zeros(R, K, dtype=BF16, device="cuda")
        hy.call("frt_hy_rmsnorm_strided", h.data_ptr(), h.stride(0), nw.data_ptr(), xn.data_ptr(), K, R, K, 1e-6, offset,
                torch.cuda.current_stream().cuda_stream, 0)
        ref = _run(hy, pw, xn, R, hy.EPI_F32)
        y = _run(hy, pw, h, R, hy.EPI_F32, norm=(nw, 1e-6, offset))
        assert ref.any() and torch.equal(y, ref)


def test_refused_shapes(hy):
    gen = _gen(1)
    pw, x = _weight(hy, 256, 256, gen), _rows(16, 264, gen)
    f = lambda **k: _s100().rows_umma_cl_e4m3(**{**dict(pw=pw, x=x.data_ptr(), ldx=264, y=x.data_ptr(), ldy=264, R=1,
                                                       epi=hy.EPI_BF16, stream=None), **k})
    nw = (x[0, :256], 1e-6, 1.0)
    for kw in (dict(R=0), dict(R=17), dict(ldx=260), dict(x=x.data_ptr() + 2), dict(ldx=128), dict(epi=9), dict(R=5, norm=nw)):
        with pytest.raises(RuntimeError, match="failed \\(1\\)"):
            f(**kw)


# ------------------------------------------------------------------------------------------------ launches
def _layer_chain(hy, R, gen, layers=4, norm_inside=False):
    """The projections of a decoder layer as the program launches them: norm, qkvz | a|b into BF16 rows, a kernel on those
    rows, the output projection onto the residual rows; dependent launches."""
    H, N = 4096, 12352
    s100 = _s100()
    ws = [(_weight(hy, N, H, gen), _weight(hy, H, H, gen)) for _ in range(2)]
    nw = (torch.randn(H, device="cuda", generator=gen) * 0.2).to(BF16)
    h0 = (torch.randn(16, H, device="cuda", generator=gen) * 2).to(BF16)
    h, xn = h0.clone(), torch.zeros(16, H, dtype=BF16, device="cuda")
    big, gated = torch.zeros(16, N, dtype=BF16, device="cuda"), torch.zeros(16, H, dtype=BF16, device="cuda")
    torch.cuda.synchronize()   # made on the default stream; the callers run the chain on a stream of their own

    def run(s, h=h):
        for i in range(layers):
            a, b = ws[i % 2]
            if norm_inside:
                s100.rows_umma_cl_e4m3(a, h.data_ptr(), H, big.data_ptr(), N, R, hy.EPI_BF16, s, norm=(nw, 1e-6, 1.0))
            else:
                hy.call("frt_hy_rmsnorm_strided", h.data_ptr(), H, nw.data_ptr(), xn.data_ptr(), H, R, H, 1e-6, 1.0,
                        s.cuda_stream, 1)
                s100.rows_umma_cl_e4m3(a, xn.data_ptr(), H, big.data_ptr(), N, R, hy.EPI_BF16, s)
            hy.call("frt_hy_silu_mul", big.data_ptr(), N, gated.data_ptr(), H, R, H, s.cuda_stream, 1)
            s100.rows_umma_cl_e4m3(b, gated.data_ptr(), H, h.data_ptr(), H, R, hy.EPI_ADD, s)
    return h, h0, run


@pytest.mark.parametrize("R,norm_inside", [(1, False), (4, True), (4, False), (16, False)])
def test_chain_in_a_graph_repeats(hy, R, norm_inside):
    """Dependent launches back to back, eager and captured in a CUDA graph: the same bits, 200 times -- those of the
    kernels launched one by one."""
    h, h0, run = _layer_chain(hy, R, _gen(R), norm_inside=norm_inside)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        run(s)
        s.synchronize()
        ref = h.clone()
        assert torch.isfinite(ref).all() and not torch.equal(ref, h0)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            run(s)
        bad = torch.zeros((), dtype=torch.int64, device="cuda")
        for i in range(200):
            h.copy_(h0)
            g.replay() if i % 4 else run(s)
            bad += (h != ref).any()
        s.synchronize()
    assert bad.item() == 0


def test_norm_inside_gives_the_chain_the_same_bits(hy):
    out = []
    for inside in (False, True):
        h, _, run = _layer_chain(hy, 3, _gen(3), norm_inside=inside)
        run(torch.cuda.current_stream())
        torch.cuda.synchronize()
        out.append(h.clone())
    assert torch.equal(*out)


@pytest.mark.parametrize("R,run_rows", [(4, 1), (12, 3), (16, 8)])
@pytest.mark.parametrize("pdl", [1, 0])
def test_launched_directly_behind_a_join_of_side_streams(hy, R, run_rows, pdl):
    """A shared pass: each session's rows are written by kernels on a stream of its own, the product starts behind their
    join, on the rows they have just written; and its residual rows were the last thing another product wrote."""
    gen, H = _gen(R), 4096
    a, b = _weight(hy, 12352, H, gen), _weight(hy, H, H, gen)
    nw = (torch.randn(H, device="cuda", generator=gen) * 0.2).to(BF16)
    h0 = (torch.randn(R, H, device="cuda", generator=gen) * 2).to(BF16)
    h, big = h0.clone(), torch.zeros(R, 12352, dtype=BF16, device="cuda")
    gated = torch.zeros(R, H, dtype=BF16, device="cuda")
    main, sides = torch.cuda.Stream(), [torch.cuda.Stream() for _ in range(R // run_rows - 1)]
    torch.cuda.synchronize()
    addr = lambda t, r: t.data_ptr() + r * t.stride(0) * 2

    def step(r, st):       # two kernels of a session, the second the longer the more work the first leaves it
        hy.call("frt_hy_silu_mul", addr(big, r), 12352, addr(gated, r), H, run_rows, H, st.cuda_stream, 1)
        hy.call("frt_hy_rmsnorm_strided", addr(gated, r), H, nw.data_ptr(), addr(gated, r), H, run_rows, H, 1e-6, 1.0,
                st.cuda_stream, 1)

    def run(serial=False):
        for _ in range(3):
            _s100().rows_umma_cl_e4m3(a, h.data_ptr(), H, big.data_ptr(), 12352, R, hy.EPI_BF16, main, pdl=pdl)
            if serial:
                main.synchronize()
            for st in sides:
                st.wait_stream(main)
            for i, st in enumerate([main] + sides):
                step(i * run_rows, st)
            for st in sides:
                main.wait_stream(st)
            if serial:
                torch.cuda.synchronize()
            _s100().rows_umma_cl_e4m3(b, gated.data_ptr(), H, h.data_ptr(), H, R, hy.EPI_ADD, main, pdl=pdl)
            if serial:
                main.synchronize()

    with torch.cuda.stream(main):
        run(serial=True)
        truth = h.clone()
        assert torch.isfinite(truth).all() and not torch.equal(truth, h0)
        h.copy_(h0)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=main):
            run()
        bad = torch.zeros((), dtype=torch.int64, device="cuda")
        for i in range(200):
            h.copy_(h0)
            big.fill_(1.0)          # a product that starts early reads other rows than the truth's
            gated.fill_(-1.0)
            g.replay() if i % 4 else run()
            bad += (h != truth).any()
        main.synchronize()
    assert bad.item() == 0


@pytest.mark.skipif(not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"), reason="needs torch.cuda.CUDAGraph(keep_graph=True)")
def test_a_graph_of_these_launches_runs_on_other_buffers(hy):
    """core/cuda_graph_rebind.py on these launches: the residual rows are another session's. The updated nodes hold the
    parameters of a capture made on the other buffers."""
    from flash_rt.core.cuda_graph_rebind import GraphRebind
    R = 4
    h, h0, run = _layer_chain(hy, R, _gen(17), layers=1)
    others = [h0.flip(0).clone(), (h0 * 0.5).clone()]
    b = _weight(hy, 4096, 4096, _gen(18))
    x = _rows(R, 4096, _gen(19))
    torch.cuda.synchronize()
    s = torch.cuda.Stream()

    def onto(buf):
        _s100().rows_umma_cl_e4m3(b, x.data_ptr(), 4096, buf.data_ptr(), 4096, R, hy.EPI_ADD, s)

    def capture(buf):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            onto(buf)
        g.instantiate()
        return g

    with torch.cuda.stream(s):
        want = []
        for start in [h0] + others:
            buf = start.clone()
            onto(buf)
            want.append(buf)
        s.synchronize()
        g = capture(h)
        rb = GraphRebind(g, [h], set_nodes=hy.lib().frt_hy_graph_set_nodes)
        assert rb.check(capture(others[0]), [others[0]]) == rb.n_addresses > 0
        for _ in range(3):
            bufs = [t.clone() for t in [h0] + others]
            for t in bufs:
                rb.apply([t])
                g.replay()
            s.synchronize()
            for t, w in zip(bufs, want):
                assert not torch.equal(w, h0) and torch.equal(t, w)


# ------------------------------------------------------------------------------------------------ the switch
def test_linear_takes_the_kernel_by_the_switch(hy, monkeypatch):
    """hybrid_sm100.Linear: off, the shared rows GEMM's bits at every row count; on, this kernel's from the row limit on;
    a call that streams the weight's NVFP4 image keeps it; a BF16 part beside an FP8 one keeps its kernel."""
    s100, gen, H = _s100(), _gen(5), 4096
    N = 2048
    pw = _weight(hy, N, H, gen)
    bf = hy.PackedWeight(hy.BF16, (torch.randn(256 * H, device="cuda", generator=gen) * 0.02).to(BF16), None, 256, H, [(256, 1.0)])
    opt = hy.LinearOptions(kb=1, rows_norm=True, rows_copy_max_rows=4)
    x = _rows(16, H, gen)
    nw = (torch.randn(H, device="cuda", generator=gen) * 0.2).to(BF16)

    def call(lin, R, norm=False):
        y = torch.zeros(R, lin.N, dtype=BF16, device="cuda")
        if norm:
            assert lin.norm_ok(R)
            lin.call_norm(x, y, R, (nw, 1e-6, 1.0))
        else:
            lin(x, y, R)
        torch.cuda.synchronize()
        return y

    monkeypatch.setattr(s100, "UMMA_E4M3_MIN_ROWS", 1)
    monkeypatch.setattr(s100, "UMMA_E4M3_NORM", 4)
    lin, shared = s100.Linear([pw], opt=opt), hy.Linear([pw], opt=opt)
    monkeypatch.setattr(s100, "UMMA_E4M3", False)
    for R in ROWS:
        assert torch.equal(call(lin, R), call(shared, R))
        assert lin.norm_ok(R) == shared.norm_ok(R) == (R == 1)
    assert torch.equal(call(lin, 1, True), call(shared, 1, True))
    want = {R: _run(hy, pw, x[:R].contiguous(), R, hy.EPI_BF16) for R in ROWS}
    want_n = {R: _run(hy, pw, x[:R].contiguous(), R, hy.EPI_BF16, norm=(nw, 1e-6, 1.0)) for R in (1, 3, 4)}
    calls = []
    real = s100.rows_umma_cl_e4m3
    monkeypatch.setattr(s100, "rows_umma_cl_e4m3", lambda *a, **k: (calls.append((a[0], a[5], k.get("norm") is not None)), real(*a, **k)))
    monkeypatch.setattr(s100, "UMMA_E4M3", True)
    for R in ROWS:
        assert torch.equal(call(lin, R), want[R])
        assert lin.norm_ok(R) == (R <= 4)
    assert [c[1] for c in calls] == ROWS and all(c[0] is pw for c in calls)
    for R in (1, 3, 4):
        assert torch.equal(call(lin, R, True), want_n[R])
    assert calls[-1][2]
    monkeypatch.setattr(s100, "UMMA_E4M3_MIN_ROWS", 13)
    calls.clear()
    for R in ROWS:
        call(lin, R)
        assert lin.norm_ok(R) == (R == 1)
    assert [c[1] for c in calls] == [16]
    monkeypatch.setattr(s100, "UMMA_E4M3_MIN_ROWS", 1)
    both = s100.Linear([pw, bf], opt=opt)
    calls.clear()
    y = call(both, 16)
    assert len(calls) == 1 and torch.equal(y[:, :N], call(lin, 16)) and torch.equal(y[:, N:], call(hy.Linear([bf], opt=opt), 16))
    pw.rows_copy = hy.nvfp4_rows_copy(pw)
    with hy.rows_copy_scope(True):                     # (a program made earlier in the process turns the default off)
        image = call(shared, 2)
        calls.clear()
        assert torch.equal(call(lin, 2), image) and not calls and not lin.norm_ok(2)
        call(lin, 9)                                   # past the image's rows: the weight itself
        with hy.rows_copy_scope(False):
            call(lin, 2)
    assert [c[1] for c in calls] == [9, 2]


def test_every_row_count_leaves_the_action_passes_without_nvfp4_images(monkeypatch):
    """ora_sm100_options: with the kernel at every row count the action passes read the FP8 weights themselves, so no
    NVFP4 images of them are made; from 13 rows on, or without the kernel, the Thor program's images stay; and
    FRT_ORA_DECODE_FP4, when it is set, decides."""
    from flash_rt.models.ora import pipeline_sm100 as program, pipeline_thor as thor
    s100 = _s100()
    monkeypatch.delenv("FRT_ORA_DECODE_FP4", raising=False)
    monkeypatch.setattr(s100, "UMMA_E4M3", True)
    monkeypatch.setattr(s100, "UMMA_E4M3_MIN_ROWS", 1)
    assert program.ora_sm100_options().decode_fp4 == ()
    monkeypatch.setattr(s100, "UMMA_E4M3_MIN_ROWS", 13)
    assert program.ora_sm100_options().decode_fp4 == thor.DECODE_FP4
    monkeypatch.setattr(s100, "UMMA_E4M3_MIN_ROWS", 1)
    monkeypatch.setattr(s100, "UMMA_E4M3", False)
    assert program.ora_sm100_options().decode_fp4 == thor.DECODE_FP4
    monkeypatch.setattr(s100, "UMMA_E4M3", True)
    monkeypatch.setenv("FRT_ORA_DECODE_FP4", "1")
    assert program.ora_sm100_options().decode_fp4 == thor.DECODE_FP4
