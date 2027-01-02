"""The tcgen05 rows GEMM with a CTA cluster per output tile (libflashrt_hybrid_sm100, csrc/hybrid_sm100/rows_umma_cl.cu)
against an FP64 product of the decoded operands: W4A4, W8A8 and BF16, every epilogue, 1..16 rows, 1..8 blocks per tile. A
row's bits do not depend on the other rows, on how many there are, on the pacing knobs or on the launch (eager,
captured, back to back). The epilogues that write the next product's operand (NVFP4, BF16) against the product into BF16
rows and the kernel that makes the operand from them, bit for bit."""
import ctypes

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

from test_hybrid_sm100_rows_umma import _case, _mx8_case, hy  # noqa: E402,F401

BF16, F32, F64 = torch.bfloat16, torch.float32, torch.float64
KNOBS = dict(stages=0, per_sm=1, smem=2, early=3, commit=4, issuers=5, min_rows=6)


def _s100():
    from flash_rt.hardware.blackwell import hybrid_sm100
    return hybrid_sm100


class knobs:
    def __init__(self, hy, **kw):
        self.f, self.kw = hy.lib().frt_hy_rows_umma_cl_knob, kw

    def __enter__(self):
        self.old = {k: self.f(KNOBS[k], v) for k, v in self.kw.items()}

    def __exit__(self, *exc):
        for k, v in self.old.items():
            self.f(KNOBS[k], v)


def _run(hy, pw, q, R, epi, N, ctas=0, h0=None, pad=0):
    y = torch.zeros(R, N + pad, dtype=F32 if epi == hy.EPI_F32 else BF16, device="cuda") if h0 is None else h0.clone()
    _s100().rows_umma_cl(pw, q, y, R, epi, torch.cuda.current_stream(), ctas=ctas)
    torch.cuda.synchronize()
    return y


def _check(hy, pw, q, ref, mag, N, R, gen, ctas):
    y = _run(hy, pw, q, R, hy.EPI_F32, N, ctas, pad=8)
    err = ((y[:, :N].to(F64) - ref).abs() / (mag + 1e-30)).max().item()
    assert err < 2e-6, err
    assert not y[:, N:].any()
    yb = _run(hy, pw, q, R, hy.EPI_BF16, N, ctas)
    h0 = (torch.randn(R, N, device="cuda", generator=gen) * 3).to(BF16)
    h = _run(hy, pw, q, R, hy.EPI_ADD, N, ctas, h0=h0)
    assert torch.equal(yb, y[:, :N].to(BF16))
    assert torch.equal(h, (h0.to(F32) + y[:, :N].to(BF16).to(F32)).to(BF16))


@pytest.mark.parametrize("N,K", [(128, 256), (256, 2048), (4096, 4096), (12288, 4096), (24576, 4096), (4096, 12288), (384, 5120)])
@pytest.mark.parametrize("R", [1, 3, 4, 8, 9, 12, 16])
def test_fp4_product(hy, N, K, R):
    gen = torch.Generator(device="cuda").manual_seed(N + K + R)
    half = N // 2 // 128 * 128
    pw, q, ref, mag = _case(hy, N, K, R, gen, segs=[(half, 0.37), (N, 0.013)] if half else [(N, 0.37)])
    _check(hy, pw, q, ref, mag, N, R, gen, 0)


@pytest.mark.parametrize("ctas", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("R", [2, 16])
def test_fp4_blocks_per_tile(hy, ctas, R):
    gen = torch.Generator(device="cuda").manual_seed(ctas + R)
    N, K = 2048, 4096
    pw, q, ref, mag = _case(hy, N, K, R, gen, row_scale=True)
    _check(hy, pw, q, ref, mag, N, R, gen, ctas)


@pytest.mark.parametrize("N,K", [(128, 128), (12352, 4096), (4096, 4096), (2944, 8192), (200, 2048)])
@pytest.mark.parametrize("R", [1, 3, 8, 9, 16])
@pytest.mark.parametrize("row_scale", [False, True])
def test_mx8_product(hy, N, K, R, row_scale):
    gen = torch.Generator(device="cuda").manual_seed(N + K + R)
    pw, _, ref, mag = _mx8_case(hy, N, K, R, gen, row_scale)
    _check(hy, pw, hy._mx8_scratch(K, torch.device("cuda", 0)), ref, mag, N, R, gen, 0)


def test_one_block_per_tile_is_the_kernel_without_clusters(hy):
    """With as many tiles as that kernel has blocks its runs are whole tiles: the same sums as one block per tile and
    one issuer here."""
    gen = torch.Generator(device="cuda").manual_seed(21)
    N, K = 128 * 640, 1024
    pw, q, _, _ = _case(hy, N, K, 5, gen, row_scale=True)
    ref = torch.zeros(5, N, dtype=F32, device="cuda")
    _s100().rows_umma(pw, ref, 5, hy.EPI_F32, torch.cuda.current_stream(), _s100().UMMA_Q, q=q)
    with knobs(hy, issuers=1):
        y = _run(hy, pw, q, 5, hy.EPI_F32, N, 1)
    assert ref.any() and torch.equal(y, ref)


def test_shared_interfaces_and_their_row_threshold(hy):
    """The entries with the shared layer's interfaces: this kernel from min_rows rows on, the other one below."""
    s, gen = torch.cuda.current_stream(), torch.Generator(device="cuda").manual_seed(31)
    fp4 = hy.lib().frt_hy_rows_fp4_umma_cl
    fp4.argtypes, fp4.restype = [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int
    N, K = 1024, 4096
    pw, q, _, _ = _case(hy, N, K, 16, gen, row_scale=True)
    for min_rows in (1, 13):
        for R in (4, 16):
            y, ref = torch.zeros(R, N, dtype=F32, device="cuda"), torch.zeros(R, N, dtype=F32, device="cuda")
            a = hy.RowsFp4Args()
            a.units, a.units_sf = pw.units.data_ptr(), pw.units_sf.data_ptr()
            a.xq, a.xsf, a.xgs = q.xq.data_ptr(), q.xsf.data_ptr(), q.xgs.data_ptr()
            a.R, a.N, a.K, a.y, a.ldy, a.epilogue = R, N, K, y.data_ptr(), N, hy.EPI_F32
            a.row_scale = pw.row_scale.data_ptr()
            with knobs(hy, min_rows=min_rows):
                assert fp4(ctypes.byref(a), s.cuda_stream) == 0
            if R >= min_rows:
                _s100().rows_umma_cl(pw, q, ref, R, hy.EPI_F32, s)
            else:
                _s100().rows_umma(pw, ref, R, hy.EPI_F32, s, _s100().UMMA_Q, q=q)
            torch.cuda.synchronize()
            assert ref.any() and torch.equal(y, ref)


@pytest.mark.parametrize("N,K", [(24576, 4096), (12288, 4096), (4096, 12288), (4096, 4096)])
def test_rows_are_independent_of_each_other_and_of_their_number(hy, N, K):
    gen = torch.Generator(device="cuda").manual_seed(N + K)
    pw, q, _, _ = _case(hy, N, K, 16, gen)
    full = _run(hy, pw, q, 16, hy.EPI_F32, N)
    for R in (1, 3, 4, 8, 9, 12, 16):
        # other contents in the operand's rows past the live ones
        q.xq.view(16, -1)[R:] = torch.randint(0, 256, (16 - R, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
        assert torch.equal(_run(hy, pw, q, R, hy.EPI_F32, N), full[:R]), R
        pw, q, _, _ = _case(hy, N, K, 16, torch.Generator(device="cuda").manual_seed(N + K))


@pytest.mark.parametrize("N,K,ctas", [(24576, 4096, 0), (12288, 4096, 0), (4096, 12288, 0), (4096, 4096, 0), (2048, 4096, 2)])
def test_pacing_knobs_keep_the_bits(hy, N, K, ctas):
    gen = torch.Generator(device="cuda").manual_seed(N + K + 1)
    for R in (3, 16):
        pw, q, _, _ = _case(hy, N, K, R, gen, row_scale=True)
        ref = _run(hy, pw, q, R, hy.EPI_F32, N, ctas)
        for kw in (dict(stages=1), dict(stages=2), dict(stages=3, commit=1), dict(smem=50), dict(per_sm=3), dict(early=0),
                   dict(early=1), dict(early=2, commit=1), dict(commit=1)):
            with knobs(hy, **kw):
                try:
                    y = _run(hy, pw, q, R, hy.EPI_F32, N, ctas)
                except RuntimeError as e:   # the block's buffers do not fit the smaller share of the shared memory
                    assert "failed (1)" in str(e) and ("smem" in kw or "per_sm" in kw)
                    continue
            assert torch.equal(y, ref), (R, kw)


class _Operand:
    def __init__(self, K):
        self.xq = torch.zeros(16 * K // 2, dtype=torch.uint8, device="cuda")
        self.xsf = torch.zeros(16 * K // 16, dtype=torch.uint8, device="cuda")
        self.xgs = torch.zeros(16, dtype=F32, device="cuda")

    def bits(self):
        return self.xq, self.xsf, self.xgs


@pytest.mark.parametrize("N,K,ctas", [(24576, 4096, 0), (24576, 4096, 2), (24576, 4096, 4), (256, 256, 1), (1536, 2048, 0)])
@pytest.mark.parametrize("R", [1, 3, 4, 8, 9, 12, 16])
@pytest.mark.parametrize("row_scale", [False, True])
def test_swiglu_operand_is_the_product_then_the_operand_kernel(hy, N, K, ctas, R, row_scale):
    gen = torch.Generator(device="cuda").manual_seed(N + K + R)
    I = N // 2
    pw, q, _, _ = _case(hy, N, K, R, gen, segs=[(I, 0.0021), (N, 0.0013)])
    if row_scale:
        pw.row_scale = (torch.rand(N, device="cuda", generator=gen) * 0.003).to(F32)
    pqs = (torch.rand(I, device="cuda", generator=gen) + 0.5).to(BF16)
    s = torch.cuda.current_stream()
    eff = ctas or 1   # the shape's rule for the pair may differ from the plain product's
    gu = _run(hy, pw, q, R, hy.EPI_BF16, N, eff)
    gs = (gu.abs().max().float() ** 2 / (448 * 6) / 4).view(1)
    a, b = _Operand(I), _Operand(I)
    hy.call("frt_hy_silu_quant_rows_fp4_static", gu.data_ptr(), N, pqs.data_ptr(), R, I, gs.data_ptr(), *(t.data_ptr() for t in a.bits()),
            s.cuda_stream, 0)
    for _ in range(2):
        _s100().rows_umma_cl(pw, q, None, R, 0, s, ctas=eff, swiglu=(pqs, gs, b))
        torch.cuda.synchronize()
        assert a.xq.any() and a.xsf.any()
        for u, v in zip(a.bits(), b.bits()):
            assert torch.equal(u, v)


# ------------------------------------------------------------------------------------------------ BF16 weights
def _bf16_weight(hy, N, K, gen, row_scale=False, segs=None):
    w = (torch.randn(N, K, device="cuda", generator=gen) * 0.05).to(BF16)
    pw = hy.PackedWeight(hy.BF16, w.reshape(-1), None, N, K, segs or [(N, 1.0)])
    ws = torch.ones(N, dtype=F64, device="cuda")
    if row_scale:
        pw.row_scale = (torch.rand(N, device="cuda", generator=gen) + 0.5).to(F32)
        ws = pw.row_scale.to(F64)
    elif segs:
        ws[: segs[0][0]] = torch.tensor(segs[0][1], dtype=F32).to(F64)
    return pw, w, ws


@pytest.mark.parametrize("N,K", [(128, 64), (4096, 4096), (24576, 4096), (4096, 12288), (10240, 4096), (200, 2048), (12352, 4096)])
@pytest.mark.parametrize("R", [1, 3, 4, 8, 9, 12, 16])
@pytest.mark.parametrize("row_scale", [False, True])
def test_bf16_product(hy, N, K, R, row_scale):
    gen = torch.Generator(device="cuda").manual_seed(N + K + R)
    pw, w, ws = _bf16_weight(hy, N, K, gen, row_scale, None if row_scale or N < 256 else [(N // 2, 0.37), (N, 1.0)])
    x = (torch.randn(R, K + 8, device="cuda", generator=gen) * 2).to(BF16)   # a row stride wider than K
    ref = (x[:, :K].to(F64) @ w.to(F64).T) * ws[None]
    mag = (x[:, :K].to(F64).abs() @ w.to(F64).abs().T) * ws[None].abs()
    _check(hy, pw, x, ref, mag, N, R, gen, 0)


@pytest.mark.parametrize("N,K", [(24576, 4096), (4096, 12288), (12352, 4096)])
@pytest.mark.parametrize("fmt", ["bf16", "mx8"])
def test_rows_of_bf16_and_mx8_products_are_independent(hy, N, K, fmt):
    gen = torch.Generator(device="cuda").manual_seed(N + K)
    if fmt == "bf16":
        pw, _, _ = _bf16_weight(hy, N, K, gen)
        x = (torch.randn(16, K, device="cuda", generator=gen) * 2).to(BF16)
        rows = lambda R: x[:R].contiguous()
    else:
        pw, x, _, _ = _mx8_case(hy, N, K, 16, gen, True)

        def rows(R):
            q = hy._mx8_scratch(K, torch.device("cuda", 0))
            q.xq.random_(0, 0x70)
            hy.call("frt_hy_quant_mx8", x.data_ptr(), x.stride(0), R, K, q.xq.data_ptr(), q.xsf.data_ptr(),
                    torch.cuda.current_stream().cuda_stream, 0)
            return q
    full = _run(hy, pw, rows(16), 16, hy.EPI_F32, N)
    for R in (1, 3, 4, 8, 9, 12, 16):
        assert torch.equal(_run(hy, pw, rows(R), R, hy.EPI_F32, N), full[:R]), R


@pytest.mark.parametrize("N,K,ctas", [(24576, 4096, 1), (24576, 4096, 2), (24576, 4096, 4), (256, 64, 1)])
@pytest.mark.parametrize("R", [1, 3, 8, 9, 16])
@pytest.mark.parametrize("scaled", [False, True])
def test_swiglu_bf16_rows_are_the_product_then_the_swiglu_kernel(hy, N, K, ctas, R, scaled):
    gen = torch.Generator(device="cuda").manual_seed(N + K + R)
    I, s = N // 2, torch.cuda.current_stream()
    pw, _, _ = _bf16_weight(hy, N, K, gen, segs=[(I, 0.37), (N, 0.9)])
    x = (torch.randn(R, K, device="cuda", generator=gen)).to(BF16)
    pqs = (torch.rand(I, device="cuda", generator=gen) + 0.5).to(BF16) if scaled else None
    gu = _run(hy, pw, x, R, hy.EPI_BF16, N, ctas)
    a = torch.zeros(R, I + 8, dtype=BF16, device="cuda")
    if scaled:
        hy.call("frt_hy_silu_mul_scaled", gu.data_ptr(), N, pqs.data_ptr(), a.data_ptr(), I + 8, R, I, s.cuda_stream, 0)
    else:
        hy.call("frt_hy_silu_mul", gu.data_ptr(), N, a.data_ptr(), I + 8, R, I, s.cuda_stream, 0)
    b = torch.zeros_like(a)
    _s100().rows_umma_cl(pw, x, None, R, 0, s, ctas=ctas, swiglu=(pqs, None, b))
    torch.cuda.synchronize()
    assert a.any() and torch.equal(a, b)


def _mlp_chain(hy, R, gen, layers=6):
    """gate | up into down's operand, down onto the residual rows, the next layer's operand: dependent launches."""
    H, I = 4096, 12288
    s100 = _s100()
    gu, qg, _, _ = _case(hy, 2 * I, H, R, gen, segs=[(I, 0.0021), (2 * I, 0.0013)])
    dn, _, _, _ = _case(hy, H, I, R, gen, segs=[(H, 0.0009)])
    gu.act_scale = torch.tensor([0.002], dtype=F32, device="cuda")
    gs = torch.tensor([0.01], dtype=F32, device="cuda")
    pqs = (torch.rand(I, device="cuda", generator=gen) + 0.5).to(BF16)
    nw = (torch.randn(H, device="cuda", generator=gen) * 0.2).to(BF16)
    h0 = (torch.randn(16, H, device="cuda", generator=gen) * 2).to(BF16)
    h, xn, qa, qd = h0.clone(), torch.zeros(16, H, dtype=BF16, device="cuda"), _Operand(H), _Operand(I)
    torch.cuda.synchronize()   # made on the default stream; the callers run the chain on a stream of their own

    def run(s, h=h):
        for _ in range(layers):
            hy.call("frt_hy_norm_quant_rows_fp4_static", h.data_ptr(), H, R, H, nw.data_ptr(), 1e-6, 1.0, xn.data_ptr(), H,
                    gu.act_scale.data_ptr(), *(t.data_ptr() for t in qa.bits()), s.cuda_stream, 1)
            s100.rows_umma_cl(gu, qa, None, R, 0, s, swiglu=(pqs, gs, qd))
            s100.rows_umma_cl(dn, qd, h, R, hy.EPI_ADD, s)
    return h, h0, run


@pytest.mark.parametrize("R", [1, 4, 16])
def test_chain_in_a_graph_repeats(hy, R):
    """Dependent launches back to back, eager and captured in a CUDA graph: the same bits, 200 times."""
    gen = torch.Generator(device="cuda").manual_seed(R)
    h, h0, run = _mlp_chain(hy, R, gen)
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


@pytest.mark.skipif(not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"), reason="needs torch.cuda.CUDAGraph(keep_graph=True)")
def test_a_graph_of_cluster_launches_runs_on_other_buffers(hy):
    """core/cuda_graph_rebind.py on these launches (the shared passes' graphs are pointed at other sessions): the updated
    nodes keep their cluster, and hold the parameters of a capture made on the other buffers."""
    from flash_rt.core.cuda_graph_rebind import GraphRebind
    R = 4
    h, h0, run = _mlp_chain(hy, R, torch.Generator(device="cuda").manual_seed(17), layers=3)
    others = [h0.flip(0).clone(), (h0 * 0.5).clone()]
    torch.cuda.synchronize()
    s = torch.cuda.Stream()

    def capture(buf):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            run(s, buf)
        g.instantiate()
        return g

    want = []
    with torch.cuda.stream(s):
        for start in [h0] + others:
            buf = start.clone()
            run(s, buf)
            want.append(buf)
        s.synchronize()
        g = capture(h)
        rb = GraphRebind(g, [h], set_nodes=hy.lib().frt_hy_graph_set_nodes)
        direct = capture(others[0])
        assert rb.check(direct, [others[0]]) == rb.n_addresses > 0
        for _ in range(3):
            bufs = [b.clone() for b in [h0] + others]
            for b in bufs:
                rb.apply([b])
                g.replay()
            s.synchronize()
            for b, w in zip(bufs, want):
                assert not torch.equal(w, h0) and torch.equal(b, w)
