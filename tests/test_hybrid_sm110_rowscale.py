"""The readers that apply a per-row-scaled projection's scales on load (Thor's deferred frt_hy_rowscale_bf16) give
the original readers' outputs after the in-place rescale, bitwise: conv run (+ conv state), WY prep gates, gated
norm, attention prep, attention gate."""
import pytest
import torch

from flash_rt.hardware.thor import hybrid_sm110

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0) or not hybrid_sm110.available(),
    reason="needs an SM 11.0 GPU and libflashrt_hybrid_sm110.so")
BF16 = torch.bfloat16


def _setup(R, N, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    y = (torch.randn(R, N, device="cuda", generator=g) * 3).to(BF16)       # the GEMM's unscaled BF16 product
    rs = (torch.rand(N, device="cuda", generator=g) * 0.02 + 1e-3).float()
    hy = hybrid_sm110.bind()
    ys = y.clone()
    s = torch.cuda.current_stream().cuda_stream
    hy.call("frt_hy_rowscale_bf16", ys.data_ptr(), ys.stride(0), R, N, rs.data_ptr(), s, 0)
    return hy, g, y, ys, rs, s


def _eq(a, b):
    torch.cuda.synchronize()
    return torch.equal(a.view(torch.int16) if a.dtype == BF16 else a, b.view(torch.int16) if b.dtype == BF16 else b)


@pytest.mark.parametrize("R", [17, 920])
def test_conv_run(R):
    kh, vh = 16, 32
    C = 2 * kh * 128 + vh * 128
    N = C + vh * 128 + 2 * vh
    hy, g, y, ys, rs, s = _setup(R, N, R)
    w = (torch.randn(C, 4, device="cuda", generator=g) * 0.5).to(BF16)
    st0 = torch.randn(3, C, device="cuda", generator=g).to(BF16)
    outs = []
    for deferred in (False, True):
        st = st0.clone()
        qk = torch.empty(R, 2 * kh * 128, dtype=BF16, device="cuda")
        vb = torch.empty(R, vh * 128, dtype=BF16, device="cuda")
        if deferred:
            hy.call("frt_hy_gdn_conv_run_rs", y.data_ptr(), N, rs.data_ptr(), w.data_ptr(), st.data_ptr(), qk.data_ptr(),
                    vb.data_ptr(), vh * 128, R, C, kh, s, 0)
        else:
            hy.call("frt_hy_gdn_conv_run", ys.data_ptr(), N, w.data_ptr(), st.data_ptr(), qk.data_ptr(), 1, vb.data_ptr(),
                    vh * 128, R, C, kh, hy.COMMIT, s, 0)
        outs.append((qk, vb, st))
    assert all(_eq(a, b) for a, b in zip(*outs))


@pytest.mark.parametrize("R", [17, 920])
def test_gated_norm(R):
    vh = 32
    N = 8192 + vh * 128 + 2 * vh
    hy, g, y, ys, rs, s = _setup(R, N, R + 1)
    o = torch.randn(R, vh * 128, device="cuda", generator=g).to(BF16)
    w = torch.randn(128, device="cuda", generator=g).to(BF16)
    a, b = (torch.empty(R, vh * 128, dtype=BF16, device="cuda") for _ in range(2))
    hy.call("frt_hy_gated_norm", o.data_ptr(), ys.data_ptr() + 8192 * 2, N, w.data_ptr(), a.data_ptr(), R, vh, 1e-6, s, 0)
    hy.call("frt_hy_gated_norm_rs", o.data_ptr(), y.data_ptr() + 8192 * 2, N, rs.data_ptr() + 8192 * 4, w.data_ptr(),
            b.data_ptr(), R, vh, 1e-6, s, 0)
    assert _eq(a, b)


@pytest.mark.parametrize("R", [17, 920])
def test_attention_readers(R):
    heads, kvh, D, rot = 16, 4, 256, 64
    N = heads * 2 * D + 2 * kvh * D
    hy, g, y, ys, rs, s = _setup(R, N, R + 2)
    qn, kn = ((torch.randn(D, device="cuda", generator=g) * 0.1).to(BF16) for _ in range(2))
    p3 = torch.randint(0, 500, (R, 3), device="cuda", dtype=torch.int32, generator=g)
    base, kvl = torch.tensor([3], device="cuda", dtype=torch.int32), torch.tensor([5], device="cuda", dtype=torch.int32)
    inv = 1.0 / (1e7 ** (torch.arange(0, rot, 2, device="cuda", dtype=torch.float32) / rot))
    o = torch.randn(R, heads * D, device="cuda", generator=g).to(BF16)
    res = []
    for deferred in (False, True):
        src = y if deferred else ys
        q = torch.empty(R, heads, D, dtype=BF16, device="cuda")
        kc, vc = (torch.zeros(R + 8, kvh, D, dtype=BF16, device="cuda") for _ in range(2))
        gated = torch.empty(R, heads * D, dtype=BF16, device="cuda")
        hy.call("frt_hy_attn_prep_rows", src.data_ptr(), N, qn.data_ptr(), kn.data_ptr(), q.data_ptr(), kc.data_ptr(),
                vc.data_ptr(), kvl.data_ptr(), p3.data_ptr(), base.data_ptr(), inv.data_ptr(), R, heads, kvh, D, rot, 1e-6,
                8, rs.data_ptr() if deferred else None, s, 0)
        if deferred:
            hy.call("frt_hy_attn_gate_rs", o.data_ptr(), y.data_ptr(), N, rs.data_ptr(), gated.data_ptr(), R, heads, D, s, 0)
        else:
            hy.call("frt_hy_attn_gate", o.data_ptr(), ys.data_ptr(), N, gated.data_ptr(), R, heads, D, s, 0)
        res.append((q, kc, vc, gated))
    assert all(_eq(a, b) for a, b in zip(*res))


@pytest.mark.parametrize("R", [17, 920])
def test_wy_gates(R):
    kh, vh, D = 16, 32, 128
    abo = 8192 + vh * D
    N = abo + 2 * vh
    hy, g, y, ys, rs, s = _setup(R, N, R + 3)
    qk16 = (torch.randn(R, 2 * kh * D, device="cuda", generator=g) * 0.3).to(BF16)
    v = torch.randn(R, vh * D, device="cuda", generator=g).to(BF16)
    nea = -torch.rand(vh, device="cuda", generator=g) * 8
    dtb = torch.randn(vh, device="cuda", generator=g)
    rec0 = torch.randn(vh, D, D, device="cuda", generator=g) * 0.1
    res = []
    for deferred in (False, True):
        rec = rec0.clone()
        out = torch.empty(R, vh, D, dtype=BF16, device="cuda")
        ws = torch.empty(max(16, hy.lib().frt_hy_gdn_wyf_ws_bytes(R, vh)), dtype=torch.uint8, device="cuda")
        src = y if deferred else ys
        hy.call("frt_hy_gdn_recur_wyf", qk16.data_ptr(), v.data_ptr(), vh * D, src.data_ptr() + abo * 2, N, 0,
                nea.data_ptr(), dtb.data_ptr(), rec.data_ptr(), out.data_ptr(), R, kh, vh, ws.data_ptr(),
                rs.data_ptr() + abo * 4 if deferred else None, s, 0)
        res.append((out, rec))
    assert all(_eq(a, b) for a, b in zip(*res))


def _mx8_of(hy, x, s):
    """frt_hy_lt_quant's MXFP8 operand of BF16 rows x [R, K]: (values, tiled scales, xscale, alpha)."""
    import ctypes
    R, K = x.shape
    xq = torch.full((R, K), 0xAB, dtype=torch.uint8, device="cuda")
    xsf = torch.full(((R + 127) // 128 * 128 * ((K // 32 + 3) // 4 * 4),), 0xCD, dtype=torch.uint8, device="cuda")
    xs, al, junk = torch.zeros(1, device="cuda"), torch.zeros(4, device="cuda"), torch.empty(4, device="cuda")
    hy.call("frt_hy_lt_quant", hy.FP8, x.data_ptr(), x.stride(0), R, K, junk.data_ptr(), xq.data_ptr(), xsf.data_ptr(),
            xs.data_ptr(), (ctypes.c_float * 4)(1.0, 0.5, 1.0, 1.0), al.data_ptr(), s, 0)
    return xq, xsf, xs, al


@pytest.mark.parametrize("R", [17, 130, 920])
def test_gated_norm_and_gate_mx8(R):
    """The MXFP8-operand forms of the gated norm and the attention gate equal frt_hy_lt_quant of their BF16 output:
    values of the real rows, scales up to the 128-row padding, xscale and the segment multipliers."""
    import ctypes
    vh = 32
    N = 8192 + vh * 128 + 2 * vh
    hy, g, y, ys, rs, s = _setup(R, N, R + 5)
    o = (torch.randn(R, vh * 128, device="cuda", generator=g) * 3).to(BF16)
    w = torch.randn(128, device="cuda", generator=g).to(BF16)
    seg = (ctypes.c_float * 4)(1.0, 0.5, 1.0, 1.0)
    cases = []
    gated = torch.empty(R, vh * 128, dtype=BF16, device="cuda")
    hy.call("frt_hy_gated_norm_rs", o.data_ptr(), y.data_ptr() + 8192 * 2, N, rs.data_ptr() + 8192 * 4, w.data_ptr(),
            gated.data_ptr(), R, vh, 1e-6, s, 0)
    ref = _mx8_of(hy, gated, s)
    out = (torch.full_like(ref[0], 0x5A), torch.full_like(ref[1], 0x77), torch.zeros(1, device="cuda"),
           torch.zeros(4, device="cuda"))
    hy.call("frt_hy_gated_norm_rs_mx8", o.data_ptr(), y.data_ptr() + 8192 * 2, N, rs.data_ptr() + 8192 * 4,
            w.data_ptr(), R, vh, 1e-6, out[0].data_ptr(), out[1].data_ptr(), out[2].data_ptr(), out[3].data_ptr(),
            seg, s, 0)
    cases.append((ref, out))
    heads, kvh, D = 16, 4, 256
    Na = heads * 2 * D + 2 * kvh * D
    hy, g, y, ys, rs, s = _setup(R, Na, R + 6)
    oa = torch.randn(R, heads * D, device="cuda", generator=g).to(BF16)
    gated = torch.empty(R, heads * D, dtype=BF16, device="cuda")
    hy.call("frt_hy_attn_gate_rs", oa.data_ptr(), y.data_ptr(), Na, rs.data_ptr(), gated.data_ptr(), R, heads, D, s, 0)
    ref = _mx8_of(hy, gated, s)
    out = (torch.full_like(ref[0], 0x5A), torch.full_like(ref[1], 0x77), torch.zeros(1, device="cuda"),
           torch.zeros(4, device="cuda"))
    hy.call("frt_hy_attn_gate_rs_mx8", oa.data_ptr(), y.data_ptr(), Na, rs.data_ptr(), R, heads, D, out[0].data_ptr(),
            out[1].data_ptr(), out[2].data_ptr(), out[3].data_ptr(), seg, s, 0)
    cases.append((ref, out))
    torch.cuda.synchronize()
    for (rq, rsf, rxs, ral), (oq, osf, oxs, oal) in cases:
        assert torch.equal(rq, oq) and torch.equal(rsf, osf) and torch.equal(rxs, oxs) and torch.equal(ral, oal)


def test_mx8_scale_exponent_on_all_floats():
    """The *_mx8 kernels' scale exponent (from the float's bits) equals frt_hy_lt_quant's (log2f with corrections) on
    every finite non-negative float."""
    hy = hybrid_sm110.bind()
    n = torch.zeros(1, dtype=torch.int32, device="cuda")
    hy.call("frt_hy_mx8_exp_mismatches", n.data_ptr(), torch.cuda.current_stream().cuda_stream)
    assert n.item() == 0


@pytest.mark.parametrize("mx8", [False, True])
def test_gated_norm_silu_table(mx8):
    """The gated norms with the SiLU table (hybrid_sm110.use_silu_table) equal the expression: z over all 65536 BF16
    values (16 rows of 32 heads x 128), several o / w draws, BF16 and MXFP8-operand outputs."""
    R, vh = 16, 32
    N = 8192 + vh * 128 + 2 * vh
    hy, g, y, ys, rs, s = _setup(R, N, 31 + mx8)
    zbits = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16).view(BF16).view(R, vh * 128)
    y[:, 8192:8192 + vh * 128] = zbits
    ones = torch.ones(N, dtype=torch.float32, device="cuda")
    xs, al = torch.empty(1, device="cuda"), torch.empty(4, device="cuda")
    seg = (__import__("ctypes").c_float * 4)(1, 1, 1, 1)
    try:
        for trial in range(4):
            o = (torch.randn(R, vh * 128, device="cuda", generator=g) * (0.1 * 10 ** trial)).to(BF16)
            w = (torch.randn(128, device="cuda", generator=g) * 0.5 + (trial - 1)).to(BF16)
            outs = []
            for tab in (False, True):
                hybrid_sm110.use_silu_table(tab)
                if mx8:
                    xq = torch.empty(R, vh * 128, dtype=torch.uint8, device="cuda")
                    xsf = torch.zeros(128 * (vh * 128 // 32), dtype=torch.uint8, device="cuda")
                    hy.call("frt_hy_gated_norm_rs_mx8", o.data_ptr(), y.data_ptr() + 8192 * 2, N, ones.data_ptr(),
                            w.data_ptr(), R, vh, 1e-6, xq.data_ptr(), xsf.data_ptr(), xs.data_ptr(), al.data_ptr(), seg,
                            s, 0)
                    outs.append((xq, xsf))
                else:
                    out = torch.empty(R, vh * 128, dtype=BF16, device="cuda")
                    hy.call("frt_hy_gated_norm_rs", o.data_ptr(), y.data_ptr() + 8192 * 2, N, ones.data_ptr(),
                            w.data_ptr(), out.data_ptr(), R, vh, 1e-6, s, 0)
                    outs.append((out,))
            for a, b in zip(*outs):
                assert _eq(a, b), trial
    finally:
        hybrid_sm110.use_silu_table(False)
