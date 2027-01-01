"""The long rows' state kernels of the SM 10.0 build (csrc/hybrid_sm100/long_rows.h) against the kernels they replace, bit
for bit: frt_hy_gdn_long_umma (the causal conv, the chunk operands and the state scan on tcgen05) against
frt_hy_gdn_conv_run_rs + frt_hy_gdn_recur_wyf, the attention prep, the gated norm; the row counts of one to four robots'
observations, random tensors at the real head counts and state sizes."""
import ctypes

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

BF16, F32 = torch.bfloat16, torch.float32
KH, VH, D = 16, 32, 128
ROWS = [917, 1069, 2138, 3207, 4276]


@pytest.fixture(scope="module")
def sm100():
    from flash_rt.hardware.blackwell import hybrid_sm100
    hybrid_sm100.bind()
    return hybrid_sm100


@pytest.fixture(scope="module")
def hy(sm100):
    return sm100.bind()


def _stream():
    return torch.cuda.current_stream().cuda_stream


def _bits(t):
    return t.contiguous().view(torch.uint8)


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


class Layer:
    """R rows as a layer's input projection leaves them, [q | k | v | z | a b (| a b)] with its column scales, and the states."""

    def __init__(self, R, seed=0, scales=True, ab_terms=1, own_ab=False):
        g = torch.Generator(device="cuda").manual_seed(1000 * seed + R)
        rn = lambda *s: torch.randn(*s, device="cuda", generator=g)
        self.R, self.C = R, (2 * KH + VH) * D
        self.abo = self.C + VH * D
        self.N = self.abo + 2 * VH * ab_terms
        self.ab_lo = 2 * VH if ab_terms == 2 else 0
        self.x = (rn(R, self.N) * 1.3).to(BF16)
        self.rs = (torch.rand(self.N, device="cuda", generator=g) + 0.5) if scales else None
        # (the unquantized pair's a and b are a projection of their own)
        self.ab = (rn(R, 2 * VH * ab_terms) * 1.3).to(BF16) if own_ab else None
        self.conv_w = (rn(self.C, 4) * 0.5).to(BF16)
        self.nea = -torch.exp(torch.rand(VH, device="cuda", generator=g) * 2).to(F32)
        self.dtb = (torch.rand(VH, device="cuda", generator=g) * 4 - 6).to(F32)
        self.conv0, self.rec0 = rn(3, self.C).to(BF16), (rn(VH, D, D) * 0.1).to(F32)
        torch.cuda.synchronize()

    def _ab(self):
        return (self.ab.data_ptr(), self.ab.stride(0)) if self.ab is not None else (self.x.data_ptr() + 2 * self.abo, self.N)

    def _rs(self, col=0):
        return self.rs.data_ptr() + 4 * col if self.rs is not None else None

    def fresh(self):
        r = (self.conv0.clone(), self.rec0.clone(), torch.full((self.R, VH, D), float("nan"), dtype=BF16, device="cuda"))
        torch.cuda.synchronize()
        return r

    def old(self, hy):
        conv, rec, out = self.fresh()
        qk, v = torch.zeros(self.R, 2 * KH * D, dtype=BF16, device="cuda"), torch.zeros(self.R, VH * D, dtype=BF16, device="cuda")
        ws = torch.empty(hy.lib().frt_hy_gdn_wyf_ws_bytes(self.R, VH), dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        hy.call("frt_hy_gdn_conv_run_rs", self.x.data_ptr(), self.N, self._rs(), self.conv_w.data_ptr(), conv.data_ptr(),
                qk.data_ptr(), v.data_ptr(), VH * D, self.R, self.C, KH, _stream(), 0)
        hy.call("frt_hy_gdn_recur_wyf", qk.data_ptr(), v.data_ptr(), VH * D, *self._ab(), self.ab_lo,
                self.nea.data_ptr(), self.dtb.data_ptr(), rec.data_ptr(), out.data_ptr(), self.R, KH, VH, ws.data_ptr(),
                self._rs(self.abo), _stream(), 0)
        torch.cuda.synchronize()
        return conv, rec, out

    def workspace(self, sm100):
        ws = torch.full((sm100.gdn_long_umma_ws_bytes(self.R, KH, VH),), 0xFF, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        return ws

    def launch(self, sm100, conv, rec, out, ws, vb=0, pdl=1):
        sm100.gdn_long_umma(_stream(), pdl=pdl, x=self.x.data_ptr(), ldx=self.N, rs=self._rs(), conv_w=self.conv_w.data_ptr(),
                            conv_state=conv.data_ptr(), ab=self._ab()[0], ldab=self._ab()[1], ab_lo=self.ab_lo,
                            ab_rs=self._rs(self.abo), neg_exp_a=self.nea.data_ptr(), dt_bias=self.dtb.data_ptr(),
                            rec_state=rec.data_ptr(), out=out.data_ptr(), ws=ws.data_ptr(), R=self.R, kh=KH, vh=VH, vb=vb)


def _check(layer, sm100, ref, vb):
    got = layer.fresh()
    layer.launch(sm100, *got, layer.workspace(sm100), vb=vb)
    torch.cuda.synchronize()
    for name, a, b in zip(("conv state", "recurrent state", "output"), ref, got):
        assert _same(a, b), f"{name}: {int((_bits(a) != _bits(b)).sum())} bytes differ"


@pytest.mark.parametrize("R", ROWS)
@pytest.mark.parametrize("vb", [32, 64])
def test_gdn_equals_the_kernels_it_replaces(hy, sm100, R, vb):
    layer = Layer(R)
    ref = layer.old(hy)
    assert torch.isfinite(ref[2].float()).all()
    _check(layer, sm100, ref, vb)


@pytest.mark.parametrize("R", [1, 2, 3, 17, 63, 64, 65, 66, 127, 128, 200])
def test_gdn_chunk_tails(hy, sm100, R):
    for ab_terms, scales, own_ab in ((1, True, False), (2, True, False), (1, False, True), (2, False, False)):
        layer = Layer(R, seed=ab_terms, scales=scales, ab_terms=ab_terms, own_ab=own_ab)
        ref = layer.old(hy)
        for vb in (32, 64):
            _check(layer, sm100, ref, vb)


def test_gdn_refuses_other_head_counts(sm100):
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    a = sm100.GdnLongUmmaArgs(R=64, kh=16, vh=16)
    assert hy.lib().frt_hy_gdn_long_umma(ctypes.byref(a), _stream()) == 1


def test_gdn_repeats_in_a_graph(hy, sm100):
    """Three layers' calls, each behind the other as a pass launches them, from a graph: the same bits at every replay."""
    layers = [Layer(1069, seed=s) for s in range(3)]
    refs = [layer.old(hy) for layer in layers]
    got = [layer.fresh() for layer in layers]
    ws = layers[0].workspace(sm100)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for layer, (conv, rec, out) in zip(layers, got):
            layer.launch(sm100, conv, rec, out, ws)
    bad = torch.zeros(1, dtype=torch.int64, device="cuda")
    for _ in range(200):
        for layer, (conv, rec, out) in zip(layers, got):
            conv.copy_(layer.conv0)
            rec.copy_(layer.rec0)
            out.fill_(float("nan"))
        graph.replay()
        for ref, g in zip(refs, got):
            for a, b in zip(ref, g):
                bad += (_bits(a) != _bits(b)).any()
    assert int(bad) == 0


@pytest.mark.parametrize("n", [2, 4])
def test_gdn_right_after_streams_join(hy, sm100, n):
    """n sequences' runs on streams of their own, each launched right behind the join of the streams before (the shape of
    a shared observation: one product, the runs side by side, one gated norm), 40 times: every run has its own bits."""
    R, K = 1069, VH * D
    layers = [Layer(R, seed=s) for s in range(n)]
    refs = [layer.old(hy) for layer in layers]
    got = [layer.fresh() for layer in layers]
    wss = [layer.workspace(sm100) for layer in layers]
    nw = torch.ones(D, dtype=BF16, device="cuda")
    gated = [torch.empty(R, K, dtype=BF16, device="cuda") for _ in layers]
    x0 = [layer.x.clone() for layer in layers]
    main = torch.cuda.current_stream()
    side = [torch.cuda.Stream() for _ in range(n - 1)]
    torch.cuda.synchronize()
    bad = torch.zeros(1, dtype=torch.int64, device="cuda")
    for _ in range(40):
        for layer, (conv, rec, out), x in zip(layers, got, x0):   # (the rows are this stream's, written just before)
            conv.copy_(layer.conv0)
            rec.copy_(layer.rec0)
            layer.x.zero_()
            layer.x.copy_(x)
        for i, st in enumerate(side, 1):
            st.wait_stream(main)
            with torch.cuda.stream(st):
                layers[i].launch(sm100, *got[i], wss[i])
        layers[0].launch(sm100, *got[0], wss[0])
        for st in side:
            main.wait_stream(st)
        for i, layer in enumerate(layers):
            hy.call("frt_hy_gated_norm_long", got[i][2].data_ptr(), layer.x.data_ptr() + 2 * layer.C, layer.N, None, nw.data_ptr(),
                    gated[i].data_ptr(), R, VH, 1e-6, main.cuda_stream, 1)
        for ref, g in zip(refs, got):
            for a, b in zip(ref, g):
                bad += (_bits(a) != _bits(b)).any()
    assert int(bad) == 0


# ------------------------------------------------------------------------------------------------ attention prep
@pytest.mark.parametrize("R", [17, 31, 33] + ROWS)
@pytest.mark.parametrize("pos3,scales", [(False, True), (True, True), (True, False)])
def test_attn_prep_equals_the_rows_kernel(hy, R, pos3, scales):
    g = torch.Generator(device="cuda").manual_seed(R + pos3)
    heads, kvh, DA, rot = 16, 4, 256, 64
    ldq = heads * 2 * DA + 2 * kvh * DA
    qkv = (torch.randn(R, ldq, device="cuda", generator=g) * 2).to(BF16)
    rs = torch.rand(ldq, device="cuda", generator=g) + 0.5
    qn, kn = ((torch.randn(DA, device="cuda", generator=g) * 0.1).to(BF16) for _ in range(2))
    p3 = torch.randint(0, 5000, (R, 3), device="cuda", dtype=torch.int32, generator=g)
    base, kvl = (torch.tensor([v], device="cuda", dtype=torch.int32) for v in (3700, 11))
    inv = 1.0 / (1e7 ** (torch.arange(0, rot, 2, device="cuda", dtype=F32) / rot))
    res = []
    for new in (False, True):
        q = torch.full((R, heads, DA), float("nan"), dtype=BF16, device="cuda")
        kc = torch.zeros(R + 16, kvh, DA, dtype=BF16, device="cuda")
        vc = torch.zeros_like(kc)
        torch.cuda.synchronize()
        args = (qkv.data_ptr(), ldq, qn.data_ptr(), kn.data_ptr(), q.data_ptr(), kc.data_ptr(), vc.data_ptr(), kvl.data_ptr(),
                p3.data_ptr() if pos3 else None, base.data_ptr(), inv.data_ptr(), R, heads, kvh, DA, rot, 1e-6)
        r = rs.data_ptr() if scales else None
        if new:
            hy.call("frt_hy_attn_prep_long", *args, r, _stream(), 1)
        else:
            hy.call("frt_hy_attn_prep_rows", *args, 8, r, _stream(), 0)
        torch.cuda.synchronize()
        res.append((q, kc, vc))
    for a, b in zip(*res):
        assert _same(a, b)


# ------------------------------------------------------------------------------------------------ gated norm
def test_silu_fast_form(hy):
    n = torch.zeros(1, dtype=torch.int32, device="cuda")
    hy.call("frt_hy_silu_f32_mismatches", n.data_ptr(), _stream())
    assert int(n) == 0


@pytest.mark.parametrize("R", [17, 128] + ROWS)
@pytest.mark.parametrize("scales", [True, False])
def test_gated_norm_equals_the_rs_kernel(hy, R, scales):
    from flash_rt.hardware.thor import hybrid_sm110
    K = VH * D
    g = torch.Generator(device="cuda").manual_seed(R)
    o = (torch.randn(R, K, device="cuda", generator=g) * 0.7).to(BF16)
    o[R // 2, :D] = 0                                                                  # a head's row of zeros
    z = (torch.randn(R, K + 64, device="cuda", generator=g) * 3).to(BF16)
    z[1, 5:9], z[2, 7], z[3, 300], z[4, 11], z[5, 12] = 0.0, -0.0, 1e-30, 88.0, -95.0   # outside the fast form's range
    rs = torch.rand(K, device="cuda", generator=g) + 0.5
    w = (torch.randn(D, device="cuda", generator=g) * 0.2 + 1).to(BF16)
    r = rs.data_ptr() if scales else None
    Rp = (R + 127) // 128 * 128
    seg = (ctypes.c_float * 4)(0.5, 1.0, 2.0, 3.0)
    for table in (False, True):
        hybrid_sm110.use_silu_table(table, "cuda")
        res = []
        for name in ("frt_hy_gated_norm_rs", "frt_hy_gated_norm_long"):
            out = torch.full((R, K), float("nan"), dtype=BF16, device="cuda")
            xq = torch.zeros(Rp, K, dtype=torch.uint8, device="cuda")
            xsf = torch.zeros(Rp * (K // 32), dtype=torch.uint8, device="cuda")
            xs, al = torch.zeros(1, device="cuda"), torch.zeros(4, device="cuda")
            torch.cuda.synchronize()
            hy.call(name, o.data_ptr(), z.data_ptr(), K + 64, r, w.data_ptr(), out.data_ptr(), R, VH, 1e-6, _stream(), 0)
            hy.call(name + "_mx8", o.data_ptr(), z.data_ptr(), K + 64, r, w.data_ptr(), R, VH, 1e-6, xq.data_ptr(), xsf.data_ptr(),
                    xs.data_ptr(), al.data_ptr(), seg, _stream(), 0)
            torch.cuda.synchronize()
            res.append((out, xq, xsf, xs, al))
        hybrid_sm110.use_silu_table(False, "cuda")
        for a, b in zip(*res):
            assert _same(a, b)
