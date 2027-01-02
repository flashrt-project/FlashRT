"""The DeltaNet state step in one launch (frt_hy_gdn_step, csrc/hybrid_sm120/gdn_step.cu) against the kernels it
replaces -- frt_hy_gdn_conv, frt_hy_gdn_recur, frt_hy_gated_norm, and for the next product's operand frt_hy_quant_mx8 or
frt_hy_quant_rows_fp4_static -- bit for bit in every buffer they write, on random tensors: 1..16 rows, committed and
peeked, the gates in one or two parts, one or two value heads per key head; every BF16 value through its SiLUs; and
the same bits on every one of 200 calls. Any GPU from SM 9.0 on (the NVFP4 operand from SM 10.0 on)."""
import ctypes

import pytest
import torch

CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
pytestmark = pytest.mark.skipif(CAP < (9, 0), reason="needs an SM 9.0 GPU or later")
BF16, F32 = torch.bfloat16, torch.float32
D = 128


@pytest.fixture(scope="module")
def hy():
    if CAP == (12, 0):
        from flash_rt.hardware.blackwell import hybrid_sm120 as m
        m.lib()
        return m
    if CAP == (10, 0):
        from flash_rt.hardware.blackwell import hybrid_sm100
        return hybrid_sm100.bind()
    if CAP == (11, 0):
        from flash_rt.hardware.thor import hybrid_sm110
        return hybrid_sm110.bind()
    from flash_rt.hardware.rtx import hybrid_sm90
    return hybrid_sm90.bind()


def _p(t):
    return None if t is None else t.data_ptr()


class Case:
    """One layer's inputs: the projection's rows [q | k | v | z | a b (a_lo b_lo)], weights and states."""

    def __init__(self, kh, vh, terms, seed, zero_state=False):
        g = torch.Generator(device="cuda").manual_seed(seed)
        rn = lambda *s: torch.randn(*s, device="cuda", generator=g)
        self.kh, self.vh, self.C = kh, vh, (2 * kh + vh) * D
        self.abo = self.C + vh * D
        self.N = self.abo + 2 * vh * terms
        self.ab_lo = 2 * vh if terms == 2 else 0
        self.x = (rn(16, self.N) * torch.exp(rn(16, 1))).to(BF16)
        self.w = (rn(self.C, 4) * 0.6).to(BF16)
        self.nea = -torch.exp(torch.rand(vh, device="cuda", generator=g) * 2.7).to(F32)
        self.dtb = (torch.rand(vh, device="cuda", generator=g) * 5 - 7).to(F32)
        self.nw = (1 + rn(D) * 0.2).to(BF16)
        self.gs = torch.full((1,), 2.7e-3, dtype=F32, device="cuda")
        self.cst = rn(3, self.C).to(BF16)
        self.rec = (rn(vh, D, D) * 0.05).to(F32)
        if zero_state:
            self.cst.zero_()
            self.rec.zero_()

    def out(self):
        """The buffers the step writes, filled with a pattern: what a call leaves alone must keep it."""
        f = lambda *s, dt=BF16: torch.full(s, 7.0, dtype=dt, device="cuda")
        b = dict(qk=f(16, 2 * self.kh * D, dt=F32), v=f(16, self.vh * D + 8), mix=f(16, self.vh * D),
                 gated=f(16, self.vh * D), cst=self.cst.clone(), rec=self.rec.clone(),
                 xq=torch.full((16, self.vh * D // 2), 0x5A, dtype=torch.uint8, device="cuda"),
                 xsf=torch.full((16, self.vh * D // 16), 0x5A, dtype=torch.uint8, device="cuda"), xgs=f(16, dt=F32),
                 mq=torch.full((16, self.vh * D), 0x5A, dtype=torch.uint8, device="cuda"),
                 msf=torch.full(((self.vh * 4 + 3) // 4 * 512,), 0x5A, dtype=torch.uint8, device="cuda"))
        return b


def _chain(hy, c, R, mode, operand=0, pdl=1):
    b, s = c.out(), torch.cuda.current_stream().cuda_stream
    hy.call("frt_hy_gdn_conv", _p(c.x), c.N, _p(c.w), _p(b["cst"]), _p(b["qk"]), _p(b["v"]), b["v"].stride(0), R, None,
            c.C, c.kh, mode, s, pdl)
    hy.call("frt_hy_gdn_recur", _p(b["qk"]), _p(b["v"]), b["v"].stride(0), _p(c.x) + 2 * c.abo, c.N, c.ab_lo, _p(c.nea),
            _p(c.dtb), _p(b["rec"]), _p(b["mix"]), R, None, c.kh, c.vh, mode, s, pdl)
    hy.call("frt_hy_gated_norm", _p(b["mix"]), _p(c.x) + 2 * c.C, c.N, _p(c.nw), _p(b["gated"]), R, c.vh, 1e-6, s, pdl)
    if operand == 1:
        hy.call("frt_hy_quant_mx8", _p(b["gated"]), b["gated"].stride(0), R, c.vh * D, _p(b["mq"]), _p(b["msf"]), s, pdl)
    if operand == 2:
        hy.call("frt_hy_quant_rows_fp4_static", _p(b["gated"]), b["gated"].stride(0), R, c.vh * D, _p(c.gs), _p(b["xq"]),
                _p(b["xsf"]), _p(b["xgs"]), s, pdl)
    torch.cuda.synchronize()
    return b


def _step(hy, c, R, mode, operand=0, pdl=1, early=1, skip=(), b=None, sync=True):
    b = b or c.out()
    xq, xsf = ("mq", "msf") if operand == 1 else ("xq", "xsf")
    g = lambda k: None if k in skip else _p(b[k])
    hy.gdn_step(torch.cuda.current_stream().cuda_stream, x=_p(c.x), z=_p(c.x) + 2 * c.C, ab=_p(c.x) + 2 * c.abo,
                ldx=c.N, ldab=c.N, ab_lo=c.ab_lo, R=R, kh=c.kh, vh=c.vh, mode=mode, state_early=early, conv_w=_p(c.w),
                conv_state=_p(b["cst"]), rec_state=_p(b["rec"]), neg_exp_a=_p(c.nea), dt_bias=_p(c.dtb),
                norm_w=_p(c.nw), eps=1e-6, qk=g("qk"), v=g("v"), ldv=b["v"].stride(0), mix=g("mix"), gated=g("gated"),
                operand=operand, op_row=0, op_rows=R, gs=_p(c.gs), xq=_p(b[xq]), xsf=_p(b[xsf]), xgs=_p(b["xgs"]), pdl=pdl)
    if sync:
        torch.cuda.synchronize()
    return b


def _same(a, b, skip=()):
    for k in a:
        if k not in skip:
            x, y = a[k].contiguous().view(torch.uint8), b[k].contiguous().view(torch.uint8)
            assert torch.equal(x, y), f"{k}: {(a[k] != b[k]).sum().item()} of {a[k].numel()} differ"


FP4 = 2 if CAP >= (10, 0) else 0


@pytest.mark.parametrize("kh,vh,terms", [(16, 32, 2), (16, 32, 1), (4, 8, 2), (4, 4, 1)])
@pytest.mark.parametrize("R", [1, 2, 3, 4, 5, 8, 9, 12, 16])
@pytest.mark.parametrize("mode", ["COMMIT", "PEEK"])
def test_step_is_the_chain(hy, kh, vh, terms, R, mode):
    m = getattr(hy, mode)
    for seed in range(4):
        c = Case(kh, vh, terms, 100 * R + seed, zero_state=seed == 2)
        op = (1, FP4, 1, 0)[seed]
        ref = _chain(hy, c, R, m, op)
        got = _step(hy, c, R, m, op, early=seed % 2)
        assert torch.isfinite(ref["gated"][:R].float()).all() and ref["mix"][:R].abs().sum() > 0
        assert torch.equal(ref["rec"], c.rec) == (m == hy.PEEK)
        _same(ref, got)


def test_the_kernels_silus_on_every_bf16_input(hy):
    n = torch.full((3,), -1, dtype=torch.int32, device="cuda")
    f = hy.lib().frt_hy_gdn_step_math_mismatches
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    assert f(n.data_ptr(), torch.cuda.current_stream().cuda_stream) == 0
    assert n.tolist() == [0, 0, 0]


def test_every_bf16_value_through_the_kernel(hy):
    """All 65536 patterns as gate columns z, and every finite one below 2^40 as the output of a v channel's
    convolution, through the kernel itself."""
    c = Case(16, 32, 2, 6)
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16).view(BF16)
    c.x[:, c.C: c.C + 4096] = bits.view(16, 4096)
    v = torch.where(bits.float().abs() < 2.0 ** 40, bits, torch.zeros_like(bits)).view(16, 4096)
    c.x[:, 2 * 16 * D: c.C] = v
    c.w[2 * 16 * D:] = torch.tensor([0, 0, 0, 1], dtype=BF16, device="cuda")
    _same(_chain(hy, c, 16, hy.PEEK), _step(hy, c, 16, hy.PEEK))


@pytest.mark.parametrize("op", [1, 2])
def test_runs_of_rows_share_an_operand(hy, op):
    """Rows of several sequences, a call each on its own state, into one operand: the operand of all the rows."""
    if op == 2 and not FP4:
        pytest.skip("the NVFP4 conversions exist from SM 10.0 on")
    c = Case(16, 32, 2, 7)
    s = torch.cuda.current_stream().cuda_stream
    run, n = 3, 4
    R = run * n
    ref, got = c.out(), c.out()
    parts = []
    for i in range(n):
        one = Case(16, 32, 2, 7)
        one.x = c.x[i * run:]
        parts.append(_chain(hy, one, run, hy.COMMIT)["gated"][:run])
        b = one.out()
        q, sf = ("mq", "msf") if op == 1 else ("xq", "xsf")
        hy.gdn_step(s, x=_p(one.x), z=_p(one.x) + 2 * c.C, ab=_p(one.x) + 2 * c.abo, ldx=c.N, ldab=c.N, ab_lo=c.ab_lo,
                    R=run, kh=16, vh=32, mode=hy.COMMIT, conv_w=_p(c.w), conv_state=_p(b["cst"]), rec_state=_p(b["rec"]),
                    neg_exp_a=_p(c.nea), dt_bias=_p(c.dtb), norm_w=_p(c.nw), eps=1e-6, operand=op, op_row=i * run,
                    op_rows=R, gs=_p(c.gs), xq=_p(got[q]), xsf=_p(got[sf]), xgs=_p(got["xgs"]), pdl=1)
    g = torch.cat(parts).contiguous()
    if op == 1:
        hy.call("frt_hy_quant_mx8", _p(g), g.stride(0), R, 4096, _p(ref["mq"]), _p(ref["msf"]), s, 0)
    else:
        hy.call("frt_hy_quant_rows_fp4_static", _p(g), g.stride(0), R, 4096, _p(c.gs), _p(ref["xq"]), _p(ref["xsf"]),
                _p(ref["xgs"]), s, 0)
    torch.cuda.synchronize()
    _same(ref, got)


def test_outputs_can_be_left_out(hy):
    c = Case(16, 32, 2, 1)
    for skip in (("qk", "v", "mix"), ("mix",), ("gated",) if FP4 else ("v",)):
        ref, got, clean = _chain(hy, c, 3, hy.COMMIT, FP4), _step(hy, c, 3, hy.COMMIT, FP4, skip=skip), c.out()
        _same(ref, got, skip)
        _same({k: clean[k] for k in skip}, got)


def test_consecutive_calls_carry_the_state(hy):
    """16 rows committed as 1 + 3 + 12, row runs on the state the calls before left: the state of one 16-row chain."""
    c = Case(16, 32, 2, 3)
    ref = _chain(hy, c, 16, hy.COMMIT)
    b, x, r0 = c.out(), c.x, 0
    outs = []
    for n in (1, 3, 12):
        c.x = x[r0:]
        _step(hy, c, n, hy.COMMIT, b=b)
        outs.append(b["gated"][:n].clone())
        r0 += n
    c.x = x
    assert torch.equal(torch.cat(outs), ref["gated"])
    _same({k: ref[k] for k in ("cst", "rec")}, b)


@pytest.mark.parametrize("R", [1, 3, 16])
def test_the_same_bits_every_time(hy, R):
    c = Case(16, 32, 2, 4)
    ref = _chain(hy, c, R, hy.COMMIT, 1)
    bad = torch.zeros((), dtype=torch.int64, device="cuda")
    b = c.out()
    for _ in range(200):
        b["cst"].copy_(c.cst)
        b["rec"].copy_(c.rec)
        for k in ("gated", "mix", "qk", "mq", "msf"):
            b[k].zero_()
        _step(hy, c, R, hy.COMMIT, 1, b=b, sync=False)
        for k in ("cst", "rec", "msf"):
            bad += (b[k] != ref[k]).sum()
        for k in ("gated", "mix", "qk", "mq"):
            bad += (b[k][:R] != ref[k][:R]).sum()
    assert bad.item() == 0


@pytest.mark.skipif(not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"), reason="needs CUDAGraph(keep_graph=True)")
@pytest.mark.parametrize("R", [1, 3, 16])
def test_a_captured_step_pointed_at_other_states(hy, R):
    """The step in a CUDA graph whose addresses are then moved to another sequence's states and outputs
    (core/cuda_graph_rebind.py: shared passes): the node keeps its cluster launch, the bytes are the chain's there."""
    from flash_rt.core.cuda_graph_rebind import GraphRebind
    c, other = Case(16, 32, 2, 8), Case(16, 32, 2, 9)
    for k in ("x", "w", "nea", "dtb", "nw", "gs"):   # the same rows and weights, other states
        setattr(other, k, getattr(c, k))
    ref = _chain(hy, c, R, hy.COMMIT, 1), _chain(hy, other, R, hy.COMMIT, 1)
    a, b = c.out(), other.out()
    st = torch.cuda.Stream()
    torch.cuda.synchronize()

    def capture(case, buf):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.stream(st), torch.cuda.graph(g, stream=st):
            _step(hy, case, R, hy.COMMIT, 1, b=buf, sync=False)
        g.instantiate()
        return g
    g = capture(c, a)
    rb = GraphRebind(g, list(a.values()))
    assert rb.check(capture(other, b), list(b.values())) == rb.n_addresses
    with torch.cuda.stream(st):
        rb.apply(list(b.values()))
        g.replay()
        torch.cuda.synchronize()
        _same(c.out(), a)                    # the buffers of the capture are as they were
        _same(ref[1], b)
        rb.apply(list(a.values()))
        g.replay()
    torch.cuda.synchronize()
    _same(ref[0], a)


def test_arguments_outside_the_kernel_are_refused(hy):
    c = Case(4, 8, 1, 5)
    with pytest.raises(RuntimeError):
        _step(hy, c, 17, hy.PEEK)
    c.vh = 16                 # four value heads per key head
    with pytest.raises(RuntimeError):
        _step(hy, c, 1, hy.PEEK, b=Case(4, 16, 1, 5).out())
