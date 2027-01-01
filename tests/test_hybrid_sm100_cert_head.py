"""The certified LM-head argmax streamed by TMA (libflashrt_hybrid_sm100, csrc/hybrid_sm100/cert_head_tma.cu): the tokens
of the masked argmax of the rows GEMM's logits rounded to BF16 (ties to the lowest id, -0 == +0), as
tests/test_hybrid_sm120_cert_head.py checks frt_hy_cert_argmax; its bounds on every allowed row; the state it leaves; the
real head's shape."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

BF16 = torch.bfloat16
SHAPES = {"small": (16384, 1024, 15000, 16000), "half": (32768, 2048, 32001, 32700), "real": (252176, 4096, 248059, 248070)}


@pytest.fixture(scope="module")
def sm100():
    from flash_rt.hardware.blackwell import hybrid_sm100
    hybrid_sm100.bind()
    return hybrid_sm100


@pytest.fixture(scope="module", params=[(s, i, b) for s in SHAPES for i, b in ((False, False), (True, False), (True, True))],
                ids=lambda p: f"{p[0]}-{'int8' if p[1] else 'fp16'}{'-boxed' if p[2] else ''}")
def head(request, sm100):
    hy = sm100.hy
    V, K, n_text, extra = SHAPES[request.param[0]]
    g = torch.Generator(device="cuda").manual_seed(5)
    w = torch.empty(V, K, dtype=BF16, device="cuda")
    for a in range(0, V, 16384):
        w[a:a + 16384] = (torch.randn(min(16384, V - a), K, device="cuda", generator=g) * 0.03).to(BF16)
    w[100] = 0                                         # a zero row (ties at +0)
    w[200] = -w[201]                                   # opposite rows
    w[300] = w[301]                                    # equal rows: the lower id
    pw = hy.PackedWeight(hy.BF16, hy._flat(w), None, V, K, [(V, 1.0)])
    mask = torch.ones(V, dtype=torch.bool, device="cuda")
    mask[:n_text] = False
    mask[extra] = False
    opt = hy.LinearOptions(kb=1)
    cert = sm100.cert_head_tma(hy.CertHead(pw, n_text, extra, opt=opt), int_products=request.param[1],
                               boxed=request.param[2], keep_rows=True)
    assert cert.entry in ("frt_hy_cert_argmax_tma", "frt_hy_cert_argmax_i8")
    yield hy, pw, w, mask, cert, opt, n_text, extra
    del pw, w, cert
    torch.cuda.empty_cache()


def _logits(hy, pw, opt, x, R):
    y = torch.zeros(R, pw.N, dtype=torch.float32, device="cuda")
    hy.RowsGemm(pw, opt)(x.data_ptr(), x.stride(0), y.data_ptr(), pw.N, R, hy.EPI_F32)
    return y


def _cases(w, K):
    g = torch.Generator(device="cuda").manual_seed(7)
    cases = [(torch.randn(16, K, device="cuda", generator=g) * sc).to(BF16) for sc in (0.5, 5.0, 50.0)]
    near = w[torch.randint(0, 14000, (16,), device="cuda", generator=g)].float()   # rows of the head: one clear winner
    cases.append((near * 40 + torch.randn(16, K, device="cuda", generator=g) * 0.1).to(BF16))
    cases.append((w[300:301].float().expand(16, K) * 30).to(BF16))                  # two equal winners
    one_hot = torch.zeros(16, K, dtype=BF16, device="cuda")
    for r in range(16):
        one_hot[r, (r * 37) % K] = (1.0 if r % 2 else -1.0) * 2.0 ** (r % 5)
    return cases + [one_hot, torch.zeros(16, K, dtype=BF16, device="cuda")]


def test_tokens_equal_the_full_head(head):
    hy, pw, w, mask, cert, opt, n_text, extra = head
    old, new = hy.CertHead.entry, cert.entry
    for x in _cases(w, pw.K):
        for R in (1, 3, 7, 8, 9, 15, 16):
            ref = _logits(hy, pw, opt, x, R).to(BF16).float().masked_fill(mask, float("-inf")).argmax(-1)
            a = cert(x, R).clone()
            n = cert.last_count
            b = cert(x, R).clone()
            assert torch.equal(a, ref) and torch.equal(b, ref), (R, a.tolist(), ref.tolist())
            assert 1 <= n <= n_text + 1 and cert.last_count == n
            cert.entry = old                            # the other kernels on the same scratch, then these again
            c = cert(x, R).clone()
            cert.entry = new
            assert torch.equal(c, ref) and torch.equal(cert(x, R), ref)
    assert cert.last_count == n_text + 1                # the zero rows: every allowed id is a candidate


def test_nonfinite_rows(head):
    """A row with an infinity or a NaN has no bound: every allowed row is a candidate, and the token is the full
    head's."""
    hy, pw, w, mask, cert, opt, n_text, extra = head
    if pw.K == 4096:
        pytest.skip("covered by the smaller heads")
    x = _cases(w, pw.K)[1].clone()
    for v in (float("inf"), float("nan"), 1e30):
        y = x.clone()
        y[3, 17] = v
        lg = _logits(hy, pw, opt, y, 16).to(BF16).float().masked_fill(mask, float("-inf"))
        lg = torch.where(lg.isnan(), torch.full_like(lg, float("inf")), lg)          # NaN above everything
        a = cert(y, 16).clone()
        ok = [r for r in range(16) if r != 3]
        assert torch.equal(a[ok], lg.argmax(-1)[ok])
        assert cert.last_count == n_text + 1
    assert torch.equal(cert(x, 16), _logits(hy, pw, opt, x, 16).to(BF16).float().masked_fill(mask, float("-inf")).argmax(-1))


def test_bounds_hold(head):
    """The coarse stage's upper bounds are at least the reference FP32 logits of every allowed row (the property the
    certificate rests on; an argmax comparison alone rarely notices a bound that is too tight), and not vacuous."""
    hy, pw, w, mask, cert, opt, n_text, extra = head
    ids = torch.cat([torch.arange(n_text, device="cuda"), torch.tensor([extra], device="cuda")])
    g = torch.Generator(device="cuda").manual_seed(11)
    for sc in (0.3, 3.0, 30.0, 300.0):
        x = (torch.randn(16, pw.K, device="cuda", generator=g) * sc).to(BF16)
        cert(x, 16)
        ub = cert.ub.view(-1, 16)[: n_text + 1].float()          # [position][row]
        for r in range(16):
            lg = _logits(hy, pw, opt, x[r:r + 1], 1)[0, ids]
            assert bool((ub[:, r] >= lg).all())
            assert float((ub[:, r] - lg).max()) < 0.2 * float(x[r].float().norm()) * float(w[:4096].float().norm(dim=1).max())


def test_repeats(head):
    """The same call 200 times (a persistent block's copies and frees never mix two stages)."""
    hy, pw, w, mask, cert, opt, n_text, extra = head
    x = _cases(w, pw.K)[1]
    ref = _logits(hy, pw, opt, x, 16).to(BF16).float().masked_fill(mask, float("-inf")).argmax(-1)
    cert(x, 16)
    ub0 = cert.ub.clone()
    bad = torch.zeros((), dtype=torch.int64, device="cuda")
    for _ in range(200):
        bad += (cert(x, 16) != ref).sum() + (cert.ub != ub0).sum()
    assert int(bad) == 0


def test_released_rows_are_refused(sm100):
    """The boxed copy replaces the row-major one: what reads the rows is refused afterwards, and the head goes on."""
    hy = sm100.hy
    V, K, n_text, extra = SHAPES["small"]
    w = (torch.randn(V, K, device="cuda", generator=torch.Generator(device="cuda").manual_seed(6)) * 0.03).to(BF16)
    pw = hy.PackedWeight(hy.BF16, hy._flat(w), None, V, K, [(V, 1.0)])
    cert = hy.CertHead(pw, n_text, extra, opt=hy.LinearOptions(kb=1))
    x = (torch.randn(16, K, device="cuda", generator=torch.Generator(device="cuda").manual_seed(8)) * 5).to(BF16)
    ref = cert(x, 16).clone()
    sm100.cert_head_tma(cert, int_products=True, boxed=True)
    assert cert.q is None and not cert.args.q and torch.equal(cert(x, 16), ref)
    new = cert.entry
    cert.entry = hy.CertHead.entry
    with pytest.raises(RuntimeError, match="released"):
        cert(x, 16)
    cert.entry = new
    with pytest.raises(RuntimeError, match="released"):
        sm100.cert_head_tma(cert, int_products=True)
    sm100.cert_head_tma(cert, boxed=True)                # the other products on the same boxes
    assert cert.entry != new and torch.equal(cert(x, 16), ref)
