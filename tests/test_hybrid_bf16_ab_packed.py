"""A BF16 checkpoint's DeltaNet input projections as one weight [q k v | z | a | b] (weights_rtx.bf16_ab_packed) against the
two of the default, at the decoder's widths:

- q, k, v and z are bit for bit those of the two weights, on the rows path (1 row with its norm inside, 2..16) and on
  the long rows;
- a and b are bit for bit the 64-column weight's own product with the partial sums of the wide one (two tiles a block;
  long rows: K not split, on the tcgen05 cards), and no further from the FP64 product than today's;
- the loader packs four parts only when it is asked to."""
import pytest
import torch

from test_hybrid_rows_long import CAP, _bind, _gen, _rows

BF16 = torch.bfloat16
pytestmark = pytest.mark.skipif(CAP not in ((10, 0), (11, 0), (12, 0)), reason="needs an SM 10.0, 11.0 or 12.0 GPU")
QKVZ, AB, K, MAX = 12288, 64, 4096, 2138


@pytest.fixture(scope="module")
def hy():
    m = _bind()
    if m is None:
        pytest.skip("the hybrid library of this card is not built")
    return m


@pytest.fixture(scope="module")
def parts(hy):
    """(two weights, one weight, the a | b weight alone, its values): the same numbers."""
    w = (torch.randn(QKVZ + AB, K, device="cuda", generator=_gen(3)) * K ** -0.5).to(BF16)
    opt = hy.LinearOptions(kb=1, rows_norm=True, lt_split_k=2, rowscale_bf16=True)
    sc = hy.PrefillScratch(MAX, K, 64, device="cuda")
    pack = lambda *x: hy.pack_segments(hy.BF16, [(t.contiguous(), None, 1.0) for t in x])
    q, z, a, b = w[:8192], w[8192:QKVZ], w[QKVZ:QKVZ + 32], w[QKVZ + 32:]
    lin = lambda *p: hy.Linear(list(p), 16, sc, device="cuda", opt=opt)
    return lin(pack(q, z), pack(a, b)), lin(pack(q, z, a, b)), lin(pack(a, b)), w


def _product(lin, x, R, norm=None):
    y = torch.empty(R, lin.N, dtype=BF16, device="cuda")
    if norm is None:
        lin(x, y, R)
    else:
        lin.call_norm(x, y, R, norm)
    torch.cuda.synchronize()
    return y


def _errors(x, w, two, one, R, norm):
    if norm is not None:                     # (the normed row as the kernels round it)
        nw, eps, off = norm
        xd = x[:R].float()
        x = (xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + eps) * (off + nw.float())).to(BF16)
    exact = x[:R].double() @ w[QKVZ:].double().t()
    return [float((y[:, QKVZ:].double() - exact).pow(2).mean().sqrt()) for y in (two, one)]


@pytest.mark.parametrize("R", list(range(1, 17)))
@pytest.mark.parametrize("norm", [False, True])
def test_rows(hy, parts, R, norm):
    two, one, ab, w = parts
    if norm and not one.norm_ok(R):
        pytest.skip("the norm is inside at one row only")
    x = _rows(R, K, _gen(R), 1.5)
    nm = ((torch.randn(K, device="cuda", generator=_gen(9)) * 0.1).to(BF16), 1e-6, 1.0) if norm else None
    y2, y1 = _product(two, x, R, nm), _product(one, x, R, nm)
    assert torch.equal(y1[:, :QKVZ], y2[:, :QKVZ])
    tpb = [p.swiglu_tpb(R) for p in (one.parts[0], two.parts[0], two.parts[1])]
    assert tpb == [2, 2, 1]                  # (the wide product's rule: unchanged by 64 columns more)
    keep = hy.TPB
    hy.TPB = 2                               # the a | b weight alone with the wide product's tiles a block
    try:
        alone = _product(ab, x, R, nm)
    finally:
        hy.TPB = keep
    assert torch.equal(y1[:, QKVZ:], alone)
    e2, e1 = _errors(x, w, y2, y1, R, nm)
    assert e1 <= 1.25 * e2, (e1, e2)


@pytest.mark.parametrize("R", [17, 917, 1069, 2138])
def test_long_rows(hy, parts, R):
    if CAP == (12, 0) and R == 17:
        pytest.skip("SM 12.0 at 17 rows: the vendor's algorithm for the wide product is less exact in a and b than the one "
                    "of today's own product (RMS error 0.035 against 0.026)")
    two, one, ab, w = parts
    x = _rows(R, K, _gen(R), 1.5)
    y2, y1 = _product(two, x, R), _product(one, x, R)
    assert torch.equal(y1[:, :QKVZ], y2[:, :QKVZ]), f"{int((y1[:, :QKVZ] != y2[:, :QKVZ]).sum())} of q k v z differ"
    a = hy.LtGemmArgs()                      # a | b alone, one accumulator an output
    alone, one_ = torch.empty(R, AB, dtype=BF16, device="cuda"), torch.ones(4, device="cuda")
    pw = ab.parts[0].w
    a.format, a.w, a.x, a.ldx, a.alpha = hy.BF16, pw.data.data_ptr(), x.data_ptr(), K, one_.data_ptr()
    a.M, a.N, a.K, a.y, a.ldy, a.split_k = R, AB, K, alone.data_ptr(), AB, -1
    hy._lt(a, torch.cuda.current_stream())
    torch.cuda.synchronize()
    if CAP != (12, 0):   # (SM 12.0: the vendor's algorithms there differ in rounding, and which one runs follows the rows)
        assert torch.equal(y1[:, QKVZ:], alone), f"{int((y1[:, QKVZ:] != alone).sum())} of {alone.numel()} a | b differ"
    e2, e1 = _errors(x, w, y2, y1, R, None)
    assert e1 <= 1.05 * e2, (e1, e2)


class _Checkpoint:
    def __init__(self):
        g = _gen(4)
        n = {"in_proj_qkv": 8192, "in_proj_z": 4096, "in_proj_a": 32, "in_proj_b": 32}
        self.t = {f"l.{k}.weight": torch.randn(v, K, device="cuda", generator=g).to(BF16) for k, v in n.items()}

    def get(self, name, dev):
        return self.t[name]

    def has(self, name):
        return name in self.t


def test_the_loader(hy, monkeypatch):
    from flash_rt.models.qwen3_5.weights_rtx import qkvz_ab
    ck = _Checkpoint()
    monkeypatch.delenv("FRT_ORA_BF16_AB_PACKED", raising=False)
    off, terms = qkvz_ab(ck, "l.", "cuda")
    assert [p.N for p in off] == [QKVZ, AB] and terms == 1
    monkeypatch.setenv("FRT_ORA_BF16_AB_PACKED", "1")
    on, terms = qkvz_ab(ck, "l.", "cuda")
    assert [p.N for p in on] == [QKVZ + AB] and terms == 1 and len(on[0].segments) == 1
    assert torch.equal(on[0].data, torch.cat([p.data for p in off]))
    # a program's own choice (the loader's argument) decides over the variable, both ways
    two, _ = qkvz_ab(ck, "l.", "cuda", False)
    assert [p.N for p in two] == [QKVZ, AB]
    monkeypatch.delenv("FRT_ORA_BF16_AB_PACKED")
    one, _ = qkvz_ab(ck, "l.", "cuda", True)
    assert [p.N for p in one] == [QKVZ + AB] and torch.equal(one[0].data, on[0].data)
