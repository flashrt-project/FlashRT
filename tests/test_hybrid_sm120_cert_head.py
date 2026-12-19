"""Certified argmax of a BF16 LM head (frt_hy_cert_argmax) against the masked argmax of the rows GEMM's FP32 logits
rounded to BF16 (ties to the lowest id, -0 == +0): random rows, rows whose logits tie in BF16 (one-hot inputs), the
zero row (every allowed id a candidate), R 1..16, the one- and two-stage forms, repeated calls (state left clean)."""
import pytest
import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                                reason="needs an SM 12.0 GPU")

V, K, N_TEXT, EXTRA = 16384, 1024, 15000, 16000
OPT = hy.LinearOptions(kb=1)   # the head's rows GEMM (the reference) keeps K in one block


@pytest.fixture(scope="module")
def head():
    g = torch.Generator(device="cuda").manual_seed(5)
    w = (torch.randn(V, K, device="cuda", generator=g) * 0.03).to(torch.bfloat16)
    w[100] = 0                                         # a zero row (ties at +0)
    w[200] = -w[201]                                   # opposite rows
    pw = hy.PackedWeight(hy.BF16, hy._flat(w), None, V, K, [(V, 1.0)])
    mask = torch.ones(V, dtype=torch.bool, device="cuda")
    mask[:N_TEXT] = False
    mask[EXTRA] = False
    return pw, mask


def _ref(pw, mask, x, R):
    y = torch.zeros(R, V, dtype=torch.float32, device="cuda")
    hy.RowsGemm(pw, OPT)(x.data_ptr(), x.stride(0), y.data_ptr(), V, R, hy.EPI_F32)
    return y.to(torch.bfloat16).float().masked_fill(mask, float("-inf")).argmax(-1)


@pytest.mark.parametrize("two_stage", [False, True])
def test_cert_head(head, two_stage):
    pw, mask = head
    cert = hy.CertHead(pw, N_TEXT, EXTRA, two_stage=two_stage, opt=OPT)
    g = torch.Generator(device="cuda").manual_seed(7)
    cases = []
    for sc in (0.5, 5.0, 50.0):
        cases.append((torch.randn(16, K, device="cuda", generator=g) * sc).to(torch.bfloat16))
    one_hot = torch.zeros(16, K, dtype=torch.bfloat16, device="cuda")
    for r in range(16):
        one_hot[r, (r * 37) % K] = (1.0 if r % 2 else -1.0) * 2.0 ** (r % 5)
    cases += [one_hot, torch.zeros(16, K, dtype=torch.bfloat16, device="cuda")]
    for x in cases:
        for R in (1, 7, 16):
            ref = _ref(pw, mask, x, R)
            a = cert(x, R).clone()
            b = cert(x, R).clone()
            assert torch.equal(a, ref) and torch.equal(b, ref), (R, a.tolist(), ref.tolist())
            assert 1 <= cert.last_count <= N_TEXT + 1
    assert cert.last_count == N_TEXT + 1                # the zero rows: every allowed id is a candidate


def test_cert_head_shape_guard(head):
    w = torch.zeros(4096, K, dtype=torch.bfloat16, device="cuda")   # rows GEMM at 1 tile per block: refused
    with pytest.raises(ValueError):
        hy.CertHead(hy.PackedWeight(hy.BF16, hy._flat(w), None, 4096, K, [(4096, 1.0)]), 4000, 4001, opt=OPT)
    with pytest.raises(ValueError):                                 # K split by shape: refused
        hy.CertHead(head[0], N_TEXT, EXTRA, opt=hy.LinearOptions(kb=0))


@pytest.mark.parametrize("two_stage", [False, True])
def test_cert_head_bounds(head, two_stage):
    """The first stage's upper bounds are at least the reference FP32 logits of every allowed row (the property the
    certificate rests on; an argmax comparison alone rarely notices a bound that is too tight)."""
    pw, mask = head
    cert = hy.CertHead(pw, N_TEXT, EXTRA, two_stage=two_stage, opt=OPT)
    ids = torch.cat([torch.arange(N_TEXT, device="cuda"), torch.tensor([EXTRA], device="cuda")])
    g = torch.Generator(device="cuda").manual_seed(11)
    for sc in (0.3, 3.0, 30.0, 300.0):
        x = (torch.randn(16, K, device="cuda", generator=g) * sc).to(torch.bfloat16)
        cert(x, 16)
        y = torch.zeros(16, V, dtype=torch.float32, device="cuda")
        hy.RowsGemm(pw, OPT)(x.data_ptr(), x.stride(0), y.data_ptr(), V, 16, hy.EPI_F32)
        ub = cert.ub[:16, : N_TEXT + 1].float()
        lg = y[:, ids]
        assert bool((ub >= lg).all())
