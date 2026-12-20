"""Thor's two-kernel WY DeltaNet (csrc/hybrid_sm110/gdn_wy_fused.cu) equals the three-kernel form bitwise (outputs and
final state), across chunk tails and head counts."""
import pytest
import torch

from flash_rt.hardware.thor import hybrid_sm110

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0) or not hybrid_sm110.available(),
    reason="needs an SM 11.0 GPU and libflashrt_hybrid_sm110.so")
BF16 = torch.bfloat16


@pytest.mark.parametrize("R", [17, 64, 200, 920, 959])
@pytest.mark.parametrize("ab_lo", [0, 1])
def test_wyf_equals_wy16(R, ab_lo):
    hy = hybrid_sm110.bind()
    g = torch.Generator(device="cuda").manual_seed(R + 7 * ab_lo)
    kh, vh, D = 16, 32, 128
    qk16 = (torch.randn(R, 2 * kh * D, device="cuda", generator=g) * 0.3).to(BF16)
    v = torch.randn(R, vh * D, device="cuda", generator=g).to(BF16)
    lda = 4 * vh if ab_lo else 2 * vh
    ab = torch.randn(R, lda, device="cuda", generator=g).to(BF16)
    nea = -torch.rand(vh, device="cuda", generator=g) * 8
    dtb = torch.randn(vh, device="cuda", generator=g)
    rec0 = torch.randn(vh, D, D, device="cuda", generator=g) * 0.1
    s = torch.cuda.current_stream().cuda_stream
    outs = []
    for fn, wsfn in (("frt_hy_gdn_recur_wy16", "frt_hy_gdn_wy_ws_bytes"), ("frt_hy_gdn_recur_wyf", "frt_hy_gdn_wyf_ws_bytes")):
        rec = rec0.clone()
        out = torch.full((R, vh, D), float("nan"), dtype=BF16, device="cuda")
        ws = torch.full((max(16, getattr(hy.lib(), wsfn)(R, vh)),), 0xFF, dtype=torch.uint8, device="cuda")
        extra = (None,) if fn.endswith("wyf") else ()
        hy.call(fn, qk16.data_ptr(), v.data_ptr(), vh * D, ab.data_ptr(), lda, 2 * vh if ab_lo else 0, nea.data_ptr(),
                dtb.data_ptr(), rec.data_ptr(), out.data_ptr(), R, kh, vh, ws.data_ptr(), *extra, s, 0)
        torch.cuda.synchronize()
        outs.append((out, rec))
    assert torch.isfinite(outs[0][0].float()).all()
    assert torch.equal(outs[0][0].view(torch.int16), outs[1][0].view(torch.int16))
    assert torch.equal(outs[0][1], outs[1][1])


@pytest.mark.parametrize("R", [17, 920, 949])
@pytest.mark.parametrize("pos3", [False, True])
def test_attn_prep_rows_equals_one_row(R, pos3):
    """frt_hy_attn_prep_rows (8 rows per block) gives frt_hy_attn_prep's q, k and v bitwise."""
    hy = hybrid_sm110.bind()
    g = torch.Generator(device="cuda").manual_seed(R + pos3)
    heads, kvh, D, rot = 16, 4, 256, 64
    ldq = heads * 2 * D + 2 * kvh * D
    qkv = (torch.randn(R, ldq, device="cuda", generator=g) * 2).to(BF16)
    qn = (torch.randn(D, device="cuda", generator=g) * 0.1).to(BF16)
    kn = (torch.randn(D, device="cuda", generator=g) * 0.1).to(BF16)
    p3 = torch.randint(0, 500, (R, 3), device="cuda", dtype=torch.int32, generator=g)
    base = torch.tensor([37], device="cuda", dtype=torch.int32)
    kvl = torch.tensor([11], device="cuda", dtype=torch.int32)
    inv = 1.0 / (1e7 ** (torch.arange(0, rot, 2, device="cuda", dtype=torch.float32) / rot))
    s = torch.cuda.current_stream().cuda_stream
    res = []
    for rows in (False, True):
        q = torch.full((R, heads, D), float("nan"), dtype=BF16, device="cuda")
        kc = torch.zeros(R + 16, kvh, D, dtype=BF16, device="cuda")
        vc = torch.zeros_like(kc)
        args = (qkv.data_ptr(), ldq, qn.data_ptr(), kn.data_ptr(), q.data_ptr(), kc.data_ptr(), vc.data_ptr(),
                kvl.data_ptr(), p3.data_ptr() if pos3 else None, base.data_ptr(), inv.data_ptr(), R, heads, kvh, D,
                rot, 1e-6)
        if rows:
            hy.call("frt_hy_attn_prep_rows", *args, 8, None, s, 0)
        else:
            hy.call("frt_hy_attn_prep", *args, s, 0)
        torch.cuda.synchronize()
        res.append((q, kc, vc))
    for a, b in zip(*res):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
