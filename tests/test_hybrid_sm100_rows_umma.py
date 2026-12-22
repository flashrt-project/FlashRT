"""The rows GEMMs on tcgen05 (libflashrt_hybrid_sm100, csrc/hybrid_sm100/rows_umma.cu) against an FP64 product of the
decoded operands: W4A4 (NVFP4 x NVFP4) and W8A8 (FP8 x MXFP8); every epilogue, 1..16 rows, one block per tile and K
split over blocks (the partial sums added inside the kernel, the same bits every time)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

BF16, F32, F64 = torch.bfloat16, torch.float32, torch.float64


@pytest.fixture(scope="module")
def hy():
    from flash_rt.hardware.blackwell import hybrid_sm100
    return hybrid_sm100.bind()


def _e2m1(codes):
    mag = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=F64, device=codes.device)[(codes & 7).long()]
    return torch.where((codes & 8) != 0, -mag, mag)


def _ue4m3(codes):
    e, m = ((codes >> 3) & 15).to(F64), (codes & 7).to(F64)
    return torch.where(e > 0, torch.ldexp(1 + m / 8, (e - 7).to(torch.int32)), torch.ldexp(m / 8, torch.tensor(-6, device=codes.device)))


def _decode(q, sf):
    """q [M, K/2] packed E2M1 (low nibble = even column), sf [M, K/16] E4M3 -> FP64 [M, K]."""
    codes = torch.stack([q & 15, q >> 4], dim=-1).reshape(q.shape[0], -1)
    return _e2m1(codes) * _ue4m3(sf).repeat_interleave(16, dim=1)


def _case(hy, N, K, R, gen, segs=None, row_scale=False):
    w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
    sf = torch.randint(0x28, 0x48, (N, K // 16), dtype=torch.uint8, device="cuda", generator=gen)
    pw = hy.PackedWeight(hy.NVFP4, hy._flat(w), hy.to_blocked(sf), N, K, segs or [(N, 0.5)])
    if row_scale:
        pw.row_scale = (torch.rand(N, device="cuda", generator=gen) + 0.5).to(F32)
    hy.make_units(pw, sf)
    assert pw.units is not None
    x = (torch.randn(R, K, device="cuda", generator=gen) * 2).to(BF16)
    q = hy._fp4_scratch(K, x.device)
    s = torch.cuda.current_stream()
    hy.call("frt_hy_quant_rows_fp4", x.data_ptr(), x.stride(0), R, K, q.xq.data_ptr(), q.xsf.data_ptr(), q.xgs.data_ptr(),
            s.cuda_stream, 0)
    torch.cuda.synchronize()
    xd = _decode(q.xq.view(16, K // 2)[:R], q.xsf.view(16, K // 16)[:R])
    wd = _decode(w, sf)
    ws = pw.row_scale.to(F64) if row_scale else torch.empty(N, dtype=F64, device="cuda")
    if not row_scale:
        lo = 0
        for end, sc in zip(pw.seg_end, pw.seg_scale):
            if end > lo:
                ws[lo:end] = sc
                lo = end
    ref = (xd @ wd.T) * ws[None] * q.xgs[:R].to(F64)[:, None]
    mag = (xd.abs() @ wd.abs().T) * ws[None].abs() * q.xgs[:R].to(F64)[:, None]
    return pw, q, ref, mag


@pytest.mark.parametrize("N,K", [(128, 256), (256, 2048), (4096, 4096), (24576, 4096), (4096, 12288), (384, 5120)])
@pytest.mark.parametrize("R", [1, 3, 8, 9, 16])
def test_rows_fp4_umma_product(hy, N, K, R):
    gen = torch.Generator(device="cuda").manual_seed(N + K + R)
    half = N // 2 // 128 * 128   # NVFP4 segments end on whole 128-row tiles
    pw, q, ref, mag = _case(hy, N, K, R, gen, segs=[(half, 0.37), (N, 0.013)] if half else [(N, 0.37)])
    s = torch.cuda.current_stream()
    y = torch.zeros(R, N + 8, dtype=F32, device="cuda")
    hy._rows_fp4(pw, q, y, R, hy.EPI_F32, s)
    torch.cuda.synchronize()
    err = ((y[:, :N].to(F64) - ref).abs() / (mag + 1e-30)).max().item()
    assert err < 2e-6, err
    assert not y[:, N:].any()
    # BF16 and residual epilogues: the rounding of the FP32 values
    yb = torch.zeros(R, N, dtype=BF16, device="cuda")
    hy._rows_fp4(pw, q, yb, R, hy.EPI_BF16, s)
    h0 = (torch.randn(R, N, device="cuda", generator=gen) * 3).to(BF16)
    h = h0.clone()
    hy._rows_fp4(pw, q, h, R, hy.EPI_ADD, s)
    torch.cuda.synchronize()
    assert torch.equal(yb, y[:, :N].to(BF16))
    assert torch.equal(h, (h0.to(F32) + y[:, :N].to(BF16).to(F32)).to(BF16))


def test_rows_fp4_umma_row_scale_and_repeat(hy):
    gen = torch.Generator(device="cuda").manual_seed(5)
    N, K, R = 4096, 12288, 4
    pw, q, ref, mag = _case(hy, N, K, R, gen, row_scale=True)
    s = torch.cuda.current_stream()
    y = torch.zeros(R, N, dtype=F32, device="cuda")
    outs = []
    for _ in range(3):   # the K-split form: the same bits every time
        y.zero_()
        hy._rows_fp4(pw, q, y, R, hy.EPI_F32, s)
        torch.cuda.synchronize()
        outs.append(y.clone())
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2])
    assert ((outs[0].to(F64) - ref).abs() / (mag + 1e-30)).max().item() < 2e-6


def test_shape_outside_the_kernel_keeps_no_units(hy):
    gen = torch.Generator(device="cuda").manual_seed(6)
    N, K = 144, 256   # not whole 128-row tiles
    w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
    sf = torch.randint(0x28, 0x48, (N, K // 16), dtype=torch.uint8, device="cuda", generator=gen)
    pw = hy.PackedWeight(hy.NVFP4, hy._flat(w), hy.to_blocked(sf), N, K, [(N, 1.0)])
    hy.make_units(pw, sf)
    assert pw.units is None and pw.units_sf is None


# ------------------------------------------------------------------------------------------------ W8A8 (FP8 x MXFP8)
def _e4m3(codes):
    c = codes.to(torch.int32)
    e, m = ((c >> 3) & 15).to(F64), (c & 7).to(F64)
    mag = torch.where(e > 0, torch.ldexp(1 + m / 8, (e - 7).to(torch.int32)), torch.ldexp(m / 8, torch.tensor(-6, device=c.device)))
    return torch.where((c & 0x80) != 0, -mag, mag)


def _mx8_case(hy, N, K, R, gen, row_scale):
    w = torch.randint(0, 256, (N, K), dtype=torch.uint8, device="cuda", generator=gen)
    w[(w & 0x7F) == 0x7F] = 0x11                       # no NaN codes
    w[(w & 0x78) == 0x78] &= 0xB7                      # keep magnitudes moderate
    pw = hy.PackedWeight(hy.FP8, hy._flat(w), None, N, K, [(N, None if row_scale else 0.25)],
                         (torch.rand(N, device="cuda", generator=gen) + 0.5).to(F32) if row_scale else None)
    x = (torch.randn(R, K, device="cuda", generator=gen) * torch.logspace(-2, 1, K, device="cuda")).to(BF16)
    q = hy._mx8_scratch(K, x.device)
    hy.call("frt_hy_quant_mx8", x.data_ptr(), x.stride(0), R, K, q.xq.data_ptr(), q.xsf.data_ptr(),
            torch.cuda.current_stream().cuda_stream, 0)
    torch.cuda.synchronize()
    sf = q.xsf.view(-1, 512)[: K // 128]               # [stage][512]: row r, block of 32 q at 16 r + q (r < 32)
    sfr = torch.stack([sf[:, r * 16: r * 16 + 4].reshape(-1) for r in range(R)])        # [R][K / 32]
    xd = _e4m3(q.xq.view(16, K)[:R]) * torch.pow(2.0, sfr.to(F64) - 127).repeat_interleave(32, dim=1)
    wd = _e4m3(w)
    ws = pw.row_scale.to(F64) if row_scale else torch.full((N,), 0.25, dtype=F64, device="cuda")
    return pw, x, (xd @ wd.T) * ws[None], (xd.abs() @ wd.abs().T) * ws[None]


@pytest.mark.parametrize("N,K", [(128, 128), (12352, 4096), (4096, 4096), (2944, 8192), (200, 2048)])
@pytest.mark.parametrize("R", [1, 3, 8, 9, 16])
@pytest.mark.parametrize("row_scale", [False, True])
def test_rows_mx8_umma_product(hy, N, K, R, row_scale):
    gen = torch.Generator(device="cuda").manual_seed(N + K + R)
    pw, x, ref, mag = _mx8_case(hy, N, K, R, gen, row_scale)
    lin = hy.Linear([pw], opt=hy.LinearOptions(fp8_rows=1))
    y = torch.zeros(R, N + 8, dtype=F32, device="cuda")
    outs = []
    for _ in range(2):
        y.zero_()
        lin(x, y, R, hy.EPI_F32)
        torch.cuda.synchronize()
        outs.append(y.clone())
    assert torch.equal(outs[0], outs[1])
    err = ((y[:, :N].to(F64) - ref).abs() / (mag + 1e-30)).max().item()
    assert err < 2e-6, err
    assert not y[:, N:].any()
    yb = torch.zeros(R, N, dtype=BF16, device="cuda")
    lin(x, yb, R, hy.EPI_BF16)
    h0 = (torch.randn(R, N, device="cuda", generator=gen) * 3).to(BF16)
    h = h0.clone()
    lin(x, h, R, hy.EPI_ADD)
    torch.cuda.synchronize()
    assert torch.equal(yb, y[:, :N].to(BF16))
    assert torch.equal(h, (h0.to(F32) + y[:, :N].to(BF16).to(F32)).to(BF16))


def test_rows_mx8_each_row_is_its_one_row_call(hy):
    """A row's values do not depend on the rows next to it (8- and 16-row forms, shared action turns)."""
    gen = torch.Generator(device="cuda").manual_seed(9)
    N, K = 4096, 4096
    pw, x, _, _ = _mx8_case(hy, N, K, 16, gen, True)
    lin = hy.Linear([pw], opt=hy.LinearOptions(fp8_rows=1))
    full = torch.zeros(16, N, dtype=F32, device="cuda")
    lin(x, full, 16, hy.EPI_F32)
    for R in (1, 4, 8, 9):
        y = torch.zeros(R, N, dtype=F32, device="cuda")
        lin(x[:R].contiguous(), y, R, hy.EPI_F32)
        torch.cuda.synchronize()
        assert torch.equal(y, full[:R])
