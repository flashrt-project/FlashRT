"""frt_hy_layernorm_mx8_rows (Thor: the vision LayerNorm into the MXFP8 operand, one warp per row with 16-byte
accesses) gives frt_hy_layernorm_mx8's residual update, values and scales bit for bit."""
import pytest
import torch

from flash_rt.hardware.thor import hybrid_sm110

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0) or not hybrid_sm110.available(),
    reason="needs an SM 11.0 GPU and libflashrt_hybrid_sm110.so")
BF16 = torch.bfloat16


@pytest.mark.parametrize("M", [1, 100, 1064, 3192])
@pytest.mark.parametrize("H", [1152, 2048, 96, 544])
@pytest.mark.parametrize("res", [False, True])
def test_layernorm_mx8_rows(M, H, res):
    hy = hybrid_sm110.bind()
    s = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device="cuda").manual_seed(M + H + res)
    x0 = (torch.randn(M, H, device="cuda", generator=g) * 3).to(BF16)
    a = (torch.randn(M, H, device="cuda", generator=g)).to(BF16) if res else None
    w = (torch.randn(H, device="cuda", generator=g) * 0.5 + 1).to(BF16)
    b = (torch.randn(H, device="cuda", generator=g) * 0.1).to(BF16)
    Mp = (M + 127) // 128 * 128
    nsf = Mp * ((H // 32 + 3) // 4 * 4)
    out = []
    for name in ("frt_hy_layernorm_mx8", "frt_hy_layernorm_mx8_rows"):
        xb = x0.clone()
        q = torch.full((Mp * H,), 0x5A, dtype=torch.uint8, device="cuda")
        sf = torch.full((nsf,), 0x77, dtype=torch.uint8, device="cuda")
        hy.call(name, xb.data_ptr(), H, a.data_ptr() if res else None, H, w.data_ptr(), b.data_ptr(), M, H, 1e-6,
                q.data_ptr(), sf.data_ptr(), s, 0)
        out.append((xb, q[: M * H], sf))
    torch.cuda.synchronize()
    assert all(torch.equal(u, v) for u, v in zip(*out))
