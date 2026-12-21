"""frt_hy_gemm_bf16_bias (Thor: BF16 GEMM + per-column bias) gives torch.addmm bitwise at the vision merger's shapes
(and one more), wide-range activations."""
import pytest
import torch

from flash_rt.hardware.thor import hybrid_sm110

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0) or not hybrid_sm110.available(),
    reason="needs an SM 11.0 GPU and libflashrt_hybrid_sm110.so")
BF16 = torch.bfloat16


@pytest.mark.parametrize("M,N,K", [(798, 4608, 4608), (798, 4096, 4608), (1000, 1024, 2048)])
def test_matches_addmm(M, N, K):
    hy = hybrid_sm110.bind()
    g = torch.Generator(device="cuda").manual_seed(M + N + K)
    mag = torch.exp(torch.randn(M, K, device="cuda", generator=g))
    x = (mag * torch.randn(M, K, device="cuda", generator=g).sign()).to(BF16)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(BF16)
    b = (torch.randn(N, device="cuda", generator=g) * 0.5).to(BF16)
    ref = torch.addmm(b, x, w.t())
    y = torch.full((M, N), float("nan"), dtype=BF16, device="cuda")
    rc = hy.lib().frt_hy_gemm_bf16_bias(x.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(), M, N, K,
                                        torch.cuda.current_stream().cuda_stream, 0)
    assert rc == 0, f"frt_hy_gemm_bf16_bias failed ({rc:#x})"
    torch.cuda.synchronize()
    diff = (y.view(torch.int16) != ref.view(torch.int16)).sum().item()
    assert diff == 0, f"{diff} of {M * N} values differ"
