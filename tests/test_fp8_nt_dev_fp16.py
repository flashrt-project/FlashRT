"""GemmRunner.fp8_nt_dev_fp16 (an (N,K) FP8 weight, FP16 output, device scales) against the FP32 product, and
fp8_kn_available (whether the loaded cuBLASLt has FP8 kernels for a (K,N) weight). GPU only."""

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
if not hasattr(fvk.GemmRunner, "fp8_nt_dev_fp16"):
    pytest.skip("built without fp8_nt_dev_fp16", allow_module_level=True)


@pytest.mark.parametrize("M,N,K", [(1, 1024, 1024), (41, 6144, 1536), (256, 2048, 2048), (512, 3072, 1024)])
def test_the_product(M, N, K):
    g = torch.Generator(device="cuda").manual_seed(M + N)
    a = (torch.randn(M, K, generator=g, device="cuda") * 2).to(torch.float8_e4m3fn)
    w = (torch.randn(N, K, generator=g, device="cuda") * 2).to(torch.float8_e4m3fn)
    sa = torch.tensor([0.03], device="cuda")
    sw = torch.tensor([0.07], device="cuda")
    out = torch.empty(M, N, dtype=torch.float16, device="cuda")
    fvk.GemmRunner().fp8_nt_dev_fp16(a.data_ptr(), w.data_ptr(), out.data_ptr(), M, N, K, sa.data_ptr(),
                                    sw.data_ptr(), 0)
    torch.cuda.synchronize()
    ref = (a.float() @ w.float().t()) * (0.03 * 0.07)
    assert (out.float() - ref).abs().max().item() <= 2e-3 * ref.abs().max().item() + 1e-3


def test_the_library_is_asked():
    assert isinstance(fvk.fp8_kn_available(), bool)
