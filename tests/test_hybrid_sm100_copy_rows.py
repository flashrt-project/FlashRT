"""The rows copy of the SM 10.0 build (csrc/hybrid_sm100/copy_rows.cu) against the strided tensor assignment it stands
for, and the decoder's tap of a layer's hidden rows on it."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

BF16 = torch.bfloat16


@pytest.fixture(scope="module")
def hy():
    from flash_rt.hardware.blackwell import hybrid_sm100
    return hybrid_sm100.bind()


@pytest.mark.parametrize("R,H,taps", [(1, 4096, 8), (3, 4096, 8), (16, 4096, 5), (1069, 4096, 8), (7, 64, 1), (2, 8, 3)])
def test_copy_rows_is_the_strided_assignment(hy, R, H, taps):
    gen = torch.Generator(device="cuda").manual_seed(R + H)
    src = torch.randn(R + 2, H + 8, device="cuda", generator=gen).to(BF16)       # rows wider than H
    for k in range(taps):
        dst = torch.randn(R + 2, taps, H, device="cuda", generator=gen).to(BF16)
        ref = dst.clone()
        ref[:R, k].copy_(src[:R, :H])
        col = dst[:, k]
        hy.call("frt_hy_copy_rows", src.data_ptr(), src.stride(0), col.data_ptr(), dst.stride(0), R, H,
                torch.cuda.current_stream().cuda_stream, 0)
        torch.cuda.synchronize()
        assert torch.equal(dst, ref)


def test_copy_rows_refuses_what_it_does_not_take(hy):
    src = torch.zeros(4, 64, dtype=BF16, device="cuda")
    dst = torch.zeros(4, 64, dtype=BF16, device="cuda")
    s = torch.cuda.current_stream().cuda_stream
    for args in ((src.data_ptr(), 64, dst.data_ptr(), 64, 0, 64), (src.data_ptr(), 64, dst.data_ptr(), 64, 2, 12),
                 (src.data_ptr(), 60, dst.data_ptr(), 64, 2, 8), (src.data_ptr() + 2, 64, dst.data_ptr(), 64, 2, 8)):
        with pytest.raises(RuntimeError):
            hy.call("frt_hy_copy_rows", *args, s, 0)
