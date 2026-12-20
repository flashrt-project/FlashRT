"""frt_hy_gemm_res_rowscale (Thor: the per-row-scaled FP8 output projection whose epilogue updates the residual)
gives the residual of frt_hy_lt_gemm's FP32 product followed by frt_hy_norm_quant's add_mode 2 update, bitwise.
Wide-range activations and weights, row scales and a non-unit multiplier."""
import ctypes

import pytest
import torch

from flash_rt.hardware.thor import hybrid_sm110

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0) or not hybrid_sm110.available(),
    reason="needs an SM 11.0 GPU and libflashrt_hybrid_sm110.so")
BF16 = torch.bfloat16


def _wide(g, r, c, scale):
    mag = torch.exp(torch.randn(r, c, device="cuda", generator=g) * 1.2)
    sign = torch.where(torch.rand(r, c, device="cuda", generator=g) < 0.5, -1.0, 1.0)
    return mag * sign * scale


def _sf_bytes(rows, cols):
    return (rows + 127) // 128 * 128 * ((cols // 32 + 3) // 4 * 4)


@pytest.mark.parametrize("M,N,K,alpha", [(920, 4096, 4096, 1.0), (17, 4096, 4096, 1.0), (300, 1024, 2048, 0.75),
                                         (1031, 512, 512, 1.0), (256, 384, 1024, 1.25)])
def test_matches_gemm_then_residual_update(M, N, K, alpha):
    hy = hybrid_sm110.bind()
    st = torch.cuda.current_stream()
    s = st.cuda_stream
    g = torch.Generator(device="cuda").manual_seed(M + N + K)
    x = _wide(g, M, K, 0.3).to(BF16)
    xq = torch.empty(M, K, dtype=torch.uint8, device="cuda")
    xsf = torch.zeros(_sf_bytes(M, K), dtype=torch.uint8, device="cuda")
    junk = torch.empty(8, device="cuda")
    seg = (ctypes.c_float * 4)(1, 1, 1, 1)
    hy.call("frt_hy_lt_quant", hy.FP8, x.data_ptr(), x.stride(0), M, K, junk.data_ptr(), xq.data_ptr(),
            xsf.data_ptr(), junk.data_ptr(), seg, junk.data_ptr() + 16, s, 0)
    w = _wide(g, N, K, 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    unit = torch.full((_sf_bytes(N, K),), 127, dtype=torch.uint8, device="cuda")
    al = torch.tensor([alpha], device="cuda")
    rs = (torch.rand(N, device="cuda", generator=g) * 0.02 + 1e-4).float()
    h0 = (torch.randn(M, N, device="cuda", generator=g) * 2).to(BF16)
    # reference: FP32 product, then the norm kernel's residual update (its operand output is not compared)
    acc = torch.empty(M, N, dtype=torch.float32, device="cuda")
    a = hy.LtGemmArgs()
    a.format, a.w, a.w_sf, a.x, a.ldx, a.x_sf, a.alpha = hy.FP8, w.data_ptr(), unit.data_ptr(), xq.data_ptr(), K, \
        xsf.data_ptr(), al.data_ptr()
    a.M, a.N, a.K, a.y, a.ldy, a.out_f32, a.accumulate = M, N, K, acc.data_ptr(), N, 1, 0
    hy._lt(a, st)
    h_ref = h0.clone()
    nw = torch.ones(N, dtype=BF16, device="cuda")
    oq = torch.empty(M, N, dtype=torch.uint8, device="cuda")
    osf = torch.empty(_sf_bytes(M, N), dtype=torch.uint8, device="cuda")
    oal = torch.empty(4, device="cuda")
    hy.call("frt_hy_norm_quant", hy.FP8, acc.data_ptr(), rs.data_ptr(), 2, h_ref.data_ptr(), N, nw.data_ptr(), 1e-6,
            0.0, M, N, None, oq.data_ptr(), osf.data_ptr(), junk.data_ptr(), seg, oal.data_ptr(), s, 0)
    h = h0.clone()
    hy.call("frt_hy_gemm_res_rowscale", xq.data_ptr(), xsf.data_ptr(), w.data_ptr(), unit.data_ptr(), al.data_ptr(),
            rs.data_ptr(), h.data_ptr(), N, M, N, K, s, 0)
    torch.cuda.synchronize()
    diff = (h.view(torch.int16) != h_ref.view(torch.int16)).sum().item()
    assert diff == 0, f"{diff} of {M * N} residual values differ"
