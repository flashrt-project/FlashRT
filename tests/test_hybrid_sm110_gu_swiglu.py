"""frt_hy_gu_swiglu_fp4 (Thor: the gate|up NVFP4 GEMM whose epilogue writes the down projection's operand) gives the
operand of frt_hy_lt_gemm (BF16 gate|up, one call per segment) followed by frt_hy_silu_mul_quant_static, bitwise:
packed values of the real rows, block scales of every row up to the 128-row padding (padding rows zero), and the
down GEMM's tensor scale / segment multipliers. Wide-range inputs and different gate / up multipliers."""
import ctypes

import pytest
import torch

from flash_rt.hardware.thor import hybrid_sm110

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0) or not hybrid_sm110.available(),
    reason="needs an SM 11.0 GPU and libflashrt_hybrid_sm110.so")
BF16 = torch.bfloat16


def test_fast_silu_exact_on_all_bf16():
    """The epilogue's MUFU SiLU equals round_bf16(g / (1 + expf(-g))) on every BF16 input (the hardware fact the
    kernel's bitwise equality rests on)."""
    hy = hybrid_sm110.bind()
    n = torch.zeros(1, dtype=torch.int32, device="cuda")
    hy.call("frt_hy_silu_bf16_mismatches", n.data_ptr(), torch.cuda.current_stream().cuda_stream)
    assert n.item() == 0


def _wide(g, r, c, scale):
    mag = torch.exp(torch.randn(r, c, device="cuda", generator=g) * 1.2)
    sign = torch.where(torch.rand(r, c, device="cuda", generator=g) < 0.5, -1.0, 1.0)
    return (mag * sign * scale).to(BF16)


def _sf_bytes(rows, cols):
    return (rows + 127) // 128 * 128 * ((cols // 16 + 3) // 4 * 4)


def _q4(hy, x, gs, s):
    R, K = x.shape
    q = torch.empty(R, K // 2, dtype=torch.uint8, device="cuda")
    sf = torch.zeros(_sf_bytes(R, K), dtype=torch.uint8, device="cuda")
    xs = torch.empty(1, device="cuda")
    al = torch.empty(4, device="cuda")
    gt = torch.full((1,), gs, device="cuda")
    hy.call("frt_hy_lt_quant_static", x.data_ptr(), x.stride(0), R, K, gt.data_ptr(), q.data_ptr(), sf.data_ptr(),
            xs.data_ptr(), None, al.data_ptr(), s, 0)
    return q, sf


@pytest.mark.parametrize("M,I,K,two_seg", [(920, 12288, 4096, False), (920, 1024, 4096, True), (17, 1024, 4096, True),
                                           (128, 512, 2048, False), (255, 640, 1024, True), (300, 1024, 4096, False),
                                           (800, 384, 512, True), (1031, 1024, 1024, False)])
def test_matches_gemm_then_silu_quant(M, I, K, two_seg):
    hy = hybrid_sm110.bind()
    s = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device="cuda").manual_seed(M * 7 + I)
    xq, xsf = _q4(hy, _wide(g, M, K, 0.3), 0.01, s)
    wq, wsf = _q4(hy, _wide(g, 2 * I, K, 0.01), 0.0004, s)
    alpha = torch.tensor([3.7e-6, 2.9e-6 if two_seg else 3.7e-6, 0.0, 0.0], device="cuda")
    pqs = (torch.rand(I, device="cuda", generator=g) * 2 + 0.25).to(BF16)
    gscale = torch.full((1,), 0.013, device="cuda")
    seg = (ctypes.c_float * 4)(0.5, 0.25, 1.0, 1.0)
    rows_p = (M + 127) // 128 * 128
    # reference: BF16 gate|up (one cuBLASLt call per segment), then the activation kernel
    gu = torch.empty(M, 2 * I, dtype=BF16, device="cuda")
    for h in range(2):
        a = hy.LtGemmArgs()
        a.format, a.w, a.w_sf = hy.NVFP4, wq.data_ptr() + h * I * K // 2, wsf.data_ptr() + h * (I // 128) * (K // 64) * 512
        a.x, a.ldx, a.x_sf, a.alpha = xq.data_ptr(), K, xsf.data_ptr(), alpha.data_ptr() + 4 * h
        a.M, a.N, a.K, a.y, a.ldy = M, I, K, gu.data_ptr() + h * I * 2, 2 * I
        hy._lt(a, torch.cuda.current_stream())
    ref_q = torch.full((M, I // 2), 0xAB, dtype=torch.uint8, device="cuda")
    ref_sf = torch.full((_sf_bytes(M, I),), 0xCD, dtype=torch.uint8, device="cuda")
    ref_xs, ref_al = torch.zeros(1, device="cuda"), torch.zeros(4, device="cuda")
    hy.call("frt_hy_silu_mul_quant_static", gu.data_ptr(), gu.stride(0), pqs.data_ptr(), M, I, gscale.data_ptr(),
            ref_q.data_ptr(), ref_sf.data_ptr(), ref_xs.data_ptr(), seg, ref_al.data_ptr(), s, 0)
    # fused
    out_q = torch.full_like(ref_q, 0x5A)
    out_sf = torch.full_like(ref_sf, 0x77)
    out_xs, out_al = torch.zeros(1, device="cuda"), torch.zeros(4, device="cuda")
    hy.call("frt_hy_gu_swiglu_fp4", xq.data_ptr(), xsf.data_ptr(), wq.data_ptr(), wsf.data_ptr(),
                 alpha.data_ptr(), alpha.data_ptr() + 4, pqs.data_ptr(), gscale.data_ptr(), out_q.data_ptr(),
                 out_sf.data_ptr(), out_xs.data_ptr(), out_al.data_ptr(), seg, M, I, K, s, 0)
    torch.cuda.synchronize()
    assert torch.equal(out_q, ref_q), f"{(out_q != ref_q).sum().item()} packed bytes differ"
    nsf = rows_p * ((I // 16 + 3) // 4 * 4)
    assert torch.equal(out_sf[:nsf], ref_sf[:nsf]), f"{(out_sf[:nsf] != ref_sf[:nsf]).sum().item()} scales differ"
    assert torch.equal(out_xs, ref_xs) and torch.equal(out_al, ref_al)
