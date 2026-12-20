"""frt_hy_gemm_mx8_bias_rope (Thor: the vision qkv projection with its 2D RoPE in the epilogue, weight rows permuted
by hybrid_sm110.bias_rope_perm) gives cuBLASLt's MXFP8 bias GEMM (frt_hy_lt_gemm, alpha 1) followed by
frt_hy_rope2d_qk_rows, bitwise. Wide-range activations and weights, every tile width, row counts around the tiles."""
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
    return (mag * sign * scale).to(BF16)


def _q8(hy, x, s):
    R, K = x.shape
    q = torch.empty(R, K, dtype=torch.uint8, device="cuda")
    sf = torch.zeros((R + 127) // 128 * 128 * ((K // 32 + 3) // 4 * 4), dtype=torch.uint8, device="cuda")
    hy.call("frt_hy_quant_mx8", x.data_ptr(), x.stride(0), R, K, q.data_ptr(), sf.data_ptr(), s, 0)
    return q, sf


@pytest.mark.parametrize("M,heads,D,K,tile_n", [(3192, 16, 72, 1152, 192), (3192, 16, 72, 1152, 128),
                                                (1064, 16, 72, 1152, 0),
                                                (100, 16, 72, 1152, 0), (1, 16, 72, 1152, 0),
                                                (300, 4, 64, 512, 0), (257, 8, 80, 256, 128)])
def test_matches_bias_gemm_then_rope(M, heads, D, K, tile_n):
    hy = hybrid_sm110.bind()
    st = torch.cuda.current_stream()
    s = st.cuda_stream
    g = torch.Generator(device="cuda").manual_seed(M + heads + D + K + tile_n)
    N, hh = 3 * heads * D, D // 2
    x = _wide(g, M, K, 1.0)
    w = _wide(g, N, K, 0.03)
    b = _wide(g, 1, N, 0.5)[0].contiguous()
    th = torch.rand(M, hh, device="cuda", generator=g) * 50
    cs, sn = torch.cos(th).contiguous(), torch.sin(th).contiguous()
    xq, xsf = _q8(hy, x, s)
    ones = torch.ones(4, device="cuda")
    # reference: cuBLASLt bias GEMM on the original weight, then the RoPE kernel in place
    wq, wsf = _q8(hy, w, s)
    ref = torch.empty(M, N, dtype=BF16, device="cuda")
    a = hy.LtGemmArgs()
    a.format, a.w, a.w_sf, a.x, a.ldx, a.x_sf, a.alpha = hy.FP8, wq.data_ptr(), wsf.data_ptr(), xq.data_ptr(), K, \
        xsf.data_ptr(), ones.data_ptr()
    a.M, a.N, a.K, a.y, a.ldy, a.bias = M, N, K, ref.data_ptr(), N, b.data_ptr()
    hy._lt(a, st)
    hy.call("frt_hy_rope2d_qk_rows", ref.data_ptr(), M, heads, D, cs.data_ptr(), sn.data_ptr(), s, 0)
    # fused: permuted weight rows and bias
    perm = hybrid_sm110.bias_rope_perm(2 * heads, D, N).cuda()
    pq, psf = _q8(hy, w[perm].contiguous(), s)
    pb = b[perm].contiguous()
    y = torch.full((M, N), float("nan"), dtype=BF16, device="cuda")
    rc = hy.lib().frt_hy_gemm_mx8_bias_rope(xq.data_ptr(), xsf.data_ptr(), pq.data_ptr(), psf.data_ptr(),
                                            pb.data_ptr(), cs.data_ptr(), sn.data_ptr(), y.data_ptr(), N, M, N, K,
                                            2 * heads * D, D, tile_n, s, 0)
    assert rc == 0, f"frt_hy_gemm_mx8_bias_rope failed ({rc:#x})"
    torch.cuda.synchronize()
    diff = (y.view(torch.int16) != ref.view(torch.int16)).sum().item()
    assert diff == 0, f"{diff} of {M * N} values differ"


def test_permutation_is_needed():
    """The same call on the unpermuted weight differs on the q / k columns (the check can fail)."""
    hy = hybrid_sm110.bind()
    st = torch.cuda.current_stream()
    s = st.cuda_stream
    g = torch.Generator(device="cuda").manual_seed(7)
    M, heads, D, K = 256, 4, 72, 256
    N, hh = 3 * heads * D, D // 2
    x, w, b = _wide(g, M, K, 1.0), _wide(g, N, K, 0.03), _wide(g, 1, N, 0.5)[0].contiguous()
    th = torch.rand(M, hh, device="cuda", generator=g) * 50
    cs, sn = torch.cos(th).contiguous(), torch.sin(th).contiguous()
    xq, xsf = _q8(hy, x, s)
    wq, wsf = _q8(hy, w, s)
    ones = torch.ones(4, device="cuda")
    ref = torch.empty(M, N, dtype=BF16, device="cuda")
    a = hy.LtGemmArgs()
    a.format, a.w, a.w_sf, a.x, a.ldx, a.x_sf, a.alpha = hy.FP8, wq.data_ptr(), wsf.data_ptr(), xq.data_ptr(), K, \
        xsf.data_ptr(), ones.data_ptr()
    a.M, a.N, a.K, a.y, a.ldy, a.bias = M, N, K, ref.data_ptr(), N, b.data_ptr()
    hy._lt(a, st)
    hy.call("frt_hy_rope2d_qk_rows", ref.data_ptr(), M, heads, D, cs.data_ptr(), sn.data_ptr(), s, 0)
    y = torch.empty(M, N, dtype=BF16, device="cuda")
    assert hy.lib().frt_hy_gemm_mx8_bias_rope(xq.data_ptr(), xsf.data_ptr(), wq.data_ptr(), wsf.data_ptr(),
                                              b.data_ptr(), cs.data_ptr(), sn.data_ptr(), y.data_ptr(), N, M, N, K,
                                              2 * heads * D, D, 0, s, 0) == 0
    torch.cuda.synchronize()
    qk = 2 * heads * D
    assert torch.equal(y[:, qk:], ref[:, qk:])
    assert (y[:, :qk] != ref[:, :qk]).float().mean().item() > 0.5


def test_bf16x2_add_sub_match_fp32_then_round():
    """The epilogue's add.rn / sub.rn.bf16x2 on the rounded products equal the FP32 operation followed by rounding to
    BF16 (the RoPE kernel's arithmetic) for every pair of BF16 operands."""
    hy = hybrid_sm110.bind()
    out = torch.empty(4, dtype=torch.int64, device="cuda")
    assert hy.lib().frt_hy_bf16_addsub_mismatches(out.data_ptr(), torch.cuda.current_stream().cuda_stream) == 0
    torch.cuda.synchronize()
    add_fin, sub_fin, add_inf, sub_inf = out.tolist()
    assert add_fin == 0 and sub_fin == 0, f"finite mismatches: add {add_fin}, sub {sub_fin}"


@pytest.mark.parametrize("M,N,K,tile_n", [(3192, 1152, 4352, 192), (3192, 1152, 4352, 128), (1064, 1152, 4352, 0),
                                         (100, 384, 512, 0), (1, 1152, 256, 0), (257, 352, 256, 128)])
def test_bias_res_matches_cublaslt_accumulate(M, N, K, tile_n):
    """frt_hy_gemm_mx8_bias_res (fc2 into the residual) gives frt_hy_lt_gemm with bias and accumulate (beta = 1)."""
    hy = hybrid_sm110.bind()
    st = torch.cuda.current_stream()
    s = st.cuda_stream
    g = torch.Generator(device="cuda").manual_seed(M + N + K + tile_n + 1)
    x, w, b = _wide(g, M, K, 1.0), _wide(g, N, K, 0.03), _wide(g, 1, N, 0.5)[0].contiguous()
    h0 = _wide(g, M, N, 2.0)
    xq, xsf = _q8(hy, x, s)
    wq, wsf = _q8(hy, w, s)
    ones = torch.ones(4, device="cuda")
    ref = h0.clone()
    a = hy.LtGemmArgs()
    a.format, a.w, a.w_sf, a.x, a.ldx, a.x_sf, a.alpha = hy.FP8, wq.data_ptr(), wsf.data_ptr(), xq.data_ptr(), K, \
        xsf.data_ptr(), ones.data_ptr()
    a.M, a.N, a.K, a.y, a.ldy, a.bias, a.accumulate = M, N, K, ref.data_ptr(), N, b.data_ptr(), 1
    hy._lt(a, st)
    y = h0.clone()
    rc = hy.lib().frt_hy_gemm_mx8_bias_res(xq.data_ptr(), xsf.data_ptr(), wq.data_ptr(), wsf.data_ptr(),
                                           b.data_ptr(), y.data_ptr(), N, M, N, K, tile_n, s, 0)
    assert rc == 0, f"frt_hy_gemm_mx8_bias_res failed ({rc:#x})"
    torch.cuda.synchronize()
    diff = (y.view(torch.int16) != ref.view(torch.int16)).sum().item()
    assert diff == 0, f"{diff} of {M * N} values differ"
