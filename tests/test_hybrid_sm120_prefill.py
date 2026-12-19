"""Long-row kernels of libflashrt_hybrid_sm120 added for Qwen3.5-family VLAs:

- frt_hy_attn_prefill (both forms: tiles in key chunks without a cached prefix, stream-K with one) and
  frt_hy_vit_attn72 against FP32 references;
- chunked gated DeltaNet (frt_hy_gdn_conv_run + frt_hy_gdn_recur_wy16) against the row kernels (frt_hy_gdn_conv +
  frt_hy_gdn_recur): q / k rounded to BF16 as the serving runtime's multi-row path, so a tolerance band;
- fusions against the kernels they replace, bit for bit: LayerNorm straight into the MXFP8 operand; RMSNorm and
  SiLU x up x pqs straight into the static NVFP4 operand of the 9..16-row W4A4 GEMM.
"""
import pytest
import torch
import torch.nn.functional as F

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                                reason="needs an SM 12.0 GPU")

BF16, F32, I32 = torch.bfloat16, torch.float32, torch.int32


def _s():
    return torch.cuda.current_stream().cuda_stream


@pytest.mark.parametrize("R,P", [(64, 0), (200, 0), (37, 300), (200, 900), (900, 2000)])
def test_attn_prefill(R, P):
    g = torch.Generator(device="cuda").manual_seed(R + P)
    H, KV, D = 16, 4, 256
    T = P + R
    q = torch.randn(R, H * D, device="cuda", generator=g).to(BF16)
    k = torch.randn(T, KV, D, device="cuda", generator=g).to(BF16)
    v = torch.randn(T, KV, D, device="cuda", generator=g).to(BF16)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    items = max(4 * R * H, 2 * sms * 64)
    o_part = torch.empty(items * D, dtype=F32, device="cuda")
    ml = torch.empty(items * 2, dtype=F32, device="cuda")
    ctr = torch.zeros(((R + 15) // 16) * KV, dtype=I32, device="cuda")
    out = torch.empty(R, H * D, dtype=BF16, device="cuda")
    for _ in range(2):            # the counters are left zero for the next call
        hy.call("frt_hy_attn_prefill", q.data_ptr(), H * D, k.data_ptr(), v.data_ptr(), out.data_ptr(), H * D,
                o_part.data_ptr(), ml.data_ptr(), ctr.data_ptr(), R, T, H, KV, D, 0, D ** -0.5, _s(), 0)
        assert int(ctr.abs().sum()) == 0
    qq = q.float().view(R, H, D).transpose(0, 1)
    kk = k.float().transpose(0, 1).repeat_interleave(H // KV, 0)
    vv = v.float().transpose(0, 1).repeat_interleave(H // KV, 0)
    s = qq @ kk.transpose(1, 2) * D ** -0.5
    s = s.masked_fill(~torch.ones(R, T, dtype=torch.bool, device="cuda").tril(P), float("-inf"))
    ref = (torch.softmax(s, -1) @ vv).transpose(0, 1).reshape(R, H * D)
    assert (out.float() - ref).abs().max().item() < 3e-2


@pytest.mark.parametrize("images,L", [(1, 1064), (3, 300), (3, 1064)])
def test_vit_attn72(images, L):
    g = torch.Generator(device="cuda").manual_seed(images * L)
    H, D = 16, 72
    qkv = (torch.randn(images * L, 3 * H * D, device="cuda", generator=g) * 1.5).to(BF16)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    o_part = torch.full((2 * 2 * sms * 64 * D,), float("nan"), dtype=F32, device="cuda")   # stale scratch: unread
    ml = torch.full((2 * 2 * sms * 64 * 2,), float("nan"), dtype=F32, device="cuda")
    ctr = torch.zeros(images * H * ((L + 63) // 64), dtype=I32, device="cuda")
    outs = []
    for _ in range(2):            # the counters are left zero; the result does not depend on the scratch's past
        out = torch.empty(images * L, H * D, dtype=BF16, device="cuda")
        hy.call("frt_hy_vit_attn72", qkv.data_ptr(), qkv.stride(0), out.data_ptr(), out.stride(0), images, L,
                D ** -0.5, o_part.data_ptr(), ml.data_ptr(), ctr.data_ptr(), 0, _s(), 0)
        assert int(ctr.abs().sum()) == 0
        outs.append(out)
    assert torch.equal(outs[0], outs[1])
    x = qkv.float().view(images, L, 3, H, D)
    q, k, v = (x[:, :, i].transpose(1, 2) for i in range(3))
    ref = torch.softmax(q @ k.transpose(-1, -2) * D ** -0.5, -1) @ v
    ref = ref.transpose(1, 2).reshape(images * L, H * D)
    assert (out.float() - ref).abs().max().item() < 2e-2


@pytest.mark.parametrize("R", [17, 200, 959])
def test_gdn_wy(R):
    g = torch.Generator(device="cuda").manual_seed(R)
    kh, vh, Dk, Dv = 16, 32, 128, 128
    C = 2 * kh * Dk + vh * Dv
    x = (torch.randn(R, C, device="cuda", generator=g) * 2).to(BF16)
    w = (torch.randn(C, 4, device="cuda", generator=g) * 0.5).to(BF16)
    st0 = torch.randn(3, C, device="cuda", generator=g).to(BF16)
    ab = torch.randn(R, 2 * vh, device="cuda", generator=g).to(BF16)
    nea = -torch.rand(vh, device="cuda", generator=g) * 8
    dtb = torch.randn(vh, device="cuda", generator=g)
    rec0 = torch.randn(vh, Dv, Dk, device="cuda", generator=g) * 0.1
    s = _s()
    # row kernels (FP32 q / k)
    st, rec = st0.clone(), rec0.clone()
    qk = torch.empty(R, 2 * kh * Dk, dtype=F32, device="cuda")
    vb = torch.empty(R, vh * Dv, dtype=BF16, device="cuda")
    hy.call("frt_hy_gdn_conv", x.data_ptr(), C, w.data_ptr(), st.data_ptr(), qk.data_ptr(), vb.data_ptr(), vh * Dv,
            R, None, C, kh, hy.COMMIT, s, 0)
    ref = torch.empty(R, vh, Dv, dtype=BF16, device="cuda")
    hy.call("frt_hy_gdn_recur", qk.data_ptr(), vb.data_ptr(), vh * Dv, ab.data_ptr(), 2 * vh, 0, nea.data_ptr(),
            dtb.data_ptr(), rec.data_ptr(), ref.data_ptr(), R, None, kh, vh, hy.COMMIT, s, 0)
    # sliding-window conv (q / k out in BF16) + WY chunks
    st2, rec2 = st0.clone(), rec0.clone()
    qk16 = torch.empty(R, 2 * kh * Dk, dtype=BF16, device="cuda")
    vb2 = torch.empty(R, vh * Dv, dtype=BF16, device="cuda")
    hy.call("frt_hy_gdn_conv_run", x.data_ptr(), C, w.data_ptr(), st2.data_ptr(), qk16.data_ptr(), 1, vb2.data_ptr(),
            vh * Dv, R, C, kh, hy.COMMIT, s, 0)
    assert torch.equal(vb2, vb) and torch.equal(st2, st)          # the conv: bitwise the row conv
    assert torch.equal(qk16, qk.to(BF16))
    ws = torch.empty(max(16, hy.lib().frt_hy_gdn_wy_ws_bytes(R, vh)), dtype=torch.uint8, device="cuda")
    out = torch.empty(R, vh, Dv, dtype=BF16, device="cuda")
    hy.call("frt_hy_gdn_recur_wy16", qk16.data_ptr(), vb2.data_ptr(), vh * Dv, ab.data_ptr(), 2 * vh, 0,
            nea.data_ptr(), dtb.data_ptr(), rec2.data_ptr(), out.data_ptr(), R, kh, vh, ws.data_ptr(), s, 0)
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
    assert rel(out, ref) < 1e-2, rel(out, ref)
    assert rel(rec2, rec) < 1e-2, rel(rec2, rec)


@pytest.mark.parametrize("M", [1, 100, 1064])
@pytest.mark.parametrize("res", [False, True])
def test_layernorm_mx8(M, res):
    g = torch.Generator(device="cuda").manual_seed(M + res)
    H = 1152
    x0 = (torch.randn(M, H, device="cuda", generator=g) * 3).to(BF16)
    a = (torch.randn(M, H, device="cuda", generator=g)).to(BF16) if res else None
    w = (torch.randn(H, device="cuda", generator=g) * 0.5 + 1).to(BF16)
    b = (torch.randn(H, device="cuda", generator=g) * 0.1).to(BF16)
    Mp = (M + 127) // 128 * 128
    nsf = Mp * ((H // 32 + 3) // 4 * 4)
    xa, y = x0.clone(), torch.empty(M, H, dtype=BF16, device="cuda")
    hy.call("frt_hy_layernorm_res", xa.data_ptr(), H, a.data_ptr() if res else None, H, w.data_ptr(), b.data_ptr(),
            y.data_ptr(), H, M, H, 1e-6, _s(), 0)
    q1, s1 = torch.zeros(Mp * H, dtype=torch.uint8, device="cuda"), torch.zeros(nsf, dtype=torch.uint8, device="cuda")
    hy.call("frt_hy_quant_mx8", y.data_ptr(), H, M, H, q1.data_ptr(), s1.data_ptr(), _s(), 0)
    xb = x0.clone()
    q2, s2 = torch.zeros_like(q1), torch.zeros_like(s1)
    hy.call("frt_hy_layernorm_mx8", xb.data_ptr(), H, a.data_ptr() if res else None, H, w.data_ptr(), b.data_ptr(),
            M, H, 1e-6, q2.data_ptr(), s2.data_ptr(), _s(), 0)
    assert torch.equal(xa, xb) and torch.equal(q1[: M * H], q2[: M * H]) and torch.equal(s1, s2)


@pytest.mark.parametrize("R", [9, 16])
def test_w4a4_operand_fusions(R):
    g = torch.Generator(device="cuda").manual_seed(R)
    K, I = 4096, 12288
    gs = torch.tensor([0.02], device="cuda")
    h = (torch.randn(R, K, device="cuda", generator=g) * 3).to(BF16)
    nw = (torch.randn(K, device="cuda", generator=g) * 0.2).to(BF16)
    q = lambda n: (torch.zeros(16 * n // 2, dtype=torch.uint8, device="cuda"),
                   torch.zeros(16 * n // 16, dtype=torch.uint8, device="cuda"), torch.zeros(16, dtype=F32, device="cuda"))
    # RMSNorm + quantization
    xn = torch.empty(R, K, dtype=BF16, device="cuda")
    hy.call("frt_hy_rmsnorm_strided", h.data_ptr(), K, nw.data_ptr(), xn.data_ptr(), K, R, K, 1e-6, 1.0, _s(), 0)
    a = q(K)
    hy.call("frt_hy_quant_rows_fp4_static", xn.data_ptr(), K, R, K, gs.data_ptr(), *(t.data_ptr() for t in a), _s(), 0)
    xn2, b = torch.zeros_like(xn), q(K)
    hy.call("frt_hy_norm_quant_rows_fp4_static", h.data_ptr(), K, R, K, nw.data_ptr(), 1e-6, 1.0, xn2.data_ptr(), K,
            gs.data_ptr(), *(t.data_ptr() for t in b), _s(), 0)
    assert torch.equal(xn2, xn) and all(torch.equal(u, v) for u, v in zip(a, b))
    # SiLU x up x pqs + quantization
    gu = (torch.randn(R, 2 * I, device="cuda", generator=g) * 2).to(BF16)
    pqs = (torch.rand(I, device="cuda", generator=g) + 0.5).to(BF16)
    act = torch.empty(R, I, dtype=BF16, device="cuda")
    hy.call("frt_hy_silu_mul_scaled", gu.data_ptr(), 2 * I, pqs.data_ptr(), act.data_ptr(), I, R, I, _s(), 0)
    a = q(I)
    hy.call("frt_hy_quant_rows_fp4_static", act.data_ptr(), I, R, I, gs.data_ptr(), *(t.data_ptr() for t in a), _s(), 0)
    b = q(I)
    hy.call("frt_hy_silu_quant_rows_fp4_static", gu.data_ptr(), 2 * I, pqs.data_ptr(), R, I, gs.data_ptr(),
            *(t.data_ptr() for t in b), _s(), 0)
    assert all(torch.equal(u, v) for u, v in zip(a, b))
