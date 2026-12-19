"""Rows attention and gated DeltaNet kernels of libflashrt_hybrid_sm120 against PyTorch references."""
import sys

import pytest
import torch
import torch.nn.functional as F

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0) or not hy.available(),
    reason="needs an SM 12.0 GPU and libflashrt_hybrid_sm120 (-DFLASHRT_ENABLE_HYBRID_SM120=ON)")
from flash_rt.models.qwen3_5.reference_torch import recurrent_gated_delta

BF16, F32, I32 = torch.bfloat16, torch.float32, torch.int32


@pytest.mark.parametrize("R", [1, 3, 8, 16])
@pytest.mark.parametrize("kv_len", [0, 5, 300, 1000, 2030])
@pytest.mark.parametrize("target", [0, 42, 7])
def test_attn_rows(R, kv_len, target):
    g = torch.Generator(device="cuda").manual_seed(R * 1000 + kv_len)
    H, KV, D, slots, chunk = 24, 4, 256, 2048, 256
    q = torch.randn(R, H, D, device="cuda", generator=g).to(BF16)
    k = torch.randn(slots, KV, D, device="cuda", generator=g).to(BF16)
    v = torch.randn(slots, KV, D, device="cuda", generator=g).to(BF16)
    kl = torch.tensor([kv_len], dtype=I32, device="cuda")
    max_splits = slots // 16 if target else slots // chunk
    o_part = torch.empty(max_splits * R * H * D, dtype=F32, device="cuda")
    ml = torch.empty(max_splits * R * H * 2, dtype=F32, device="cuda")
    out = torch.empty(R, H, D, dtype=BF16, device="cuda")
    hy.call("frt_hy_attn_rows", q.data_ptr(), k.data_ptr(), v.data_ptr(), kl.data_ptr(), out.data_ptr(),
            o_part.data_ptr(), ml.data_ptr(), R, H, KV, D, chunk, max_splits, target, D ** -0.5,
            torch.cuda.current_stream().cuda_stream, 0)
    T = kv_len + R
    qq = q.float().transpose(0, 1)                                  # [H, R, D]
    kk = k[:T].float().transpose(0, 1).repeat_interleave(H // KV, 0)
    vv = v[:T].float().transpose(0, 1).repeat_interleave(H // KV, 0)
    s = qq @ kk.transpose(1, 2) * D ** -0.5
    mask = torch.ones(R, T, dtype=torch.bool, device="cuda").tril(kv_len)
    s = s.masked_fill(~mask, float("-inf"))
    ref = (torch.softmax(s, -1) @ vv).transpose(0, 1)
    err = (out.float() - ref).abs().max().item()
    assert err < 3e-2, err


@pytest.mark.parametrize("R", [1, 5, 16, 40])
def test_gdn(R):
    g = torch.Generator(device="cuda").manual_seed(R)
    kh, vh, Dk, Dv = 16, 48, 128, 128
    C = 2 * kh * Dk + vh * Dv
    x = (torch.randn(R, C, device="cuda", generator=g) * 2).to(BF16)       # pre-conv
    w = (torch.randn(C, 4, device="cuda", generator=g) * 0.5).to(BF16)
    st0 = (torch.randn(3, C, device="cuda", generator=g)).to(BF16)
    ab = torch.randn(R, 2 * vh, device="cuda", generator=g).to(BF16)
    nea = -torch.rand(vh, device="cuda", generator=g) * 8
    dtb = torch.randn(vh, device="cuda", generator=g)
    rec0 = torch.randn(vh, Dv, Dk, device="cuda", generator=g) * 0.1
    # kernels (COMMIT)
    st = st0.clone()
    qk = torch.empty(R, 2 * kh * Dk, dtype=F32, device="cuda")
    vb = torch.empty(R, vh * Dv, dtype=BF16, device="cuda")
    s = torch.cuda.current_stream().cuda_stream
    hy.call("frt_hy_gdn_conv", x.data_ptr(), C, w.data_ptr(), st.data_ptr(), qk.data_ptr(), vb.data_ptr(), vh * Dv,
            R, None, C, kh, hy.COMMIT, s, 0)
    rec = rec0.clone()
    out = torch.empty(R, vh, Dv, dtype=BF16, device="cuda")
    hy.call("frt_hy_gdn_recur", qk.data_ptr(), vb.data_ptr(), vh * Dv, ab.data_ptr(), 2 * vh, 0, nea.data_ptr(),
            dtb.data_ptr(), rec.data_ptr(), out.data_ptr(), R, None, kh, vh, hy.COMMIT, s, 0)
    # reference
    seq = torch.cat([st0, x], 0).t()                                  # [C, 3+R]
    y = F.conv1d(seq[None].float(), w.float()[:, None, :], groups=C)[0].to(BF16)
    y = F.silu(y.float()).to(BF16).t()
    q, k, v = torch.split(y, [kh * Dk, kh * Dk, vh * Dv], -1)
    assert torch.equal(v, vb)
    qn = F.normalize(q.float().reshape(R, kh, Dk), dim=-1) * Dk ** -0.5
    assert (qn - qk[:, : kh * Dk].view(R, kh, Dk)).abs().max().item() < 1e-5
    q = q.reshape(R, kh, Dk).repeat_interleave(vh // kh, 1)
    k = k.reshape(R, kh, Dk).repeat_interleave(vh // kh, 1)
    v = v.reshape(R, vh, Dv)
    a, b = ab[:, :vh].float(), ab[:, vh:]
    gg = nea * F.softplus(a + dtb)
    beta = b.sigmoid()
    ref, rst = recurrent_gated_delta(q, k, v, gg, beta, rec0.transpose(1, 2))  # reference state is [h, Dk, Dv]
    assert (out.float() - ref.float()).abs().max().item() < 2e-2 * max(1.0, ref.float().abs().max().item())
    assert (rec.transpose(1, 2) - rst).abs().max().item() < 1e-3 * max(1.0, rst.abs().max().item())
    assert torch.equal(st, torch.cat([st0, x], 0)[-3:])
    # PEEK leaves the state; FOLD of all rows == COMMIT
    st2, rec2 = st0.clone(), rec0.clone()
    out2 = torch.empty_like(out)
    qk2, vb2 = torch.empty_like(qk), torch.empty_like(vb)
    hy.call("frt_hy_gdn_conv", x.data_ptr(), C, w.data_ptr(), st2.data_ptr(), qk2.data_ptr(), vb2.data_ptr(), vh * Dv,
            R, None, C, kh, hy.PEEK, s, 0)
    hy.call("frt_hy_gdn_recur", qk2.data_ptr(), vb2.data_ptr(), vh * Dv, ab.data_ptr(), 2 * vh, 0, nea.data_ptr(),
            dtb.data_ptr(), rec2.data_ptr(), out2.data_ptr(), R, None, kh, vh, hy.PEEK, s, 0)
    torch.cuda.synchronize()
    assert torch.equal(st2, st0) and torch.equal(rec2, rec0) and torch.equal(out2, out)
    n = torch.tensor([R], dtype=I32, device="cuda")
    hy.call("frt_hy_gdn_conv", x.data_ptr(), C, w.data_ptr(), st2.data_ptr(), None, None, vh * Dv, R, n.data_ptr(),
            C, kh, hy.FOLD, s, 0)
    hy.call("frt_hy_gdn_recur", qk2.data_ptr(), vb2.data_ptr(), vh * Dv, ab.data_ptr(), 2 * vh, 0, nea.data_ptr(),
            dtb.data_ptr(), rec2.data_ptr(), None, R, n.data_ptr(), kh, vh, hy.FOLD, s, 0)
    torch.cuda.synchronize()
    assert torch.equal(st2, st) and torch.equal(rec2, rec)


@pytest.mark.parametrize("merge", [1, 4])
def test_layernorm_mxfp8(merge):
    """LayerNorm == torch (BF16 out); its MXFP8 output == frt_hy_lt_quant of that BF16 output, bitwise, also in the
    merged-row view."""
    g = torch.Generator(device="cuda").manual_seed(merge)
    M, D = 256, 1152
    x = (torch.randn(M, D, device="cuda", generator=g) * 3 + 1).to(BF16)
    w = (torch.randn(D, device="cuda", generator=g) * 0.2 + 1).to(BF16)
    b = (torch.randn(D, device="cuda", generator=g) * 0.1).to(BF16)
    s = torch.cuda.current_stream().cuda_stream
    y = torch.empty(M, D, dtype=BF16, device="cuda")
    Mq, K = M // merge, D * merge
    sfb = (Mq + 127) // 128 * ((K // 32 + 3) // 4) * 512
    q1, sf1 = torch.empty(M * D, dtype=torch.uint8, device="cuda"), torch.full((sfb,), 127, dtype=torch.uint8, device="cuda")
    hy.call("frt_hy_layernorm", x.data_ptr(), D, M, D, w.data_ptr(), b.data_ptr(), 1e-6, y.data_ptr(), D,
            q1.data_ptr(), sf1.data_ptr(), merge, s, 1)
    ref = F.layer_norm(x.float(), (D,), w.float(), b.float(), 1e-6)
    assert (y.float() - ref).abs().max().item() < 2e-2 * ref.abs().max().item()
    q2, sf2 = torch.empty_like(q1), torch.full_like(sf1, 127)
    rmax, xs = torch.empty(Mq, device="cuda"), torch.empty(1, device="cuda")
    hy.call("frt_hy_lt_quant", hy.FP8, y.data_ptr(), K, Mq, K, rmax.data_ptr(), q2.data_ptr(), sf2.data_ptr(),
            xs.data_ptr(), None, None, s, 1)
    torch.cuda.synchronize()
    assert torch.equal(q1, q2) and torch.equal(sf1, sf2)


@pytest.mark.parametrize("act", [0, 1, 2])
def test_act_quant(act):
    g = torch.Generator(device="cuda").manual_seed(10 + act)
    M, K = 64, 4320
    x = (torch.randn(M, K, device="cuda", generator=g) * 2).to(BF16)
    s = torch.cuda.current_stream().cuda_stream
    y = x.clone()
    hy.call("frt_hy_act_quant", y.data_ptr(), K, M, K, act, 1, None, None, s, 1)
    ref = [x.float(), F.gelu(x.float(), approximate="tanh"), F.gelu(x.float())][act]
    assert (y.float() - ref).abs().max().item() <= 1e-2 * max(1.0, ref.abs().max().item())
    sfb = (M + 127) // 128 * ((K // 32 + 3) // 4) * 512
    q1, sf1 = torch.empty(M * K, dtype=torch.uint8, device="cuda"), torch.full((sfb,), 127, dtype=torch.uint8, device="cuda")
    z = x.clone()
    hy.call("frt_hy_act_quant", z.data_ptr(), K, M, K, act, 0, q1.data_ptr(), sf1.data_ptr(), s, 1)
    q2, sf2 = torch.empty_like(q1), torch.full_like(sf1, 127)
    rmax, xs = torch.empty(M, device="cuda"), torch.empty(1, device="cuda")
    hy.call("frt_hy_lt_quant", hy.FP8, y.data_ptr(), K, M, K, rmax.data_ptr(), q2.data_ptr(), sf2.data_ptr(),
            xs.data_ptr(), None, None, s, 1)
    torch.cuda.synchronize()
    assert torch.equal(z, x) and torch.equal(q1, q2) and torch.equal(sf1, sf2)


def test_rotary_2d():
    g = torch.Generator(device="cuda").manual_seed(5)
    S, H, Dh = 300, 16, 72
    qkv = torch.randn(S, 3 * H * Dh, device="cuda", generator=g).to(BF16)
    ang = torch.rand(S, Dh // 2, device="cuda", generator=g) * 6
    cs, sn = torch.cat([ang.cos(), ang.cos()], 1).contiguous(), torch.cat([ang.sin(), ang.sin()], 1).contiguous()
    out = qkv.clone()
    hy.call("frt_hy_rotary_2d", out.data_ptr(), 3 * H * Dh, S, H, Dh, cs.data_ptr(), sn.data_ptr(),
            torch.cuda.current_stream().cuda_stream, 1)
    torch.cuda.synchronize()
    x = qkv.view(S, 3, H, Dh).float()
    rot = torch.cat([-x[..., Dh // 2:], x[..., : Dh // 2]], -1)
    ref = (x * cs[:, None, None] + rot * sn[:, None, None]).to(BF16)
    o = out.view(S, 3, H, Dh)
    assert torch.equal(o[:, :2], ref[:, :2]) and torch.equal(o[:, 2], qkv.view(S, 3, H, Dh)[:, 2])


@pytest.mark.parametrize("n", [0, 1, 2, 3, 5, 8])
def test_gdn_lazy_fold(n):
    """Verification that first folds the previous verification's n accepted rows == FOLD then PEEK, bitwise."""
    g = torch.Generator(device="cuda").manual_seed(100 + n)
    kh, vh, Dk, Dv, B = 16, 48, 128, 128, 8
    C = 2 * kh * Dk + vh * Dv
    x0 = (torch.randn(B, C, device="cuda", generator=g) * 2).to(BF16)     # previous verification (pre-conv)
    x1 = (torch.randn(B, C, device="cuda", generator=g) * 2).to(BF16)     # this verification
    w = (torch.randn(C, 4, device="cuda", generator=g) * 0.5).to(BF16)
    cst0 = torch.randn(3, C, device="cuda", generator=g).to(BF16)
    ab0 = torch.randn(B, 2 * vh, device="cuda", generator=g).to(BF16)
    ab1 = torch.randn(B, 2 * vh, device="cuda", generator=g).to(BF16)
    nea = -torch.rand(vh, device="cuda", generator=g) * 8
    dtb = torch.randn(vh, device="cuda", generator=g)
    rec0 = torch.randn(vh, Dv, Dk, device="cuda", generator=g) * 0.1
    nt = torch.tensor([n], dtype=I32, device="cuda")
    s = torch.cuda.current_stream().cuda_stream
    def conv_peek(x, cst):
        qk = torch.empty(B, 2 * kh * Dk, dtype=F32, device="cuda"); vb = torch.empty(B, vh * Dv, dtype=BF16, device="cuda")
        hy.call("frt_hy_gdn_conv", x.data_ptr(), C, w.data_ptr(), cst.data_ptr(), qk.data_ptr(), vb.data_ptr(), vh * Dv,
                B, None, C, kh, hy.PEEK, s, 1)
        return qk, vb
    qk0, v0 = conv_peek(x0, cst0)                 # the previous verification's rows (kept)
    # A: FOLD n rows, then PEEK
    cA, rA = cst0.clone(), rec0.clone()
    hy.call("frt_hy_gdn_conv", x0.data_ptr(), C, w.data_ptr(), cA.data_ptr(), None, None, vh * Dv, B, nt.data_ptr(), C,
            kh, hy.FOLD, s, 1)
    hy.call("frt_hy_gdn_recur", qk0.data_ptr(), v0.data_ptr(), vh * Dv, ab0.data_ptr(), 2 * vh, 0, nea.data_ptr(),
            dtb.data_ptr(), rA.data_ptr(), None, B, nt.data_ptr(), kh, vh, hy.FOLD, s, 1)
    qkA, vA = conv_peek(x1, cA)
    oA = torch.empty(B, vh, Dv, dtype=BF16, device="cuda")
    hy.call("frt_hy_gdn_recur", qkA.data_ptr(), vA.data_ptr(), vh * Dv, ab1.data_ptr(), 2 * vh, 0, nea.data_ptr(),
            dtb.data_ptr(), rA.data_ptr(), oA.data_ptr(), B, None, kh, vh, hy.PEEK, s, 1)
    # B: lazy
    cB, rB = cst0.clone(), rec0.clone()
    qkB = torch.empty_like(qkA); vB = torch.empty_like(vA); oB = torch.empty_like(oA)
    hy.call("frt_hy_gdn_conv_lazy", x1.data_ptr(), C, w.data_ptr(), cB.data_ptr(), qkB.data_ptr(), vB.data_ptr(),
            vh * Dv, B, C, kh, x0.data_ptr(), C, nt.data_ptr(), s, 1)
    hy.call("frt_hy_gdn_recur_lazy", qkB.data_ptr(), vB.data_ptr(), vh * Dv, ab1.data_ptr(), 2 * vh, 0, nea.data_ptr(),
            dtb.data_ptr(), rB.data_ptr(), oB.data_ptr(), B, kh, vh, qk0.data_ptr(), v0.data_ptr(), ab0.data_ptr(),
            nt.data_ptr(), x0.data_ptr(), C, cB.data_ptr(), C, s, 1)
    torch.cuda.synchronize()
    assert torch.equal(qkA, qkB) and torch.equal(vA, vB) and torch.equal(oA, oB)
    assert torch.equal(rA, rB) and torch.equal(cA, cB)


@pytest.mark.parametrize("n", [0, 1, 5, 8, 16])
@pytest.mark.parametrize("hpb", [1, 6, 24, 48])
@pytest.mark.parametrize("ab_lo", [0, 1])
def test_gdn_fold_layers(n, hpb, ab_lo):
    """One launch folding n verification rows into every layer == FOLD (conv + recurrence) layer by layer, bitwise."""
    g = torch.Generator(device="cuda").manual_seed(1000 * n + hpb + ab_lo)
    nl, kh, vh, Dk, Dv, V = 3, 16, 48, 128, 128, 16
    C = 2 * kh * Dk + vh * Dv                # conv channels: q | k | v
    abo = C + vh * Dv                        # then z, then a / b (and their second terms)
    qkvz_n = abo + 4 * vh
    x = (torch.randn(nl, V, qkvz_n, device="cuda", generator=g) * 2).to(BF16)
    qk = torch.nn.functional.normalize(torch.randn(nl, V, 2 * kh, Dk, device="cuda", generator=g), dim=-1)
    qk = qk.reshape(nl, V, 2 * kh * Dk).contiguous()
    vv = torch.randn(nl, V, vh * Dv, device="cuda", generator=g).to(BF16)
    nea = -torch.rand(nl, vh, device="cuda", generator=g) * 8
    dtb = torch.randn(nl, vh, device="cuda", generator=g)
    rec0 = torch.randn(nl, vh, Dv, Dk, device="cuda", generator=g) * 0.1
    cst0 = torch.randn(nl, 3, C, device="cuda", generator=g).to(BF16)
    nt = torch.tensor([n], dtype=I32, device="cuda")
    lo = 2 * vh if ab_lo else 0
    s = torch.cuda.current_stream().cuda_stream
    rA, cA = rec0.clone(), cst0.clone()
    for l in range(nl):
        hy.call("frt_hy_gdn_conv", x[l].data_ptr(), qkvz_n, None, cA[l].data_ptr(), None, None, vh * Dv, V,
                nt.data_ptr(), C, kh, hy.FOLD, s, 1)
        hy.call("frt_hy_gdn_recur", qk[l].data_ptr(), vv[l].data_ptr(), vh * Dv, x[l].data_ptr() + 2 * abo, qkvz_n, lo,
                nea[l].data_ptr(), dtb[l].data_ptr(), rA[l].data_ptr(), None, V, nt.data_ptr(), kh, vh, hy.FOLD, s, 1)
    rB, cB = rec0.clone(), cst0.clone()
    hy.call("frt_hy_gdn_fold_layers", qk.data_ptr(), V * 2 * kh * Dk, 2 * kh * Dk, vv.data_ptr(), V * vh * Dv, vh * Dv,
            x.data_ptr() + 2 * abo, V * qkvz_n, qkvz_n, lo, nea.data_ptr(), dtb.data_ptr(), rB.data_ptr(), x.data_ptr(),
            V * qkvz_n, qkvz_n, cB.data_ptr(), C, nt.data_ptr(), nl, kh, vh, hpb, s, 1)
    torch.cuda.synchronize()
    assert torch.equal(rA, rB) and torch.equal(cA, cB)
    if n:
        assert not torch.equal(rB, rec0)


@pytest.mark.parametrize("R", [17, 48, 100, 1024])
@pytest.mark.parametrize("ab_lo", [0, 1])
def test_gdn_chunked(R, ab_lo):
    """Chunked DeltaNet (COMMIT, tensor cores) == the row recurrence up to rounding; two calls chain the state."""
    g = torch.Generator(device="cuda").manual_seed(R + 7 * ab_lo)
    kh, vh, D = 16, 48, 128
    q = F.normalize(torch.randn(R, kh, D, device="cuda", generator=g), dim=-1) * D ** -0.5
    k = F.normalize(torch.randn(R, kh, D, device="cuda", generator=g), dim=-1)
    qk = torch.cat([q, k], 1).contiguous()
    v = (torch.randn(R, vh * D, device="cuda", generator=g) * 2).to(BF16)
    lda = 4 * vh if ab_lo else 2 * vh
    ab = (torch.randn(R, lda, device="cuda", generator=g) * 2).to(BF16)
    lo = 2 * vh if ab_lo else 0
    nea = -(torch.rand(vh, device="cuda", generator=g) * 4 + 0.05)
    dtb = torch.randn(vh, device="cuda", generator=g) * 0.5
    st0 = torch.randn(vh, D, D, device="cuda", generator=g) * 0.1
    s = torch.cuda.current_stream().cuda_stream
    need = hy.lib().frt_hy_gdn_chunked_scratch(R, kh, vh)
    sc = torch.empty(need, dtype=F32, device="cuda")
    ra, ca = st0.clone(), st0.clone()
    oa = torch.empty(R, vh, D, dtype=BF16, device="cuda")
    ob = torch.empty_like(oa)
    hy.call("frt_hy_gdn_recur", qk.data_ptr(), v.data_ptr(), vh * D, ab.data_ptr(), lda, lo, nea.data_ptr(),
            dtb.data_ptr(), ra.data_ptr(), oa.data_ptr(), R, None, kh, vh, hy.COMMIT, s, 0)
    hy.call("frt_hy_gdn_chunked", qk.data_ptr(), v.data_ptr(), vh * D, ab.data_ptr(), lda, lo, nea.data_ptr(),
            dtb.data_ptr(), ca.data_ptr(), ob.data_ptr(), R, kh, vh, sc.data_ptr(), sc.numel(), s, 0)
    torch.cuda.synchronize()
    rel = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()
    assert rel(ob, oa) < 2e-3 and rel(ca, ra) < 1e-3, (rel(ob, oa), rel(ca, ra))
    # too little scratch: refused, nothing written
    assert hy.lib().frt_hy_gdn_chunked(qk.data_ptr(), v.data_ptr(), vh * D, ab.data_ptr(), lda, lo, nea.data_ptr(),
                                       dtb.data_ptr(), ca.data_ptr(), ob.data_ptr(), R, kh, vh, sc.data_ptr(),
                                       need - 64 - 1, s, 0) == 2
    # two calls (split at a row that is not a chunk boundary) == one
    if R >= 48:
        h1 = R // 2 + 3
        cb = st0.clone()
        oc = torch.empty_like(oa)
        for a0, a1 in ((0, h1), (h1, R)):
            hy.call("frt_hy_gdn_chunked", qk[a0:].data_ptr(), v[a0:].data_ptr(), vh * D, ab[a0:].data_ptr(), lda, lo,
                    nea.data_ptr(), dtb.data_ptr(), cb.data_ptr(), oc[a0:].data_ptr(), a1 - a0, kh, vh,
                    sc.data_ptr(), sc.numel(), s, 0)
        torch.cuda.synchronize()
        assert rel(oc, oa) < 2e-3 and rel(cb, ra) < 1e-3, (rel(oc, oa), rel(cb, ra))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def _accept_reference(am32, drafts, stop, out, count, done, kv_len, pos, B):
    """The PyTorch form of the speculative cycle's acceptance (as the cycle computed it before spec_accept)."""
    I64_ = torch.int64
    ar = torch.arange(B, device="cuda", dtype=I64_)
    am = am32.to(I64_)
    eq = drafts == am[: B - 1]
    is_stop = torch.isin(drafts, stop)
    keep = torch.cumprod((eq & ~torch.cat([torch.zeros(1, dtype=torch.bool, device="cuda"), is_stop[:-1]])).to(I64_), 0)
    n = keep.sum()
    bonus = am.gather(0, n.view(1))
    emitted = torch.where(ar < n, torch.cat([drafts, drafts[-1:]]), bonus.expand(B))
    idx = (count + ar).clamp(max=out.numel() - 1)
    out.index_copy_(0, idx, emitted)
    stop_hit = torch.isin(emitted, stop) & (ar <= n)
    done.copy_(stop_hit.any().view(1) | done)
    count.add_(n + 1)
    n_commit = (n + 1).to(I32).view(1)
    old_len = kv_len.to(I64_)
    kv_len.add_(n_commit)
    pos.add_(n_commit)
    stat = torch.cat([(n + 1).view(1), done.to(I64_), emitted])
    return n_commit, old_len, bonus, kv_len.to(I64_), stat


@pytest.mark.parametrize("seed", range(40))
def test_spec_accept(seed):
    """spec_accept (one launch) == the PyTorch acceptance: counts, output, flags, positions and stat."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    B = 8
    stop = torch.tensor(sorted({7, 11} if seed % 3 else {5}), dtype=torch.int64, device="cuda")
    m = int(torch.randint(0, B, (1,), generator=g))                  # leading matches
    am = torch.randint(0, 16, (B,), generator=g).to(torch.int32)
    drafts = am[: B - 1].clone().to(torch.int64)
    if m < B - 1:
        drafts[m] = (drafts[m] + 1) % 16
    if seed % 5 == 0 and m > 2:                                       # a stop token among the matched drafts
        drafts[m // 2] = int(stop[0]); am[m // 2] = int(stop[0])
    am, drafts = am.cuda(), drafts.cuda()
    out_len = 20 if seed % 4 else 10                                  # small buffers clamp the index
    count0 = int(torch.randint(0, 8, (1,), generator=g))
    out_r = torch.full((out_len,), -1, dtype=torch.int64, device="cuda"); out_k = out_r.clone()
    count_r = torch.tensor([count0], dtype=torch.int64, device="cuda"); count_k = count_r.clone()
    done_r = torch.tensor([seed % 7 == 0], device="cuda"); done_k = done_r.clone()
    kv_r = torch.tensor([1000 + seed], dtype=torch.int32, device="cuda"); kv_k = kv_r.clone()
    pos_r = torch.tensor([2000 + seed], dtype=torch.int32, device="cuda"); pos_k = pos_r.clone()
    nc_r, old_r, bonus_r, apos_r, stat_r = _accept_reference(am, drafts, stop, out_r, count_r, done_r, kv_r, pos_r, B)
    nc_k = torch.zeros(1, dtype=torch.int32, device="cuda"); old_k = torch.zeros(1, dtype=torch.int64, device="cuda")
    anchor_k = torch.zeros(1, dtype=torch.int64, device="cuda"); apos_k = torch.zeros(1, dtype=torch.int64, device="cuda")
    stat_k = torch.zeros(2 + B, dtype=torch.int64, device="cuda")
    hy.call("frt_hy_spec_accept", am.data_ptr(), drafts.data_ptr(), stop.data_ptr(), stop.numel(), out_k.data_ptr(),
            out_len, count_k.data_ptr(), done_k.data_ptr(), nc_k.data_ptr(), old_k.data_ptr(), kv_k.data_ptr(),
            pos_k.data_ptr(), anchor_k.data_ptr(), apos_k.data_ptr(), stat_k.data_ptr(), B,
            torch.cuda.current_stream().cuda_stream, 1)
    torch.cuda.synchronize()
    # a clamped index (count + B past the buffer: never in the cycle, whose buffer holds max_new + 2B) gets several
    # writes; index_copy_ leaves which one undefined, so only the slots before it are compared there
    clamped = count0 + B > out_len
    assert torch.equal(out_k[:-1], out_r[:-1]) if clamped else torch.equal(out_k, out_r)
    assert torch.equal(count_k, count_r) and torch.equal(done_k, done_r)
    assert torch.equal(nc_k, nc_r) and torch.equal(old_k, old_r.view(1)) and torch.equal(anchor_k, bonus_r)
    assert torch.equal(kv_k, kv_r) and torch.equal(pos_k, pos_r) and torch.equal(apos_k, apos_r.view(1))
    assert torch.equal(stat_k, stat_r)


@pytest.mark.parametrize("R", [1, 8, 16])
@pytest.mark.parametrize("kv_len", [5, 1000, 4000])
def test_attn_rows_gated(R, kv_len):
    """attn_rows_gated == attn_rows then attn_gate, bitwise."""
    g = torch.Generator(device="cuda").manual_seed(R * 7 + kv_len)
    H, KV, D, slots, chunk = 24, 4, 256, 4096, 256
    q = torch.randn(R, H, D, device="cuda", generator=g).to(BF16)
    k = torch.randn(slots, KV, D, device="cuda", generator=g).to(BF16)
    v = torch.randn(slots, KV, D, device="cuda", generator=g).to(BF16)
    qg = (torch.randn(R, H * 2 * D + 2 * KV * D, device="cuda", generator=g) * 3).to(BF16)
    kl = torch.tensor([kv_len], dtype=I32, device="cuda")
    max_splits = slots // 16
    o_part = torch.empty(max_splits * R * H * D, dtype=F32, device="cuda")
    ml = torch.empty(max_splits * R * H * 2, dtype=F32, device="cuda")
    mix = torch.empty(R, H, D, dtype=BF16, device="cuda")
    ref = torch.empty_like(mix)
    out = torch.empty_like(mix)
    s = torch.cuda.current_stream().cuda_stream
    args = (q.data_ptr(), k.data_ptr(), v.data_ptr(), kl.data_ptr())
    tail = (o_part.data_ptr(), ml.data_ptr(), R, H, KV, D, chunk, max_splits, 42, D ** -0.5)
    hy.call("frt_hy_attn_rows", *args, mix.data_ptr(), *tail, s, 1)
    hy.call("frt_hy_attn_gate", mix.data_ptr(), qg.data_ptr(), qg.shape[1], ref.data_ptr(), R, H, D, s, 1)
    hy.call("frt_hy_attn_rows_gated", *args, out.data_ptr(), *tail, qg.data_ptr(), qg.shape[1], s, 1)
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
