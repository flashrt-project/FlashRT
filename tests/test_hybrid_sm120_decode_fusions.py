"""Decode-size fusions of libflashrt_hybrid_sm120 against the unfused kernels they replace (bit for bit), and the
fused samplers against their PyTorch form (same generator draws).

- rows_gu: gate|up + SiLU x up x pqs in one kernel (tile and persistent forms; with the RMSNorm prologue);
- rows_gemm_norm: RMSNorm + rows GEMM, one row;
- rows GEMM with the next chunk's activations prefetched (every form);
- rows attention: the one-warp decode form, the 4-warp kernel at 2 / 3 / 4 K/V stages;
- topk_sample_guard: top-k temperature sampling + the progressive repeat guard (ties incl. +-0);
- route_guard: greedy route + the slot-0 guard at temperature 0.
"""
import pytest
import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                                reason="needs an SM 12.0 GPU")

BF16, F32, I32, I64 = torch.bfloat16, torch.float32, torch.int32, torch.int64


def _s():
    return torch.cuda.current_stream().cuda_stream


def _nvfp4_gate_up(I, K, gen):
    """NVFP4 [gate | up] weight with two scalar segments and its rows-FP4 units."""
    N = 2 * I
    w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
    sf = torch.randint(0x20, 0x48, (N, K // 16), dtype=torch.uint8, device="cuda", generator=gen)
    pw = hy.PackedWeight(hy.NVFP4, hy._flat(w), hy.to_blocked(sf), N, K, [(I, 0.37), (N, 0.013)])
    return hy.make_units(pw, sf)


def _weight(fmt, N, K, gen):
    if fmt == hy.NVFP4:
        w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
        sf = torch.randint(0x20, 0x48, (N, K // 16), dtype=torch.uint8, device="cuda", generator=gen)
        return hy.PackedWeight(fmt, hy._flat(w), hy.to_blocked(sf), N, K, [(N, 0.5)])
    if fmt == hy.FP8:
        w = torch.randint(0, 256, (N, K), dtype=torch.uint8, device="cuda", generator=gen)
        w[(w & 0x7F) == 0x7F] = 0x11
        return hy.PackedWeight(fmt, hy._flat(w), None, N, K, [(N, 0.25)])
    w = (torch.randn(N, K, device="cuda", generator=gen) * 0.05).to(BF16)
    return hy.PackedWeight(fmt, hy._flat(w), None, N, K, [(N, 1.0)])


@pytest.mark.parametrize("R", [1, 2, 3, 4])
@pytest.mark.parametrize("persist", [0, 2])
def test_rows_gu(R, persist):
    gen = torch.Generator(device="cuda").manual_seed(10 + R)
    I, K = 1024, 2048
    pw = _nvfp4_gate_up(I, K, gen)
    lin = hy.Linear([pw], opt=hy.LinearOptions(rows_gu=True))
    assert lin.rows_gu_ok(R) and not hy.Linear([pw]).rows_gu_ok(R)
    h = (torch.randn(R, K, device="cuda", generator=gen) * 3).to(BF16)
    nw = (torch.randn(K, device="cuda", generator=gen) * 0.2).to(BF16)
    pqs = (torch.rand(I, device="cuda", generator=gen) + 0.5).to(BF16)
    # reference: RMSNorm, rows GEMM (one tile per block), SiLU x up x pqs
    xn = torch.empty(R, K, dtype=BF16, device="cuda")
    hy.call("frt_hy_rmsnorm_strided", h.data_ptr(), K, nw.data_ptr(), xn.data_ptr(), K, R, K, 1e-6, 1.0, _s(), 0)
    gu = torch.empty(R, 2 * I, dtype=BF16, device="cuda")
    hy.TPB = 1
    hy.RowsGemm(pw, hy.LinearOptions(kb=1))(xn.data_ptr(), K, gu.data_ptr(), 2 * I, R, hy.EPI_BF16)
    hy.TPB = 0
    ref = torch.empty(R, I, dtype=BF16, device="cuda")
    hy.call("frt_hy_silu_mul_scaled", gu.data_ptr(), 2 * I, pqs.data_ptr(), ref.data_ptr(), I, R, I, _s(), 0)
    hy.lib().frt_hy_set_gu_persist(persist)
    try:
        act = torch.zeros(R, I, dtype=BF16, device="cuda")
        lin.rows_gu(xn, R, pqs, act)
        assert torch.equal(act, ref)
        act2 = torch.zeros(R, I, dtype=BF16, device="cuda")
        lin.rows_gu(h, R, pqs, act2, norm=(nw, 1e-6, 1.0))
        assert torch.equal(act2, ref)
    finally:
        hy.lib().frt_hy_set_gu_persist(2)


@pytest.mark.parametrize("fmt", [hy.NVFP4, hy.FP8, hy.BF16])
def test_rows_gemm_norm(fmt):
    gen = torch.Generator(device="cuda").manual_seed(20 + fmt)
    N, K = 1536, 4096
    lin = hy.Linear([_weight(fmt, N, K, gen)], opt=hy.LinearOptions(rows_norm=True, kb=1))
    assert lin.norm_ok(1)
    h = (torch.randn(1, K, device="cuda", generator=gen) * 3).to(BF16)
    nw = (torch.randn(K, device="cuda", generator=gen) * 0.2).to(BF16)
    xn = torch.empty(1, K, dtype=BF16, device="cuda")
    hy.call("frt_hy_rmsnorm_strided", h.data_ptr(), K, nw.data_ptr(), xn.data_ptr(), K, 1, K, 1e-6, 1.0, _s(), 0)
    for epi in (hy.EPI_BF16, hy.EPI_F32):
        dt = F32 if epi == hy.EPI_F32 else BF16
        ref, y = torch.zeros(1, N, dtype=dt, device="cuda"), torch.ones(1, N, dtype=dt, device="cuda")
        lin(xn, ref, 1, epi)
        lin.call_norm(h, y, 1, (nw, 1e-6, 1.0), epi)
        assert torch.equal(y, ref)


@pytest.mark.parametrize("fmt", [hy.NVFP4, hy.FP8, hy.BF16])
@pytest.mark.parametrize("R", [1, 6, 16])
def test_rows_gemm_xp(fmt, R):
    gen = torch.Generator(device="cuda").manual_seed(30 + fmt * 7 + R)
    N, K = 1024, 4096
    pw = _weight(fmt, N, K, gen)
    x = (torch.randn(R, K, device="cuda", generator=gen) * 2).to(BF16)
    outs = []
    for xp in (0, 2):
        hy.lib().frt_hy_set_rows_xp(xp)
        for tpb in (1, 2, 4):
            hy.TPB = tpb
            y = torch.zeros(R, N, dtype=F32, device="cuda")
            hy.RowsGemm(pw)(x.data_ptr(), K, y.data_ptr(), N, R, hy.EPI_F32)
            outs.append((tpb, y))
    hy.TPB = 0
    hy.lib().frt_hy_set_rows_xp(1)
    for (ta, ya), (tb, yb) in zip(outs[:3], outs[3:]):
        assert ta == tb and torch.equal(ya, yb)


def _attn(R, kv_len, chunk, H=16, KV=4, D=256, slots=4096, seed=0, gated=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(R, H, D, device="cuda", generator=g).to(BF16)
    k = torch.randn(slots, KV, D, device="cuda", generator=g).to(BF16)
    v = torch.randn(slots, KV, D, device="cuda", generator=g).to(BF16)
    kl = torch.tensor([kv_len], dtype=I32, device="cuda")
    max_splits = slots // chunk
    o_part = torch.empty(max_splits * R * H * D, dtype=F32, device="cuda")
    ml = torch.empty(max_splits * R * H * 2, dtype=F32, device="cuda")

    qg = torch.randn(R, H * 2 * D, device="cuda", generator=g).to(BF16)   # [q | gate] per head

    def run():
        out = torch.empty(R, H, D, dtype=BF16, device="cuda")
        if gated:
            hy.call("frt_hy_attn_rows_gated", q.data_ptr(), k.data_ptr(), v.data_ptr(), kl.data_ptr(), out.data_ptr(),
                    o_part.data_ptr(), ml.data_ptr(), R, H, KV, D, chunk, max_splits, 0, D ** -0.5, qg.data_ptr(),
                    qg.stride(0), _s(), 0)
        else:
            hy.call("frt_hy_attn_rows", q.data_ptr(), k.data_ptr(), v.data_ptr(), kl.data_ptr(), out.data_ptr(),
                    o_part.data_ptr(), ml.data_ptr(), R, H, KV, D, chunk, max_splits, 0, D ** -0.5, _s(), 0)
        return out
    run.gate = lambda o: _gate(o, qg, R, H, D)
    return run


def _gate(o, qg, R, H, D):
    out = torch.empty_like(o)
    hy.call("frt_hy_attn_gate", o.data_ptr(), qg.data_ptr(), qg.stride(0), out.data_ptr(), R, H, D, _s(), 0)
    return out


@pytest.mark.parametrize("R", [1, 2, 4])
@pytest.mark.parametrize("kv_len", [3, 31, 32, 1000, 4000])
def test_attn_rows_decode_form(R, kv_len):
    run = _attn(R, kv_len, 32, seed=R * 31 + kv_len)
    hy.lib().frt_hy_set_attn_dec(0)
    ref = run()
    hy.lib().frt_hy_set_attn_dec(1)
    assert torch.equal(run(), ref)


@pytest.mark.parametrize("chunk", [32, 256])
@pytest.mark.parametrize("R", [1, 4, 16])
def test_attn_rows_gated(chunk, R):
    """The output gate in the combine (narrow merge; with 32-key splits the decode form and the wide merge) gives
    attn_rows then attn_gate."""
    run, rung = _attn(R, 3000, chunk, seed=R + chunk), _attn(R, 3000, chunk, seed=R + chunk, gated=True)
    assert torch.equal(rung(), run.gate(run()))


@pytest.mark.parametrize("kv_len", [5, 700, 3000])
def test_attn_rows_stages(kv_len):
    run = _attn(16, kv_len, 256, seed=kv_len)
    outs = []
    for ns in (2, 3, 4):
        hy.lib().frt_hy_set_attn_ns(ns)
        outs.append(run())
    hy.lib().frt_hy_set_attn_ns(4)
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])


def _select_index(scores, temp, top_k):
    """The official sampler: greedy at T == 0, else top-k of (scores - max) / T, one multinomial draw."""
    g = scores.argmax(-1)
    gs = scores.gather(-1, g.unsqueeze(-1))
    vals, idx = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1) if top_k else (scores, None)
    div = torch.where(temp > 0, temp, torch.ones_like(temp))
    p = torch.softmax((vals.float() - gs.float()) / div, -1)
    s = torch.multinomial(p, 1).squeeze(-1)
    sel = s if idx is None else idx.gather(-1, s.unsqueeze(-1)).squeeze(-1)
    return torch.where(temp == 0, g, sel)


def _guard_ref(scores, ids, temp, top_k, tokens, prev, repeat_slot, triggered, slot, cand):
    prefix = (tokens[:slot] == prev[:slot]).all() if slot else torch.ones((), dtype=torch.bool, device="cuda")
    active = (repeat_slot == slot) & prefix & (cand == prev[slot])
    blocked = active & (ids == prev[slot])
    rep = _select_index(scores.masked_fill(blocked, float("-inf")), temp, top_k).reshape(1)
    triggered.logical_or_(active)
    return torch.where(active, ids.index_select(0, rep).reshape(()), cand)


@pytest.mark.parametrize("K", [25, 31, 32])   # 32 (kMaxK): the guard's masked list reads the (k + 1)-th candidate
@pytest.mark.parametrize("N,trials", [(4096, 600), (8000, 200)])   # 16 / 32 elements per thread
def test_topk_sample_guard(N, trials, K):
    Hz = 5
    ids = torch.arange(1000, 1000 + N, dtype=I64, device="cuda")
    rng = torch.Generator().manual_seed(0)
    bad = active_n = 0
    for t in range(trials):
        scale = [0.5, 2.0, 8.0, 30.0][t % 4]
        scores = torch.randn(1, N, generator=rng) * scale
        if t % 3 == 0:            # exact ties among the top entries (incl. the k-th value, +-0)
            step = [0.25, 1.0, 4.0][t % 9 // 3]
            scores = (scores / step).round() * step
        scores = scores.cuda()
        temp = torch.tensor([0.05, 0.1, 0.3, 1.0, 0.0][t % 5], device="cuda")
        slot = 1 + t % (Hz - 1)
        tokens = torch.randint(1000, 1000 + N, (Hz,), generator=rng).cuda()
        prev = tokens.clone() if t % 10 < 7 else torch.randint(1000, 1000 + N, (Hz,), generator=rng).cuda()
        repeat_slot = torch.tensor(slot if t % 10 < 7 else (slot + 1) % Hz, dtype=I64, device="cuda")
        seed = 1000 + t
        if t % 2:                 # make the candidate repeat prev[slot]: the guard fires
            torch.manual_seed(seed)
            c = ids.index_select(0, _select_index(scores, temp, K).reshape(1)).reshape(())
            prev = prev.clone()
            prev[slot] = c
        tA, tB = tokens.clone(), tokens.clone()
        trA, trB = torch.zeros((), dtype=torch.bool, device="cuda"), torch.zeros((), dtype=torch.bool, device="cuda")
        torch.manual_seed(seed)
        cand = ids.index_select(0, _select_index(scores, temp, K).reshape(1)).reshape(())
        tA[slot] = _guard_ref(scores, ids, temp, K, tA, prev, repeat_slot, trA, slot, cand)
        gA = torch.rand(3, device="cuda")
        torch.manual_seed(seed)
        q = torch.empty(2, 1, K, dtype=F32, device="cuda")
        q[0].exponential_(1)
        q[1].exponential_(1)
        nid = torch.zeros(1, dtype=I32, device="cuda")
        hy.call("frt_hy_topk_sample_guard", scores.data_ptr(), N, K, temp.data_ptr(), q[0].data_ptr(), q[1].data_ptr(),
                ids.data_ptr(), tB.data_ptr(), prev.data_ptr(), repeat_slot.data_ptr(), trB.data_ptr(), slot,
                nid.data_ptr(), _s(), 0)
        gB = torch.rand(3, device="cuda")
        ok = (torch.equal(tA, tB) and bool(trA) == bool(trB) and int(nid) == int(tB[slot]) and torch.equal(gA, gB))
        bad += not ok
        active_n += int(bool(trA))
    assert bad == 0
    assert active_n > trials // 6


def test_route_guard():
    n_action, action0, think, done = 256, 5000, 7, 9000
    route_ids = torch.tensor([think] + list(range(action0, action0 + n_action)) + [done], dtype=I64, device="cuda")
    n_route = len(route_ids)
    action_ids = torch.arange(action0, action0 + n_action, dtype=I64, device="cuda")
    Hz = 5
    rng = torch.Generator().manual_seed(1)
    bad = active_n = 0
    for t in range(400):
        x = torch.randn(1, n_route + 6, generator=rng) * [0.5, 3.0, 20.0][t % 3]
        if t % 3 == 0:
            x = x.round()
        sc = x.cuda()
        prev = torch.randint(action0, action0 + n_action, (Hz,), generator=rng).cuda()
        repeat_slot = torch.tensor([0, 0, 1, 4][t % 4], dtype=I64, device="cuda")
        if t % 2:
            prev[0] = route_ids[int(sc[0, :n_route].argmax())]
        seed = 77 + t
        outs = []
        for fused in (False, True):
            route_tok = torch.full((), -5, dtype=I64, device="cuda")
            tokens = torch.full((Hz,), -7, dtype=I64, device="cuda")
            triggered = torch.ones((), dtype=torch.bool, device="cuda")
            torch.manual_seed(seed)
            if fused:
                q = torch.empty(1, n_action, dtype=F32, device="cuda")
                q.exponential_(1)
                hy.call("frt_hy_route_guard", sc.data_ptr(), n_route, route_ids.data_ptr(), n_action,
                        action_ids.data_ptr(), action0, prev.data_ptr(), repeat_slot.data_ptr(), triggered.data_ptr(),
                        route_tok.data_ptr(), tokens.data_ptr(), _s(), 0)
            else:
                s = sc[:, :n_route]
                tok = route_ids.index_select(0, s.argmax(-1).reshape(1)).reshape(())
                triggered.zero_()
                guarded = _guard_ref(s[:, 1:1 + n_action], action_ids, torch.zeros((), dtype=F32, device="cuda"), 0,
                                     tokens, prev, repeat_slot, triggered, 0, tok)
                is_action = (tok >= action0) & (tok < action0 + n_action)
                route_tok.copy_(torch.where(is_action, guarded, tok))
                tokens[0] = route_tok
            g = torch.rand(3, device="cuda")
            outs.append((int(route_tok), int(tokens[0]), bool(triggered), g.tolist()))
        bad += outs[0] != outs[1]
        active_n += int(outs[0][2])
    assert bad == 0
    assert active_n > 50
