"""DFlash 2 kernels added for the verify round:

- frt_hy_df_topk_v2 (warp-per-slice top-k, per-step score tables, walk) gives the drafts, int32 row ids and slice
  lists of frt_hy_df_topk, including logits with many exact ties;
- frt_hy_df_round_prep / _accept / _advance against the round's PyTorch bookkeeping (\\n forced after <|im_end|>,
  accepted prefix, kept rows, finish code, bonus token, counters), every finish code.
"""
import pytest
import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                                reason="needs an SM 12.0 GPU")

I32, I64, F32, BF16 = torch.int32, torch.int64, torch.float32, torch.bfloat16


def _s():
    return torch.cuda.current_stream().cuda_stream


@pytest.mark.parametrize("vmap", [False, True])
def test_df_topk_v2(vmap):
    rows, V, slices, rank, tok_vocab = 15, 16384, 128, 256, 40000
    g = torch.Generator(device="cuda").manual_seed(3 + vmap)
    pred = (torch.randn(tok_vocab, rank, device="cuda", generator=g) * 0.3).to(BF16)
    succ = (torch.randn(tok_vocab, rank, device="cuda", generator=g) * 0.3).to(BF16)
    hid = (torch.randn(rows, rank, device="cuda", generator=g)).to(BF16)
    vm = torch.sort(torch.randperm(tok_vocab, device="cuda", generator=g)[:V])[0].to(I32) if vmap else None
    anchor = torch.tensor([17], dtype=I64, device="cuda")
    pv, pi = torch.empty(rows * slices * 16, dtype=F32, device="cuda"), torch.empty(rows * slices * 16, dtype=I32, device="cuda")
    scratch = torch.zeros(16 * 16 * 16 + 16 * 16 + 16, dtype=F32, device="cuda")

    def run(v2, logits):
        drafts = torch.zeros(rows, dtype=I64, device="cuda")
        ids32 = torch.full((rows + 1,), -1, dtype=I32, device="cuda")
        args = (logits.data_ptr(), rows, V, slices, pv.data_ptr(), pi.data_ptr(), hid.data_ptr(), pred.data_ptr(),
                succ.data_ptr(), anchor.data_ptr(), drafts.data_ptr(), None, rank, 0.0,
                vm.data_ptr() if vm is not None else None, ids32.data_ptr())
        if v2:
            hy.call("frt_hy_df_topk_v2", *args, scratch.data_ptr(), _s(), 0)
        else:
            hy.call("frt_hy_df_topk", *args, _s(), 0)
        return drafts, pi.clone(), ids32
    for t in range(30):
        logits = torch.randn(rows, V, device="cuda", generator=g) * 4
        if t % 2:
            logits = logits.round() / (1 if t % 4 == 1 else 64)          # many exact ties
        a, b = run(False, logits), run(True, logits)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
        assert torch.equal(a[2], torch.cat([anchor, a[0]]).to(I32))
    assert int(scratch[-16:].abs().sum()) == 0                             # the walk counter is left zero


def _round_ref(drafts0, anchor, am, kv0, pos0, B, im_end, nl, done):
    drafts = drafts0.clone()
    prev_end = torch.cat([torch.zeros(1, dtype=torch.bool, device="cuda"), drafts[:-1] == im_end])
    drafts.copy_(torch.where(prev_end, torch.full_like(drafts, nl), drafts))
    ids = torch.cat([anchor, drafts]).to(I32)
    acc = torch.cumprod((drafts == am[: B - 1]).to(I64), 0)
    a = acc.sum()
    idx = torch.arange(B - 1, device="cuda", dtype=I64)
    big = torch.full_like(idx, 1 << 20)
    first_end = torch.where((drafts == im_end) & (acc > 0), idx, big).min()
    first_done = torch.where((drafts == done) & (acc > 0), idx, big).min()
    bonus = am.gather(0, a.view(1)).reshape(())
    kept = a + 1
    end_first = first_end < first_done
    kept = torch.where(end_first & (first_end < B - 2), first_end + 3,
                       torch.where(end_first & (first_end == B - 2), torch.full_like(kept, B), kept))
    kept = torch.where(~end_first & (first_done < big[0]), first_done + 1, kept)
    finish = torch.where(end_first & (first_end < B - 2), 1, torch.where(end_first, 2, torch.where(
        first_done < big[0], 3, torch.where(bonus == im_end, 4, torch.where(bonus == done, 3, 0)))))
    stat = torch.cat([torch.stack([kept, a, finish, bonus]), drafts])
    kv = kv0 + kept.to(I32)
    return ids, drafts, stat, kept.to(I32), bonus, kv0.to(I64), kv, pos0 + kept.to(I32), kv.to(I64)


def test_df_round_bookkeeping():
    B, im_end, nl, done = 16, 248046, 198, 252174
    alpha = torch.tensor([5, 7, 11, im_end, nl, done], device="cuda")
    g = torch.Generator(device="cuda").manual_seed(0)
    finishes = torch.zeros(5, dtype=I64)
    for t in range(2000):
        w = torch.tensor([1., 1., 1., .15, .15, .1] if t % 4 else [1., 1., 1., 0., 0., 0.], device="cuda")
        drafts0 = alpha[torch.multinomial(w, B - 1, replacement=True, generator=g)]
        if t % 7 == 0:
            drafts0[B - 2] = im_end
        pe = torch.cat([torch.zeros(1, dtype=torch.bool, device="cuda"), drafts0[:-1] == im_end])
        fixed = torch.where(pe, torch.full_like(drafts0, nl), drafts0)
        bonus = alpha[torch.randint(0, len(alpha), (1,), generator=g, device="cuda")]
        if t % 5 == 0:
            bonus[0] = im_end
        am = torch.cat([fixed, bonus])
        k = int(torch.randint(0, 2 * B, (1,), generator=g, device="cuda"))
        if k < B - 1:
            am[k] = 999
        anchor = alpha[t % len(alpha)].view(1).clone()
        kv0 = torch.tensor([1000 + t], dtype=I32, device="cuda")
        pos0 = torch.tensor([2000 + t], dtype=I32, device="cuda")
        r = _round_ref(drafts0, anchor, am, kv0, pos0, B, im_end, nl, done)
        drafts, ids = drafts0.clone(), torch.zeros(B, dtype=I32, device="cuda")
        n_commit, stat = torch.zeros(1, dtype=I32, device="cuda"), torch.zeros(4 + B - 1, dtype=I64, device="cuda")
        anc, old_len = anchor.clone(), torch.zeros(1, dtype=I64, device="cuda")
        kv, pos, anchor_pos = kv0.clone(), pos0.clone(), torch.zeros(1, dtype=I64, device="cuda")
        hy.call("frt_hy_df_round_prep", drafts.data_ptr(), anc.data_ptr(), ids.data_ptr(), B - 1, im_end, nl, _s(), 0)
        hy.call("frt_hy_df_round_accept", am.data_ptr(), drafts.data_ptr(), B, im_end, done, n_commit.data_ptr(),
                stat.data_ptr(), anc.data_ptr(), kv.data_ptr(), old_len.data_ptr(), _s(), 0)
        hy.call("frt_hy_df_round_advance", kv.data_ptr(), pos.data_ptr(), n_commit.data_ptr(), anchor_pos.data_ptr(),
                _s(), 0)
        got = (ids, drafts, stat, n_commit[0], anc[0], old_len[0], kv[0], pos[0], anchor_pos[0])
        assert all(torch.equal(x.reshape(-1), y.reshape(-1)) for x, y in zip(got, r))
        finishes[int(r[2][2])] += 1
    assert bool((finishes > 50).all()), finishes.tolist()
