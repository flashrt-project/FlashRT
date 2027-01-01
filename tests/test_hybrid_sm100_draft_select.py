"""DFlash 2's candidate selection of the SM 10.0 build (csrc/hybrid_sm100/draft_select.cu, frt_hy_df_topk_v3) against
frt_hy_df_topk: the same drafts, int32 row ids, slice lists and candidate values, including logits with many exact ties."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

BF16, F32, I32, I64 = torch.bfloat16, torch.float32, torch.int32, torch.int64


@pytest.fixture(scope="module")
def hy():
    from flash_rt.hardware.blackwell import hybrid_sm100
    return hybrid_sm100.bind()


@pytest.mark.parametrize("V", [16384, 15000, 32768])
@pytest.mark.parametrize("vmap", [False, True])
def test_df_topk_v3(hy, vmap, V):
    rows, slices, rank, tok_vocab = 15, 128, 256, 40000
    g = torch.Generator(device="cuda").manual_seed(3 + vmap + V)
    pred = (torch.randn(tok_vocab, rank, device="cuda", generator=g) * 0.3).to(BF16)
    succ = (torch.randn(tok_vocab, rank, device="cuda", generator=g) * 0.3).to(BF16)
    hid = (torch.randn(rows, rank, device="cuda", generator=g)).to(BF16)
    vm = torch.sort(torch.randperm(tok_vocab, device="cuda", generator=g)[:V])[0].to(I32) if vmap else None
    scratch = torch.zeros(16 * 16 * 16 + 16 * 16 + 16, dtype=I32, device="cuda")   # frt_hy_df_topk_v2's
    s = torch.cuda.current_stream().cuda_stream

    def run(new, logits, anchor, softcap):
        n = rows * slices * 16
        pv, pi = torch.empty(n, dtype=F32, device="cuda"), torch.empty(n, dtype=I32, device="cuda")
        drafts, tv = torch.zeros(rows, dtype=I64, device="cuda"), torch.zeros(rows * 16, dtype=F32, device="cuda")
        ids32 = torch.full((rows + 1,), -1, dtype=I32, device="cuda")
        args = (logits.data_ptr(), rows, V, slices, pv.data_ptr(), pi.data_ptr(), hid.data_ptr(), pred.data_ptr(),
                succ.data_ptr(), anchor.data_ptr(), drafts.data_ptr(), tv.data_ptr(), rank, softcap,
                vm.data_ptr() if vm is not None else None, ids32.data_ptr())
        if new:
            hy.call("frt_hy_df_topk_v3", *args, scratch.data_ptr(), s, 1)
        else:
            hy.call("frt_hy_df_topk", *args, s, 1)
        torch.cuda.synchronize()
        return drafts, ids32, tv, pi

    moved = set()
    for t in range(40):
        logits = torch.randn(rows, V, device="cuda", generator=g) * 4
        if t % 2:
            logits = logits.round() / (1 if t % 4 == 1 else 64)          # many exact ties
        anchor = torch.tensor([17 + 31 * t], dtype=I64, device="cuda")
        cap = 0.0 if t % 3 else 8.0
        a, b = run(False, logits, anchor, cap), run(True, logits, anchor, cap)
        for x, y in zip(a, b):
            assert torch.equal(x, y), t
        moved.update(a[0].tolist())
    assert len(moved) > 100
    assert int(scratch[-16:].abs().sum()) == 0                             # the counter is left zero
