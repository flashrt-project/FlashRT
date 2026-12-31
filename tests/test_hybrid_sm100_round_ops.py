"""The verify round's bookkeeping kernels of the SM 10.0 build (csrc/hybrid_sm100/round_ops.cu): a draft block's first rows
against the kernels it replaces, bit for bit; the round's result on the host in the order a polling host relies on."""
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

BF16, I32, I64 = torch.bfloat16, torch.int32, torch.int64


@pytest.fixture(scope="module")
def hy():
    from flash_rt.hardware.blackwell import hybrid_sm100
    return hybrid_sm100.bind()


@pytest.mark.parametrize("H", [1024, 4096, 5120])
def test_block_begin_equals_the_launches_it_replaces(hy, H):
    g = torch.Generator(device="cuda").manual_seed(H)
    V, B, eps = 5000, 16, 1e-6
    rn = lambda *s: torch.randn(*s, device="cuda", generator=g).to(BF16)
    table = rn(V, H)
    host = table.cpu().pin_memory()                      # the embedding table may be host-mapped
    ids = torch.arange(0, V, 7, device="cuda")
    emap = torch.full((V,), -1, dtype=I32, device="cuda")
    emap[ids] = torch.arange(len(ids), dtype=I32, device="cuda")
    cache = table[ids].contiguous()
    w, mask = rn(H) * 0.3 + 1, rn(1, H)
    s = torch.cuda.current_stream().cuda_stream
    hb_mask = torch.empty_like(mask)
    hy.call("frt_hy_rmsnorm_strided", mask.data_ptr(), H, w.data_ptr(), hb_mask.data_ptr(), H, 1, H, eps, 0.0, s, 1)
    for tok, pos in ((0, 5), (7, 16000), (3333, 1), (4999, 262143)):
        anchor, apos = (torch.tensor([v], dtype=I64, device="cuda") for v in (tok, pos))
        x = torch.cat([table[tok:tok + 1], mask.expand(B - 1, H)]).contiguous()
        hb = torch.empty_like(x)
        hy.call("frt_hy_rmsnorm_strided", x.data_ptr(), H, w.data_ptr(), hb.data_ptr(), H, B, H, eps, 0.0, s, 1)
        for tb, mp, ch in ((table, emap, cache), (host, emap, cache), (host, None, None)):
            x1, hb1, p32 = torch.zeros_like(x), torch.zeros_like(hb), torch.zeros(1, dtype=I32, device="cuda")
            hy.call("frt_hy_df_block_begin", anchor.data_ptr(), apos.data_ptr(), mp.data_ptr() if mp is not None else None,
                    ch.data_ptr() if ch is not None else None, tb.data_ptr(), mask.data_ptr(), hb_mask.data_ptr(),
                    w.data_ptr(), eps, x1.data_ptr(), hb1.data_ptr(), p32.data_ptr(), B, H, s, 1)
            torch.cuda.synchronize()
            assert torch.equal(x, x1) and torch.equal(hb, hb1) and int(p32) == pos


def test_put_host_seq_orders_words_before_the_count(hy):
    n = 20
    src = torch.zeros(n, dtype=I64, device="cuda")
    seq = torch.zeros(1, dtype=I64, device="cuda")
    host = torch.zeros(n + 1, dtype=I64, pin_memory=True)
    view = host.numpy()
    s = torch.cuda.current_stream().cuda_stream
    for k in range(1, 501):
        src.fill_(k * 1000 + 7)
        hy.call("frt_hy_put_host_seq", src.data_ptr(), host.data_ptr(), n, seq.data_ptr(), s, 1)
        t0 = time.perf_counter()
        while int(view[n]) != k:
            assert time.perf_counter() - t0 < 5
        assert (view[:n] == k * 1000 + 7).all(), k
    torch.cuda.synchronize()
    assert int(seq) == 500
