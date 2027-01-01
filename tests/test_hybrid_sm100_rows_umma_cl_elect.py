"""The cluster kernel's other way of issuing (csrc/hybrid_sm100/rows_umma_cl_elect.cu, frt_hy_rows_umma_cl_elect) against the
kernel itself: the same bits for every format, epilogue and row count, alone and 200 times in a chain of dependent launches."""
import contextlib

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

from test_hybrid_sm100_rows_umma import _case, _mx8_case, hy  # noqa: E402,F401
import test_hybrid_sm100_rows_umma_cl as C  # noqa: E402

BF16, F32 = torch.bfloat16, torch.float32
ENTRIES = "frt_hy_rows_umma_cl", "frt_hy_rows_umma_cl_elect"


@contextlib.contextmanager
def entry(hy, name):
    """hybrid_sm100.rows_umma_cl on the entry `name`."""
    import ctypes
    lib = hy.lib()
    old = lib.frt_hy_rows_umma_cl
    new = ctypes.CDLL(lib._name)[name]             # (a function object of its own: neither is the switch's)
    new.argtypes, new.restype = [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int
    lib.frt_hy_rows_umma_cl = new
    try:
        yield
    finally:
        lib.frt_hy_rows_umma_cl = old


def _both(hy, f):
    out = []
    for name in ENTRIES:
        with entry(hy, name):
            out.append(f())
    return out


@pytest.mark.parametrize("fmt,N,K", [("fp4", 24576, 4096), ("fp4", 4096, 12288), ("fp4", 12288, 4096), ("fp4", 4096, 4096),
                                     ("mx8", 12352, 4096), ("mx8", 4096, 4096), ("bf16", 24576, 4096), ("bf16", 4096, 12288),
                                     ("bf16", 12352, 4096), ("bf16", 4096, 4096)])
@pytest.mark.parametrize("R", [1, 3, 4, 8, 9, 12, 16])
def test_same_bits(hy, fmt, N, K, R):
    gen = torch.Generator(device="cuda").manual_seed(N + K + R)
    if fmt == "fp4":
        pw, q, _, _ = _case(hy, N, K, R, gen, row_scale=True)
    elif fmt == "mx8":
        pw, _, _, _ = _mx8_case(hy, N, K, R, gen, True)
        q = hy._mx8_scratch(K, torch.device("cuda", 0))
    else:
        pw, _, _ = C._bf16_weight(hy, N, K, gen, True)
        q = (torch.randn(R, K, device="cuda", generator=gen) * 2).to(BF16)
    h0 = (torch.randn(R, N, device="cuda", generator=gen) * 3).to(BF16)
    for epi, start in ((hy.EPI_F32, None), (hy.EPI_BF16, None), (hy.EPI_ADD, h0)):
        a, b = _both(hy, lambda: C._run(hy, pw, q, R, epi, N, h0=start))
        assert a.any() and torch.equal(a, b)


@pytest.mark.parametrize("R", [1, 3, 8, 12, 16])
def test_same_operand_for_down(hy, R):
    """The epilogues that write the next product's operand: NVFP4 and BF16."""
    N, K, gen = 24576, 4096, torch.Generator(device="cuda").manual_seed(R)
    I, s = N // 2, torch.cuda.current_stream()
    pw, q, _, _ = _case(hy, N, K, R, gen, segs=[(I, 0.0021), (N, 0.0013)])
    pqs, gs = (torch.rand(I, device="cuda", generator=gen) + 0.5).to(BF16), torch.tensor([0.01], dtype=F32, device="cuda")

    def fp4():
        o = C._Operand(I)
        C._s100().rows_umma_cl(pw, q, None, R, 0, s, swiglu=(pqs, gs, o))
        torch.cuda.synchronize()
        return torch.cat([t.view(torch.uint8) for t in o.bits()])
    bw, _, _ = C._bf16_weight(hy, N, K, gen)
    x = torch.randn(R, K, device="cuda", generator=gen).to(BF16)

    def bf16():
        o = torch.zeros(R, I, dtype=BF16, device="cuda")
        C._s100().rows_umma_cl(bw, x, None, R, 0, s, swiglu=(pqs, None, o))
        torch.cuda.synchronize()
        return o
    for f in (fp4, bf16):
        a, b = _both(hy, f)
        assert a.any() and torch.equal(a, b)


@pytest.mark.parametrize("R", [1, 4, 16])
def test_chain_repeats(hy, R):
    """The MLP chain in a CUDA graph on the elected form, 200 replays against the kernel's own result."""
    h, h0, run = C._mlp_chain(hy, R, torch.Generator(device="cuda").manual_seed(R))
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with entry(hy, ENTRIES[0]):
            run(s)
        s.synchronize()
        ref = h.clone()
        assert torch.isfinite(ref).all() and not torch.equal(ref, h0)
        g = torch.cuda.CUDAGraph()
        with entry(hy, ENTRIES[1]), torch.cuda.graph(g, stream=s):
            run(s)
        bad = torch.zeros((), dtype=torch.int64, device="cuda")
        for _ in range(200):
            h.copy_(h0)
            g.replay()
            bad += (h != ref).any()
        s.synchronize()
    assert bad.item() == 0
