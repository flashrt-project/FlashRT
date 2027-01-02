"""The clustered tcgen05 rows GEMM (csrc/hybrid_sm100/rows_umma_cl.cu) as the first launch after a join of streams: in a
shared pass the sessions' state kernels run side by side, one session's on the pass's own stream and the others' on side
streams, and the projection that reads all their rows is launched, as a dependent launch, right after the pass's stream has
waited for them. Every weight form, launched eagerly and from a CUDA graph, against the same call with the device idle
before it: the same bits, a few hundred times. The writers start late and the operand holds other rows before every
pass, so a launch that reads early gives other bits; the last test takes the joins away and sees that it does.
No checkpoint needed."""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

from test_hybrid_sm100_rows_umma import _case, _mx8_case, hy  # noqa: E402,F401
from test_hybrid_sm100_rows_umma_cl import _bf16_weight, _s100  # noqa: E402

BF16, F32 = torch.bfloat16, torch.float32
REPEATS = int(os.environ.get("FRT_TEST_JOIN_REPEATS", "200"))
SHAPES = {"bf16": [(12352, 4096), (4096, 4096)], "mx8": [(12352, 4096), (4096, 4096)], "fp4": [(12288, 4096), (4096, 4096)]}


class _Operand:
    """R rows of a weight form's operand as 2-D blocks of BF16-sized words, (rows, leading dimension, words per row) -- what
    frt_hy_copy_rows copies -- with the words of operand row r: part(r0, r1) lists the blocks that hold rows r0 .. r1 - 1."""

    def __init__(self, hy, fmt, N, K, R, seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.fmt, self.K, self.R = fmt, K, R
        if fmt == "bf16":
            self.pw, _, _ = _bf16_weight(hy, N, K, gen)
            self.q = (torch.randn(R, K, device="cuda", generator=gen) * 2).to(BF16)
            self.bufs = [self.q]
        elif fmt == "fp4":
            self.pw, self.q, _, _ = _case(hy, N, K, R, gen)
            self.bufs = [self.q.xq, self.q.xsf, self.q.xgs]
        else:
            self.pw, _, _, _ = _mx8_case(hy, N, K, R, gen, True)
            self.q = hy._mx8_scratch(K, torch.device("cuda", 0))
            self.bufs = [self.q.xq, self.q.xsf]
        torch.cuda.synchronize()
        self.good = [b.clone() for b in self.bufs]
        # other rows: the operand before the writers have run (codes, scales and globals, each a little off)
        if fmt == "bf16":
            self.stale = [self.good[0].flip(1)]
        else:
            self.stale = [self.good[0] ^ (0x11 if fmt == "fp4" else 1), self.good[1] ^ 1] + [b * 1.5 for b in self.good[2:]]
        torch.cuda.synchronize()   # (made on the default stream, which the test's own streams do not wait for)

    def part(self, r0, r1):
        K, n = self.K, r1 - r0
        if self.fmt == "bf16":
            return [(0, r0 * K, n, K, K)]
        if self.fmt == "fp4":
            return [(0, r0 * (K // 4), n, K // 4, K // 4), (1, r0 * (K // 32), n, K // 32, K // 32)]
        return [(0, r0 * (K // 2), n, K // 2, K // 2), (1, r0 * 8, K // 128, 256, 8 * n)]

    def restore(self, src):
        for b, c in zip(self.bufs, src):
            b.copy_(c)

    def write(self, hy, r0, r1, stream):
        """Rows r0 .. r1 - 1 by kernels of `stream` (the current one), dependent launches as the state kernels are."""
        if self.fmt == "fp4":
            self.bufs[2][r0:r1].copy_(self.good[2][r0:r1])
        for i, at, rows, ld, words in self.part(r0, r1):
            hy.call("frt_hy_copy_rows", self.good[i].data_ptr() + 2 * at, ld, self.bufs[i].data_ptr() + 2 * at, ld, rows,
                    words, stream.cuda_stream, 1)


SESSIONS = {1: 1, 2: 2, 3: 3, 4: 4, 6: 2, 9: 3, 12: 4}   # rows of a shared pass: one or three a session


def _runs(R):
    """The operand rows of each session of an R-row pass, run 0 on the pass's own stream."""
    n = SESSIONS[R]
    return [(i * R // n, (i + 1) * R // n) for i in range(n)]


class _Delay:
    """Work that keeps a stream busy for about a millisecond or more, in front of its writer."""

    def __init__(self):
        self.a, self.b = (torch.randn(1536, 1536, device="cuda") for _ in range(2))
        self.out = {}

    def __call__(self, i, n):
        out = self.out.setdefault(i, torch.zeros_like(self.a))
        for _ in range(n):
            torch.matmul(self.a, self.b, out=out)


@pytest.fixture(scope="module")
def streams(hy):  # noqa: F811
    return torch.cuda.Stream(), [torch.cuda.Stream() for _ in range(3)]


def _pass(hy, op, y, R, epi, main, side, delay, runs, join=True, busy=2):
    """What a shared pass does: fork, every session's rows written (run 0 on the pass's stream), join, the product."""
    for i, (r0, r1) in enumerate(runs[1:]):
        st = side[i]
        st.wait_stream(main)
        with torch.cuda.stream(st):
            delay(i + 1, busy)
            op.write(hy, r0, r1, st)
    if len(runs) == 1:                        # one row: its writer on a side stream, something else on the pass's
        st = side[0]
        st.wait_stream(main)
        with torch.cuda.stream(st):
            delay(1, busy)
            op.write(hy, *runs[0], st)
    else:
        op.write(hy, *runs[0], main)
    if join:
        for st in side[:max(1, len(runs) - 1)]:
            main.wait_stream(st)
    _s100().rows_umma_cl(op.pw, op.q, y, R, epi, main)


@pytest.mark.parametrize("fmt,N,K", [(f, N, K) for f, v in SHAPES.items() for N, K in v])
@pytest.mark.parametrize("R", list(SESSIONS))
def test_first_launch_after_a_join(hy, streams, fmt, N, K, R):  # noqa: F811
    main, side = streams
    op, delay = _Operand(hy, fmt, N, K, R, N + K + R), _Delay()
    runs = _runs(R)
    gen = torch.Generator(device="cuda").manual_seed(R)
    y0 = (torch.randn(R, N, device="cuda", generator=gen) * 3).to(BF16)
    y = y0.clone()
    torch.cuda.synchronize()       # (as above: what the default stream made, before another stream reads it)
    with torch.cuda.stream(main):
        op.restore(op.good)
        torch.cuda.synchronize()
        _s100().rows_umma_cl(op.pw, op.q, y, R, hy.EPI_ADD, main, pdl=0)
        torch.cuda.synchronize()
        ref = y.clone()
        assert torch.isfinite(ref).all() and not torch.equal(ref, y0)
        op.restore(op.stale)
        y.copy_(y0)
        torch.cuda.synchronize()
        _s100().rows_umma_cl(op.pw, op.q, y, R, hy.EPI_ADD, main, pdl=0)
        torch.cuda.synchronize()
        assert not torch.equal(ref, y), "the rows before the writers ran give the same product: the test sees nothing"
        _pass(hy, op, y, R, hy.EPI_ADD, main, side, delay, runs)     # (what a kernel keeps per stream, before the capture)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=main):
            _pass(hy, op, y, R, hy.EPI_ADD, main, side, delay, runs)
        torch.cuda.synchronize()
        bad = torch.zeros(2, dtype=torch.int64, device="cuda")
        for i in range(REPEATS):
            for k in range(2):                # kernel by kernel, and from the graph
                op.restore(op.stale)
                y.copy_(y0)
                if k:
                    g.replay()
                else:
                    _pass(hy, op, y, R, hy.EPI_ADD, main, side, delay, runs, busy=i % 3)
                bad[k] += (y != ref).any()
        torch.cuda.synchronize()
    assert bad.tolist() == [0, 0], f"passes that differ, launched and from the graph, of {REPEATS} each: {bad.tolist()}"


@pytest.mark.parametrize("fmt", list(SHAPES))
def test_without_the_join_the_bits_differ(hy, streams, fmt):  # noqa: F811
    """What the test above would see if the product did not wait for the side streams."""
    main, side = streams
    N, K = SHAPES[fmt][0]
    R = 6
    op, delay = _Operand(hy, fmt, N, K, R, 5), _Delay()
    y = torch.zeros(R, N, dtype=BF16, device="cuda")
    torch.cuda.synchronize()
    seen = 0
    with torch.cuda.stream(main):
        op.restore(op.good)
        torch.cuda.synchronize()
        _s100().rows_umma_cl(op.pw, op.q, y, R, hy.EPI_BF16, main, pdl=0)
        torch.cuda.synchronize()
        ref = y.clone()
        for _ in range(5):
            op.restore(op.stale)
            torch.cuda.synchronize()
            _pass(hy, op, y, R, hy.EPI_BF16, main, side, delay, _runs(R), join=False, busy=20)
            torch.cuda.synchronize()
            seen += not torch.equal(y, ref)
    assert seen == 5
