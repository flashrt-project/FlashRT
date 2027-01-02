"""A session's rows in a shared pass have the bits of its own pass, whatever kernels the options choose by the number of
rows: a decoder of four layers over random BF16 weights (the unquantized release's shapes, no checkpoint), sessions of
one row (an action slot) and of three (a turn's tail) alone and two to four of them in one pass, launched with their
state kernels side by side, one after another, and from a CUDA graph.

What it is there for: an option that holds up to some number of rows (LinearOptions.rows_swiglu, rows_silu, the cluster
kernel's least number of rows) can put a session's three rows on one kernel and the six to twelve of a shared pass on
another, whose FP32 sums run in another order."""
import dataclasses
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")

from test_hybrid_bf16_decoder import _weights, target  # noqa: E402,F401

STATE = ("conv_state", "rec_state", "k_cache", "v_cache", "kv_len", "pos")
S_MAX = 4


@pytest.fixture(scope="module")
def weights(target):  # noqa: F811
    return {p: _weights(target[0], ab_packed=p) for p in (False, True)}


def _start(dec):
    """Four sessions after 40 rows of their own; (their buffers, what each held)."""
    gen = torch.Generator(device="cuda").manual_seed(8)
    out = []
    for _ in range(S_MAX):
        dec.reset()
        dec.h[:40] = torch.randn(40, dec.g.hidden, device="cuda", generator=gen).to(torch.bfloat16)
        dec.run(dec.rows(40, 0))
        dec.kv_len.add_(40)
        dec.pos.add_(40)
        out.append({k: getattr(dec, k).clone() for k in STATE})
    torch.cuda.synchronize()
    return [SimpleNamespace(**{k: v.clone() for k, v in s.items()}) for s in out], out


def _back(ss, start):
    for s, c in zip(ss, start):
        for k, v in c.items():
            getattr(s, k).copy_(v)


def _left(dec, ss, n):
    """Per session: its rows of h and its state."""
    return [[dec.h[i * n:(i + 1) * n].clone()] + [getattr(s, k).clone() for k in STATE[:4]] for i, s in enumerate(ss)]


def _differ(a, b):
    return [(i, name, int((x != y).sum())) for i, (p, q) in enumerate(zip(a, b))
            for name, x, y in zip(("h",) + STATE[:4], p, q) if not torch.equal(x, y)]


@pytest.mark.parametrize("cluster,min_rows,swiglu,silu,packed", [
    (4, 1, 4, 0, True),        # the all-rows line: the cluster kernel at every row count, the activation inside up to 4
    (4, 1, 0, 0, True), (4, 1, 16, 0, False), (4, 1, 0, 4, False),
    (4, 13, 4, 0, True),       # the cluster kernel for a verification round only
    (0, 1, 4, 0, True), (0, 1, 0, 4, False)])
def test_shared_pass_is_each_sessions_own(target, weights, monkeypatch, cluster, min_rows, swiglu, silu, packed):  # noqa: F811
    hy, make = target
    from flash_rt.hardware.blackwell import hybrid_sm100 as s100
    monkeypatch.setattr(s100, "UMMA_CLUSTER", cluster)
    monkeypatch.setattr(s100, "UMMA_CLUSTER_MIN_ROWS", min_rows)
    dec = make(weights[packed])
    dec = make(weights[packed], bound_parallel=True, linear=dataclasses.replace(dec.opt.linear, rows_swiglu=swiglu, rows_silu=silu))
    ss, start = _start(dec)
    gen = torch.Generator(device="cuda").manual_seed(9)
    live = {k: getattr(dec, k) for k in STATE}
    st = torch.cuda.Stream()
    bad = []
    for n in (1, 3):
        x = torch.randn(S_MAX * n, dec.g.hidden, device="cuda", generator=gen).to(torch.bfloat16)
        own = []
        for i, s in enumerate(ss):
            for k in STATE:
                setattr(dec, k, getattr(s, k))
            dec.h[:n].copy_(x[i * n:(i + 1) * n])
            dec.run(dec.rows(n, hy.COMMIT))
            own.append(_left(dec, [s], n)[0])
        for k, v in live.items():
            setattr(dec, k, v)
        assert all(bool(torch.isfinite(t).all()) for p in own for t in p)
        for S in (2, 3, 4):
            def body():
                dec.h[:S * n].copy_(x[:S * n])
                dec.run(dec.rows(S * n, hy.COMMIT, bound=ss[:S], run=n))
            for how in ("side by side", "one after another", "graph"):
                _back(ss, start)
                torch.cuda.synchronize()
                if how == "one after another":
                    with dec.serial_runs():
                        body()
                elif how == "graph":
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.stream(st):
                        with torch.cuda.graph(g, stream=st):
                            body()
                    torch.cuda.synchronize()
                    _back(ss, start)
                    g.replay()
                else:
                    body()
                torch.cuda.synchronize()
                bad += [(S * n, how) + d for d in _differ(own[:S], _left(dec, ss[:S], n))]
        _back(ss, start)
    assert not bad, f"(rows of the pass, how, session, what, values that differ): {bad[:6]} and {max(0, len(bad) - 6)} more"
