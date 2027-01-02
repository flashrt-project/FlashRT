"""The algorithm table of frt_hy_lt_gemm (csrc/hybrid_sm120/lt_gemm.cu): a named algorithm runs, for the shapes and rows
its line covers; an entry the library does not take is reported and leaves the product as it was without a table."""
import os
import re
import subprocess
import sys

import pytest
import torch

from test_hybrid_rows_long import CAP, _bind, _gen

BF16 = torch.bfloat16
pytestmark = pytest.mark.skipif(CAP not in ((10, 0), (11, 0), (12, 0)), reason="needs an SM 10.0, 11.0 or 12.0 GPU")
M, N, K = 1069, 4096, 2048


@pytest.fixture(scope="module")
def hy():
    m = _bind()
    if m is None:
        pytest.skip("the hybrid library of this card is not built")
    yield m
    m.set_lt_table(None)


@pytest.fixture(scope="module")
def data():
    g = _gen(1)
    w = (torch.randn(N, K, device="cuda", generator=g) * K ** -0.5).to(BF16)
    x = torch.randn(2 * M, K, device="cuda", generator=g).to(BF16)
    return w, x, (x.double() @ w.double().t())


def _args(hy, data, m=M, acc=0, split_k=0):
    w, x, _ = data
    a = hy.LtGemmArgs()
    a.format, a.w, a.x, a.ldx = hy.BF16, w.data_ptr(), x.data_ptr(), K
    a._alpha = torch.ones(4, device="cuda")
    a._y = torch.zeros(m, N, dtype=BF16, device="cuda")
    a.alpha, a.M, a.N, a.K, a.y, a.ldy = a._alpha.data_ptr(), m, N, K, a._y.data_ptr(), N
    a.accumulate, a.split_k = acc, split_k
    return a


def _run(hy, data, **kw):
    a = _args(hy, data, **kw)
    hy._lt(a, torch.cuda.current_stream())
    torch.cuda.synchronize()
    return a._y


def _table(tmp_path, *lines):
    p = tmp_path / "table.txt"
    p.write_text("# a comment\n\n" + "\n".join(lines) + "\n")
    return p


def test_each_candidate_runs_by_its_descriptor(hy, data, tmp_path):
    hy.set_lt_table(None)
    ref = _run(hy, data)
    assert hy.lt_table_use() == (0, 0)
    ver, cands = hy.lt_candidates(_args(hy, data))
    assert len(cands) > 1 and len({w for w, _ in cands}) == len(cands)
    assert all(set(a) == set(hy.LT_ATTRS) for _, a in cands)
    err = lambda y, m=M: float((y.double() - data[2][:m]).abs().max())
    for i, (words, at) in enumerate(cands[:6]):
        line = hy.lt_table_line(hy.BF16, N, K, 0, 1000, 1100, ver, words, f"tile={at['tile']}")
        assert hy.set_lt_table(_table(tmp_path, line)) == 1
        y = _run(hy, data)
        assert hy.lt_table_use() == (1, 0)
        assert err(y) <= 1.5 * err(ref)          # (another algorithm may round otherwise, not worse)
        assert torch.equal(y, _run(hy, data))
        if i == 0:                               # the heuristic's first one: the product as it was
            assert torch.equal(y, ref)
        # other rows, another output kind: not this line's
        for kw in (dict(m=999), dict(m=1101), dict(acc=1)):
            before = hy.lt_table_use()
            _run(hy, data, **kw)
            assert hy.lt_table_use() == before
    hy.set_lt_table(None)
    assert torch.equal(_run(hy, data), ref) and hy.lt_table_use() == (0, 0)


def test_the_first_line_that_covers_a_call(hy, data, tmp_path):
    ver, cands = hy.lt_candidates(_args(hy, data))
    want = []
    for w, _ in cands[:2]:
        hy.set_lt_table(_table(tmp_path, hy.lt_table_line(hy.BF16, N, K, 0, 1, 4000, ver, w)))
        want.append([_run(hy, data, m=m) for m in (M, 2 * M)])
    hy.set_lt_table(_table(tmp_path, hy.lt_table_line(hy.BF16, N, K, 0, 1000, 1100, ver, cands[1][0]),
                           hy.lt_table_line(hy.BF16, N, K, 0, 1, 4000, ver, cands[0][0])))
    assert torch.equal(_run(hy, data), want[1][0]) and torch.equal(_run(hy, data, m=2 * M), want[0][1])
    assert hy.lt_table_use() == (2, 0)


def test_an_entry_the_library_does_not_take(hy, data, tmp_path, capfd):
    """Another library version; a descriptor that is none; one accumulator asked of a split-K algorithm: the call runs
    as without a table, with one line on stderr per entry."""
    hy.set_lt_table(None)
    ref = _run(hy, data)
    ver, cands = hy.lt_candidates(_args(hy, data))
    words = cands[1][0]
    broken = (0x7FFFFFFF7FFFFFFF,) * 8
    for v, w, why in ((ver + 1, words, "recorded with cuBLASLt"), (ver, broken, "does not take it")):
        assert hy.set_lt_table(_table(tmp_path, hy.lt_table_line(hy.BF16, N, K, 0, 1, 4000, v, w))) == 1
        capfd.readouterr()
        y = _run(hy, data)
        _run(hy, data, m=2 * M)
        out = capfd.readouterr().err
        assert out.count("frt_hy_lt_gemm: the algorithm table's entry") == 1 and why in out and f"N {N} K {K}" in out
        assert hy.lt_table_use() == (0, 2)
        assert torch.equal(y, ref)
    hy.set_lt_table(None)


def test_malformed_files(hy, tmp_path):
    good = hy.lt_table_line(hy.BF16, N, K, 0, 1, 4000, 1, (1,) * 8)
    for bad in (good.replace("algo", "algos"), good.rsplit(" ", 1)[0], good.replace(" 4000 ", " 0 "), "x"):
        with pytest.raises(ValueError, match="line 4"):
            hy.set_lt_table(_table(tmp_path, good, bad))
    with pytest.raises(ValueError, match="no algorithm table entries"):
        hy.set_lt_table(_table(tmp_path))
    with pytest.raises(FileNotFoundError):
        hy.set_lt_table(tmp_path / "missing.txt")
    assert hy.set_lt_table(None) == 0


def test_named_by_the_environment(hy, data, tmp_path):
    """FRT_HY_LT_TABLE is read when the library is bound; a file that is not there stops the program."""
    ver, cands = hy.lt_candidates(_args(hy, data))
    p = _table(tmp_path, hy.lt_table_line(hy.BF16, N, K, 0, 1, 4000, ver, cands[1][0]))
    prog = ("import test_hybrid_lt_table as t, test_hybrid_rows_long as r; hy = r._bind(); d = t.data.__wrapped__(); "
            "t._run(hy, d); print('USE', hy.lt_table_use())")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(__file__)] + sys.path))
    run = lambda f: subprocess.run([sys.executable, "-c", prog], env=dict(env, FRT_HY_LT_TABLE=str(f)),
                                   capture_output=True, text=True)
    r = run(p)
    assert re.search(r"USE \(1, 0\)", r.stdout), r.stderr[-800:]
    r = run(tmp_path / "missing.txt")
    assert r.returncode and "FileNotFoundError" in r.stderr
