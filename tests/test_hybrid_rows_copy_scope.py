"""rows_copy_scope (CPU): whether a rows call streams a weight's rows_copy image (the NVFP4 action images on Thor).
A scope's setting is its own thread's: scopes in other threads, entered or left meanwhile, neither see nor undo it;
it nests and returns after the block, also on an exception; outside every scope the process default holds
(set_rows_copy)."""
import threading
from types import SimpleNamespace

import pytest

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

W = SimpleNamespace(rows_copy=object())          # a weight with an image
OPT = SimpleNamespace(rows_copy_max_rows=4)


def on() -> bool:
    """What a 1-row call issued now would stream: the image (True) or the weight."""
    return hy._use_copy(W, 1, OPT)


@pytest.fixture(autouse=True)
def _process_default():
    prev = hy._ROWS_COPY_ON[0]
    hy.set_rows_copy(False)          # as OraThor sets it (images only inside the action program)
    yield
    hy.set_rows_copy(prev)


def test_scope_nests_and_returns_on_exception():
    assert not on()
    with hy.rows_copy_scope(True):
        assert on()
        with hy.rows_copy_scope(False):
            assert not on()
        assert on()
    assert not on()
    with pytest.raises(RuntimeError):
        with hy.rows_copy_scope(True):
            assert on()
            raise RuntimeError("inside the action program")
    assert not on()
    assert not hy._use_copy(W, 5, OPT) and not hy._use_copy(SimpleNamespace(rows_copy=None), 1, OPT)


def test_interleaved_threads_keep_their_own_setting():
    """A enters, B enters, C (no scope) issues calls, A leaves while B is inside, B leaves. With one process-wide
    flag C would take the images, B's rest would lose them, and B's exit would leave them on for every later call."""
    step = [threading.Barrier(3) for _ in range(4)]
    seen, errors = {}, []

    def run(f):
        def g():
            try:
                f()
            except BaseException as e:   # pragma: no cover - reported below
                errors.append(e)
                for b in step:
                    b.abort()
        return g

    def a():
        with hy.rows_copy_scope(True):
            step[0].wait()
            step[1].wait()
            seen["A inside"] = on()
        step[2].wait()
        step[3].wait()

    def b():
        with hy.rows_copy_scope(True):
            step[0].wait()
            step[1].wait()
            step[2].wait()               # A has left
            seen["B inside, A gone"] = on()
        seen["B after"] = on()
        step[3].wait()

    def c():
        step[0].wait()                   # A and B are inside
        seen["C, A and B inside"] = on()
        step[1].wait()
        step[2].wait()
        seen["C, B inside"] = on()
        step[3].wait()

    ts = [threading.Thread(target=run(f)) for f in (a, b, c)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not errors and not any(t.is_alive() for t in ts)
    assert seen == {"A inside": True, "B inside, A gone": True, "B after": False, "C, A and B inside": False,
                    "C, B inside": False}
    assert not on() and hy._ROWS_COPY_ON[0] is False   # the process default is untouched
