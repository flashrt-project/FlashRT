"""The cache room of a turn the host prepared (CPU only, no checkpoint): OraRtx.observe_prefix and append_assistant
check the whole turn before its first row, as observe() does (the turn and an action turn's rows), so a turn that
does not fit ends with token_limit and nothing of the episode is touched.

The program here has no device state at all: any step past the capacity check fails on a missing attribute, which
is how these tests tell a refusal before writing from a refusal part way through."""
from types import SimpleNamespace

import numpy as np
import pytest

from flash_rt.models.ora.program_rtx import OraRtx

HORIZON = 5


def _program(preserved, max_seq):
    m = object.__new__(OraRtx)
    m.dec = SimpleNamespace(max_seq=max_seq, Rm=64, host_len=preserved)
    m.L = SimpleNamespace(horizon=HORIZON, think=1, im_end=2, newline=3)
    m.g = SimpleNamespace(hidden=8)
    m.preserved_len, m.preserved_end, m.drafter, m._taps_fresh = preserved, 0, None, True
    return m


def _turn(n):
    return np.arange(n), np.zeros((n, 3), np.int64)


def _untouched(m, preserved):
    return (m.preserved_len, m.dec.host_len) == (preserved, preserved) and vars(m.dec).keys() == {"max_seq", "Rm",
                                                                                                    "host_len"}


@pytest.mark.parametrize("route", [True, False])
def test_a_prepared_turn_needs_room_for_itself_and_an_action_turn(route):
    # 90 of 100 rows kept, a turn of 10 rows: it would fill the cache and leave no row for the action
    m = _program(90, 100)
    with pytest.raises(RuntimeError, match="token_limit"):
        m.observe_prefix(*_turn(10), route=route)
    assert _untouched(m, 90)
    # with the rows of an action turn free as well (2 x horizon, observe()'s rule) it goes on to the device
    m = _program(90, 100 + 2 * HORIZON)
    with pytest.raises(AttributeError):
        m.observe_prefix(*_turn(10), route=route)


def test_segments_are_checked_before_the_first_one_is_written():
    ids, pos = _turn(32)
    # a later, kept segment that does not fit: refused before the first segment is appended
    m = _program(60, 100)
    with pytest.raises(RuntimeError, match="token_limit"):
        m.observe_prefix(ids, pos, [(0, 2, True), (2, 32, True)])
    assert _untouched(m, 60)
    # the same rows when the long segment leaves attention after its step: it only needs its rows while appended
    m = _program(60, 100)
    with pytest.raises(AttributeError):
        m.observe_prefix(ids, pos, [(0, 30, False), (30, 32, True)])
    # ... which still have to fit while they are there
    m = _program(75, 100)
    with pytest.raises(RuntimeError, match="token_limit"):
        m.observe_prefix(ids, pos, [(0, 30, False), (30, 32, True)])
    assert _untouched(m, 75)


def test_an_authored_turn_needs_room_for_all_its_rows():
    m = _program(95, 100)
    with pytest.raises(RuntimeError, match="token_limit"):
        m.append_assistant([1, 7, 8, 9, 2, 3])
    assert _untouched(m, 95)
    m = _program(94, 100)
    with pytest.raises(AttributeError):
        m.append_assistant([1, 7, 8, 9, 2, 3])
