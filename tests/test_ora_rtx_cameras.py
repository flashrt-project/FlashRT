"""Ora with cameras other than three 450 x 600, on the program of the card (SM 12.0, SM 11.0, SM 9.0, SM 8.0): the
prefill buffers follow the cameras (OraRtx.turn_rows_for, max_turn_rows). FRT_TEST_ORA_POLICY and FRT_TEST_ORA_DRAFTER
as test_ora_rtx_model.py."""
import os

import numpy as np
import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER and CAP in ((12, 0), (11, 0), (10, 0), (9, 0), (8, 0))),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 12.0, SM 11.0, SM 10.0, SM 9.0 or SM 8.0 GPU")


def _program():
    if CAP == (9, 0):
        from flash_rt.models.ora.pipeline_rtx_sm90 import OraRtxSm90 as Program
    elif CAP == (8, 0):
        from flash_rt.models.ora.pipeline_rtx_sm80 import OraRtxSm80 as Program
    elif CAP == (11, 0):
        from flash_rt.models.ora.pipeline_thor import OraThor as Program
    elif CAP == (10, 0):
        from flash_rt.models.ora.pipeline_sm100 import OraSm100 as Program
    else:
        from flash_rt.models.ora.program_rtx import OraRtx as Program
    return Program

WIDE = ((540, 960), (360, 640), (360, 640))      # a head camera and two wrist cameras: 950 image tokens
PROMPT = "turn the mug right side up"


def _frames(seed, shapes=WIDE):
    rng = np.random.default_rng(seed)
    return [np.kron(rng.integers(0, 256, (h // 30, w // 32, 3), dtype=np.uint8), np.ones((30, 32, 1), np.uint8))[:h, :w]
            for h, w in shapes]


def _state(k=0):
    s = np.zeros(20, np.float32)
    s[[3, 7, 13, 17]] = 1.0
    return s + 0.01 * k


def test_turn_rows_follow_the_cameras():
    from flash_rt.models.ora.layout import OraLayout
    L, rows = OraLayout(POLICY), _program().turn_rows_for
    assert rows(L, ((450, 600),) * 3) == 1024       # the default cameras: as before
    assert rows(L, WIDE) == 1216
    assert rows(L, ((224, 224),) * 3) == 1024


@pytest.fixture(scope="module")
def model():
    return _program()(POLICY, DRAFTER, max_seq=8192, camera_shapes=WIDE)


def test_wide_cameras_take_their_turns(model):
    m = model
    assert m.dec.Rm == 1216
    m.reset()
    torch.manual_seed(0)
    m.observe(_frames(0), _state(), prompt=PROMPT)
    assert 1024 < m.turn_rows <= m.dec.Rm               # a turn the 1024-row buffers could not hold
    m.think_spec()
    acted = False
    for k in range(6):
        r = m.observe(_frames(0), _state(k + 1))
        if m.L.is_action(r):
            acted = True
            break
        m.think_spec()
    assert acted
    cap = m.capsule()
    out = []
    for graph in (False, True):       # the action turn eager, then from its CUDA graph: the same tokens and actions
        m.restore(cap)
        if graph:
            m.capture_action()
            m.restore(cap)
        torch.manual_seed(5)
        a = m.act()
        out.append((a.tokens, a.actions.tolist()))
    m.graphs.pop("action", None)
    m.graphs.pop("tail", None)
    assert out[0] == out[1]
    assert np.isfinite(np.asarray(out[0][1])).all()


def test_a_turn_past_the_buffer_is_appended_in_chunks(model):
    """A task prompt of some 400 words: more rows than the prefill buffer holds. The turn is served (in chunks),
    kept whole by its reasoning turn; a later chat message of that length too."""
    m = model
    m.reset()
    torch.manual_seed(0)
    long = PROMPT + ". " + " ".join(f"Rule {i}: keep the {c} cup away from the edge of the table."
                                    for i, c in enumerate(("red", "blue", "green", "white", "black", "grey") * 6))
    assert m.observe(_frames(1), _state(), prompt=long) == m.L.think
    rows = m.turn_rows
    assert rows > m.dec.Rm and m.preserved_len == 0
    r = m.think_spec()
    assert r.route == "text" and m.preserved_len == rows + len(r.tokens)
    kept = m.preserved_len
    assert m.observe(_frames(1), _state(1), text="Which rule matters most? " + long, reply="think") == m.L.think
    reply = m.think_spec(keep_done=False)
    assert reply.route == "text" and m.preserved_len > kept + m.dec.Rm
    acted = False
    for k in range(6):
        if m.L.is_action(m.observe(_frames(1), _state(2 + k))):
            assert np.isfinite(m.act().actions).all()
            acted = True
            break
        m.think_spec()
    assert acted
    m.reset()
