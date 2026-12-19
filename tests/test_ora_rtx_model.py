"""Ora on RTX SM120 at model level, on the real checkpoint: FRT_TEST_ORA_POLICY (the Ora NVFP4 policy directory) and
FRT_TEST_ORA_DRAFTER (its DFlash 2 drafter). The pictures are drawn by the test.

- speculative text (DFlash 2 verify rounds) equals serial greedy decoding under the verify rows' numerics (every
  draft rejected: one token per round), eager and as the served graph. (The 16 verify rows run the W4A4 GEMMs of
  the official verify path; 1-row decoding runs W4A16, so at near ties its greedy text can differ.)
- the action turn as a CUDA graph equals the eager turn (tokens, actions, generator state);
- the fused samplers (route guard, slot sampling) and the verify round's kernels (certified head, bookkeeping) give the
  outputs of their PyTorch forms;
- reset: the same episode after reset gives the same turns;
- near the end of the KV cache, observation turns, text tokens, verify rounds and a turn's tail rows stop with
  token_limit before they would write past max_seq.
"""
import os

import numpy as np
import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER) or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 12.0 GPU")

PROMPT = "turn the mug right side up"


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.program_rtx import OraRtx
    return OraRtx(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)


def _frames(seed):
    rng = np.random.default_rng(seed)
    return [np.kron(rng.integers(0, 256, (15, 20, 3), dtype=np.uint8), np.ones((30, 30, 1), np.uint8))
            for _ in range(3)]


def _state(k=0):
    s = np.zeros(20, np.float32)
    s[[3, 7, 13, 17]] = 1.0
    return s + 0.01 * k


def _opening(m, seed=0):
    m.reset()
    torch.manual_seed(seed)
    m.observe(_frames(seed), _state(), prompt=PROMPT)


def _action_turn(m, seed=0):
    """Opening think turn, then observations of the same scene until one routes to an action."""
    _opening(m, seed)
    m.think_spec()
    for k in range(6):
        r = m.observe(_frames(seed), _state(k + 1))
        if m.L.is_action(r):
            return True
        m.think_spec()
    return False


def test_speculative_equals_serial_greedy(model):
    m = model
    D = m.drafter
    _opening(m)
    cap = m.capsule()
    draft = D.draft

    def rejected():          # drafts the head can never emit (masked ids): one token per verify round
        out = draft()
        D.drafts.fill_(m.L.action0)
        return out
    D.draft = rejected
    try:
        serial = m.think_spec()
    finally:
        D.draft = draft
    m.restore(cap)
    spec = m.think_spec()
    assert spec.tokens == serial.tokens
    assert spec.timing["cycles"] < serial.timing["cycles"]
    m.capture_spec()
    m.restore(cap)
    assert m.think_spec().tokens == serial.tokens
    m.graphs.pop("spec", None)


def test_action_graph_equals_eager(model):
    m = model
    assert _action_turn(m)
    cap = m.capsule()
    out = []
    for graph in (False, True):
        m.restore(cap)
        if graph:
            m.capture_action()
            m.restore(cap)
        else:
            m.graphs.pop("action", None)
            m.graphs.pop("tail", None)
        torch.manual_seed(5)
        a = m.act()
        out.append((a.tokens, a.actions.tolist(), torch.rand(4, device="cuda").tolist()))
    m.graphs.pop("action", None)
    m.graphs.pop("tail", None)
    assert out[0] == out[1]


def test_fused_paths_equal_torch_forms(model):
    import flash_rt.models.ora.program_rtx as pr
    m = model
    cert = m.cert
    flags = ("FUSED_SAMPLER", "FUSED_ACCEPT")
    saved = {f: getattr(pr, f) for f in flags}, m.drafter.fast_select
    res = []
    try:
        for on in (True, False):
            for f in flags:
                setattr(pr, f, int(on))
            m.drafter.fast_select = on
            m.cert = cert if on else None
            _opening(m, 1)
            text = m.think_spec().tokens
            turns = []
            for k in range(4):
                torch.manual_seed(100 + k)
                r = m.observe(_frames(1), _state(k + 1))
                turns.append((int(r), int(m.route_tok), bool(m.triggered)))
                if m.L.is_action(r):
                    a = m.act()
                    turns.append((a.tokens, a.actions.tolist()))
                else:
                    turns.append(m.think_spec().tokens)
                turns.append(torch.rand(2, device="cuda").tolist())
            res.append((text, turns))
    finally:
        for f, v in saved[0].items():
            setattr(pr, f, v)
        m.drafter.fast_select = saved[1]
        m.cert = cert
    assert res[0] == res[1]


def test_reset(model):
    m = model
    runs = []
    for _ in range(2):
        _opening(m, 2)
        text = m.think_spec().tokens
        torch.manual_seed(9)
        r = m.observe(_frames(2), _state(1))
        nxt = m.act().tokens if m.L.is_action(r) else m.think_spec().tokens
        runs.append((text, int(r), nxt))
    assert runs[0] == runs[1]


def _near_end(m, free):
    """An opening turn, then the cache length moved to max_seq - free (rows past the real ones read as zeros)."""
    _opening(m, 3)
    m._set_len(m.dec.max_seq - free)
    m.dec.pos.fill_(m.dec.max_seq - free)


def _turn_near_end(m, free, fn):
    """(stopped by token_limit, cache length after) of a text turn started `free` rows before the end."""
    _near_end(m, free)
    saved, m.max_text = m.max_text, 1 << 30
    try:
        fn()
        ended = False
    except RuntimeError as e:
        assert "token_limit" in str(e)
        ended = True
    finally:
        m.max_text = saved
    return ended, int(m.dec.kv_len)


def test_text_rows_stop_at_capacity(model):
    m = model
    try:
        for free in (0, 1, 2, 3):
            ended, n = _turn_near_end(m, free, m.think)
            assert n <= m.dec.max_seq
            if free == 0:                      # no row fits: nothing written
                assert ended and n == m.dec.max_seq
    finally:
        m.reset()


def test_verify_rounds_stop_at_capacity(model):
    m = model
    B = m.spec_B
    try:
        for free in (B - 1, B, B + 1, 2 * B + 5):
            ended, n = _turn_near_end(m, free, m.think_spec)
            assert n <= m.dec.max_seq
            if free < B:                       # not one round fits: nothing written
                assert ended and n == m.dec.max_seq - free
            elif ended:                        # stopped where the next round or the tail would not fit
                assert n + B > m.dec.max_seq or n + 2 > m.dec.max_seq
    finally:
        m.reset()


def test_observation_stops_at_capacity(model):
    m = model
    try:
        _opening(m, 4)
        m.preserved_len = m.dec.max_seq - 8
        with pytest.raises(RuntimeError, match="token_limit"):
            m.observe(_frames(4), _state(1))
    finally:
        m.reset()
