"""Ora's text at a temperature and the operator-chat turns, on the program of the card (SM 12.0, SM 11.0, SM 10.0,
SM 9.0, SM 8.0) with the real checkpoint: FRT_TEST_ORA_POLICY and FRT_TEST_ORA_DRAFTER as test_ora_rtx_model.py.

- the verify round with the text sampler at temperature 0 gives the certified greedy round's text;
- text at a temperature: the same generator state gives the same text (eager, and from the captured graph), another
  state gives another text; every token is a text token; the serial decoder samples too;
- a robot turn without the state text (proprioception off);
- operator chat: the text route is forced, the reply never holds task-done, the turn is preserved; a follow-up of
  text alone; a reply without reasoning starts at the template's empty reasoning block; the episode goes on with
  robot turns afterwards.
"""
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

PROMPT = "turn the mug right side up"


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


@pytest.fixture(scope="module")
def model():
    return _program()(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)


def _frames(seed=0):
    rng = np.random.default_rng(seed)
    return [np.kron(rng.integers(0, 256, (15, 20, 3), dtype=np.uint8), np.ones((30, 30, 1), np.uint8))
            for _ in range(3)]


def _state(k=0):
    s = np.zeros(20, np.float32)
    s[[3, 7, 13, 17]] = 1.0
    return s + 0.01 * k


def _opening(m, seed=0, **kw):
    m.reset()
    torch.manual_seed(seed)
    return m.observe(_frames(), _state(), prompt=PROMPT, **kw)


def _is_text(m, r, done_allowed=True):
    L = m.L
    body = r.tokens[1:]
    assert all(t < L.text_vocab or (done_allowed and t == L.done) for t in body)
    if r.route == "text":                 # ends at <|im_end|> (the verify rounds report the appended newline too)
        assert body[-1] == L.im_end or body[-2:] == [L.im_end, L.newline]
        assert body.count(L.im_end) == 1
    return True


def test_sampler_round_at_zero_temperature_is_the_greedy_round(model):
    m = model
    _opening(m)
    greedy = m.think_spec()
    for graph in (False, True):
        if graph:
            m.capture_spec(sample=True)
        _opening(m)
        m.think_begin()
        m._think["mode"] = (0.0, 1, int(m.L.done))        # the sampler's round, greedy, task-done kept
        while not m.think_done():
            m.think_round()
        assert m.think_end().tokens == greedy.tokens
    m.graphs.pop("spec_s", None)


def test_text_at_a_temperature(model):
    m = model

    def turn(seed):
        _opening(m, seed)
        r = m.think_spec(temperature=0.7, top_k=10)
        assert _is_text(m, r)
        return r.tokens

    a = turn(1)
    assert turn(1) == a                                   # the generator state decides the text
    others = [turn(s) for s in (2, 3, 4)]
    assert any(o != a for o in others)
    _opening(m, 1)
    assert m.think_spec().tokens != a or all(o != a for o in others)    # and it is not just the greedy text
    m.capture_spec(sample=True)                           # the served graph: the same text
    try:
        assert turn(1) == a
    finally:
        m.graphs.pop("spec_s", None)
    m.set_text_sampling(0.7, 10)                          # as the model's default
    try:
        _opening(m, 1)
        assert m.think_spec().tokens == a
    finally:
        m.set_text_sampling(0.0)
    _opening(m, 1)
    greedy = m.think_spec().tokens
    _opening(m, 1)
    assert m.think_spec(temperature=0.0, top_k=10).tokens == greedy      # temperature 0 with a top-k: greedy


def test_serial_text_at_a_temperature(model):
    m = model
    out = []
    for seed in (1, 1, 2):
        _opening(m, seed)
        r = m.think(temperature=0.7, top_k=10)
        assert _is_text(m, r)
        out.append(r.tokens)
    assert out[0] == out[1]
    _opening(m, 1)
    greedy = m.think().tokens
    _opening(m, 1)
    assert m.think(temperature=0.0, top_k=25).tokens == greedy


def test_serial_text_from_its_step_graph_is_the_launched_text(model):
    """think() with a token's kernels from a CUDA graph (text_step_graph): the tokens and the state of the text
    launched kernel by kernel, greedy and at a temperature."""
    m = model
    had = m.text_step_graph
    out = {}
    try:
        for graph in (False, True):
            m.text_step_graph = graph
            if graph and "text1" not in m.graphs:
                m.capture_text_step()
                m.capture_text_step(sample=True)
            for name, kw in (("greedy", {}), ("sampled", dict(temperature=0.7, top_k=10))):
                _opening(m, 3)
                r = m.think(**kw)
                torch.cuda.synchronize()
                d = m.dec
                n = int(d.kv_len.item())
                out[graph, name] = (list(r.tokens), d.rec_state.clone(), d.conv_state.clone(), n,
                                    d.k_cache[:, :n].clone(), d.v_cache[:, :n].clone())
    finally:
        m.text_step_graph = had
    for name in ("greedy", "sampled"):
        a, b = out[False, name], out[True, name]
        assert a[0] == b[0] and a[3] == b[3] and len(a[0]) > 3
        assert all(torch.equal(x, y) for x, y in zip(a[1:3] + a[4:], b[1:3] + b[4:]))


def test_text_options_are_checked(model):
    m = model
    with pytest.raises(ValueError):
        m.set_text_sampling(0.5, 0)                       # the whole vocabulary at a temperature is not sampled
    with pytest.raises(ValueError):
        m.set_text_sampling(0.5, 65)
    with pytest.raises(ValueError):
        m.set_text_sampling(-1.0, 10)
    m.set_text_sampling(0.0, 0)                           # greedy: top-k is not used
    assert (m.text_T, m.text_k) == (0.0, 0)
    m.set_text_sampling(0.0, 1)


def test_a_new_base_action_temperature_restarts_the_adaptive_one(model):
    m = model
    m.reset()
    base = m.t_base
    try:
        m.temp.fill_(0.45)                                    # where the repeat guard may have left it
        m.set_action_sampling(base, None)                     # the same base: untouched
        assert round(float(m.temp.item()), 6) == 0.45
        m.set_action_sampling(0.2, None)                      # a lower base: from it again (not max(0.45, 0.2))
        assert (m.t_base, round(float(m.temp.item()), 6)) == (0.2, 0.2)
        m.set_action_sampling(0.6, None)
        assert round(float(m.temp.item()), 6) == 0.6
    finally:
        m.set_action_sampling(base, None)
        m.reset()


def test_turn_without_the_state_text(model):
    m = model
    _opening(m)
    full = m.turn_rows
    m.think_spec()
    m.observe(_frames(), _state(1))
    steady = m.turn_rows
    m._finish(preserve=False)
    r = m.observe(_frames(), None)
    assert m.turn_rows == steady - 83                     # "State", ":", 20 x (" " + 3 digits), ";"
    if m.L.is_action(r):
        res = m.act()
        assert res.actions.shape == (m.L.horizon, 20) and np.isfinite(res.actions).all()
    else:
        m.think_spec()
    m.reset()
    torch.manual_seed(0)
    m.observe(_frames(), None, prompt=PROMPT)
    assert m.turn_rows == full - 83
    assert _is_text(m, m.think_spec())


def test_operator_chat(model):
    m, L = model, model.L
    _opening(m)
    m.think_spec()
    kept = m.preserved_len
    # a chat on an observation: the text route whatever the scores say, no task-done in the reply, preserved
    r = m.observe(_frames(), _state(1), text="What is on the table?", reply="think")
    assert r == L.think
    rows = m.turn_rows
    reply = m.think_spec(keep_done=False)
    assert reply.route == "text" and _is_text(m, reply, done_allowed=False)
    assert m.preserved_len == kept + rows + len(reply.tokens)
    kept = m.preserved_len
    # a follow-up of text alone: a short turn without cameras
    r = m.observe(None, None, text="and which arm is closer to it?", reply="think")
    assert r == L.think and m.turn_rows < 40
    rows = m.turn_rows
    reply2 = m.think_spec(keep_done=False, temperature=0.7, top_k=10)
    assert reply2.route == "text" and _is_text(m, reply2, done_allowed=False)
    assert m.preserved_len == kept + rows + len(reply2.tokens)
    # a reply without reasoning: the route is the last token of the empty reasoning block
    direct = L.tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False).ids[-1]
    r = m.observe(_frames(), _state(2), text="Answer in one word: is the mug upright?", reply="direct")
    assert r == direct
    reply3 = m.think_spec(keep_done=False)
    assert reply3.route == "text" and reply3.tokens[0] == direct and L.think not in reply3.tokens
    # the serial decoder takes a chat reply as well
    m.observe(None, None, text="thanks", reply="think")
    assert _is_text(m, m.think(keep_done=False), done_allowed=False)
    # the episode goes on
    acted = False
    for k in range(6):
        r = m.observe(_frames(), _state(3 + k))
        if L.is_action(r):
            res = m.act()
            assert res.actions.shape == (L.horizon, 20) and np.isfinite(res.actions).all()
            acted = True
            break
        m.think_spec()
    assert acted


def test_chat_is_refused_without_text(model):
    m = model
    _opening(m)
    m.think_spec()
    with pytest.raises(ValueError):
        m.observe(None, None, reply="think")
    with pytest.raises(ValueError):
        m.observe(None, _state(), text="hello", reply="think")
    with pytest.raises(ValueError):
        m.observe(_frames(), _state(), text="hello", reply="aloud")


def _chat_episode(m, i, rec):
    """Episode i, one unit per step: an opening reasoning turn at its text temperature, an operator chat on an
    observation, a follow-up of text alone, then robot turns."""
    T = (0.0, 0.5, 0.9)[i]
    snap = lambda: (int(m.dec.kv_len.item()), int(m.dec.pos.item()), m.preserved_len)

    def text(**kw):
        m.think_begin(**kw)
        while not m.think_done():
            yield
            rec.append(("round", tuple(m.think_round()), tuple(m.spec_host.tolist()), snap()))
        yield
        rec.append(("text", tuple(m.think_end().tokens), snap()))

    m.observe(_frames(i), _state(i), prompt=PROMPT)
    yield from text(temperature=T, top_k=10)
    yield
    m.observe(_frames(i), _state(i + 1), text=f"What is object number {i + 1}?", reply="think")
    yield from text(temperature=T, top_k=10, keep_done=False)
    yield
    m.observe(None, None, text="say that again", reply="direct" if i == 1 else "think")
    yield from text(temperature=0.9 - T, top_k=5, keep_done=False)
    for k in range(3):
        yield
        r = m.observe(_frames(i), _state(i + 2 + k))
        if m.L.is_action(r):
            yield
            a = m.act()
            rec.append(("action", tuple(a.tokens), a.actions.tobytes()))
        elif r == m.L.done:
            m.finish_done()
            break
        else:
            yield from text(temperature=T, top_k=10)


def _chat_run(m, sessions, order_seed):
    import random
    recs = [[] for _ in sessions]
    gens = []
    for i, s in enumerate(sessions):
        m.activate(s)
        m.reset_session(seed=500 + i)
        gens.append(_chat_episode(m, i, recs[i]))
    alive = list(range(len(sessions)))
    rng = random.Random(order_seed)
    while alive:
        i = alive[0] if order_seed is None else rng.choice(alive)
        m.activate(sessions[i])
        try:
            next(gens[i])
        except StopIteration:
            alive.remove(i)
    return recs


@pytest.mark.parametrize("graph", [False, True])
def test_sessions_with_sampled_text_and_chat_equal_solo(model, graph):
    """Three episodes with their own random streams, switched between every unit (verify rounds included): each
    computes what it computes alone -- the text sampler's settings and draws travel with the session."""
    m = model
    if graph:
        m.capture_all()
    sessions = [m.new_session(seed=500 + i) for i in range(3)]
    try:
        solo = _chat_run(m, sessions, None)
        assert all(any(r[0] == "text" for r in rec) for rec in solo)
        assert len({tuple(rec) for rec in solo}) == 3
        for order in (1, 2):
            got = _chat_run(m, sessions, order)
            for i in range(3):
                first = next((k for k, (a, b) in enumerate(zip(solo[i], got[i])) if a != b), None)
                assert solo[i] == got[i], f"session {i}: first difference at record {first}"
    finally:
        m.deactivate()
        m.active = None
        m.graphs.clear()
        m.batch_graphs.clear()
