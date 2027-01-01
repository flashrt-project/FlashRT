"""Episode sessions of OraRtx (flash_rt/models/ora/sessions_rtx.py) on the real checkpoint: FRT_TEST_ORA_POLICY (the Ora
NVFP4 policy directory) and FRT_TEST_ORA_DRAFTER (its DFlash 2 drafter).

Isolation: N sessions advanced unit by unit in a random order compute, bit for bit, what each computes alone: routes,
text and action tokens, actions, every verify round's drafts, and the whole session state after every unit. The same
comparison must FAIL when one item of the session state is left out of the switch (the test of the test).
Action turns of several sessions run together (act_batch) give each session the same bits again.
Sampling parameters: the temperature belongs to its session, the top-k is the model's and fixed once sessions exist."""
import contextlib
import hashlib
import os
import random

import numpy as np
import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER) or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 12.0 GPU")

N, TURNS = 3, 9
PROMPTS = ("turn the mug right side up", "put exactly 1 object in the box", "hand the item to the other side")
# the frames of the still episode (episode 0): a program whose values differ picks frames on which its actions repeat
# within TURNS (tests/test_ora_sm100_sessions.py)
STILL_FRAMES = 0


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.program_rtx import OraRtx
    m = OraRtx(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)
    m.capture_all()
    return m


def _h(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


def _sum(t):
    w = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return int(t.contiguous().view(-1).view(w).to(torch.int64).sum())


def _state(m):
    """Checksums of the active session's whole state (device sums of the raw bits; the K / V rows in use)."""
    d, D = m.dec, m.drafter
    n = int(d.kv_len.item())
    return ("state", _sum(d.rec_state), _sum(d.conv_state), _sum(d.k_cache[:, :n]), _sum(d.v_cache[:, :n]), n,
            int(d.pos.item()), d.host_len, _sum(m.temp), _sum(m.prev), _sum(m.repeat_slot), _sum(m.triggered),
            _sum(m.tokens), _sum(m.route_tok), m.preserved_len, m.preserved_end, m.opening, m.t_base,
            _sum(m.vision.result))


def _frames(seed):
    rng = np.random.default_rng(seed)
    return [np.kron(rng.integers(0, 256, (15, 20, 3), dtype=np.uint8), np.ones((30, 30, 1), np.uint8))
            for _ in range(3)]


def _episode(m, i, rec):
    """Episode i as a generator: one unit per step (the caller activates its session before each step)."""
    still = i == 0          # episode 0: the same observation every turn at the default temperature -> the actions
    if not still:           # repeat and the repeat guard works; the others: every token depends on the random stream
        m.set_action_sampling(1.0, None)
    state = np.zeros(20, np.float32)
    state[[3, 7, 13, 17]] = 1.0
    frames, resend = _frames(STILL_FRAMES if still else 100 * i), False
    for k in range(TURNS):
        if not resend and not still:
            frames = _frames(100 * i + k)
        r = m.observe(frames, state + 0.01 * i + (0.0 if still else 0.002 * k), prompt=PROMPTS[i % len(PROMPTS)],
                      reuse_vision=resend)
        resend = False
        if m.L.is_action(r):
            rec.append(_state(m))
            a = yield "act"                           # between observe() and act(); a: its act_batch() result
            if a is None:
                a = m.act()
            else:
                m.act_finish()
            rec.append(("action", r, tuple(a.tokens), _h(torch.from_numpy(np.ascontiguousarray(a.actions))),
                        a.repeat_triggered))
        elif r == m.L.done:
            m.finish_done()
            rec.append(("done",))
            break
        else:
            m.think_begin()
            while not m.think_done():
                rec.append(_state(m))
                yield "round"                         # between verify rounds
                new = m.think_round()
                rec.append(("round", tuple(new), tuple(m.spec_host.tolist())))
            rec.append(_state(m))
            yield "end"
            t = m.think_end()
            rec.append(("text", tuple(t.tokens)))
            resend = True                             # the harness sends the same frames again
        rec.append(_state(m))
        yield "turn"


def _run(m, order_seed, seeded=True, batch=None):
    """N episodes; order_seed None: one after another, else interleaved unit by unit in a random order.
    batch ("eager" / "graph"): the sessions that wait at an action turn run it together (OraRtx.act_batch)."""
    recs = [[] for _ in range(N)]
    sessions = [m.new_session(seed=1000 + i if seeded else None) for i in range(N)]
    if batch == "graph":
        m.capture_action_batches(sessions)
    gens, at = [], [None] * N
    for i in range(N):
        m.activate(sessions[i])
        m.reset_session(seed=1000 + i if seeded else None)
        gens.append(_episode(m, i, recs[i]))
    alive = list(range(N))
    rng = random.Random(order_seed)
    batches = []

    def step(i, value=None):
        m.activate(sessions[i])
        try:
            at[i] = gens[i].send(value)
        except StopIteration:
            alive.remove(i)
            at[i] = "over"

    while alive:
        if batch:
            rest = [i for i in alive if at[i] != "act"]       # bring the others to their action turn first
            if rest:
                step(rng.choice(rest))
                continue
            if len(alive) > 1:
                grp = sorted(alive, key=lambda _: rng.random())
                batches.append(len(grp))
                for i, res in zip(grp, m.act_batch([sessions[i] for i in grp])):
                    step(i, res)
                continue
        step(alive[0] if order_seed is None else rng.choice(alive))
    _run.batches = batches
    return recs


@pytest.fixture(scope="module")
def solo(model):
    return _run(model, None)


def test_units_cover_text_and_actions(solo):
    kinds = [{r[0] for r in rec} for rec in solo]
    assert all({"action", "round", "text", "state"} <= k for k in kinds)
    assert len({tuple(rec) for rec in solo}) == N     # the episodes differ from each other
    assert any(r[0] == "action" and r[4] for r in solo[0])   # the repeat guard worked in the still episode


@pytest.mark.parametrize("order_seed", [1, 2, 3])
def test_interleaved_sessions_equal_solo(model, solo, order_seed):
    got = _run(model, order_seed)
    for i in range(N):
        first = next((k for k, (a, b) in enumerate(zip(solo[i], got[i])) if a != b), None)
        assert solo[i] == got[i], f"session {i}: first difference at record {first}"


@pytest.mark.parametrize("how", ["eager", "graph"])
def test_batched_action_turns_equal_solo(model, solo, how):
    got = _run(model, 5, batch=how)
    assert sum(_run.batches) >= 6 and max(_run.batches) == N       # action turns were shared, also by all sessions
    for i in range(N):
        first = next((k for k, (a, b) in enumerate(zip(solo[i], got[i])) if a != b), None)
        assert solo[i] == got[i], f"session {i}: first difference at record {first}: {solo[i][first]} {got[i][first]}"


def test_solo_is_reproducible(model, solo):
    assert _run(model, None) == solo


@contextlib.contextmanager
def _mode(m, how):
    """how "eager": the action turn and its tail run without their CUDA graphs (the top-k is then not pinned by a
    captured graph either); the graphs are put back afterwards."""
    kept = {k: m.graphs.pop(k) for k in ("action", "tail") if how == "eager" and k in m.graphs}
    try:
        yield
    finally:
        m.graphs.update(kept)


def test_interleaved_sessions_equal_solo_without_action_graphs(model):
    with _mode(model, "eager"):                       # episodes 1 and 2 sample at T = 1, episode 0 at the default
        alone, got = _run(model, None), _run(model, 4)
    for i in range(N):
        first = next((k for k, (a, b) in enumerate(zip(alone[i], got[i])) if a != b), None)
        assert alone[i] == got[i], f"session {i}: first difference at record {first}"


@pytest.mark.parametrize("how", ["eager", "graph"])
def test_temperature_stays_with_its_session(model, how):
    m = model
    a, b = m.new_session(seed=1), m.new_session(seed=2)
    with _mode(m, how):
        m.activate(a)
        m.reset_session(seed=1)
        base = m.t_base
        m.set_action_sampling(0.7, None)
        m.activate(b)
        m.reset_session(seed=2)
        assert (m.t_base, round(float(m.temp.item()), 6)) == (base, round(base, 6))     # a's change is not b's
        m.set_action_sampling(0.3, None)
        m.activate(a)
        assert (m.t_base, round(float(m.temp.item()), 6)) == (0.7, 0.7)
        m.activate(b)
        assert (m.t_base, round(float(m.temp.item()), 6)) == (0.3, 0.3)
        m.deactivate()
        assert (round(float(a.model["temp"].item()), 6), round(float(b.model["temp"].item()), 6)) == (0.7, 0.3)


@pytest.mark.parametrize("how", ["eager", "graph"])
def test_top_k_is_fixed_once_sessions_exist(model, how):
    m = model
    a, b = m.new_session(seed=1), m.new_session(seed=2)
    k = m.k_action
    with _mode(m, how):
        m.activate(a)
        m.reset_session(seed=1)
        with pytest.raises(ValueError, match="top-k"):
            m.set_action_sampling(m.t_base, k + 7)                # would outgrow every session's sampling buffers
        assert m.k_action == k
        m.set_action_sampling(m.t_base, k)                        # the same k is no change
        m.activate(b)
        assert m.k_action == k and a.q.shape[-1] == b.q.shape[-1] == k
        m.deactivate()
        m.k_action = k + 7                                        # past the setter: the shared turn still refuses
        try:
            with pytest.raises(ValueError, match="sampling buffers"):
                m.act_batch([a, b])
            with pytest.raises(ValueError, match="sampling buffers"):
                m.capture_action_batches([a, b])
        finally:
            m.k_action = k


def _keep_live(m, monkeypatch, tensors):
    """load() that leaves the given live tensors as they were (as if they were not part of the session)."""
    from flash_rt.models.ora import sessions_rtx as ss
    orig = ss.load

    def load(mm, s):
        keep = [t.clone() for t in tensors(mm)]
        orig(mm, s)
        for t, k in zip(tensors(mm), keep):
            t.copy_(k)
    monkeypatch.setattr(ss, "load", load)


@pytest.mark.parametrize("left_out", ["rec_state", "pos", "prev", "kv", "vision", "drafter", "random"])
def test_missing_state_is_detected(model, solo, monkeypatch, left_out):
    from flash_rt.models.ora import sessions_rtx as ss
    seeded = True
    if left_out in ("rec_state", "pos"):
        _keep_live(model, monkeypatch, lambda m: [getattr(m.dec, left_out)])
    elif left_out == "prev":
        _keep_live(model, monkeypatch, lambda m: [m.prev])
    elif left_out == "kv":
        _keep_live(model, monkeypatch, lambda m: [m.dec.k_cache, m.dec.v_cache])
    elif left_out == "vision":
        _keep_live(model, monkeypatch, lambda m: [m.vision.result])
    elif left_out == "drafter":
        monkeypatch.setattr(ss, "own_drafter", lambda m, s: setattr(m, "draft_owner", s))
    else:
        seeded = False                                # the sessions share the process-wide generator
    try:
        got = _run(model, 1, seeded=seeded)
    except RuntimeError as e:        # sampled text on another session's drafter context may not come to its end
        assert left_out == "drafter" and "max_text_tokens" in str(e)
        return
    assert got != solo


def test_sessions_and_capsules_ask_the_device_for_no_memory_while_they_run(model):
    """What a server does between requests must not allocate on the device: a session has the buffers of its parked
    drafter context from new_session() on (own_drafter() used to make them when the context was first parked: in the
    middle of another session's text turn), and a capsule takes the buffers of one that was let go. After one warm run
    of interleaved episodes with text turns, a second one leaves the allocator's count of device segments where it was."""
    m = model
    s = m.new_session(seed=7)
    assert (s.draft is not None) == (m.drafter is not None)
    a = m.capsule()
    pa = a["rec_state"].data_ptr()
    b = m.capsule()
    assert b["rec_state"].data_ptr() != pa                # both are held: two sets of buffers
    assert all(torch.equal(a[k], b[k]) for k in m._CAPSULE_DEVICE + m._CAPSULE_MODEL)
    del a
    c = m.capsule()
    assert c["rec_state"].data_ptr() == pa                # the one let go gives its buffers
    del b, c, s
    _run(m, 5)                                            # (every kernel's own first-use memory, the sessions' buffers)
    segments = torch.cuda.memory_stats()["segment.all.allocated"]
    recs = _run(m, 5)
    assert any(r[0] == "text" for rec in recs for r in rec)
    assert torch.cuda.memory_stats()["segment.all.allocated"] == segments
