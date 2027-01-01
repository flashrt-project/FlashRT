"""The host's part of a robot turn beside the device's (OraRtx.encode_ahead, observe(ahead=, act=True), host_ahead) on
the real checkpoint: FRT_TEST_ORA_POLICY and FRT_TEST_ORA_DRAFTER, on the card's own program (SM 12.0 or SM 10.0).

An episode of reasoning, steady, still and chat turns gives the same bits either way after every turn: routes and their
scores, tokens, actions, the sampling state a turn used and the one it left, the whole episode state, the random
stream. And nothing waits for the device between the route's read and the action program's launch."""
import os

import numpy as np
import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
CARD = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
pytestmark = pytest.mark.skipif(not (POLICY and DRAFTER) or CARD not in ((12, 0), (10, 0)),
                                reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 12.0 or 10.0 GPU")
CAMERAS = ((540, 960), (360, 640), (360, 640))
PROMPT = "turn the mug right side up"


@pytest.fixture(scope="module")
def model():
    if CARD == (10, 0):
        from flash_rt.models.ora.pipeline_sm100 import OraSm100 as Program
    else:
        from flash_rt.models.ora.program_rtx import OraRtx as Program
    m = Program(POLICY, DRAFTER, max_seq=8192, camera_shapes=CAMERAS)
    m.capture_all()
    return m


def _frames(seed):
    rng = np.random.default_rng(seed)
    return [torch.from_numpy(np.ascontiguousarray(np.kron(
        rng.integers(0, 256, (h // 30 + 1, w // 30 + 1, 3), dtype=np.uint8), np.ones((30, 30, 1), np.uint8))[:h, :w])).cuda()
        for h, w in CAMERAS]


def _sum(t):
    w = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return int(t.contiguous().view(-1).view(w).to(torch.int64).sum())


def _state(m):
    d = m.dec
    n = int(d.kv_len.item())
    return (_sum(d.rec_state), _sum(d.conv_state), _sum(d.k_cache[:, :n]), _sum(d.v_cache[:, :n]), n, int(d.pos.item()),
            d.host_len, *(_sum(getattr(m, k)) for k in ("temp", "prev", "repeat_slot", "triggered", "tokens", "route_tok")),
            m.preserved_len, m.preserved_end, m.opening, m.t_base, _sum(m.vision.result),
            hash(torch.cuda.get_rng_state().numpy().tobytes()))


def _episode(m, ahead: bool, turns=14):
    """ahead: the frames go to the tower before the turn, the action program is launched by observe()."""
    m.host_ahead = ahead
    m.reset()
    m.tokens.zero_()                                              # (what an earlier episode left there is not state)
    m.set_action_sampling(m.t_base0, None)
    torch.cuda.manual_seed(5)
    state = np.zeros(20, np.float32)
    state[[3, 7, 13, 17]] = 1.0
    out, begun = [], 0
    for k in range(turns):
        still = k >= 5                                            # the same observation: the repeat guard at work
        frames = _frames(5 if still else k)
        x = state + (0.0 if still else 0.002 * k)
        tm = {}
        kw = dict(prompt=PROMPT if m.opening else None, timing=tm)
        if k == 3:
            kw.update(text="what do you see?", reply="think")     # an operator's message: the text route, forced
        if ahead:
            kw.update(ahead=m.encode_ahead(frames), act=True)
        before = m.sampling_state()
        route = m.observe(frames, x, **kw)
        out.append((k, int(route), _sum(m.route_scores)))
        assert set(tm) >= {"vision_ms", "prefill_ms", "route_ms"} and tm["vision_ms"] > 0
        if m.L.is_action(route):
            begun += m._act_begun is not None
            r = m.act(timing=tm)
            used, left = m.act_sampling() if ahead else (before, m.sampling_state())
            assert used == before and left == m.sampling_state()
            out.append((list(r.tokens), np.asarray(r.actions).tobytes(), r.repeat_triggered, used, left))
        else:
            out.append(list(m.think_spec().tokens))
        out.append(_state(m))
    m.host_ahead = False
    return out, begun


def test_an_episode_is_the_same_bits(model):
    plain, none = _episode(model, False)
    ahead, begun = _episode(model, True)
    again, _ = _episode(model, False)
    acts = [o for o in plain if isinstance(o, tuple) and isinstance(o[0], list)]
    assert len(acts) >= 6 and any(a[2] for a in acts), "the episode needs action turns, and the repeat guard at work"
    assert none == 0 and begun == len(acts)
    assert plain == again
    for a, b in zip(plain, ahead):
        assert a == b


def test_what_was_launched_is_what_act_takes(model):
    """Another top-k than the launched slots' is refused; a reset and a restore drop what was launched."""
    m = model
    m.host_ahead = True
    try:
        m.reset()
        torch.cuda.manual_seed(1)
        state = np.zeros(20, np.float32)
        state[[3, 7, 13, 17]] = 1.0
        m.observe(_frames(0), state, prompt=PROMPT, act=True)
        assert m._act_begun is None                               # (an opening turn reasons)
        m.think_spec()
        for k in range(1, 8):
            cap = m.capsule()
            if m.L.is_action(m.observe(_frames(k), state, act=True)):
                break
            m.think_spec()
        assert m._act_begun is not None
        with pytest.raises(ValueError, match="top-k"):
            m.act(top_k=3)
        m.restore(cap)
        first = m.observe(_frames(k), state, act=True)
        tokens = list(m.act().tokens)
        m.restore(cap)
        assert m.observe(_frames(k), state) == first and m._act_begun is None
        cap2 = m.capsule()
        assert len(m.act(top_k=3).tokens) == 5                    # another top-k: its own, launched by act()
        m.restore(cap2)
        m.reset()
        assert m._act_begun is None and len(tokens) == 5
    finally:
        m.host_ahead = False
        m.reset()
