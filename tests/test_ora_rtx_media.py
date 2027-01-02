"""Ora turns prepared by the host, on the program of the card (SM 12.0, SM 11.0, SM 9.0, SM 8.0) with the real
checkpoint: FRT_TEST_ORA_POLICY and FRT_TEST_ORA_DRAFTER as test_ora_rtx_model.py.

- vision_embed (the tower for media of any size) against the camera tower on the cameras' own patches, and on other
  sizes and several images of one size (a video's temporal patches);
- observe_prefix: a chat turn given as token ids, positions and vision tokens gives the text observe() gives; the
  same rows in several kept segments; a segment that leaves attention; rows beyond one prefill chunk;
- append_assistant: an assistant turn written by someone else stays in the context like a generated one;
- act(top_k=): an action turn at another top-k than the model's.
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
TEXT = "What is on the table?"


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
    return _program()(POLICY, DRAFTER, max_seq=16384, camera_shapes=((450, 600),) * 3)


def _frames(seed=0):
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
    m.observe(_frames(), _state(), prompt=PROMPT)
    return m.think_spec()


def _chat_parts(m, text=TEXT):
    """The chat turn on the last encoded frames as observe_prefix takes it: ids, positions, the cameras' tokens."""
    L = m.L
    tpl = L.turn(m.mgrids, None, True, text)
    ids = L.turn_ids(tpl, _state(1))
    tok, media, o = m.vision.result.clone(), [], 0
    for row, n in tpl.image_rows:
        media.append((row, tok[o:o + n]))
        o += n
    return tpl, ids, media


def test_vision_embed_is_the_camera_tower(model):
    m = model
    _opening(m)                                             # the camera tower ran on these frames
    ref = m.vision.result.float()
    got = m.vision_embed(m.prep.patches, m.prep.grids).float()
    assert got.shape == ref.shape
    cos = torch.nn.functional.cosine_similarity(got, ref, dim=-1)
    rel = ((got - ref).norm() / ref.norm()).item()
    # the camera tower runs quantized GEMMs on most cards: the same tokens up to that
    assert cos.min().item() > 0.8 and cos.mean().item() > 0.99, (cos.min().item(), cos.mean().item(), rel)
    if CAP == (12, 0):                                      # against the camera tower on its BF16 path
        from flash_rt.models.ora import vision_rtx
        keep = vision_rtx.FP8, vision_rtx.ATTN72
        vision_rtx.FP8 = vision_rtx.ATTN72 = 0
        try:
            t = vision_rtx.VisionTowerRtx(POLICY, m.prep.grids, "cuda")
            t.inp.copy_(m.prep.patches)
            exact = t.forward().float()
        finally:
            vision_rtx.FP8, vision_rtx.ATTN72 = keep
        # the same arithmetic with other rounding points (kernels there, PyTorch here): 1.4 % after the 27 blocks
        assert ((got - exact).norm() / exact.norm()).item() < 0.03
        assert torch.nn.functional.cosine_similarity(got, exact, dim=-1).min().item() > 0.998
        del t
    # other sizes, and several images of one size in one call equal to one at a time
    g = torch.Generator(device="cuda").manual_seed(0)
    C = m.prep.patches.shape[1]
    a = torch.randn(8 * 12, C, generator=g, device="cuda").to(torch.bfloat16)
    b = torch.randn(3 * 4 * 6, C, generator=g, device="cuda").to(torch.bfloat16)
    one = m.vision_embed(a, [(8, 12)])
    assert one.shape == (24, m.g.hidden) and torch.isfinite(one.float()).all()
    both = m.vision_embed(torch.cat([a, b]), [(8, 12), (4, 6), (4, 6), (4, 6)])
    assert torch.equal(both[:24], one)
    each = torch.cat([m.vision_embed(b[i * 24:(i + 1) * 24], [(4, 6)]) for i in range(3)])
    # (batched GEMMs and attention round in another order than one image at a time)
    assert ((both[24:].float() - each.float()).norm() / each.float().norm()).item() < 0.05
    with pytest.raises(ValueError):
        m.vision_embed(a, [(8, 11)])


def test_prefix_is_the_chat_turn(model):
    m, L = model, model.L
    _opening(m)
    cap = m.capsule()
    m.observe(_frames(), _state(1), text=TEXT, reply="think", reuse_vision=True)
    rows = m.turn_rows
    ref = m.think_spec(keep_done=False)
    kept = m.preserved_len
    tpl, ids, media = _chat_parts(m)
    assert len(ids) == rows
    m.restore(cap)
    assert m.observe_prefix(ids, tpl.pos3, None, media) == L.think
    got = m.think_spec(keep_done=False)
    assert got.tokens == ref.tokens and m.preserved_len == kept
    # the same rows as three kept segments (other chunk boundaries): the same context size, a text reply
    m.restore(cap)
    n = len(ids)
    m.observe_prefix(ids, tpl.pos3, [(0, 300, True), (300, 301, True), (301, n, True)], media)
    again = m.think_spec(keep_done=False)
    assert again.route == "text" and m.preserved_len == kept - len(ref.tokens) + len(again.tokens)
    # the first camera leaves attention after its rows: it is not in the kept context
    m.restore(cap)
    first = tpl.image_rows[0][0] + tpl.image_rows[0][1] + 1
    before = m.preserved_len
    m.observe_prefix(ids, tpl.pos3, [(0, first, False), (first, n, True)], media)
    r = m.think_spec(keep_done=False)
    assert r.route == "text" and m.preserved_len == before + (n - first) + len(r.tokens)
    # a reply without reasoning: the forced route is the caller's
    m.restore(cap)
    direct = L.tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False).ids
    tpl2 = L.turn(m.mgrids, None, True, TEXT, "direct")
    assert m.observe_prefix(L.turn_ids(tpl2, _state(1)), tpl2.pos3, None, media, forced=tpl2.forced) == direct[-1]
    assert m.think_spec(keep_done=False).route == "text"


def test_prefix_longer_than_a_prefill_chunk(model):
    m, L = model, model.L
    _opening(m)
    before = m.preserved_len
    # an uploaded image of 40 x 44 merged tokens (1760 rows) between text: more rows than the prefill buffer holds
    gh, gw = 80, 88
    g = torch.Generator(device="cuda").manual_seed(1)
    patches = torch.randn(gh * gw, m.prep.patches.shape[1], generator=g, device="cuda").to(torch.bfloat16)
    tokens = m.vision_embed(patches, [(gh, gw)])
    k = tokens.shape[0]
    assert k == 1760 > m.dec.Rm
    enc = lambda t: L.tok.encode(t, add_special_tokens=False).ids
    head = enc("<|im_start|>user\n<|vision_start|>")
    tail = enc("<|vision_end|>Describe this picture.<|im_end|>\n<|im_start|>assistant\n")
    ids = head + [L.image_pad] * k + tail
    pos, cur = [], 0
    for _ in head:
        pos.append((cur, cur, cur)); cur += 1
    for i in range(gh // 2):
        for j in range(gw // 2):
            pos.append((cur, cur + i, cur + j))
    cur += max(gh // 2, gw // 2)
    for _ in tail:
        pos.append((cur, cur, cur)); cur += 1
    m.observe_prefix(ids, np.asarray(pos), None, [(len(head), tokens)])
    assert int(m.dec.pos.item()) == m.preserved_end + cur
    r = m.think_spec(keep_done=False)
    assert r.route == "text" and m.preserved_len == before + len(ids) + len(r.tokens)
    with pytest.raises(ValueError):
        m.observe_prefix(ids, np.asarray(pos), [(0, 10, True), (11, len(ids), True)], [])


def test_append_assistant(model):
    m, L = model, model.L
    ref = _opening(m)                                       # a generated reasoning turn
    kept, pos = m.preserved_len, m.preserved_end
    m.reset()
    torch.manual_seed(0)
    m.observe(_frames(), _state(), prompt=PROMPT)
    m.append_assistant(ref.tokens)                          # the same turn, written from outside
    assert (m.preserved_len, m.preserved_end) == (kept, pos)
    acted = False
    for k in range(6):                                      # the episode goes on
        r = m.observe(_frames(), _state(1 + k))
        if L.is_action(r):
            res = m.act()
            assert np.isfinite(res.actions).all()
            acted = True
            break
        m.think_spec()
    assert acted
    m.observe(_frames(), _state(9))
    with pytest.raises(ValueError):
        m.append_assistant([L.think, 40])
    m._finish(preserve=False)
    with pytest.raises(RuntimeError):
        m.observe(_frames(), _state(9)); m._taps_fresh = False; m.append_assistant(ref.tokens)


def test_action_top_k_of_a_turn(model):
    m, L = model, model.L
    _opening(m)
    for k in range(6):
        r = m.observe(_frames(), _state(1 + k))
        if L.is_action(r):
            break
        m.think_spec()
    assert L.is_action(r)
    cap = m.capsule()
    out = {}
    for top_k in (None, m.k_action, 5, 1, 0, 40):           # the model's, others (fused sampler and torch's), all
        runs = []
        for _ in range(2):
            m.restore(cap)
            torch.manual_seed(3)
            res = m.act(top_k=top_k)
            assert res.actions.shape == (L.horizon, 20) and np.isfinite(res.actions).all()
            assert all(L.is_action(t) for t in res.tokens)
            runs.append(res.tokens)
        assert runs[0] == runs[1]
        out[top_k] = runs[0]
    assert out[None] == out[m.k_action]
    assert m.k_action == 25
    with pytest.raises(ValueError):
        m.restore(cap); m.act(top_k=-1)
    # with the action graph captured: a turn at another top-k leaves the graph's own buffers alone, and the graph
    # gives the model's turn before and after it
    m.restore(cap)
    m.capture_action()
    try:
        held = m._sample_qs[m.k_action]
        runs = []
        for top_k in (None, 5, None, 7, None):
            m.restore(cap)
            torch.manual_seed(3)
            runs.append((top_k, m.act(top_k=top_k).tokens))
            junk = [torch.empty(8, 1, n, device="cuda").normal_() for n in (5, 7, 25, 25)]   # (reuse freed memory)
            del junk
        assert m._sample_qs[m.k_action] is held
        assert [t for k, t in runs if k is None] == [out[None]] * 3
        assert dict(runs)[5] == out[5]
    finally:
        m.graphs.pop("action", None)
        m.graphs.pop("tail", None)
    m._finish(preserve=False)


def test_prefix_takes_the_models_route(model):
    """A robot turn given as a prefix with the camera tower's own tokens: the route and the action of observe()."""
    m, L = model, model.L
    _opening(m)
    for k in range(8):
        cap = m.capsule()
        torch.manual_seed(11)
        r = m.observe(_frames(), _state(1 + k))
        if L.is_action(r):
            ref = m.act()
            break
        m.think_spec()
    assert L.is_action(r)
    m.restore(cap)
    torch.manual_seed(11)
    tpl = L.turn(m.mgrids, None)
    tok, media, o = m.vision.result.clone(), [], 0
    for row, n in tpl.image_rows:
        media.append((row, tok[o:o + n]))
        o += n
    assert m.observe_prefix(L.turn_ids(tpl, _state(1 + k)), tpl.pos3, None, media, route=True) == r
    got = m.act()
    assert got.tokens == ref.tokens and np.array_equal(got.actions, ref.actions)


def test_frames_of_other_cameras(model):
    """An episode whose cameras are not the program's: the general path serves it (more rows than a chunk holds)."""
    m, L = model, model.L
    rng = np.random.default_rng(5)
    wide = [np.kron(rng.integers(0, 256, (h // 30, w // 32, 3), dtype=np.uint8), np.ones((30, 32, 1), np.uint8))[:h, :w]
            for h, w in ((540, 960), (360, 640), (360, 640))]
    m.reset()
    torch.manual_seed(0)
    tm = {}
    with pytest.raises(ValueError):
        m.observe(wide, _state(), prompt=PROMPT)                                 # not without being asked to
    assert m.observe(wide, _state(), prompt=PROMPT, timing=tm, other_cameras=True) == L.think   # the opening turn
    assert {"vision_ms", "prefill_ms", "route_ms"} <= set(tm)
    assert m.preserved_len == 0 and m.turn_rows > 1069 > m.dec.Rm                # nothing kept before the route
    turn = m.turn_rows
    r = m.think_spec()
    assert r.route == "text" and m.preserved_len == turn + len(r.tokens)         # a reasoning turn: kept whole
    acted = False
    for k in range(8):
        kept = m.preserved_len
        route = m.observe(wide, _state(1 + k), reuse_vision=True, other_cameras=True)   # (reuse: the fast path's)
        if L.is_action(route):
            res = m.act()
            assert res.actions.shape == (L.horizon, 20) and np.isfinite(res.actions).all()
            assert m.preserved_len == kept and int(m.dec.kv_len.item()) == kept  # an action turn: evicted whole
            acted = True
            break
        m.think_spec()
    assert acted
    assert m.observe(wide, _state(9), text="What do you see?", reply="think", other_cameras=True) == L.think
    assert m.think_spec(keep_done=False).route == "text"
    with pytest.raises(ValueError):
        m.observe(wide[:2], _state(), other_cameras=True)                        # still one frame per camera


def _episode(m):
    """The episode state a refused turn must leave alone: counters, host bookkeeping, the recurrent / conv state."""
    d = m.dec
    s = lambda t: int(t.contiguous().view(-1).view(torch.int16).to(torch.int64).sum())
    return (int(d.kv_len.item()), int(d.pos.item()), d.host_len, m.preserved_len, m.preserved_end, m.opening,
            s(d.rec_state.to(torch.bfloat16)), s(d.conv_state.to(torch.bfloat16)))


def test_prepared_turns_stop_at_capacity_before_writing(model):
    """Near the end of the K / V cache: a turn that does not fit with an action turn's rows ends with token_limit
    and leaves the episode as it was; with exactly that room it is served and its action turn fits."""
    m, L = model, model.L
    _opening(m)
    full, need = m.dec.max_seq, 2 * L.horizon
    wide = [np.zeros((h, w, 3), np.uint8) for h, w in ((360, 480),) * 3]
    try:
        # a robot turn as a prepared prefix
        tpl = L.turn(m.mgrids, None)
        ids = L.turn_ids(tpl, _state(1))
        tok, media, o = m.vision.result.clone(), [], 0
        for row, k in tpl.image_rows:
            media.append((row, tok[o:o + k]))
            o += k
        n, before = len(ids), _episode(m)
        m.dec.max_seq = m.preserved_len + n + need - 1
        with pytest.raises(RuntimeError, match="token_limit"):
            m.observe_prefix(ids, tpl.pos3, None, media, route=True)
        assert _episode(m) == before
        # a later segment that does not fit: refused before the first segment is written
        with pytest.raises(RuntimeError, match="token_limit"):
            m.observe_prefix(ids, tpl.pos3, [(0, 300, True), (300, n, True)], media)
        assert _episode(m) == before
        m.dec.max_seq += 1                                   # exactly the turn and an action turn's rows
        route = m.observe_prefix(ids, tpl.pos3, None, media, route=True)
        if L.is_action(route):
            m.act()
            assert int(m.dec.kv_len.item()) == m.preserved_len == before[3]
        else:
            m._finish(preserve=False)
        # frames of other cameras: refused before the frames are read
        other = L.turn(((11, 15),) * 3, None)
        before = _episode(m)
        m.dec.max_seq = m.preserved_len + len(other.ids) + need - 1
        with pytest.raises(RuntimeError, match="token_limit"):
            m.observe(wide, _state(2), other_cameras=True)
        assert _episode(m) == before
        m.dec.max_seq += 1
        route = m.observe(wide, _state(2), other_cameras=True)
        (m.act if L.is_action(route) else lambda: m._finish(preserve=False))()
        # an authored assistant turn: all of its rows, before the first one
        m.dec.max_seq = full
        m.observe(_frames(), _state(3))
        text = L.tok.encode("I will look at the table first.", add_special_tokens=False).ids
        authored = [L.think] + text + [L.im_end, L.newline]
        after_observe = _episode(m)
        m.dec.max_seq = m.dec.host_len + len(authored) - 1
        with pytest.raises(RuntimeError, match="token_limit"):
            m.append_assistant(authored)
        assert _episode(m) == after_observe
        m.dec.max_seq += 1
        m.append_assistant(authored)
        assert int(m.dec.kv_len.item()) == m.dec.max_seq == m.preserved_len
    finally:
        m.dec.max_seq = full
        m.reset()
