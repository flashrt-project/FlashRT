"""Shared observations (OraRtx.observe_batch) on the program of the card, with the real checkpoint:
FRT_TEST_ORA_POLICY and FRT_TEST_ORA_DRAFTER as test_ora_rtx_model.py.

- a batch of 2, 3 or 4 sessions gives every session the route token, the route scores and the parked state (DeltaNet
  states, K / V rows, lengths, positions, sampling state, host bookkeeping) of its own observe(), bit for bit, in
  any order of the sessions;
- a session that a batch leaves on the text route goes on as after its own observe(): the same text, the same next
  turn;
- episodes' first turns, sessions in a text turn and groups that do not fit the prefill buffers are refused before
  anything is written.

Where a row's bits depend on the row count of a long-row GEMM the first two are not properties of the default build
(OraRtx.observe_batch_exact): on SM 12.0 cuBLASLt's split-K is switched off for this file (the program's structure
is what is tested there).
"""
import dataclasses
import os

import numpy as np
import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER and CAP in ((12, 0), (11, 0), (10, 0))),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 12.0, SM 11.0 or SM 10.0 GPU")

CAMS = ((450, 600),) * 3
N = 4
REPEATS = int(os.environ.get("FRT_TEST_OBS_BATCH_REPEATS", "3"))
# SM 11.0's long-row kernels give a row other bits from the rows of four sessions on (a shared observation of two or
# three sessions is each session's own there; the route scores of four differ in their last bits)
MAX_OBSERVED = 3 if CAP == (11, 0) else 4


def _fits(group):
    if len(group) > MAX_OBSERVED:
        pytest.skip("on this card a shared observation of this many sessions is not each session's own, bit for bit")


def _program():
    if CAP == (10, 0):
        from flash_rt.models.ora.pipeline_sm100 import OraSm100 as Program
        return Program
    if CAP == (11, 0):               # the SM 10.0 program's kernels, built for sm_110a: what this file measures here
        from flash_rt.models.ora.pipeline_thor import OraThor

        class Measured(OraThor):
            observe_batch_exact = True
            tail_batch_exact = True
        return Measured
    from flash_rt.models.ora.program_rtx import OraRtx

    class NoSplitK(OraRtx):          # the long-row GEMMs without cuBLASLt's split-K: a row's bits at any row count
        @staticmethod
        def options():
            o = OraRtx.options()
            return dataclasses.replace(o, linear=dataclasses.replace(o.linear, lt_split_k=0))
    return NoSplitK


def _frames(seed):
    rng = np.random.default_rng(seed)
    return [np.kron(rng.integers(0, 256, (15, 20, 3), dtype=np.uint8), np.ones((30, 30, 1), np.uint8)) for _ in CAMS]


def _state(seed):
    s = np.zeros(20, np.float32)
    s[[3, 7, 13, 17]] = 1.0
    return s + 0.01 * np.random.default_rng(1000 + seed).standard_normal(20).astype(np.float32)


def _turn(m, route):
    m.act() if m.L.is_action(route) else m.think_spec()


def _episode(m, s, i):
    """Session s into its own episode: an opening turn and 2 + i steady ones."""
    m.activate(s)
    m.reset_session(seed=100 + i)
    _turn(m, m.observe(_frames(i), _state(i), prompt=("turn the mug right side up", "put the block in the bowl")[i % 2]))
    for k in range(2 + i):
        _turn(m, m.observe(_frames(10 * i + k + 1), _state(10 * i + k + 1)))
    m.deactivate()


@pytest.fixture(scope="module")
def model():
    Program = _program()
    probe = Program.turn_rows_for
    from flash_rt.models.ora.layout import OraLayout
    rows = probe(OraLayout(POLICY), CAMS)                  # (the default buffers: one turn and its prompt)
    m = Program(POLICY, DRAFTER, max_seq=8192, camera_shapes=CAMS, max_turn_rows=N * rows)
    m.capture_all()
    if not m.observe_batch_exact:
        pytest.skip("this build's long rows give a row bits that depend on the row count (observe_batch_exact)")
    return m


@pytest.fixture(scope="module")
def sessions(model):
    m = model
    S = [m.new_session(seed=100 + i) for i in range(N)]
    for i, s in enumerate(S):
        _episode(m, s, i)
    torch.cuda.synchronize()
    return S


def _parked(s):
    n = s.rows
    return dict(conv=s.dec["conv_state"].clone(), rec=s.dec["rec_state"].clone(), kv_len=s.dec["kv_len"].clone(),
                pos=s.dec["pos"].clone(), k=s.k[:, :n].clone(), v=s.v[:, :n].clone(), rows=n, host_len=s.host_len,
                model={k: v.clone() for k, v in s.model.items()},
                host={k: v for k, v in s.host.items() if k != "_think"})


def _same(a, b):
    if torch.is_tensor(a):
        return a.shape == b.shape and bool(torch.equal(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


@pytest.fixture(scope="module")
def solo(model, sessions):
    """Per session: (capsule before, route, route scores, parked state) of its own observe() of the test frames."""
    m, out = model, []
    for i, s in enumerate(sessions):
        m.activate(s)
        cap = m.capsule()
        r = m.observe(_frames(500 + i), _state(500 + i))
        sc = m.route_scores[0, : m.n_route].clone()
        m.deactivate()
        out.append((cap, int(r), sc, _parked(s)))
        m.activate(s)
        m.restore(cap)
        m.deactivate()
    torch.cuda.synchronize()
    return out


def _back(m, sessions, solo, group):
    for i in group:
        m.activate(sessions[i])
        m.restore(solo[i][0])
    m.deactivate()


@pytest.mark.parametrize("group", [[0, 1], [3, 2], [0, 1, 2], [3, 1, 0], [0, 1, 2, 3], [2, 0, 3, 1]])
def test_batch_equals_solo(model, sessions, solo, group):
    m = model
    _fits(group)
    ss = [sessions[i] for i in group]
    info = []
    try:
        routes = m.observe_batch(ss, [_frames(500 + i) for i in group], [_state(500 + i) for i in group], info=info)
        torch.cuda.synchronize()
        order = sorted(range(len(group)), key=lambda j: ss[j].index)
        for j, i in enumerate(group):
            _, r, sc, st = solo[i]
            assert int(routes[j]) == r, (group, i)
            assert torch.equal(m.batch_route[order.index(j), : m.n_route], sc), (group, i)
            assert _same(st, _parked(sessions[i])), (group, i)
            assert info[j]["turn_rows"] == st["host"]["turn_rows"]
            assert info[j]["sampling"] == (float(st["model"]["temp"]), int(st["model"]["repeat_slot"]))
    finally:
        _back(m, sessions, solo, group)


@pytest.mark.parametrize("group", [[0, 1, 2, 3], [3, 1, 0], [1, 2]])
def test_batch_repeated_equals_solo(model, sessions, solo, group):
    """The same batch again and again (its graph replayed; with DecoderOptions.seg_parallel the runs' state kernels
    side by side): every time each session's own turn. FRT_TEST_OBS_BATCH_REPEATS=200 is the stress run for a change
    of the pass's structure."""
    m = model
    _fits(group)
    ss = [sessions[i] for i in group]
    order = sorted(range(len(group)), key=lambda j: ss[j].index)
    for rep in range(REPEATS):
        try:
            routes = m.observe_batch(ss, [_frames(500 + i) for i in group], [_state(500 + i) for i in group])
            torch.cuda.synchronize()
            for j, i in enumerate(group):
                _, r, sc, st = solo[i]
                assert int(routes[j]) == r, (rep, group, i)
                assert torch.equal(m.batch_route[order.index(j), : m.n_route], sc), (rep, group, i)
                assert _same(st, _parked(sessions[i])), (rep, group, i)
        finally:
            _back(m, sessions, solo, group)


def test_action_turn_after_a_batch_equals_solo(model, sessions, solo):
    """observe_batch, then each session's own act(): the tokens and actions of observe() + act()."""
    m, group = model, [0, 1]
    ref = []
    for i in group:
        m.activate(sessions[i])
        r = m.observe(_frames(500 + i), _state(500 + i))
        assert m.L.is_action(r)
        a = m.act()
        ref.append((list(a.tokens), np.asarray(a.actions).copy()))
        m.restore(solo[i][0])
    m.deactivate()
    try:
        m.observe_batch([sessions[i] for i in group], [_frames(500 + i) for i in group], [_state(500 + i) for i in group])
        for j, i in enumerate(group):
            m.activate(sessions[i])
            a = m.act()
            assert list(a.tokens) == ref[j][0] and np.array_equal(np.asarray(a.actions), ref[j][1])
    finally:
        _back(m, sessions, solo, group)


@pytest.mark.parametrize("tail", ["each", "together"])
@pytest.mark.parametrize("group", [[0, 1], [3, 1, 2], [0, 1, 2, 3]])
def test_shared_step_on_parked_sessions_equals_solo(model, sessions, solo, group, tail):
    """A whole robot step without binding a session -- observe_batch, act_batch, then the sessions' tails, each on
    its own buffers (act_finish_parked) or all in one pass (act_finish_batch, where the program's short rows give
    a row the same bits at both row counts) -- against observe() + act(): the tokens, the actions and the state it
    leaves; and again, so that the tail graphs are replayed too."""
    m = model
    if tail == "together" and not m.tail_batch_exact:
        pytest.skip("this build's short rows give a row bits that depend on the row count (tail_batch_exact)")
    _fits(group)
    if len(m.batch_graphs) == 0:
        m.capture_action_batches([m.new_session(seed=50 + i) for i in range(N)])
    ref = []
    for i in group:
        m.activate(sessions[i])
        r = m.observe(_frames(500 + i), _state(500 + i))
        assert m.L.is_action(r)
        a = m.act()
        m.deactivate()
        ref.append((list(a.tokens), np.asarray(a.actions).copy(), _parked(sessions[i])))
        m.activate(sessions[i])
        m.restore(solo[i][0])
    m.deactivate()
    ss = [sessions[i] for i in group]
    try:
        for _ in range(3):
            m.observe_batch(ss, [_frames(500 + i) for i in group], [_state(500 + i) for i in group])
            out = m.act_batch(ss)
            if tail == "together":
                m.act_finish_batch(ss)
            else:
                for s in ss:
                    m.act_finish_parked(s)
            torch.cuda.synchronize()
            assert m.active is None
            for j, i in enumerate(group):
                assert list(out[j].tokens) == ref[j][0] and np.array_equal(np.asarray(out[j].actions), ref[j][1])
                assert _same(ref[j][2], _parked(sessions[i])), (group, i)
            _back(m, sessions, solo, group)
    finally:
        _back(m, sessions, solo, group)


@pytest.mark.parametrize("group", [[0, 1], [3, 1, 2], [0, 1, 2, 3]])
def test_tails_in_one_pass_equal_each_on_its_own(model, sessions, solo, group):
    """After each session's own observation and their shared action turn: the tails in one pass (act_finish_batch,
    then again from the group's graph) leave every session the state of its own tail (act_finish_parked)."""
    m = model
    if not m.tail_batch_exact:
        pytest.skip("this build's short rows give a row bits that depend on the row count (tail_batch_exact)")
    if len(m.batch_graphs) == 0:
        m.capture_action_batches([m.new_session(seed=50 + i) for i in range(N)])
    ss, left = [sessions[i] for i in group], []
    try:
        for tail in ("each", "together", "together", "together"):
            for i in group:
                m.activate(sessions[i])
                assert m.L.is_action(m.observe(_frames(500 + i), _state(500 + i)))
            m.deactivate()
            out = m.act_batch(ss)
            if tail == "each":
                for s in ss:
                    m.act_finish_parked(s)
            else:
                m.act_finish_batch(ss)
            torch.cuda.synchronize()
            left.append(([list(o.tokens) for o in out], [_parked(sessions[i]) for i in group]))
            _back(m, sessions, solo, group)
        for toks, states in left[1:]:
            assert toks == left[0][0]
            for j, i in enumerate(group):
                assert _same(left[0][1][j], states[j]), (group, i)
    finally:
        _back(m, sessions, solo, group)


def test_shared_tails_back_to_back(model, sessions, solo):
    """Two groups' tails one right after the other, nothing waited for in between: the second group's graph is
    captured while the first group's kernels may still run on the streams its sessions' state kernels share
    (DecoderOptions.bound_parallel). The states are those of each session's own tail, again and again."""
    m = model
    if not m.tail_batch_exact:
        pytest.skip("this build's short rows give a row bits that depend on the row count (tail_batch_exact)")
    if len(m.batch_graphs) == 0:
        m.capture_action_batches([m.new_session(seed=50 + i) for i in range(N)])
    group, left = [0, 1, 2, 3], []
    pairs = ([sessions[0], sessions[1]], [sessions[2], sessions[3]])
    try:
        for tail in ("each", "together", "together", "together", "together"):
            for i in group:
                m.activate(sessions[i])
                assert m.L.is_action(m.observe(_frames(500 + i), _state(500 + i)))
            m.deactivate()
            for ss in pairs:
                m.act_batch(ss)
            if tail == "each":
                for s in sessions:
                    m.act_finish_parked(s)
            else:
                m.__dict__.pop("_tail_batch_g", None)        # (each round captures both groups anew)
                for ss in pairs:
                    m.act_finish_batch(ss)
            torch.cuda.synchronize()
            left.append([_parked(sessions[i]) for i in group])
            _back(m, sessions, solo, group)
        for states in left[1:]:
            for j, i in enumerate(group):
                assert _same(left[0][j], states[j]), i
    finally:
        _back(m, sessions, solo, group)


@pytest.mark.parametrize("group", [[0, 1, 2, 3], [3, 1]])
def test_tails_of_a_group_beyond_the_graph_table(model, sessions, solo, group, monkeypatch):
    """A group that finds the table of group graphs full (more groups than OBS_BATCH_GRAPHS: from eleven robots on)
    gets no graph of its own and is not launched kernel by kernel either: act_finish_batch runs each session's own
    tail graph. The states are those of act_finish_parked, on every card."""
    import flash_rt.models.ora.program_rtx as program
    m = model
    if "tail" not in m.graphs:
        pytest.skip("the program runs without its CUDA graphs")
    if len(m.batch_graphs) == 0:
        m.capture_action_batches([m.new_session(seed=50 + i) for i in range(N)])
    monkeypatch.setattr(program, "OBS_BATCH_GRAPHS", 0)
    held = dict(m.__dict__.get("_tail_batch_g", {}))
    m.__dict__["_tail_batch_g"] = {}
    ss, left = [sessions[i] for i in group], []
    try:
        for tail in ("each", "together", "together"):
            for i in group:
                m.activate(sessions[i])
                assert m.L.is_action(m.observe(_frames(500 + i), _state(500 + i)))
            m.deactivate()
            out = m.act_batch(ss)
            if tail == "each":
                for s in ss:
                    m.act_finish_parked(s)
            else:
                m.act_finish_batch(ss)
            torch.cuda.synchronize()
            left.append(([list(o.tokens) for o in out], [_parked(sessions[i]) for i in group]))
            _back(m, sessions, solo, group)
        assert m.__dict__["_tail_batch_g"] == {}
        for toks, states in left[1:]:
            assert toks == left[0][0]
            for j, i in enumerate(group):
                assert _same(left[0][1][j], states[j]), (group, i)
    finally:
        m.__dict__["_tail_batch_g"] = held
        _back(m, sessions, solo, group)


@pytest.mark.parametrize("kind", ["slots", "tail", "obs"])
def test_one_graph_for_every_group(model, sessions, solo, kind):
    """OraRtx.group_rebind: the graph of a shared pass captured once per group size and pointed at a group's session
    buffers before a replay. For every group of two, three and four among five sessions (the template's own, groups
    that share sessions with it at other positions, groups that share none): from the same states, the pass from
    that one graph leaves every buffer of every session -- in the group and outside it -- bit for bit as the
    group's own graph does. And GraphRebind.check, which a server runs once per graph before serving, refuses a
    capture that is not the template moved to the buffers it is told, and a list of session buffers that leaves out
    one the pass addresses."""
    import itertools
    m, d = model, model.dec
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"):
        pytest.skip("this torch's CUDAGraph does not keep its cudaGraph_t (keep_graph)")
    from flash_rt.models.qwen3_5.pipeline_rtx import HybridDecoderRtx
    if type(d)._tap is HybridDecoderRtx._tap:
        pytest.skip("this program's decoder stores the tapped rows with PyTorch's strided copy, a kernel "
                    "GraphRebind.check refuses: its graphs are not pointed at other sessions")
    tpl = m.L.turn(m.mgrids, None, True, None, None)
    R = len(tpl.ids)
    if kind == "obs" and not (getattr(m, "_prefill_graphs", False) and getattr(d, "dynamic_prefill", False)):
        pytest.skip("this program's shared observation rows are not captured (their kernels read host values)")
    body = {"slots": m._act_batch_slots, "tail": m._act_batch_tail,
            "obs": lambda grp: m._observe_batch_rows(grp, R, tpl.image_rows, [0] * len(grp))}[kind]
    m.deactivate()
    extra = m.__dict__.get("_test_fifth")
    if extra is None:
        extra = m.__dict__["_test_fifth"] = m.new_session(seed=70)
        _episode(m, extra, 1)
    every = list(sessions) + [extra]
    # what is kept, restored and compared of a session: its buffers, the K / V rows up to where a pass on any of
    # these sessions writes (a pass on the wrong session would write at another session's length)
    rows_ = max(s.rows for s in every) + max(R, m.L.horizon) + 16

    def views(s):
        return [t[:, :rows_] if t is s.k or t is s.v else t for t in s.buffers()]

    keep = [t.clone() for s in every for t in views(s)]
    draws = torch.Generator(device=m.dev).manual_seed(5)

    def restore():
        for t, c in zip((t for s in every for t in views(s)), keep):
            t.copy_(c)

    st = torch.cuda.Stream(device=m.dev)

    def capture(grp):
        d.runs_idle()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(g, stream=st):
                body(grp)
            g.instantiate()
        torch.cuda.current_stream().wait_stream(st)
        return g

    def left():                              # the bits of what is kept of every session
        torch.cuda.current_stream().synchronize()
        ints = {2: torch.int16, 4: torch.int32}
        return [t.clone().view(ints[t.element_size()]) if t.is_floating_point() else t.clone()
                for s in every for t in views(s)]

    try:
        for s in every:                      # the draws an action turn reads (act_batch fills them per turn)
            s.q.exponential_(1, generator=draws)
        keep = [t.clone() for s in every for t in views(s)]
        before = left()
        for S in (2, 3, 4):
            if kind == "obs":
                if not m.observe_batch_ok(S):
                    continue
                for k in range(S):
                    d.ids[k * R:(k + 1) * R].copy_(torch.from_numpy(tpl.ids.astype(np.int32)))
                    d.pos3[k * R:(k + 1) * R].copy_(torch.from_numpy(tpl.pos3.astype(np.int32)))
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):      # launched once on the captures' stream: the plans of this size and
                body(every[:S])              # what a kernel keeps per stream
            torch.cuda.current_stream().wait_stream(st)
            key = ("test", kind, S)
            m._group_template(key, every, S, body)          # (checked there against a capture on the last S)
            restore()
            g, rb, only = m._group_g[key]
            assert rb.n_addresses > 0 and only is None
            for grp in itertools.combinations(every, S):
                own = capture(grp)
                own.replay()
                want = left()
                restore()
                assert m._group_replay(key, list(grp))
                have = left()
                restore()
                names = [(s.index, i) for s in every for i in range(len(s.buffers()))]
                diff = [n for n, a, b in zip(names, want, have) if not torch.equal(a, b)]
                assert not diff, (kind, [s.index for s in grp], diff)
                assert any(not torch.equal(a, b) for a, b in zip(want, before))     # (the pass wrote something)
                del own
            # the check a server runs once per graph (both captures on one stream, as there): a capture on other
            # sessions than it is told, sessions in another order, and a session buffer the graph is not told about
            # (it would stay the template's)
            from flash_rt.core.cuda_graph_rebind import GraphRebind
            mine, other = capture(every[:S]), capture(every[-S:])
            bufs = lambda grp: [t for s in grp for t in s.buffers()]
            chk = GraphRebind(mine, bufs(every[:S]))
            assert chk.check(other, bufs(every[-S:])) == chk.n_addresses == rb.n_addresses
            with pytest.raises(RuntimeError, match="parameters differ"):
                chk.check(other, bufs(every[-S:][::-1]))
            with pytest.raises(RuntimeError, match="parameters differ"):
                chk.check(other, bufs(every[:S]))
            reported = 0
            for leave in range(len(every[0].buffers())):
                part = lambda grp: [t for s in grp for i, t in enumerate(s.buffers()) if i != leave]
                short = GraphRebind(mine, part(every[:S]))
                if short.n_addresses == chk.n_addresses:
                    continue                 # (a buffer this pass does not address)
                try:                         # reported where a kernel of the library takes its address;
                    short.check(other, part(every[-S:]))     # PyTorch's functors are not all compared
                except RuntimeError as e:
                    assert "parameters differ" in str(e)
                    reported += 1
            assert reported >= 4             # the DeltaNet states, the K / V rows, the lengths: every pass's
            del mine, other, chk
            # ... and with the host stack under every launch of the library filled with a device address, another one
            # for each capture: what a launch of this library left unset in its parameters would read as an address
            # that differs (they leave nothing: compared as they are). With `unset`, the bytes in which two
            # captures of one group differ are left out besides
            from flash_rt.hardware.blackwell import hybrid_sm120 as hy_
            words = [t.data_ptr() + 64 for t in (torch.zeros(4096, dtype=torch.uint8, device=m.dev) for _ in range(2))]
            with hy_.stack_filled(words[0]) as filled:
                mine = capture(every[:S])
            if filled:
                with hy_.stack_filled(words[1]):
                    again, other = capture(every[:S]), capture(every[-S:])
                assert GraphRebind(mine, bufs(every[:S])).check(other, bufs(every[-S:])) == rb.n_addresses
                chk = GraphRebind(mine, bufs(every[:S]), unset=again)
                assert chk.check(other, bufs(every[-S:])) == chk.n_addresses <= rb.n_addresses
                with pytest.raises(RuntimeError, match="parameters differ"):
                    chk.check(other, bufs(every[:S]))
                del again, other, chk
            del mine
            del m._group_g[key]
    finally:
        restore()
        torch.cuda.synchronize()


def test_session_buffers_list_every_device_tensor(model, sessions):
    """The graph that serves every group is pointed at OraSession.buffers(): a device tensor a session owns is in
    that list, or it is one no shared pass addresses -- the parked drafter context and a text turn's features (text
    turns run one session at a time, on the live buffers)."""
    def walk(x, seen):
        if torch.is_tensor(x):
            if x.is_cuda:
                seen[x.data_ptr()] = x
        elif isinstance(x, dict):
            for v in x.values():
                walk(v, seen)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v, seen)
        elif hasattr(x, "__dict__"):
            for v in vars(x).values():
                walk(v, seen)

    for s in sessions:
        seen = {}
        for name, v in vars(s).items():
            if name not in ("draft", "turn_taps"):
                walk(v, seen)
        listed = s.buffers()
        assert len({t.data_ptr() for t in listed}) == len(listed)
        assert set(seen) == {t.data_ptr() for t in listed}


def test_torch_graphs_keep_their_blas_workspace(model, sessions):
    """The FSQ decode and the vision tower are CUDA graphs of torch operations on cuBLAS. PyTorch gives cuBLAS a
    workspace per stream (its streams are a pool of 32, handed out in turn) and frees a stream's when a graph
    captured on it is destroyed. A graph that held the address of a workspace from ordinary memory would go on
    writing its scratch there. Here graphs are captured on every stream of the pool and destroyed, and memory is
    then allocated on those streams (the allocator hands a stream's freed blocks back to that stream first): it
    stays as written while the model's graphs replay."""
    m = model
    x = torch.zeros(8, device=m.dev)
    streams = [torch.cuda.Stream(device=m.dev) for _ in range(40)]
    graphs = []
    for st in streams:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=st):
            x.add_(1)
        graphs.append(g)
    torch.cuda.synchronize()
    del graphs, g
    soak = []
    for st in streams:
        with torch.cuda.stream(st):        # (cuBLAS workspaces: 32 MiB by default, 128 KiB in the small setting)
            soak += [torch.zeros(n, dtype=torch.uint8, device=m.dev) for n in (32 << 20, 128 << 10)]
    torch.cuda.synchronize()
    m.deactivate()
    for _ in range(3):
        m.fsq.tokens.copy_(sessions[0].model["tokens"])
        m.fsq.decode()
        m.graphs["vision"].replay()
    torch.cuda.synchronize()
    assert not any(bool(t.any()) for t in soak)


def test_text_route_after_a_batch_equals_solo(model):
    """Two sessions with the same history; one observes alone, the other in a batch, both are sent down the text
    route: the same text and the same turn after it (the batch handed the session its rows' features)."""
    m, L = model, model.L
    a, b, c = (m.new_session(seed=7), m.new_session(seed=7), m.new_session(seed=8))
    for s in (a, b):
        _episode(m, s, 1)
    _episode(m, c, 2)
    fr, st = _frames(900), _state(900)

    def text_then_turn():
        m.route_tok.fill_(L.think)                     # (the model's route was the action: the text is forced)
        out = [list(m.think_spec().tokens)]
        r = m.observe(_frames(901), _state(901))
        out += [int(r), m.route_scores[0, : m.n_route].clone()]
        m.deactivate()
        return out

    m.activate(a)
    m.observe(fr, st)
    ref = text_then_turn()
    is_action = L.is_action
    L.is_action = lambda t: False                      # the batch keeps every session's features, as for a text route
    try:
        m.observe_batch([b, c], [fr, _frames(902)], [st, _state(902)])
    finally:
        L.is_action = is_action
    assert b.turn_taps is not None
    m.activate(b)
    got = text_then_turn()
    assert len(ref[0]) >= 8
    assert got[0] == ref[0] and got[1] == ref[1] and torch.equal(got[2], ref[2])


def test_refused_before_anything_is_written(model, sessions):
    m = model
    fresh = m.new_session(seed=1)
    before = [_parked(s) for s in sessions[:2]]
    with pytest.raises(ValueError, match="steady robot turns"):
        m.observe_batch([sessions[0], fresh], [_frames(1), _frames(2)], [_state(1), _state(2)])
    with pytest.raises(ValueError, match="2..4 sessions"):
        m.observe_batch([sessions[0]], [_frames(1)], [_state(1)])
    bad = [f[:, :-1] for f in _frames(3)]
    with pytest.raises(ValueError):
        m.observe_batch(sessions[:2], [_frames(1), bad], [_state(1), _state(2)])
    assert all(_same(x, _parked(s)) for x, s in zip(before, sessions[:2]))


def test_a_new_session_holds_no_junk_past_its_rows(model):
    """A shared observation runs its long-row attention on the sessions' own K / V buffers and loads them in whole
    tiles: the slots past a session's rows are read too, and a masked value that is not finite still gives NaN
    (0 x NaN). So a new session's caches are zeros, whatever the memory they are given held before."""
    m = model
    junk = [torch.full_like(t, float("nan")) for t in (m.dec.k_cache, m.dec.v_cache)]
    del junk                                 # the allocator hands these blocks to the next request of their size
    s = m.new_session(seed=1)
    assert not bool(s.k.any()) and not bool(s.v.any())


def test_a_group_template_is_captured_again_when_its_check_is_refused_once(model, sessions, monkeypatch):
    """OraRtx._group_template: a check that refuses with "parameters differ" -- a capture that carried, in a parameter
    its launch did not set, what an earlier launch left there -- has both graphs made again, up to
    group_template_tries times; a difference that stays is raised as before."""
    m = model
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"):
        pytest.skip("this torch's CUDAGraph does not keep its cudaGraph_t (keep_graph)")
    from flash_rt.core.cuda_graph_rebind import GraphRebind
    from flash_rt.models.qwen3_5.pipeline_rtx import HybridDecoderRtx
    if type(m.dec)._tap is HybridDecoderRtx._tap:
        pytest.skip("this program's graphs are not pointed at other sessions")
    m.deactivate()
    real, calls = GraphRebind.check, []

    def once(self, *a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("GraphRebind: 16 parameters differ from a capture on other buffers (the test's)")
        return real(self, *a, **k)
    monkeypatch.setattr(GraphRebind, "check", once)
    key = ("test", 2)
    try:
        m._group_template(key, list(sessions), 2, m._act_batch_slots)
        assert len(calls) == 2 and key in m._group_g

        def always(self, *a, **k):
            calls.append(1)
            raise RuntimeError("GraphRebind: 1 parameters differ from a capture on other buffers (the test's)")
        monkeypatch.setattr(GraphRebind, "check", always)
        del m._group_g[key]
        calls.clear()
        with pytest.raises(RuntimeError, match="parameters differ"):
            m._group_template(key, list(sessions), 2, m._act_batch_slots)
        assert len(calls) == m.group_template_tries and key not in m._group_g
    finally:
        m.__dict__.get("_group_g", {}).pop(key, None)
