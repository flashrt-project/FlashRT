"""Episode sessions of one OraRtx: one set of weights, kernels and CUDA graphs, N episode states.

The kernels and the captured graphs address the episode state through fixed buffers (the live buffers of the model and
its decoder). A session is that state while another episode holds the live buffers: `OraRtx.activate(session)` parks
the active session (device copies in stream order) and loads the given one, so the same graphs then run that episode.
Nothing else changes: a session that is activated, runs units and is parked computes exactly what it would compute
alone.

State of an episode (every item is parked; tests/test_ora_rtx_sessions.py compares interleaved sessions with solo runs
bit for bit and fails when an item is left out):
  decoder   conv_state, rec_state, kv_len, pos, host_len, the K / V rows [0, kv_len)
  program   preserved_len / _end, opening, turn_rows, decode_start, the action sampling state (base and adaptive
            temperature, repeat guard, previous tokens), the route token, a text turn's host progress
  vision    the tower output of the last encoded frames (a re-sent frame reuses it)
  drafter   rings, ring positions, anchor, drafts: only text turns use them, so they follow the sessions lazily
            (own_drafter: parked / loaded when another session starts or continues a text turn)
  random    the device generator's state when the session has its own stream (seeded per episode)

Switching is allowed between units: observe() (followed at once by think_begin() on a text route), act(),
think_round(), think_end().

Action turns of several sessions can share their weight passes (OraRtx.act_batch): the batch runs on the sessions'
parked state directly (no session is active meanwhile, nothing is copied), one row per session.
"""
from __future__ import annotations

import torch

_DEC = ("conv_state", "rec_state", "kv_len", "pos")
_MODEL = ("temp", "prev", "repeat_slot", "triggered", "tokens", "route_tok")
_HOST = ("preserved_len", "preserved_end", "opening", "turn_rows", "decode_start", "t_base", "_think")
_DRAFT = ("ring_pos", "anchor", "anchor_pos", "drafts")
_NO_POS = -(1 << 30)


def _rings(D):
    k, v = D.ring_k, D.ring_v
    return (list(k) if isinstance(k, (list, tuple)) else [k]) + (list(v) if isinstance(v, (list, tuple)) else [v])


class _Refs:
    """A parked session's state under the decoder's names (HybridDecoderRtx.rows(bound=...))."""

    def __init__(self, s):
        self.conv_state, self.rec_state = s.dec["conv_state"], s.dec["rec_state"]
        self.kv_len, self.pos = s.dec["kv_len"], s.dec["pos"]
        self.k_cache, self.v_cache = s.k, s.v


class OraSession:
    """A parked episode state of model m (fresh: the state reset() leaves)."""

    def __init__(self, m, seed: int | None = None):
        d = m.dec
        self.index = m._n_sessions = getattr(m, "_n_sessions", -1) + 1     # creation order (batch row order)
        self.dec = {k: torch.zeros_like(getattr(d, k)) for k in _DEC}
        self.model = {k: torch.zeros_like(getattr(m, k)) for k in _MODEL}
        self.model["temp"].fill_(m.t_base0)
        self.model["prev"].fill_(-1)
        self.model["repeat_slot"].fill_(m.L.horizon - 1)
        # rows [0, self.rows) are this episode's. The rows past them are read too: the long-row attention of a shared
        # observation runs on these buffers and loads keys and values in whole tiles, and a masked value still goes
        # through 0 x value, which is NaN for one that is not finite
        self.k = torch.zeros_like(d.k_cache)
        self.v = torch.zeros_like(d.v_cache)
        self.rows = 0
        self.host_len = 0
        self.vision = torch.zeros_like(m.vision.result)
        self.host = dict(preserved_len=0, preserved_end=0, opening=True, turn_rows=0, decode_start=0,
                         t_base=m.t_base0, _think=None)
        self.refs = _Refs(self)
        # the sample / guard draws of one action turn (OraRtx.act_batch draws them from this session's stream)
        self.q = torch.zeros(2 * (m.L.horizon - 1), 1, m.k_action, dtype=torch.float32, device=m.dev)
        self.draft = None                           # parked drafter context (its buffers: reserve_drafter)
        self.draft_fresh = True                     # ... not yet written: the context starts empty
        self.rng = None
        self.dev = m.dev
        self.reseed(seed)

    def buffers(self):
        """The device buffers a kernel launched on this parked session may address, in a fixed order (what a CUDA
        graph of a group of sessions is pointed at: OraRtx.group_rebind)."""
        return ([self.dec[k] for k in _DEC] + [self.model[k] for k in _MODEL]
                + [self.k, self.v, self.vision, self.q])

    def reseed(self, seed: int | None):
        """Its own random stream from seed (None: the process-wide device generator, shared)."""
        if seed is None:
            self.rng = None
            return
        keep = torch.cuda.get_rng_state(self.dev)
        with torch.cuda.device(self.dev):
            torch.cuda.manual_seed(int(seed))
        self.rng = torch.cuda.get_rng_state(self.dev)
        torch.cuda.set_rng_state(keep, self.dev)

    def clear(self, m):
        """Back to the fresh state (parked)."""
        for t in self.dec.values():
            t.zero_()
        for k, t in self.model.items():
            t.zero_()
        self.model["temp"].fill_(m.t_base0)
        self.model["prev"].fill_(-1)
        self.model["repeat_slot"].fill_(m.L.horizon - 1)
        self.rows = self.host_len = 0
        self.host = dict(preserved_len=0, preserved_end=0, opening=True, turn_rows=0, decode_start=0,
                         t_base=m.t_base0, _think=None)
        self.draft_fresh = True

    def nbytes(self) -> int:
        ts = list(self.dec.values()) + list(self.model.values()) + [self.k, self.v, self.vision]
        if self.draft is not None:
            ts += self.draft["rings"] + [self.draft[k] for k in _DRAFT]
        return sum(t.numel() * t.element_size() for t in ts)


def park(m, s: OraSession):
    """The live episode state -> s."""
    d = m.dec
    n = int(d.kv_len.item())                         # waits for the stream: the unit's last kernels are done
    for k in _DEC:
        s.dec[k].copy_(getattr(d, k))
    for k in _MODEL:
        s.model[k].copy_(getattr(m, k))
    s.k[:, :n].copy_(d.k_cache[:, :n])
    s.v[:, :n].copy_(d.v_cache[:, :n])
    s.rows, s.host_len = n, d.host_len
    s.vision.copy_(m.vision.result)
    s.host = {k: getattr(m, k, 0) for k in _HOST}
    if s.rng is not None:
        s.rng = torch.cuda.get_rng_state(m.dev)


def load(m, s: OraSession):
    """s -> the live episode state."""
    d = m.dec
    for k in _DEC:
        getattr(d, k).copy_(s.dec[k])
    for k in _MODEL:
        getattr(m, k).copy_(s.model[k])
    n = s.rows
    d.k_cache[:, :n].copy_(s.k[:, :n])
    d.v_cache[:, :n].copy_(s.v[:, :n])
    d.host_len = s.host_len
    m.vision.result.copy_(s.vision)
    for k in _HOST:
        setattr(m, k, s.host[k])
    if s.rng is not None:
        torch.cuda.set_rng_state(s.rng, m.dev)


def _fresh_drafter(D):
    for t in _rings(D):
        t.zero_()
    D.ring_pos.fill_(_NO_POS)
    for k in ("anchor", "anchor_pos", "drafts"):
        getattr(D, k).zero_()


def reserve_drafter(m, s: OraSession):
    """The buffers of s's parked drafter context, made now. OraRtx.new_session() calls it: a session made before serving
    then never asks the device for memory when its context is first parked -- in a server that allocation fell into a
    request (another session's text turn), and a device allocation beside a loaded card was seen to hold every CUDA
    call of the process for seconds."""
    D = getattr(m, "drafter", None)
    if D is not None and s.draft is None:
        s.draft = {"rings": [torch.empty_like(t) for t in _rings(D)],
                   **{k: torch.empty_like(getattr(D, k)) for k in _DRAFT}}


def own_drafter(m, s: OraSession):
    """The drafter context becomes s's: the owner's is parked, s's is loaded (fresh when it has none)."""
    D, o = m.drafter, m.draft_owner
    if o is not None and o is not s:
        reserve_drafter(m, o)                       # (a session made by hand, without new_session())
        for dst, src in zip(o.draft["rings"], _rings(D)):
            dst.copy_(src)
        for k in _DRAFT:
            o.draft[k].copy_(getattr(D, k))
        o.draft_fresh = False
    if s.draft_fresh:
        _fresh_drafter(D)
    else:
        for dst, src in zip(_rings(D), s.draft["rings"]):
            dst.copy_(src)
        for k in _DRAFT:
            getattr(D, k).copy_(s.draft[k])
    m.draft_owner = s


def renew(m, s: OraSession | None, seed: int | None):
    """After reset() on the active session s: a fresh drafter context and random stream (a new episode)."""
    if s is None:
        return
    if m.drafter is not None:
        if m.draft_owner is s:
            _fresh_drafter(m.drafter)
        s.draft_fresh = True
    s.reseed(seed)
    if s.rng is not None:
        torch.cuda.set_rng_state(s.rng, m.dev)
