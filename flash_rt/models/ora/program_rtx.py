"""Ora robot policy on RTX SM120: one resident episode, the official streaming semantics, native kernels.

A turn starts with an observation (3 cameras + 20-d state): the turn's 917 rows (opening turn: + prompt) are
appended to the hybrid decoder after the preserved context. The first generated token is the route: a greedy argmax
of FP32 scores restricted to [<think>, 4096 action ids, <|robot_task_done|>].

* action route: 5 FSQ tokens (slot 0 = the route token, greedy; slots 1-4 top-25 sampling at the adaptive action
  temperature, with the progressive repeat guard), appended as 4 single rows + one 3-row tail
  [token 4, <|im_end|>, \\n]; then the turn is evicted from attention (K/V length and positions return to the
  preserved prefix). The DeltaNet state is never rolled back: it absorbs every row, as the official runtime does.
* text route: greedy text (ids < 248077 or task-done, BF16-rounded logits) until <|im_end|>, then \\n; the turn is
  preserved.

Device counters: decoder ``kv_len`` (K/V rows, = preserved + transient) and ``pos`` (rotary position of the next
text row). Host mirrors: ``preserved_len`` / ``preserved_end``.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from flash_rt import hybrid_sm120 as hy
from flash_rt.models.ora.fsq import FsqDecoder
from flash_rt.models.ora.image_rtx import CameraPrep
from flash_rt.models.ora.layout import OraLayout
from flash_rt.models.qwen3_5.pipeline_rtx import HybridDecoderRtx
from flash_rt.models.qwen3_5.vision_rtx import VisionTowerRtx
from flash_rt.models.qwen3_5.weights_rtx import load_decoder

BF16, F32, I32, I64 = torch.bfloat16, torch.float32, torch.int32, torch.int64


def _p(t: torch.Tensor) -> int:
    return t.data_ptr()


@dataclass
class TurnResult:
    route: str                      # "action" | "text" | "done"
    tokens: list                    # action tokens (5) or generated text tokens (incl. the route token)
    actions: np.ndarray | None = None
    timing: dict = field(default_factory=dict)
    repeat_triggered: bool = False


def select_index(scores: torch.Tensor, temp: torch.Tensor, top_k: int) -> torch.Tensor:
    """The official sampler: greedy at T == 0, else top-k of (scores - max) / T, one multinomial draw."""
    g = scores.argmax(-1)
    if top_k == 1:
        return g
    gs = scores.gather(-1, g.unsqueeze(-1))
    vals, idx = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1) if top_k else (scores, None)
    div = torch.where(temp > 0, temp, torch.ones_like(temp))
    p = torch.softmax((vals.float() - gs.float()) / div, -1)
    s = torch.multinomial(p, 1).squeeze(-1)
    sel = s if idx is None else idx.gather(-1, s.unsqueeze(-1)).squeeze(-1)
    return torch.where(temp == 0, g, sel)


class OraRtx:
    def __init__(self, policy_dir, drafter_dir=None, max_seq: int = 16384, camera_hw=(450, 600),
                 action_temperature: float = 0.05, action_top_k: int = 25, max_text_tokens: int = 2048,
                 device="cuda"):
        t0 = time.perf_counter()
        self.dir = Path(policy_dir)
        self.dev = torch.device(device)
        self.L = L = OraLayout(policy_dir)
        self.taps = ()
        if drafter_dir is not None:
            self.taps = tuple(json.loads((Path(drafter_dir) / "config.json").read_text())["dflash_config"]
                              ["target_layer_ids"])
        w = load_decoder(policy_dir, device)
        self.w = w
        self.dec = HybridDecoderRtx(w, max_seq=max_seq, prefill_chunk=1024, taps=self.taps, device=device)
        self.g = w.geo
        H = self.g.hidden
        # cameras -> patches -> vision tower (shared input buffer)
        self.prep = CameraPrep(len(L.CAMERAS), camera_hw[0], camera_hw[1], L.patch, L.merge, L.tpatch, device)
        self.grid = (self.prep.gh // L.merge, self.prep.gw // L.merge)
        self.vision = VisionTowerRtx(policy_dir, len(L.CAMERAS), (self.prep.gh, self.prep.gw), device)
        self.vision.inp = self.prep.patches
        # restricted heads: rows [<think>, actions..., done] of lm_head (BF16), padded to 16 rows; FP32 scores
        from flash_rt.models.qwen3_5.reference_torch import Checkpoint
        ck = Checkpoint(policy_dir)
        lm = ck.get("lm_head.weight", "cpu")
        rid = torch.from_numpy(L.route_ids)
        nr = (len(rid) + 15) // 16 * 16
        rw = torch.zeros(nr, H, dtype=BF16)
        rw[: len(rid)] = lm[rid]
        self.route_w = rw.to(self.dev)
        del lm
        mk = lambda N, off: hy.Linear([hy.PackedWeight(hy.BF16, hy._flat(self.route_w[off:off + N]), None, N, H,
                                                         [(N, 1.0)])], 16, self.dec.scratch, device=self.dev)
        self.route_head = mk(nr, 0)
        self.action_head = mk(L.n_action, 1)            # rows 1..4096 = the action ids, contiguous
        self.n_route = len(rid)
        self.route_scores = torch.zeros(1, nr, dtype=F32, device=self.dev)
        self.action_scores = torch.zeros(1, L.n_action, dtype=F32, device=self.dev)
        self.fsq = FsqDecoder(self.dir / "action_tokenizer.pt", L.action0, device)
        # sampling state (device): adaptive temperature, repeat guard
        self.k_action = action_top_k
        self.t_base = action_temperature
        self.temp = torch.full((), action_temperature, dtype=F32, device=self.dev)
        self.prev = torch.full((L.horizon,), -1, dtype=I64, device=self.dev)
        self.repeat_slot = torch.full((), L.horizon - 1, dtype=I64, device=self.dev)
        self.triggered = torch.zeros((), dtype=torch.bool, device=self.dev)
        self.tokens = torch.zeros(L.horizon, dtype=I64, device=self.dev)
        self.route_tok = torch.zeros((), dtype=I64, device=self.dev)
        self.action_ids = torch.arange(L.action0, L.action0 + L.n_action, dtype=I64, device=self.dev)
        self.route_ids_dev = torch.from_numpy(L.route_ids).to(self.dev)
        self.tail_ids = torch.tensor([L.im_end, L.newline], dtype=I32, device=self.dev)
        self.host_tok = torch.zeros(L.horizon + 2, dtype=I64, pin_memory=True)
        self.max_text = max_text_tokens
        # text head mask (ids >= text_vocab except done)
        self.text_mask = torch.zeros(self.g.vocab, dtype=torch.bool, device=self.dev)
        self.text_mask[L.text_vocab:] = True
        self.text_mask[L.done] = False
        self.frames_host = torch.zeros(len(L.CAMERAS), camera_hw[0], camera_hw[1], 3, dtype=torch.uint8,
                                       pin_memory=True)
        self.graphs = {}
        self.reset()
        torch.cuda.synchronize()
        self.load_s = time.perf_counter() - t0

    # ------------------------------------------------------------------------------------------ episode state
    def reset(self):
        self.dec.reset()
        self.preserved_len = 0
        self.preserved_end = 0
        self.opening = True
        self.temp.fill_(self.t_base)
        self.prev.fill_(-1)
        self.repeat_slot.fill_(self.L.horizon - 1)
        self.triggered.zero_()

    def _set_len(self, n: int):
        self.dec.kv_len.fill_(n)
        self.dec.host_len = n

    # ------------------------------------------------------------------------------------------ pieces
    def _vision(self):
        self.prep.run()
        return self.vision.forward()

    def capture_vision(self):
        s = torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._vision()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                self._vision()
        torch.cuda.current_stream().wait_stream(s)
        self.graphs["vision"] = g

    def _final_norm_row(self, src_row: int, rows: int = 1):
        d, g = self.dec, self.g
        if src_row:
            d.h[:rows].copy_(d.h[src_row:src_row + rows])
        hy.call("frt_hy_rmsnorm", _p(d.h), g.hidden, _p(self.w.final_norm), _p(d.hn), g.hidden, rows, g.hidden,
                g.eps, 1.0, torch.cuda.current_stream().cuda_stream, 1)

    def _guard(self, scores: torch.Tensor, slot: int, candidate: torch.Tensor, temp, top_k) -> torch.Tensor:
        """Progressive repeat guard (official _select_guarded_action_token) on action-index scores [1, 4096]."""
        prefix = (self.tokens[:slot] == self.prev[:slot]).all() if slot else torch.ones((), dtype=torch.bool,
                                                                                         device=self.dev)
        active = (self.repeat_slot == slot) & prefix & (candidate == self.prev[slot])
        blocked = active & (self.action_ids == self.prev[slot])
        rep = select_index(scores.masked_fill(blocked, float("-inf")), temp, top_k).reshape(1)
        self.triggered.logical_or_(active)
        return torch.where(active, self.action_ids.index_select(0, rep).reshape(()), candidate)

    def _append_rows(self, R: int):
        """Append R rows whose token ids are in dec.ids[:R] at positions dec.pos .. (text rows)."""
        d = self.dec
        hy.call("frt_hy_embed", _p(d.ids), _p(self.w.embed), _p(d.h), self.g.hidden, R, self.g.hidden,
                torch.cuda.current_stream().cuda_stream, 1)
        d.run(d.rows(R, hy.COMMIT))
        d.kv_len.add_(R)
        d.pos.add_(R)

    def _action_program(self):
        """Slots 1..4 and the tail, from self.tokens[0] (the guarded route token); device only."""
        d, zero = self.dec, torch.zeros((), dtype=F32, device=self.dev)
        for s in range(1, self.L.horizon):
            d.ids[:1].copy_(self.tokens[s - 1:s].to(I32))
            self._append_rows(1)
            self._final_norm_row(0)
            self.action_head(d.hn, self.action_scores, 1, hy.EPI_F32)
            cand = self.action_ids.index_select(0, select_index(self.action_scores, self.temp, self.k_action)
                                                .reshape(1)).reshape(())
            self.tokens[s] = self._guard(self.action_scores, s, cand, self.temp, self.k_action)
        self.fsq.tokens.copy_(self.tokens)
        d.ids[:1].copy_(self.tokens[-1:].to(I32))
        d.ids[1:3].copy_(self.tail_ids)
        self._append_rows(3)

    def capture_action(self):
        s = torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream())
        snap = self._snapshot()
        with torch.cuda.stream(s):
            self._action_program()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                self._action_program()
        torch.cuda.current_stream().wait_stream(s)
        self._restore(snap)
        self.graphs["action"] = g
        self.fsq.capture()

    def _snapshot(self):
        d = self.dec
        return [t.clone() for t in (d.conv_state, d.rec_state, d.kv_len, d.pos, self.temp, self.prev,
                                    self.repeat_slot, self.triggered, self.tokens)]

    def _restore(self, snap):
        d = self.dec
        for dst, src in zip((d.conv_state, d.rec_state, d.kv_len, d.pos, self.temp, self.prev, self.repeat_slot,
                             self.triggered, self.tokens), snap):
            dst.copy_(src)

    # ------------------------------------------------------------------------------------------ turn
    @torch.no_grad()
    def observe(self, images, state: np.ndarray, prompt: str | None = None, timing: dict | None = None):
        """Append an observation turn and select the route token. images: 3 HWC uint8 arrays (or a device
        tensor [3, H, W, 3]). Returns the route token id (host int)."""
        tm = timing if timing is not None else {}
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        d, L = self.dec, self.L
        tpl = L.turn((self.grid,) * len(L.CAMERAS), prompt if self.opening else None)
        ids = L.turn_ids(tpl, state)
        R = len(ids)
        if R > d.Rm:
            raise ValueError(f"turn of {R} rows exceeds the prefill buffer ({d.Rm})")
        if self.preserved_len + R + 2 * L.horizon > d.max_seq:
            raise RuntimeError("token_limit: context full")
        ev[0].record()
        if torch.is_tensor(images):
            self.prep.frames.copy_(images, non_blocking=True)
        else:
            for i, im in enumerate(images):
                self.frames_host[i].numpy()[...] = im
            self.prep.frames.copy_(self.frames_host, non_blocking=True)
        if "vision" in self.graphs:
            self.graphs["vision"].replay()
        else:
            self._vision()
        ev[1].record()
        # rows: token embeddings, image rows from the tower
        d.ids[:R].copy_(torch.from_numpy(ids.astype(np.int32)), non_blocking=True)
        hy.call("frt_hy_embed", _p(d.ids), _p(self.w.embed), _p(d.h), self.g.hidden, R, self.g.hidden,
                torch.cuda.current_stream().cuda_stream, 1)
        tok = self.vision.result
        o = 0
        for row, n in tpl.image_rows:
            d.h[row:row + n].copy_(tok[o:o + n])
            o += n
        d.pos3[:R].copy_(torch.from_numpy((tpl.pos3 + self.preserved_end).astype(np.int32)), non_blocking=True)
        self._set_len(self.preserved_len)
        d.run(d.rows(R, hy.COMMIT, pos3=True))
        d.kv_len.add_(R)
        d.host_len += R
        self.turn_rows = R
        self.decode_start = self.preserved_end + tpl.span
        d.pos.fill_(self.decode_start)
        ev[2].record()
        # route: FP32 restricted scores, greedy; opening turn forced to <think> unless task-done
        self._final_norm_row(R - 1)
        self.route_head(d.hn, self.route_scores, 1, hy.EPI_F32)
        sc = self.route_scores[:, : self.n_route]
        r = sc.argmax(-1).reshape(1)
        tok_route = self.route_ids_dev.index_select(0, r).reshape(())
        self.triggered.zero_()
        guarded = self._guard(sc[:, 1:1 + L.n_action], 0, tok_route, torch.zeros((), dtype=F32, device=self.dev),
                              0)
        is_action = (tok_route >= L.action0) & (tok_route < L.action0 + L.n_action)
        self.route_tok.copy_(torch.where(is_action, guarded, tok_route))
        self.tokens[0] = self.route_tok
        ev[3].record()
        self.host_tok[:1].copy_(self.route_tok.view(1), non_blocking=True)
        torch.cuda.current_stream().synchronize()
        tm["vision_ms"] = ev[0].elapsed_time(ev[1])
        tm["prefill_ms"] = ev[1].elapsed_time(ev[2])
        tm["route_ms"] = ev[2].elapsed_time(ev[3])
        t = int(self.host_tok[0])
        if self.opening and t != L.done:
            t = L.think
            self.route_tok.fill_(t)
        self.opening = False
        return t

    @torch.no_grad()
    def act(self, timing: dict | None = None) -> TurnResult:
        """After an action route: the remaining slots, FSQ decode, eviction."""
        tm = timing if timing is not None else {}
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        ev[0].record()
        if "action" in self.graphs:
            self.graphs["action"].replay()
        else:
            self._action_program()
        ev[1].record()
        chunk = self.fsq.decode()
        ev[2].record()
        self.host_tok[: self.L.horizon].copy_(self.tokens, non_blocking=True)
        host_chunk = chunk.to("cpu", non_blocking=True)
        trig = self.triggered.to("cpu", non_blocking=True)
        torch.cuda.current_stream().synchronize()
        tm["action_ms"] = ev[0].elapsed_time(ev[1])
        tm["fsq_ms"] = ev[1].elapsed_time(ev[2])
        toks = self.host_tok[: self.L.horizon].tolist()
        actions = self.L.action_unnormalize(host_chunk.numpy())
        repeated = bool(trig)
        # adaptive temperature and guard slot for the next action turn; previous tokens
        self.temp.copy_(torch.where(self.triggered, (self.temp + 0.1).clamp(max=1.0),
                                    (self.temp - 0.1).clamp(min=self.t_base)))
        self.repeat_slot.copy_(torch.where(self.triggered, (self.repeat_slot - 1).clamp(min=0),
                                           (self.repeat_slot + 1).clamp(max=self.L.horizon - 1)))
        self.prev.copy_(self.tokens)
        self._finish(preserve=False)
        return TurnResult("action", toks, actions, tm, repeated)

    @torch.no_grad()
    def think(self, on_tokens=None, timing: dict | None = None) -> TurnResult:
        """After a text route (<think>): greedy text until <|im_end|> (then \\n); the turn is preserved."""
        tm = timing if timing is not None else {}
        d, L = self.dec, self.L
        t0 = time.perf_counter()
        out = [int(self.route_tok)]
        cur = out[0]
        hn_logits = torch.zeros(1, self.g.vocab, dtype=F32, device=self.dev)
        while True:
            d.ids[:1].fill_(cur)
            self._append_rows(1)
            self._final_norm_row(0)
            d.head(d.hn, d.logits, 1, hy.EPI_F32)
            lg = d.logits[0, : self.g.vocab].to(BF16).float().masked_fill(self.text_mask, float("-inf"))
            nxt = int(lg.argmax())
            out.append(nxt)
            if on_tokens:
                on_tokens([nxt])
            if nxt == L.done:            # emitted, not appended; the episode ends
                self._finish(preserve=True)
                tm["text_ms"] = (time.perf_counter() - t0) * 1e3
                return TurnResult("done", out, timing=tm)
            if nxt == L.im_end:
                d.ids[:2].copy_(self.tail_ids)
                self._append_rows(2)
                break
            if len(out) >= self.max_text:
                raise RuntimeError("text turn exceeded max_text_tokens")
            cur = nxt
        torch.cuda.current_stream().synchronize()
        tm["text_ms"] = (time.perf_counter() - t0) * 1e3
        self._finish(preserve=True)
        return TurnResult("text", out, timing=tm)

    def _finish(self, preserve: bool):
        d = self.dec
        if preserve:
            n = int(d.kv_len.item())
            self.preserved_end = int(d.pos.item())
            self.preserved_len = n
            d.host_len = n
        else:
            self._set_len(self.preserved_len)
