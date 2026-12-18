"""Greedy speculative decoding of a resident qwen3_5 target with a DFlash 2 drafter (RTX SM120).

One cycle (fixed shapes, captured as one CUDA graph):
  verify   rows [anchor, d1 .. d_{B-1}] in PEEK mode -> target argmax per row
  accept   n = leading drafts equal to the target's argmax; bonus = argmax[n]; EOS inside the accepted drafts
           cuts n there; the n + 1 committed rows are logged
  commit   DeltaNet fold of n + 1 rows, kv_len / pos += n + 1
  context  drafter K / V of the verified rows at their positions (rows past the commit are masked by position
           and overwritten by the next cycle)
  draft    anchor = bonus at position kv_len -> next drafts
The host reads [n, tokens] from pinned memory once per cycle (stop / streaming); everything else stays on the
device. Output is exactly the target's greedy decode: the drafts only decide how many tokens a cycle commits.
"""
from __future__ import annotations

import torch

from flash_rt import hybrid_sm120 as hy
from flash_rt.models.dflash2.drafter_rtx import DFlash2DrafterRtx
from flash_rt.models.qwen3_5.pipeline_rtx import HybridDecoderRtx

I32, I64 = torch.int32, torch.int64


class SpecDecoderRtx:
    def __init__(self, target: HybridDecoderRtx, drafter: DFlash2DrafterRtx, stop_ids=(), max_new=1024):
        self.t, self.d = target, drafter
        self.B = drafter.B
        dev = target.dev
        self.stop = torch.tensor(sorted(set(stop_ids)) or [-1], dtype=I64, device=dev)
        self.max_new = max_new
        self.out = torch.zeros(max_new + 2 * self.B, dtype=I64, device=dev)
        self.count = torch.zeros(1, dtype=I64, device=dev)
        self.n_commit = torch.zeros(1, dtype=I32, device=dev)
        self.old_len = torch.zeros(1, dtype=I64, device=dev)
        self.done = torch.zeros(1, dtype=torch.bool, device=dev)
        self.host = torch.zeros(2 + self.B, dtype=I64, pin_memory=True)   # [n_commit, done, tokens..]
        self.stat = torch.zeros(2 + self.B, dtype=I64, device=dev)
        self.ar = torch.arange(self.B, device=dev, dtype=I64)
        self.graph = None
        self.feats = target.taps_buf.view(target.taps_buf.shape[0], -1)   # [rows][taps * H]

    # ------------------------------------------------------------------------------------------- pieces
    def _cycle(self):
        t, d, B = self.t, self.d, self.B
        t.ids[:B].copy_(torch.cat([d.anchor, d.drafts]).to(I32))
        hy.call("frt_hy_embed", t.ids.data_ptr(), t.w.embed.data_ptr(), t.h.data_ptr(), t.g.hidden, B, t.g.hidden,
                torch.cuda.current_stream().cuda_stream, 1)
        t.run(t.rows(B, hy.PEEK))
        t.run(t.head_rows(B))
        am = t.argmax_out[:B].to(I64)
        eq = (d.drafts == am[: B - 1])
        # EOS among accepted drafts: stop after it (it is committed, nothing past it)
        is_stop = torch.isin(d.drafts, self.stop)
        keep = torch.cumprod((eq & ~torch.cat([torch.zeros(1, dtype=torch.bool, device=eq.device),
                                                is_stop[:-1]])).to(I64), 0)
        n = keep.sum()                                  # accepted drafts (0 .. B-1)
        bonus = am.gather(0, n.view(1))
        # committed rows this cycle = anchor + n accepted drafts; emitted tokens = drafts[:n] + bonus
        emitted = torch.where(self.ar < n, torch.cat([d.drafts, d.drafts[-1:]]), bonus.expand(self.B))
        idx = (self.count + self.ar).clamp(max=self.out.numel() - 1)
        self.out.index_copy_(0, idx, emitted)
        stop_hit = torch.isin(emitted, self.stop) & (self.ar <= n)
        self.done.copy_(stop_hit.any().view(1) | self.done)
        self.count.add_(n + 1)
        self.n_commit.copy_((n + 1).to(I32).view(1))
        t.run(t.fold(self.n_commit))
        self.old_len.copy_(t.kv_len.to(I64))
        d.context(self.feats, B, self.old_len)
        t.kv_len.add_(self.n_commit)
        t.pos.add_(self.n_commit)
        d.anchor.copy_(bonus)
        d.anchor_pos.copy_(t.kv_len.to(I64))
        d.draft()
        self.stat[0:1].copy_(n + 1)
        self.stat[1:2].copy_(self.done.to(I64))
        self.stat[2:].copy_(emitted)
        # stored into the pinned buffer by a kernel: a copy-engine transfer would queue behind any large
        # asynchronous device-to-host copy (a session capsule) and stall the cycle
        hy.call("frt_hy_put_host", self.stat.data_ptr(), self.host.data_ptr(), self.stat.numel(),
                torch.cuda.current_stream().cuda_stream, 1)

    def capture(self):
        """Capture the cycle (after a first eager run warmed every kernel)."""
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            with torch.cuda.graph(g, stream=s):
                self._cycle()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = g

    # ------------------------------------------------------------------------------------------- driving
    def start(self, first_token: int):
        """After the prompt is committed: anchor = first generated token at position kv_len, first drafts."""
        t, d = self.t, self.d
        self.count.zero_()
        self.done.zero_()
        d.anchor.fill_(first_token)
        d.anchor_pos.copy_(t.kv_len.to(I64))
        d.draft()

    def generate(self, first_token: int, max_new: int, use_graph=True, on_tokens=None):
        """Greedy tokens after the prompt (first_token included), cut after the first stop token.
        Returns (tokens, cycles, emitted): emitted = every token the cycles produced (the device state has
        committed all of them but the last)."""
        self.start(first_token)
        toks = [first_token]
        self.emitted = [first_token]
        cycles = 0
        if first_token in self._stops:
            return toks, 0
        while len(toks) < max_new:
            if use_graph and self.graph is not None:
                self.graph.replay()
            else:
                self._cycle()
            torch.cuda.current_stream().synchronize()
            cycles += 1
            h = self.host.tolist()
            n, done, new = h[0], h[1], h[2:2 + h[0]]
            self.emitted.extend(new)
            for tk in new:
                toks.append(tk)
                if tk in self._stops or len(toks) >= max_new:
                    return toks, cycles
            if on_tokens:
                on_tokens(new)
        return toks, cycles

    @property
    def _stops(self):
        if not hasattr(self, "_stop_set"):
            self._stop_set = set(self.stop.tolist())
        return self._stop_set
