"""Greedy speculative decoding of a resident qwen3_5 target with a DFlash 2 drafter (RTX SM120).

One cycle (fixed shapes, captured as one CUDA graph):
  verify   rows [anchor, d1 .. d_{B-1}] in PEEK mode -> target argmax per row
  accept   n = leading drafts equal to the target's argmax; bonus = argmax[n]; EOS inside the accepted drafts
           cuts n there; the n + 1 committed rows are logged
  commit   kv_len / pos += n + 1; the DeltaNet fold of the n + 1 rows (every layer, one launch) runs on a side
           branch beside context / draft and joins before the cycle ends: layer l's fold needs only this cycle's
           count and verification rows, and its reader is the next cycle's verification of layer l
           (FRT_SPEC_SIDE_FOLD=0: lazy, the next cycle's verification kernels fold them first, two verification
           buffer sets, one graph per set, flush() at the end; FRT_SPEC_LAZY_FOLD=0 as well: in the cycle)
  context  drafter K / V of the verified rows at their positions (rows past the commit are masked by position
           and overwritten by the next cycle)
  draft    anchor = bonus at position kv_len -> next drafts
The host reads [n, tokens] from pinned memory once per cycle (stop / streaming); everything else stays on the
device. Every emitted token is the target's greedy choice; the drafts decide how many tokens a cycle commits (the
attention splits follow the live key count, so the cycle boundaries can reorder a position's attention sums).
"""
from __future__ import annotations

import torch

import os

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.models.dflash2.drafter_rtx import DFlash2DrafterRtx
from flash_rt.models.qwen3_5.pipeline_rtx import HybridDecoderRtx

I32, I64 = torch.int32, torch.int64
LAZY_FOLD = int(os.environ.get("FRT_SPEC_LAZY_FOLD", "1"))   # 0: fold at the end of every cycle
# 1: fold the accepted rows on a side branch of the cycle, beside the drafter (the fold of layer l needs only this
# cycle's count and verification buffers; its reader is the next cycle's verification of layer l)
SIDE_FOLD = int(os.environ.get("FRT_SPEC_SIDE_FOLD", "1"))
FOLD_HPB = int(os.environ.get("FRT_SPEC_FOLD_HPB", "24"))   # side fold: v-heads per block (blocks = layers x heads / this)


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
        self.graphs = {}
        self.side_fold = bool(SIDE_FOLD)
        self.lazy = bool(LAZY_FOLD) and not self.side_fold
        self.zero = torch.zeros(1, dtype=I32, device=dev)   # side fold: nothing pending at verification
        self.side = torch.cuda.Stream(device=dev)
        self.fold_hpb = FOLD_HPB
        self.parity = 0          # verification set of the next cycle
        self.pending = False     # the last cycle's committed rows still wait for a fold
        self.feats = target.taps_buf.view(target.taps_buf.shape[0], -1)   # [rows][taps * H]
        drafter.ids_out = target.ids   # the drafter's selection writes the next verification's row ids

    # ------------------------------------------------------------------------------------------- pieces
    def _cycle(self, parity: int = 0):
        t, d, B = self.t, self.d, self.B
        # t.ids[:B] = [anchor, drafts]: written by the drafter's selection (d.ids_out)
        hy.call("frt_hy_embed", t.ids.data_ptr(), t.w.embed.data_ptr(), t.h.data_ptr(), t.g.hidden, B, t.g.hidden,
                torch.cuda.current_stream().cuda_stream, 1)
        # lazy: n_commit still holds the previous cycle's count (0 after start()): its rows (other set) fold first
        pending = self.n_commit if self.lazy else (self.zero if self.side_fold else None)
        t.run(t.rows(B, hy.PEEK, parity=parity, pending=pending))
        t.run(t.head_rows(B))
        sh = torch.cuda.current_stream().cuda_stream
        # accept: n leading drafts equal to the argmax (a stop token among them ends the run after it), bonus =
        # argmax[n]; out / count / done / n_commit, old_len = kv_len, kv_len and pos += n + 1, anchor = bonus at
        # anchor_pos = kv_len, stat = [n + 1, done, emitted] (spec.cu: one launch)
        hy.call("frt_hy_spec_accept", t.argmax_out.data_ptr(), d.drafts.data_ptr(), self.stop.data_ptr(),
                self.stop.numel(), self.out.data_ptr(), self.out.numel(), self.count.data_ptr(), self.done.data_ptr(),
                self.n_commit.data_ptr(), self.old_len.data_ptr(), t.kv_len.data_ptr(), t.pos.data_ptr(),
                d.anchor.data_ptr(), d.anchor_pos.data_ptr(), self.stat.data_ptr(), B, sh, 1)
        if self.side_fold:
            self.side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.side):
                t.run(t.fold_layers(self.n_commit, parity, self.fold_hpb))
        elif not self.lazy:
            t.run(t.fold(self.n_commit, parity))
        d.context(self.feats, B, self.old_len)
        d.draft()
        # stored into the pinned buffer by a kernel: a copy-engine transfer would queue behind any large
        # asynchronous device-to-host copy (a session capsule) and stall the cycle
        hy.call("frt_hy_put_host", self.stat.data_ptr(), self.host.data_ptr(), self.stat.numel(),
                torch.cuda.current_stream().cuda_stream, 1)
        if self.side_fold:
            torch.cuda.current_stream().wait_stream(self.side)

    def capture(self):
        """Capture the cycle (after a first eager run warmed every kernel): one graph per verification set."""
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        for par in ((0, 1) if self.lazy else (0,)):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(s):
                with torch.cuda.graph(g, stream=s):
                    self._cycle(par)
            self.graphs[par] = g
        torch.cuda.current_stream().wait_stream(s)
        self.graph = self.graphs[0]

    def flush(self):
        """Fold the last cycle's committed rows into the DeltaNet states (lazy fold): call before anything else
        reads or captures the target state."""
        if self.pending:
            self.t.run(self.t.fold(self.n_commit, 1 - self.parity))
            self.pending = False

    # ------------------------------------------------------------------------------------------- driving
    def start(self, first_token: int):
        """After the prompt is committed: anchor = first generated token at position kv_len, first drafts."""
        t, d = self.t, self.d
        self.flush()
        self.count.zero_()
        self.done.zero_()
        self.n_commit.zero_()    # nothing pending for the first cycle
        self.parity = 0
        d.anchor.fill_(first_token)
        d.anchor_pos.copy_(t.kv_len.to(I64))
        d.draft()

    def generate(self, first_token: int, max_new: int, use_graph=True, on_tokens=None):
        """Greedy tokens after the prompt (first_token included), cut after the first stop token.
        Returns (tokens, cycles, emitted): emitted = every token the cycles produced (the device state has
        committed all of them but the last)."""
        try:
            return self._generate(first_token, max_new, use_graph, on_tokens)
        finally:
            self.flush()

    def _generate(self, first_token: int, max_new: int, use_graph, on_tokens):
        self.start(first_token)
        toks = [first_token]
        self.emitted = [first_token]
        cycles = 0
        if first_token in self._stops:
            return toks, 0
        while len(toks) < max_new:
            if use_graph and self.graph is not None:
                self.graphs[self.parity].replay()
            else:
                self._cycle(self.parity)
            if self.lazy:
                self.parity ^= 1
                self.pending = True
            else:
                self.parity = 0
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
