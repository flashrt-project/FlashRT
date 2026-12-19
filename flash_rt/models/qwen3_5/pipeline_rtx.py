"""Qwen3.5-family hybrid decoder (gated DeltaNet + gated attention) on RTX SM120: one resident sequence.

The decoder is a function of rows. ``rows(R, mode)`` returns the kernel calls that append R rows (whose input
embeddings are in ``self.h[:R]``) to the sequence:

* ``COMMIT`` (prefill, plain decode): the rows become part of the state;
* ``PEEK`` (verification, R <= 16): every layer reads the committed state and leaves it unchanged; the DeltaNet
  inputs of the rows stay in per-layer buffers, and ``fold()`` later commits the first n of them (device count)
  with the same arithmetic, so verification + fold == committing the accepted rows.

Attention keys / values of new rows land in the cache at slots ``kv_len ..`` either way; rows past the committed
length are invisible and overwritten by the next append. Rows of 16 or fewer use the rows GEMM (weight-only
quantized, mma) and the split-KV rows attention, so a call can be captured in a CUDA graph and replayed while
the device counters move. Longer rows (prefill chunks) run cuBLASLt on the same weights (activations quantized per
tensor to the weight's format) and FA2; committed DeltaNet runs of ``GDN_CHUNK_MIN`` rows or more take the chunked
tensor-core recurrence (``frt_hy_gdn_chunked``), shorter ones the row recurrence.

State (all on the device): BF16 KV [attention layers][slots][kv_heads][head_dim]; DeltaNet conv state
[layers][3][channels] BF16 and recurrent state [layers][v_heads][Dv][Dk] FP32; counters ``kv_len`` (cache slots
used) and ``pos`` (rotary position of the next text row).
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.models.qwen3_5.weights_rtx import DecoderWeights

BF16, F32, I32 = torch.bfloat16, torch.float32, torch.int32
VERIFY_ROWS = 16
ATTN_CHUNK = 256
# committed rows at or above this count take the chunked DeltaNet (tensor cores); 0: always the row recurrence
GDN_CHUNK_MIN = int(os.environ.get("FRT_GDN_CHUNK_MIN", "48"))


def _p(t: torch.Tensor) -> int:
    return t.data_ptr()


class _Fa2:
    """FA2 causal forward (vendored FlashRT build, C ABI)."""

    def __init__(self):
        path = os.environ.get("FLASHRT_FA2_RAW_LIB") or str(hy.LIB_DIR / "libflashrt_fa2_raw.so")
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"{path} not found. Build it with -DFLASHRT_ENABLE_NATIVE_CPP=ON -DFA2_HDIMS=256 -DFA2_DTYPES=bf16 "
                f"(CMake target flashrt_fa2_raw), or name it in FLASHRT_FA2_RAW_LIB.")
        self.lib = ctypes.CDLL(path)
        f = self.lib.fvk_attention_fa2_fwd_bf16_causal
        P, I = ctypes.c_void_p, ctypes.c_int
        f.argtypes = [P, P, P, P, P, P, P] + [I] * 18 + [ctypes.c_float, I, P]
        f.restype = None
        self.f = f
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count

    def causal(self, q, k, v, o, lse, R, T, heads, kv_heads, D, scale, stream):
        self.f(q, k, v, o, lse, None, None, 1, R, T, heads, kv_heads, D,
               R * heads * D, heads * D, D, T * kv_heads * D, kv_heads * D, D,
               T * kv_heads * D, kv_heads * D, D, R * heads * D, heads * D, D,
               ctypes.c_float(scale), self.sms, stream)


class HybridDecoderRtx:
    def __init__(self, w: DecoderWeights, max_seq: int, prefill_chunk: int = 1024, taps=(), device="cuda"):
        g = self.g = w.geo
        self.w = w
        self.dev = torch.device(device)
        self.max_seq = max_seq
        self.chunk = prefill_chunk
        self.taps = tuple(taps)
        dev, H = self.dev, g.hidden
        z = lambda *s, dt=BF16: torch.zeros(*s, dtype=dt, device=dev)
        self.gdn_index = {l: j for j, l in enumerate(g.gdn_layers)}
        self.attn_index = {l: j for j, l in enumerate(g.attn_layers)}
        nG, nA = len(g.gdn_layers), len(g.attn_layers)
        # ---- state
        self.k_cache = z(nA, max_seq, g.kv_heads, g.head_dim)
        self.v_cache = z(nA, max_seq, g.kv_heads, g.head_dim)
        self.conv_state = z(nG, g.conv_k - 1, g.lin_qkv)
        self.rec_state = z(nG, g.lin_v_heads, g.lin_v_dim, g.lin_k_dim, dt=F32)
        self.kv_len = z(1, dt=I32)
        self.pos = z(1, dt=I32)
        self.host_len = 0
        # ---- row buffers (shared across layers)
        Rm = max(prefill_chunk, VERIFY_ROWS)
        self.Rm = Rm
        self.ids = z(Rm, dt=I32)
        self.h = z(Rm, H)
        self.xn = z(Rm, H)
        qkvz_n = self.qkvz_n = sum(p.N for p in w.layers[g.gdn_layers[0]].qkvz) if g.gdn_layers else 0
        self.ab_fused = bool(g.gdn_layers) and not w.layers[g.gdn_layers[0]].ab
        attn_n = g.attn_q + 2 * g.attn_kv
        self.big = z(Rm, max(2 * g.inter, qkvz_n, attn_n))
        self.qk = z(Rm, 2 * g.lin_k_heads * g.lin_k_dim, dt=F32)   # normalised q, k (FP32)
        self.vbuf = z(Rm, g.lin_v)
        self.ab = z(Rm, 2 * g.lin_v_heads)
        self.mix = z(Rm, max(g.lin_v, g.heads * g.head_dim))   # DeltaNet o / attention o
        self.gated = z(Rm, max(g.lin_v, g.heads * g.head_dim))
        self.q = z(Rm, g.heads, g.head_dim)
        self.act = z(Rm, g.inter)
        self.pos3 = z(Rm, 3, dt=I32)
        self.lse = z(g.heads, Rm, dt=F32)
        self.taps_buf = z(Rm, max(len(self.taps), 1), H)   # [row][tap][H]: a row's features are contiguous
        # per-layer verification buffers (PEEK rows kept for the fold), two sets: a verification may first fold the
        # rows the previous one (in the other set) accepted (lazy fold)
        V = VERIFY_ROWS
        self.v_sets = [dict(qkvz=z(nG, V, qkvz_n), qk=z(nG, V, 2 * g.lin_k_heads * g.lin_k_dim, dt=F32),
                            v=z(nG, V, g.lin_v), ab=z(nG, V, 2 * g.lin_v_heads)) for _ in range(2)]
        self.v_qkvz, self.v_qk, self.v_v, self.v_ab = (self.v_sets[0][k] for k in ("qkvz", "qk", "v", "ab"))
        self.n_fold = z(1, dt=I32)
        # per-layer gate parameters stacked [layer][v_heads] for the all-layer fold
        gl = [w.layers[i] for i in g.gdn_layers]
        self.nea_all = torch.stack([L.neg_exp_a for L in gl]).contiguous() if gl else None
        self.dtb_all = torch.stack([L.dt_bias for L in gl]).contiguous() if gl else None
        # chunked DeltaNet for long committed rows (prefill): FP32 / FP16 scratch for one prefill chunk
        self.gdn_chunk_min = GDN_CHUNK_MIN
        self.gdn_scratch = None
        if GDN_CHUNK_MIN and Rm >= GDN_CHUNK_MIN:
            n = hy.lib().frt_hy_gdn_chunked_scratch(Rm, g.lin_k_heads, g.lin_v_heads)
            self.gdn_scratch = z(n, dt=F32)
        # attention rows scratch
        self.max_splits = (max_seq + ATTN_CHUNK - 1) // ATTN_CHUNK
        self.o_part = z(self.max_splits * V * g.heads * g.head_dim, dt=F32)
        self.ml_part = z(self.max_splits * V * g.heads * 2, dt=F32)
        # head
        self.hn = z(Rm, H)
        self.logits = z(V, g.vocab, dt=F32)
        self.argmax_out = z(V, dt=I32)
        self.am_slices = 64
        self.am_pv = z(V * self.am_slices, dt=F32)
        self.am_pi = z(V * self.am_slices, dt=I32)
        self.am_cnt = z(V, dt=I32)
        # ---- linears (rows GEMM <= 16 rows, cuBLASLt beyond)
        # max_k / max_rowscaled_n also cover a DFlash drafter's fc over 5 target layers (it shares this scratch)
        self.scratch = hy.PrefillScratch(max_rows=Rm, max_k=max(g.inter, g.hidden, g.lin_v, 5 * g.hidden),
                                         max_rowscaled_n=g.hidden, device=dev)
        mk = lambda pws: hy.Linear(pws, V, self.scratch, device=dev)
        self.gemms = []
        for L in w.layers:
            d = {"gu": mk(L.gu), "down": mk(L.down)}
            if L.kind == "linear_attention":
                d.update(qkvz=mk(L.qkvz), out=mk(L.out))
                if L.ab:
                    d["ab"] = mk(L.ab)
            else:
                d.update(qkv=mk(L.qkv), o=mk(L.o))
            self.gemms.append(d)
        self.head = mk(w.head)
        # execution order on the rows path: each GEMM prefetches the start of the next one's weights into L2
        seq = []
        for d in self.gemms:
            seq += [d["qkvz"]] + ([d["ab"]] if "ab" in d else []) + [d["out"]] if "qkvz" in d else [d["qkv"], d["o"]]
            seq += [d["gu"], d["down"]]
        seq.append(self.head)
        for a, b in zip(seq, seq[1:]):
            a.then(b)
        self.fa2 = None
        self.scale = g.head_dim ** -0.5

    # ------------------------------------------------------------------------------------------ helpers
    def reset(self):
        self.conv_state.zero_()
        self.rec_state.zero_()
        self.kv_len.zero_()
        self.pos.zero_()
        self.host_len = 0

    def _gemm(self, lin, x, y, R, epi, s):
        lin(x, y, R, epi, s)

    # ------------------------------------------------------------------------------------------ programs
    def rows(self, R: int, mode: int, pos3: bool = False, parity: int = 0, pending: torch.Tensor | None = None,
             snaps=()):
        """Kernel calls appending R rows (embeddings in self.h[:R]). pos3: per-row (T, H, W) positions in
        self.pos3 (prompt rows with images); else text rows at self.pos + r. PEEK: the rows are kept in
        verification set `parity`; pending (device int): first fold that many rows of the other set (lazy fold).
        snaps (COMMIT): [(r, views)], 0 < r < R: the DeltaNet states after the first r rows are copied into
        views["deltanet_recurrent"][j] / views["deltanet_conv"][j] (a state capture inside the chunk)."""
        snaps = sorted((r, v) for r, v in snaps if 0 < r < R) if mode == hy.COMMIT else []
        g, w, H = self.g, self.w, self.g.hidden
        if mode == hy.PEEK and R > VERIFY_ROWS:
            raise ValueError("PEEK rows are verification rows (<= 16)")
        calls = []
        s_of = lambda: torch.cuda.current_stream()
        qkvz_n = self.qkvz_n
        attn_n = g.attn_q + 2 * g.attn_kv
        abo = g.lin_qkv + g.lin_v            # a / b columns inside the fused projection output
        for i, L in enumerate(w.layers):
            gm = self.gemms[i]

            def layer(i=i, L=L, gm=gm):
                s = s_of()
                sh = s.cuda_stream
                hy.call("frt_hy_rmsnorm", _p(self.h), H, _p(L.in_norm), _p(self.xn), H, R, H, g.eps, 1.0, sh, 1)
                if L.kind == "linear_attention":
                    j = self.gdn_index[i]
                    if mode == hy.PEEK:
                        vs = self.v_sets[parity]
                        qkvz, qk, vb, ab = vs["qkvz"][j], vs["qk"][j], vs["v"][j], vs["ab"][j]
                    else:
                        qkvz, qk, vb, ab = self.big[:, :qkvz_n], self.qk, self.vbuf, self.ab
                    self._gemm(gm["qkvz"], self.xn, qkvz, R, hy.EPI_BF16, s)
                    if self.ab_fused:
                        ab, ab_lo = qkvz[:, abo:], 2 * g.lin_v_heads
                    else:
                        self._gemm(gm["ab"], self.xn, ab, R, hy.EPI_BF16, s)
                        ab_lo = 0
                    lazy = mode == hy.PEEK and pending is not None
                    if lazy:   # previous verification's accepted rows (other set) folded first
                        ps = self.v_sets[1 - parity]
                        pq = ps["qkvz"][j]
                        p_ab = _p(pq) + 2 * abo if self.ab_fused else _p(ps["ab"][j])
                        hy.call("frt_hy_gdn_conv_lazy", _p(qkvz), qkvz.stride(0), _p(L.conv_w), _p(self.conv_state[j]),
                                _p(qk), _p(vb), vb.stride(0), R, g.lin_qkv, g.lin_k_heads, _p(pq), pq.stride(0),
                                _p(pending), sh, 1)
                    elif snaps:   # committed in segments, the states copied out at each snapshot row
                        bounds = [r for r, _ in snaps] + [R]
                        r0 = 0
                        for r1 in bounds:
                            n = r1 - r0
                            hy.call("frt_hy_gdn_conv", _p(qkvz[r0:]), qkvz.stride(0), _p(L.conv_w),
                                    _p(self.conv_state[j]), _p(qk[r0:]), _p(vb[r0:]), vb.stride(0), n, None,
                                    g.lin_qkv, g.lin_k_heads, mode, sh, 1)
                            self._recur_commit(L, j, qk[r0:], vb[r0:], ab[r0:], ab_lo, self.mix[r0:], n, sh)
                            for r, views in snaps:
                                if r == r1:
                                    views["deltanet_conv"][j].copy_(self.conv_state[j])
                                    views["deltanet_recurrent"][j].copy_(self.rec_state[j])
                            r0 = r1
                    else:
                        hy.call("frt_hy_gdn_conv", _p(qkvz), qkvz.stride(0), _p(L.conv_w), _p(self.conv_state[j]),
                                _p(qk), _p(vb), vb.stride(0), R, None, g.lin_qkv, g.lin_k_heads, mode, sh, 1)
                    if lazy:
                        hy.call("frt_hy_gdn_recur_lazy", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                                _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(self.mix), R,
                                g.lin_k_heads, g.lin_v_heads, _p(ps["qk"][j]), _p(ps["v"][j]), p_ab, _p(pending),
                                _p(pq), pq.stride(0), _p(self.conv_state[j]), g.lin_qkv, sh, 1)
                    elif snaps:
                        pass   # committed segment by segment above
                    elif mode == hy.COMMIT:
                        self._recur_commit(L, j, qk, vb, ab, ab_lo, self.mix, R, sh)
                    else:
                        hy.call("frt_hy_gdn_recur", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                                _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(self.mix), R, None,
                                g.lin_k_heads, g.lin_v_heads, mode, sh, 1)
                    hy.call("frt_hy_gated_norm", _p(self.mix), _p(qkvz) + g.lin_qkv * 2, qkvz.stride(0), _p(L.norm_w),
                            _p(self.gated), R, g.lin_v_heads, g.eps, sh, 1)
                    self._gemm(gm["out"], self.gated[:, : g.lin_v], self.h, R, hy.EPI_ADD, s)
                else:
                    j = self.attn_index[i]
                    big = self.big[:, :attn_n]
                    self._gemm(gm["qkv"], self.xn, big, R, hy.EPI_BF16, s)
                    hy.call("frt_hy_attn_prep", _p(big), big.stride(0), _p(L.q_norm), _p(L.k_norm), _p(self.q),
                            _p(self.k_cache[j]), _p(self.v_cache[j]), _p(self.kv_len),
                            _p(self.pos3) if pos3 else None, _p(self.pos), _p(w.inv_freq), R, g.heads, g.kv_heads,
                            g.head_dim, g.rotary_dim, g.eps, sh, 1)
                    if R <= VERIFY_ROWS:   # split-KV rows attention, output gate fused into its combine
                        hy.call("frt_hy_attn_rows_gated", _p(self.q), _p(self.k_cache[j]), _p(self.v_cache[j]),
                                _p(self.kv_len), _p(self.gated), _p(self.o_part), _p(self.ml_part), R, g.heads,
                                g.kv_heads, g.head_dim, ATTN_CHUNK, self.max_splits,
                                hy.attn_target_splits(g.kv_heads), self.scale, _p(big), big.stride(0), sh, 1)
                    else:
                        if self.fa2 is None:
                            self.fa2 = _Fa2()
                        T = self.host_len + R
                        self.fa2.causal(_p(self.q), _p(self.k_cache[j]), _p(self.v_cache[j]), _p(self.mix),
                                        _p(self.lse), R, T, g.heads, g.kv_heads, g.head_dim, self.scale, sh)
                        hy.call("frt_hy_attn_gate", _p(self.mix), _p(big), big.stride(0), _p(self.gated), R, g.heads,
                                g.head_dim, sh, 1)
                    self._gemm(gm["o"], self.gated[:, : g.heads * g.head_dim], self.h, R, hy.EPI_ADD, s)
                hy.call("frt_hy_rmsnorm", _p(self.h), H, _p(L.post_norm), _p(self.xn), H, R, H, g.eps, 1.0, sh, 1)
                gu = self.big[:, : 2 * g.inter]
                self._gemm(gm["gu"], self.xn, gu, R, hy.EPI_BF16, s)
                hy.call("frt_hy_silu_mul", _p(gu), gu.stride(0), _p(self.act), g.inter, R, g.inter, sh, 1)
                self._gemm(gm["down"], self.act, self.h, R, hy.EPI_ADD, s)
                if i in self.taps:
                    self.taps_buf[:R, self.taps.index(i)].copy_(self.h[:R])
            calls.append(layer)
        return calls

    def _recur_commit(self, L, j, qk, vb, ab, ab_lo, out, R, sh):
        """DeltaNet recurrence committing R rows: chunked (tensor cores) for long rows, else row by row."""
        g = self.g
        if self.gdn_scratch is not None and R >= self.gdn_chunk_min:
            hy.call("frt_hy_gdn_chunked", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                    _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(out), R,
                    g.lin_k_heads, g.lin_v_heads, _p(self.gdn_scratch), self.gdn_scratch.numel(), sh, 1)
        else:
            hy.call("frt_hy_gdn_recur", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                    _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(out), R, None,
                    g.lin_k_heads, g.lin_v_heads, hy.COMMIT, sh, 1)

    def head_rows(self, R: int, argmax: bool = True):
        """Final norm + LM head (FP32 logits) of rows 0..R-1 (R <= 16) and their argmax."""
        g, H = self.g, self.g.hidden

        def run():
            s = torch.cuda.current_stream().cuda_stream
            hy.call("frt_hy_rmsnorm", _p(self.h), H, _p(self.w.final_norm), _p(self.hn), H, R, H, g.eps, 1.0, s, 1)
            self._gemm(self.head, self.hn, self.logits, R, hy.EPI_F32, torch.cuda.current_stream())
            if argmax:
                hy.call("frt_hy_argmax", _p(self.logits), g.vocab, R, g.vocab, _p(self.argmax_out), _p(self.am_pv),
                        _p(self.am_pi), _p(self.am_cnt), self.am_slices, s, 1)
        return [run]

    def fold(self, nrows: torch.Tensor, parity: int = 0):
        """Commit the first nrows (device int) rows of the last PEEK call (verification set `parity`) into the
        DeltaNet states."""
        g = self.g
        qkvz_n = self.qkvz_n
        abo = g.lin_qkv + g.lin_v
        vs = self.v_sets[parity]

        def run():
            s = torch.cuda.current_stream().cuda_stream
            for i in g.gdn_layers:
                j = self.gdn_index[i]
                L = self.w.layers[i]
                hy.call("frt_hy_gdn_conv", _p(vs["qkvz"][j]), qkvz_n, _p(L.conv_w), _p(self.conv_state[j]), None,
                        None, g.lin_v, VERIFY_ROWS, _p(nrows), g.lin_qkv, g.lin_k_heads, hy.FOLD, s, 1)
                if self.ab_fused:
                    ab, lda, ab_lo = _p(vs["qkvz"][j]) + 2 * abo, qkvz_n, 2 * g.lin_v_heads
                else:
                    ab, lda, ab_lo = _p(vs["ab"][j]), 2 * g.lin_v_heads, 0
                hy.call("frt_hy_gdn_recur", _p(vs["qk"][j]), _p(vs["v"][j]), g.lin_v, ab, lda, ab_lo,
                        _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), None, VERIFY_ROWS,
                        _p(nrows), g.lin_k_heads, g.lin_v_heads, hy.FOLD, s, 1)
        return [run]

    def fold_layers(self, nrows: torch.Tensor, parity: int = 0, hpb: int = 24):
        """fold() for every DeltaNet layer in one launch (same bytes): block per (layer, hpb v-heads)."""
        g = self.g
        vs = self.v_sets[parity]
        V, qkvz_n = VERIFY_ROWS, self.qkvz_n
        abo = g.lin_qkv + g.lin_v
        if self.ab_fused:
            ab, ab_ls, lda, ab_lo = _p(vs["qkvz"]) + 2 * abo, V * qkvz_n, qkvz_n, 2 * g.lin_v_heads
        else:
            ab, ab_ls, lda, ab_lo = _p(vs["ab"]), V * 2 * g.lin_v_heads, 2 * g.lin_v_heads, 0
        qk_ld = 2 * g.lin_k_heads * g.lin_k_dim

        def run():
            hy.call("frt_hy_gdn_fold_layers", _p(vs["qk"]), V * qk_ld, qk_ld, _p(vs["v"]), V * g.lin_v, g.lin_v,
                    ab, ab_ls, lda, ab_lo, _p(self.nea_all), _p(self.dtb_all), _p(self.rec_state), _p(vs["qkvz"]),
                    V * qkvz_n, qkvz_n, _p(self.conv_state), g.lin_qkv, _p(nrows), len(g.gdn_layers),
                    g.lin_k_heads, g.lin_v_heads, hpb, torch.cuda.current_stream().cuda_stream, 1)
        return [run]

    # ------------------------------------------------------------------------------------------ eager helpers
    @staticmethod
    def run(calls):
        for c in calls:
            c()

    def embed_ids(self, ids: torch.Tensor):
        R = ids.numel()
        self.ids[:R].copy_(ids.to(I32))
        hy.call("frt_hy_embed", _p(self.ids), _p(self.w.embed), _p(self.h), self.g.hidden, R, self.g.hidden,
                torch.cuda.current_stream().cuda_stream, 1)

    def append(self, embeds: torch.Tensor, pos3: torch.Tensor | None = None, want_logits: bool = True,
               after_chunk=None, snaps=()):
        """Prefill / decode: commit rows (embeddings [R, H], optional rope positions [R, 3]) in chunks.
        Returns FP32 logits of the last row (and leaves taps / hn of the last chunk in place). snaps: [(row, views)]
        DeltaNet state captures after `row` rows, inside a chunk (see rows()); a row on a chunk boundary is left to
        after_chunk (the live state)."""
        R_all = embeds.shape[0]
        out = None
        for a in range(0, R_all, self.chunk):
            b = min(R_all, a + self.chunk)
            R = b - a
            self.h[:R].copy_(embeds[a:b])
            if pos3 is not None:
                self.pos3[:R].copy_(pos3[a:b].to(I32))
            self.run(self.rows(R, hy.COMMIT, pos3=pos3 is not None,
                               snaps=[(r - a, v) for r, v in snaps if a < r < b]))
            if after_chunk is not None:
                after_chunk(a, R)
            self.kv_len.add_(R)
            self.host_len += R
            if pos3 is None:
                self.pos.add_(R)
            # with explicit positions the caller sets self.pos (the next row's rotary position)
        if want_logits:
            # last row: move it to row 0 for the head
            self.h[:1].copy_(self.h[R - 1:R])
            self.run(self.head_rows(1, argmax=True))
            out = self.logits[0]
        return out
