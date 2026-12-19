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
tensor to the weight's format) and FA2.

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

from flash_rt import hybrid_sm120 as hy
from flash_rt.models.qwen3_5.weights_rtx import DecoderWeights

BF16, F32, I32 = torch.bfloat16, torch.float32, torch.int32
VERIFY_ROWS = 16
# keys per split of the rows attention (decode / verification); >= max_seq / 512 (combine weights in shared memory)
ATTN_CHUNK = int(os.environ.get("FRT_HY_ATTN_CHUNK", "256"))
# decode-size calls (<= ATTN_SMALL_ROWS rows; one warp per block): shorter splits, so more blocks stream the cache
ATTN_CHUNK_SMALL = int(os.environ.get("FRT_HY_ATTN_CHUNK_SMALL", "32"))
ATTN_SMALL_ROWS = 4
# long COMMIT runs (prefill) of the DeltaNet recurrence: chunk-parallel (WY form) instead of row by row
GDN_CHUNKED = int(os.environ.get("FRT_HY_GDN_CHUNKED", "0"))
# long COMMIT runs row by row with tuned scheduling (frt_hy_gdn_recur_long variant; 0 = the decode kernel)
GDN_LONG = int(os.environ.get("FRT_HY_GDN_LONG", "164"))
# long COMMIT runs chunk-parallel on the BF16 tensor cores (q / k rounded to BF16 as the serving runtime's multi-row path)
GDN_MMA = int(os.environ.get("FRT_HY_GDN_MMA", "1"))
# long COMMIT runs as prep (parallel) / state scan (sequential) / output (parallel) kernels (gdn_wy.cu)
GDN_WY = int(os.environ.get("FRT_HY_GDN_WY", "1"))
# long COMMIT runs: conv by sliding row windows (bitwise the row conv); with GDN_WY q / k go out in BF16
GDN_CONV_RUN = int(os.environ.get("FRT_HY_GDN_CONV_RUN", "1"))
# long rows: MLP activation quantized straight to the down projection's static NVFP4 operand (no BF16 activation)
MLP_FUSED_QUANT = int(os.environ.get("FRT_HY_MLP_FUSED_QUANT", "1"))
# 9..16-row MLP (W4A4 rows_fp4, static activation scale): RMSNorm + operand quantization and SiLU x up x pqs + operand
# quantization as one kernel each (same values)
FP4_FUSED_OPS = int(os.environ.get("FRT_HY_FP4_FUSED_OPS", "0"))
# long rows: RMSNorm straight into the next GEMM's quantized operand (input norm -> FP8 projection; per-row-scaled
# output projection + residual + post norm -> NVFP4 MLP operand); NORM_QUANT_ADD: 1 / 2 = FMUL + FADD / FMA form of
# the residual update (2 is bitwise frt_hy_rowscale_out: its multiply-add is contracted)
NORM_QUANT = int(os.environ.get("FRT_HY_NORM_QUANT", "1"))
NORM_QUANT_ADD = int(os.environ.get("FRT_HY_NORM_QUANT_ADD", "2"))
# long rows: causal attention by frt_hy_attn_prefill (GQA-packed blocks, heavy tiles first, key chunks merged in
# order; stream-K when a cached prefix exists) instead of FA2; PF_SPLITS > 0 forces the kernel's split argument
PREFILL_ATTN = int(os.environ.get("FRT_HY_PREFILL_ATTN", "1"))
PF_SPLITS = int(os.environ.get("FRT_HY_PF_SPLITS", "0"))
PF_PDL = int(os.environ.get("FRT_HY_PF_PDL", "0"))   # whole-SM blocks: not an early-released dependent
# decode-size programs (<= TAIL_ROWS rows): the residual-add GEMMs (out / o, down) normalise their output rows for the
# next GEMM in their last block (frt_hy_rows_gemm_tn: the post norm, the next layer's input norm) -- no norm launches
GU_NORM = int(os.environ.get("FRT_HY_GU_NORM", "1"))   # post-attention RMSNorm inside the decode gate|up kernel
# long runs: gated RMSNorm in the WY output kernel (bitwise; prefill 24.21 vs 24.16 ms in process: off)
GDN_WY_GN = int(os.environ.get("FRT_HY_GDN_WY_GN", "0"))
TAIL_NORM = int(os.environ.get("FRT_HY_TAIL_NORM", "0"))   # off: bitwise, but the serial tail + fences cost more (+0.11 ms / action turn)
TAIL_ROWS = 4


def _p(t: torch.Tensor) -> int:
    return t.data_ptr()


class _Fa2:
    """FA2 causal forward (vendored FlashRT build, C ABI)."""

    def __init__(self):
        path = os.environ.get("FLASHRT_FA2_RAW_LIB") or str(Path(hy.__file__).with_name("libflashrt_fa2_raw.so"))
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
        # per-layer verification buffers (PEEK rows kept for fold)
        V = VERIFY_ROWS
        self.v_qkvz = z(nG, V, qkvz_n)
        self.v_qk = z(nG, V, 2 * g.lin_k_heads * g.lin_k_dim, dt=F32)
        self.v_v = z(nG, V, g.lin_v)
        self.v_ab = z(nG, V, 2 * g.lin_v_heads)
        self.n_fold = z(1, dt=I32)
        self.gdn_ws = z(max(1, hy.lib().frt_hy_gdn_chunk_ws_bytes(Rm, g.lin_v_heads) // 4), dt=F32)
        self.gdn_wy_ws = z(max(16, hy.lib().frt_hy_gdn_wy_ws_bytes(Rm, g.lin_v_heads)), dt=torch.uint8)
        # attention rows scratch
        self.max_splits = (max_seq + ATTN_CHUNK - 1) // ATTN_CHUNK
        # the combine kernel weighs at most 512 splits
        self.chunk_small = max(ATTN_CHUNK_SMALL, (max_seq + 512 * 16 - 1) // (512 * 16) * 16)
        self.max_splits_small = (max_seq + self.chunk_small - 1) // self.chunk_small
        part = max(self.max_splits * V, self.max_splits_small * min(V, ATTN_SMALL_ROWS))
        self.o_part = z(part * g.heads * g.head_dim, dt=F32)
        self.ml_part = z(part * g.heads * 2, dt=F32)
        # head
        self.hn = z(Rm, H)
        self.logits = z(V, sum(p.N for p in w.head), dt=F32)    # head rows padded to 16: columns >= vocab are 0
        self.argmax_out = z(V, dt=I32)
        self.am_slices = 64
        self.am_pv = z(V * self.am_slices, dt=F32)
        self.am_pi = z(V * self.am_slices, dt=I32)
        self.am_cnt = z(V, dt=I32)
        # ---- linears (rows GEMM <= 16 rows, cuBLASLt beyond)
        # max_k / max_rowscaled_n also cover a DFlash drafter's fc over 5 target layers (it shares this scratch)
        rowscaled = [pw.N for L in w.layers for grp in (L.gu, L.down, L.qkvz, L.ab, L.out, L.qkv, L.o) for pw in grp
                     if pw.row_scale is not None]
        self.scratch = hy.PrefillScratch(max_rows=Rm, max_k=max(g.inter, g.hidden, g.lin_v, 8 * g.hidden),
                                         max_rowscaled_n=max([g.hidden] + rowscaled), device=dev)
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
        self.fa2 = None
        self.scale = g.head_dim ** -0.5

    # ------------------------------------------------------------------------------------------ helpers
    def reset(self):
        self.conv_state.zero_()
        self.rec_state.zero_()
        self.kv_len.zero_()
        self.pos.zero_()
        self.host_len = 0

    def _norm_quant(self, op, lin, w_norm, R, sh, acc=None, rs=None):
        """RMSNorm of self.h (after h += acc * rs when given) into lin's long-row operand op = lin.operand()."""
        fmt, gscale, seg = op
        d, g = lin.scratch, self.g
        hy.call("frt_hy_norm_quant", fmt, _p(acc) if acc is not None else None, _p(rs) if rs is not None else None,
                NORM_QUANT_ADD if acc is not None else 0, _p(self.h), g.hidden, _p(w_norm), g.eps, 1.0, R, g.hidden,
                _p(gscale) if gscale is not None else None, _p(d.xq), _p(d.xsf), _p(d.xscale),
                (ctypes.c_float * 4)(*seg), _p(d.alpha), sh, 1)

    @staticmethod
    def _acc_ok(lin) -> bool:
        pw = lin.parts[0].w
        return (len(lin.parts) == 1 and pw.row_scale is not None and len(pw.segments) == 1 and pw.fmt == hy.FP8
                and hy.FP8_LONG != "w8a16" and lin.scratch is not None)

    def _prefill_attn(self, j, R, T, sh):
        g = self.g
        if getattr(self, "pf_o", None) is None:
            Rm = self.Rm
            sms = torch.cuda.get_device_properties(self.dev).multi_processor_count
            items = max(4 * Rm * g.heads, 2 * sms * 64)
            self.pf_o = torch.empty(items * g.head_dim, dtype=F32, device=self.dev)
            self.pf_ml = torch.empty(items * 2, dtype=F32, device=self.dev)
            self.pf_ctr = torch.zeros(((Rm + 15) // 16) * g.kv_heads, dtype=I32, device=self.dev)
        sp = PF_SPLITS            # 0: the kernel's automatic choice (stream-K once a cached prefix exists)
        hy.call("frt_hy_attn_prefill", _p(self.q), g.heads * g.head_dim, _p(self.k_cache[j]), _p(self.v_cache[j]),
                _p(self.mix), self.mix.stride(0), _p(self.pf_o), _p(self.pf_ml), _p(self.pf_ctr), R, T, g.heads,
                g.kv_heads, g.head_dim, sp, self.scale, sh, PF_PDL)

    def _tail(self, w_norm, out, key):
        """TailNormArgs: RMSNorm (offset 1) of the rows into out; one counter per call site."""
        if not hasattr(self, "tail_ctr"):
            self.tail_ctr = torch.zeros(4 * len(self.w.layers) + 8, dtype=I32, device=self.dev)
            self.tail_args = {}
        t = self.tail_args.get(key)
        if t is None:
            g = self.g
            t = self.tail_args[key] = hy.TailNormArgs(w_norm.data_ptr(), out.data_ptr(), out.stride(0), g.hidden,
                                                      g.eps, 1.0, self.tail_ctr.data_ptr() + 4 * len(self.tail_args))
        return t

    def _attn_split(self, R):
        """(keys per split, splits) of the rows attention for R rows."""
        if R <= ATTN_SMALL_ROWS:
            return self.chunk_small, self.max_splits_small
        return ATTN_CHUNK, self.max_splits

    def _gemm(self, lin, x, y, R, epi, s):
        lin(x, y, R, epi, s)

    # ------------------------------------------------------------------------------------------ programs
    def rows(self, R: int, mode: int, pos3: bool = False, last_row_out: bool = False):
        """Kernel calls appending R rows (embeddings in self.h[:R]). pos3: per-row (T, H, W) positions in
        self.pos3 (prompt rows with images); else text rows at self.pos + r.
        last_row_out: only the last row's output is wanted (a prompt whose logits are read at its end): the last
        layer's MLP runs for that row alone, which ends in self.h[0] (the other rows' outputs have no reader: later
        rows read the cached K / V and the recurrent state, both fixed before the last MLP)."""
        g, w, H = self.g, self.w, self.g.hidden
        last = g.layers - 1
        if last_row_out and (last in self.taps or R < 2):
            last_row_out = False
        if mode == hy.PEEK and R > VERIFY_ROWS:
            raise ValueError("PEEK rows are verification rows (<= 16)")
        calls = []
        s_of = lambda: torch.cuda.current_stream()
        qkvz_n = self.qkvz_n
        attn_n = g.attn_q + 2 * g.attn_kv
        abo = g.lin_qkv + g.lin_v            # a / b columns inside the fused projection output
        small = TAIL_NORM and R <= TAIL_ROWS
        # tail_in[i]: layer i's input norm is done by layer i - 1's down projection
        tail_in = [False] + [bool(small and self.gemms[i - 1]["down"].tail_ok(R) and w.layers[i - 1].down_pqs is not None
                                  and not (last_row_out and i - 1 == last)) for i in range(1, len(w.layers))]
        for i, L in enumerate(w.layers):
            gm = self.gemms[i]
            lin_o = gm["out"] if L.kind == "linear_attention" else gm["o"]
            tail_post = bool(small and lin_o.tail_ok(R) and not (last_row_out and i == last))

            def layer(i=i, L=L, gm=gm, tail_post=tail_post):
                s = s_of()
                sh = s.cuda_stream
                gdn = L.kind == "linear_attention"
                long = NORM_QUANT and R > VERIFY_ROWS
                lin_in, lin_out = (gm["qkvz"], gm["out"]) if gdn else (gm["qkv"], gm["o"])
                op_in = lin_in.operand() if long and (not gdn or self.ab_fused) else None
                pre_in = op_in is not None and op_in[0] == hy.FP8
                op_gu = gm["gu"].operand() if long else None
                fuse_mid = (op_gu is not None and op_gu[0] == hy.NVFP4 and self._acc_ok(lin_out)
                            and not (last_row_out and i == last))
                in_norm = (not pre_in and not (i > 0 and tail_in[i]) and lin_in.norm_ok(R)
                           and (not gdn or self.ab_fused))     # RMSNorm inside the qkvz / qkv kernel
                if pre_in:
                    self._norm_quant(op_in, lin_in, L.in_norm, R, sh)
                elif in_norm:
                    pass
                elif not (i > 0 and tail_in[i]):
                    hy.call("frt_hy_rmsnorm", _p(self.h), H, _p(L.in_norm), _p(self.xn), H, R, H, g.eps, 1.0, sh, 1)
                acc_rs = None
                if gdn:
                    j = self.gdn_index[i]
                    if mode == hy.PEEK:
                        qkvz, qk, vb, ab = self.v_qkvz[j], self.v_qk[j], self.v_v[j], self.v_ab[j]
                    else:
                        qkvz, qk, vb, ab = self.big[:, :qkvz_n], self.qk, self.vbuf, self.ab
                    if pre_in:
                        lin_in.long_prequant(qkvz, R, hy.EPI_BF16, s)
                    elif in_norm:
                        lin_in.call_norm(self.h, qkvz, R, (L.in_norm, g.eps, 1.0), hy.EPI_BF16, s)
                    else:
                        self._gemm(gm["qkvz"], self.xn, qkvz, R, hy.EPI_BF16, s)
                    if self.ab_fused:
                        ab, ab_lo = qkvz[:, abo:], (2 * g.lin_v_heads if L.ab_terms == 2 else 0)
                    else:
                        self._gemm(gm["ab"], self.xn, ab, R, hy.EPI_BF16, s)
                        ab_lo = 0
                    long = mode == hy.COMMIT and R > VERIFY_ROWS
                    if GDN_CONV_RUN and long:
                        hy.call("frt_hy_gdn_conv_run", _p(qkvz), qkvz.stride(0), _p(L.conv_w), _p(self.conv_state[j]),
                                _p(qk), int(bool(GDN_WY)), _p(vb), vb.stride(0), R, g.lin_qkv, g.lin_k_heads, mode,
                                sh, 1)
                    else:
                        hy.call("frt_hy_gdn_conv", _p(qkvz), qkvz.stride(0), _p(L.conv_w), _p(self.conv_state[j]),
                                _p(qk), _p(vb), vb.stride(0), R, None, g.lin_qkv, g.lin_k_heads, mode, sh, 1)
                    gn_done = False
                    if GDN_WY and long and GDN_CONV_RUN and GDN_WY_GN:
                        hy.call("frt_hy_gdn_recur_wy16_gn", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                                _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), R, g.lin_k_heads,
                                g.lin_v_heads, _p(self.gdn_wy_ws), _p(qkvz) + g.lin_qkv * 2, qkvz.stride(0),
                                _p(L.norm_w), _p(self.gated), g.eps, sh, 1)
                        gn_done = True
                    elif GDN_WY and long:
                        hy.call("frt_hy_gdn_recur_wy16" if GDN_CONV_RUN else "frt_hy_gdn_recur_wy", _p(qk), _p(vb),
                                vb.stride(0), _p(ab), ab.stride(0), ab_lo, _p(L.neg_exp_a), _p(L.dt_bias),
                                _p(self.rec_state[j]), _p(self.mix), R, g.lin_k_heads, g.lin_v_heads,
                                _p(self.gdn_wy_ws), sh, 1)
                    elif GDN_MMA and mode == hy.COMMIT and R > VERIFY_ROWS:
                        hy.call("frt_hy_gdn_recur_mma", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                                _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(self.mix), R,
                                g.lin_k_heads, g.lin_v_heads, _p(self.gdn_ws), sh, 1)
                    elif GDN_LONG and mode == hy.COMMIT and R > VERIFY_ROWS:
                        hy.call("frt_hy_gdn_recur_long", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                                _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(self.mix), R,
                                g.lin_k_heads, g.lin_v_heads, GDN_LONG, sh, 1)
                    elif GDN_CHUNKED and mode == hy.COMMIT and R > VERIFY_ROWS:
                        hy.call("frt_hy_gdn_recur_chunked", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                                _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(self.mix), R,
                                g.lin_k_heads, g.lin_v_heads, _p(self.gdn_ws), sh, 1)
                    else:
                        hy.call("frt_hy_gdn_recur", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                                _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(self.mix), R, None,
                                g.lin_k_heads, g.lin_v_heads, mode, sh, 1)
                    if not gn_done:
                        hy.call("frt_hy_gated_norm", _p(self.mix), _p(qkvz) + g.lin_qkv * 2, qkvz.stride(0),
                                _p(L.norm_w), _p(self.gated), R, g.lin_v_heads, g.eps, sh, 1)
                    if fuse_mid:
                        acc_rs = lin_out.long_acc(self.gated[:, : g.lin_v], R, s)
                    elif tail_post:
                        lin_out.call_tail(self.gated[:, : g.lin_v], self.h, R, self._tail(L.post_norm, self.xn, ("post", i)), s)
                    else:
                        self._gemm(gm["out"], self.gated[:, : g.lin_v], self.h, R, hy.EPI_ADD, s)
                else:
                    j = self.attn_index[i]
                    big = self.big[:, :attn_n]
                    if pre_in:
                        lin_in.long_prequant(big, R, hy.EPI_BF16, s)
                    elif in_norm:
                        lin_in.call_norm(self.h, big, R, (L.in_norm, g.eps, 1.0), hy.EPI_BF16, s)
                    else:
                        self._gemm(gm["qkv"], self.xn, big, R, hy.EPI_BF16, s)
                    hy.call("frt_hy_attn_prep", _p(big), big.stride(0), _p(L.q_norm), _p(L.k_norm), _p(self.q),
                            _p(self.k_cache[j]), _p(self.v_cache[j]), _p(self.kv_len),
                            _p(self.pos3) if pos3 else None, _p(self.pos), _p(w.inv_freq), R, g.heads, g.kv_heads,
                            g.head_dim, g.rotary_dim, g.eps, sh, 1)
                    if R <= VERIFY_ROWS:
                        hy.call("frt_hy_attn_rows", _p(self.q), _p(self.k_cache[j]), _p(self.v_cache[j]),
                                _p(self.kv_len), _p(self.mix), _p(self.o_part), _p(self.ml_part), R, g.heads,
                                g.kv_heads, g.head_dim, *self._attn_split(R), self.scale, sh, 1)
                    elif PREFILL_ATTN and g.heads == 4 * g.kv_heads and g.head_dim == 256:
                        T = self.host_len + R
                        self._prefill_attn(j, R, T, sh)
                    else:
                        if self.fa2 is None:
                            self.fa2 = _Fa2()
                        T = self.host_len + R
                        self.fa2.causal(_p(self.q), _p(self.k_cache[j]), _p(self.v_cache[j]), _p(self.mix),
                                        _p(self.lse), R, T, g.heads, g.kv_heads, g.head_dim, self.scale, sh)
                    hy.call("frt_hy_attn_gate", _p(self.mix), _p(big), big.stride(0), _p(self.gated), R, g.heads,
                            g.head_dim, sh, 1)
                    if fuse_mid:
                        acc_rs = lin_out.long_acc(self.gated[:, : g.heads * g.head_dim], R, s)
                    elif tail_post:
                        lin_out.call_tail(self.gated[:, : g.heads * g.head_dim], self.h, R,
                                          self._tail(L.post_norm, self.xn, ("post", i)), s)
                    else:
                        self._gemm(gm["o"], self.gated[:, : g.heads * g.head_dim], self.h, R, hy.EPI_ADD, s)
                rr = R
                if last_row_out and i == last:          # dead rows: only the last row's MLP has a reader
                    self.h[:1].copy_(self.h[R - 1:R])
                    rr = 1
                gu = self.big[:, : 2 * g.inter]
                small_gu = not fuse_mid and gm["gu"].rows_gu_ok(rr)
                if fuse_mid:
                    self._norm_quant(op_gu, gm["gu"], L.post_norm, R, sh, acc=acc_rs[0], rs=acc_rs[1])
                    gm["gu"].long_prequant(gu, R, hy.EPI_BF16, s)
                elif small_gu and GU_NORM and not tail_post and rr <= 4:   # RMSNorm + gate|up + SiLU, one kernel
                    gm["gu"].rows_gu(self.h, rr, L.down_pqs, self.act, s, norm=(L.post_norm, g.eps, 1.0))
                elif (FP4_FUSED_OPS and not tail_post and gm["gu"].fp4_static_ok(rr) and L.down_pqs is not None
                      and gm["down"].fp4_static_ok(rr) and not (i < last and tail_in[i + 1])):
                    pg, pd = gm["gu"].parts[0].w, gm["down"].parts[0].w
                    qg, qd = gm["gu"].fp4_operand(self.h.device), gm["down"].fp4_operand(self.h.device)
                    hy.call("frt_hy_norm_quant_rows_fp4_static", _p(self.h), H, rr, H, _p(L.post_norm), g.eps, 1.0,
                            _p(self.xn), H, _p(pg.act_scale), _p(qg.xq), _p(qg.xsf), _p(qg.xgs), sh, 1)
                    gm["gu"].call_quantized(gu, rr, hy.EPI_BF16, s)
                    hy.call("frt_hy_silu_quant_rows_fp4_static", _p(gu), gu.stride(0), _p(L.down_pqs), rr, g.inter,
                            _p(pd.act_scale), _p(qd.xq), _p(qd.xsf), _p(qd.xgs), sh, 1)
                    gm["down"].call_quantized(self.h, rr, hy.EPI_ADD, s)
                    if i in self.taps:
                        self.taps_buf[:rr, self.taps.index(i)].copy_(self.h[:rr])
                    return
                else:
                    if not tail_post:
                        hy.call("frt_hy_rmsnorm", _p(self.h), H, _p(L.post_norm), _p(self.xn), H, rr, H, g.eps, 1.0,
                                sh, 1)
                    if small_gu:   # gate|up straight into the activation (rows_gu.cu)
                        gm["gu"].rows_gu(self.xn, rr, L.down_pqs, self.act, s)
                    else:
                        self._gemm(gm["gu"], self.xn, gu, rr, hy.EPI_BF16, s)
                down_tail = i < last and tail_in[i + 1]
                if not small_gu and (MLP_FUSED_QUANT and L.down_pqs is not None
                                     and gm["down"].mlp_down(gu, L.down_pqs, self.h, rr, hy.EPI_ADD, s)):
                    pass
                else:
                    if not small_gu:
                        if L.down_pqs is not None:
                            hy.call("frt_hy_silu_mul_scaled", _p(gu), gu.stride(0), _p(L.down_pqs), _p(self.act),
                                    g.inter, rr, g.inter, sh, 1)
                        else:
                            hy.call("frt_hy_silu_mul", _p(gu), gu.stride(0), _p(self.act), g.inter, rr, g.inter, sh, 1)
                    if down_tail:
                        gm["down"].call_tail(self.act, self.h, rr,
                                             self._tail(w.layers[i + 1].in_norm, self.xn, ("in", i + 1)), s)
                    else:
                        self._gemm(gm["down"], self.act, self.h, rr, hy.EPI_ADD, s)
                if i in self.taps:
                    self.taps_buf[:rr, self.taps.index(i)].copy_(self.h[:rr])
            calls.append(layer)
        return calls

    def head_rows(self, R: int, argmax: bool = True):
        """Final norm + LM head (FP32 logits) of rows 0..R-1 (R <= 16) and their argmax."""
        g, H = self.g, self.g.hidden

        def run():
            s = torch.cuda.current_stream().cuda_stream
            hy.call("frt_hy_rmsnorm", _p(self.h), H, _p(self.w.final_norm), _p(self.hn), H, R, H, g.eps, 1.0, s, 1)
            self._gemm(self.head, self.hn, self.logits, R, hy.EPI_F32, torch.cuda.current_stream())
            if argmax:
                hy.call("frt_hy_argmax", _p(self.logits), self.logits.stride(0), R, g.vocab, _p(self.argmax_out), _p(self.am_pv),
                        _p(self.am_pi), _p(self.am_cnt), self.am_slices, s, 1)
        return [run]

    def head_norm(self, R: int):
        """The final norm of head_rows alone: rows 0..R-1 of h into hn."""
        g, H = self.g, self.g.hidden

        def run():
            s = torch.cuda.current_stream().cuda_stream
            hy.call("frt_hy_rmsnorm", _p(self.h), H, _p(self.w.final_norm), _p(self.hn), H, R, H, g.eps, 1.0, s, 1)
        return [run]

    def fold(self, nrows: torch.Tensor):
        """Commit the first nrows (device int) rows of the last PEEK call into the DeltaNet states."""
        g = self.g
        qkvz_n = self.qkvz_n
        abo = g.lin_qkv + g.lin_v

        def run():
            s = torch.cuda.current_stream().cuda_stream
            for i in g.gdn_layers:
                j = self.gdn_index[i]
                L = self.w.layers[i]
                hy.call("frt_hy_gdn_conv", _p(self.v_qkvz[j]), qkvz_n, _p(L.conv_w), _p(self.conv_state[j]), None,
                        None, g.lin_v, VERIFY_ROWS, _p(nrows), g.lin_qkv, g.lin_k_heads, hy.FOLD, s, 1)
                if self.ab_fused:
                    ab, lda, ab_lo = _p(self.v_qkvz[j]) + 2 * abo, qkvz_n, (2 * g.lin_v_heads if L.ab_terms == 2 else 0)
                else:
                    ab, lda, ab_lo = _p(self.v_ab[j]), 2 * g.lin_v_heads, 0
                hy.call("frt_hy_gdn_recur", _p(self.v_qk[j]), _p(self.v_v[j]), g.lin_v, ab, lda, ab_lo,
                        _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), None, VERIFY_ROWS,
                        _p(nrows), g.lin_k_heads, g.lin_v_heads, hy.FOLD, s, 1)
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
               after_chunk=None):
        """Prefill / decode: commit rows (embeddings [R, H], optional rope positions [R, 3]) in chunks.
        Returns FP32 logits of the last row (and leaves taps / hn of the last chunk in place)."""
        R_all = embeds.shape[0]
        out = None
        for a in range(0, R_all, self.chunk):
            b = min(R_all, a + self.chunk)
            R = b - a
            self.h[:R].copy_(embeds[a:b])
            if pos3 is not None:
                self.pos3[:R].copy_(pos3[a:b].to(I32))
            self.run(self.rows(R, hy.COMMIT, pos3=pos3 is not None))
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
