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
tensor-core recurrence (``frt_hy_gdn_chunked``), shorter ones the row recurrence. ``DecoderOptions`` selects other
paths a model's reference numerics or measurements call for (the defaults are the paths above).

State (all on the device): BF16 KV [attention layers][slots][kv_heads][head_dim]; DeltaNet conv state
[layers][3][channels] BF16 and recurrent state [layers][v_heads][Dv][Dk] FP32; counters ``kv_len`` (cache slots
used) and ``pos`` (rotary position of the next text row).
"""
from __future__ import annotations

import contextlib
import ctypes
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.models.qwen3_5.weights_rtx import DecoderWeights

BF16, F32, I32 = torch.bfloat16, torch.float32, torch.int32
VERIFY_ROWS = 16
ATTN_CHUNK = 256
# committed rows at or above this count take the chunked DeltaNet (tensor cores); 0: always the row recurrence
GDN_CHUNK_MIN = int(os.environ.get("FRT_GDN_CHUNK_MIN", "48"))
ATTN_SMALL_ROWS = 4   # decode-size rows attention calls (DecoderOptions.attn_chunk_small)


@dataclass
class DecoderOptions:
    """Per-model choices of the decoder's paths; the defaults are the ones the module docstring describes."""
    linear: hy.LinearOptions = field(default_factory=hy.LinearOptions)
    # committed long rows (prefill) of the DeltaNet: "chunked" (frt_hy_gdn_chunked from GDN_CHUNK_MIN rows); "wy":
    # beyond 16 rows the WY form on BF16 tensor cores as prep / state scan / output kernels (gdn_wy.cu; q / k in BF16
    # as the official Ora runtime's multi-row path), the conv by row windows (bitwise the row conv); "row": the row
    # recurrence
    gdn_long: str = "chunked"
    # rows attention: splits sized from the live key count (key-group kernel, hy.attn_target_splits); False: fixed
    # ATTN_CHUNK-key splits (one-group kernel)
    attn_target_splits: bool = True
    # decode-size calls (<= ATTN_SMALL_ROWS rows) with fixed splits: this many keys per split (0: ATTN_CHUNK); 32
    # takes the one-warp decode kernel and, past 128 splits, the wide merge
    attn_chunk_small: int = 0
    # long rows: causal attention by frt_hy_attn_prefill (heads == 4 kv_heads, head_dim 256) instead of FA2
    prefill_attn: bool = False
    # rows(segs=...): each run's state kernels (DeltaNet conv and recurrence; attention where the target's kernel
    # keeps no scratch between calls) on a stream of its own, beside the other runs' (same values)
    seg_parallel: bool = False
    # rows(bound=...): each sequence's state kernels (DeltaNet conv and recurrence, attention prep and rows attention
    # with a partials scratch of its own) on a stream of its own, beside the other sequences' (same values)
    bound_parallel: bool = False
    # long rows: RMSNorm straight into the next GEMM's quantized operand (input norm -> FP8 projection; per-row-scaled
    # output projection + residual + post norm -> static NVFP4 MLP operand, the residual update in the FMA form,
    # bitwise frt_hy_rowscale_out)
    norm_quant: bool = False
    # long rows: the MLP activation quantized straight to the down projection's static NVFP4 operand
    mlp_fused_quant: bool = False
    # 9..16-row MLP on W4A4 rows FP4 with static scales: RMSNorm + operand quantization and SiLU x up x pqs + operand
    # quantization as one kernel each (same values)
    fp4_fused_ops: bool = False
    gu_norm: bool = False        # decode post-attention RMSNorm inside the gate|up kernel (with linear.rows_gu)
    # decode post-attention RMSNorm inside the gate|up rows GEMM (Linear.call_norm: frt_hy_rows_gemm_norm, the values of
    # the strided RMSNorm + rows GEMM) when the persistent gate|up kernel is off
    gu_rows_norm: bool = False
    # weight kinds ("qkvz", "qkv", "out", "o") whose per-row-scaled FP8 weights stream an NVFP4 image on the rows path
    # (<= 16 rows: decode, verification; PackedWeight.rows_copy). Value-changing; the long-row paths keep FP8
    decode_fp4: tuple = ()
    prefetch: bool = True        # rows GEMMs prefetch the start of the next weight into L2 (Linear.then)
    # RMSNorm kernel: "vec" (frt_hy_rmsnorm, a thread per 8 columns) or "strided" (frt_hy_rmsnorm_strided: the order
    # the fused-norm kernels behind linear.rows_norm / rows_gu, gu_norm, norm_quant and fp4_fused_ops reproduce)
    rmsnorm: str = "vec"
    scratch_taps: int = 5        # long-row scratch K covers a drafter fc over this many target layers
    # one committed DeltaNet row (decode): the conv kernel advances the conv state of the channels it read
    # (frt_hy_gdn_conv1, same values) instead of a separate state kernel
    gdn_conv1: bool = False
    # the state step of a DeltaNet layer in calls of at most 16 rows (decode, tails, bound rows, verification without a
    # lazy fold): 1: the conv, the recurrence and the gated norm in one launch (frt_hy_gdn_step, same bytes); 2: which
    # also writes the output projection's operand where that call takes a quantized one (Linear.rows_operand); 0: a
    # kernel each
    gdn_step: int = 0
    # long rows (with norm_quant and mlp_fused_quant): GEMMs that take the next elementwise step into their epilogue
    # where the target has them (Thor, csrc/hybrid_sm110: gate|up + SwiGLU + the down projection's operand; the
    # per-row-scaled output projection + the residual update), the same values
    fused_epilogues: bool = False
    # long-row gated norms take their FP32 SiLU of a BF16 z from a 65536-entry table where the target has it (Thor:
    # the values of the expression), one lookup instead of expf + an IEEE division
    silu_table: bool = False
    # long rows whose operations are stored in BF16 (weights that take BF16 activations: nothing to fuse them into):
    # the kernels written for a thousand rows, same values. Any of "norm" (frt_hy_rmsnorm_rows for the strided
    # RMSNorm), "silu" (frt_hy_silu_mul_rows) and, where the target has them (csrc/hybrid_sm110), "gated" (the gated
    # norm) and "conv" (the DeltaNet conv run)
    long_state: tuple = ()
    # decode calls of this many rows or more (0: none): the attention with the queries, keys and values made in it, fed by
    # TMA where the target has the kernel (SM 10.0: frt_hy_attn_rows_tma, two launches instead of three; the same values)
    attn_tma: int = 0
    # long rows: the state kernels made for a card of many SMs where the target has them (SM 10.0,
    # csrc/hybrid_sm100/long_rows.h), the same values: "gdn" the conv run and the WY recurrence in two launches on tcgen05,
    # "attn" the attention prep, "gated" the gated norm
    long_umma: tuple = ()


def _rp(t: torch.Tensor, r: int) -> int:
    """Address of row r of a row buffer."""
    return t.data_ptr() + r * t.stride(0) * t.element_size()


def _p(t: torch.Tensor) -> int:
    return t.data_ptr()


def _rowscaled_n(pw) -> int:
    """Rows of pw's largest per-row-scaled segment (0 if none)."""
    n, start = 0, 0
    for end, sc in pw.segments:
        if sc is None:
            n = max(n, end - start)
        start = end
    return n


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
    linear_cls = hy.Linear   # the Linear of the layers and the head (a target may route its long rows)

    def __init__(self, w: DecoderWeights, max_seq: int, prefill_chunk: int = 1024, taps=(), device="cuda",
                 opt: DecoderOptions | None = None):
        g = self.g = w.geo
        self.w = w
        self.opt = opt = opt or DecoderOptions()
        self.rms = "frt_hy_rmsnorm" if opt.rmsnorm == "vec" else "frt_hy_rmsnorm_strided"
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
        self.gdn_scratch = self.gdn_wy_ws = None
        self.gdn_wy_fn = "frt_hy_gdn_recur_wy16"   # the WY entry (same arguments; another target may name its own)
        if opt.gdn_long == "chunked" and GDN_CHUNK_MIN and Rm >= GDN_CHUNK_MIN:
            n = hy.lib().frt_hy_gdn_chunked_scratch(Rm, g.lin_k_heads, g.lin_v_heads)
            self.gdn_scratch = z(n, dt=F32)
        elif opt.gdn_long == "wy":
            n = max(16, hy.lib().frt_hy_gdn_wy_ws_bytes(Rm, g.lin_v_heads))
            if opt.seg_parallel:   # runs side by side: a region each (_wy_run_bytes)
                n = max(n, max(k * self._wy_run_bytes(Rm // k) for k in (2, 3, 4)))
            self.gdn_wy_ws = z(n, dt=torch.uint8)
        # rows(segs=...) with opt.seg_parallel: the streams of runs 1..3 (run 0 stays on the caller's)
        self.seg_streams = ([torch.cuda.Stream(device=dev) for _ in range(3)]
                            if opt.seg_parallel or opt.bound_parallel else None)
        # attention rows scratch
        self.max_splits = (max_seq + ATTN_CHUNK - 1) // ATTN_CHUNK
        part = self.max_splits * V
        if opt.attn_chunk_small:   # the combine kernels weigh at most 512 splits
            self.chunk_small = max(opt.attn_chunk_small, (max_seq + 512 * 16 - 1) // (512 * 16) * 16)
            self.max_splits_small = (max_seq + self.chunk_small - 1) // self.chunk_small
            part = max(part, self.max_splits_small * min(V, ATTN_SMALL_ROWS))
        self.o_part = z(part * g.heads * g.head_dim, dt=F32)
        self.ml_part = z(part * g.heads * 2, dt=F32)
        # rows(bound=...) with opt.bound_parallel: the partials of sequences 1..3 (their rows attention side by side)
        self.part_runs = [(self.o_part, self.ml_part)] + (
            [(z(part * g.heads * g.head_dim, dt=F32), z(part * g.heads * 2, dt=F32)) for _ in range(3)]
            if opt.bound_parallel else [])
        # head
        self.hn = z(Rm, H)
        self.logits = z(V, sum(p.N for p in w.head), dt=F32)    # head rows padded to 16: columns >= vocab are 0
        self.argmax_out = z(V, dt=I32)
        self.am_slices = 64
        self.am_pv = z(V * self.am_slices, dt=F32)
        self.am_pi = z(V * self.am_slices, dt=I32)
        self.am_cnt = z(V, dt=I32)
        # ---- linears (rows GEMM <= 16 rows, cuBLASLt beyond)
        # max_k / max_rowscaled_n also cover a DFlash drafter's fc over its target layers (it shares this scratch)
        rowscaled = [_rowscaled_n(pw) for L in w.layers for grp in (L.gu, L.down, L.qkvz, L.ab, L.out, L.qkv, L.o)
                     for pw in grp]
        self.scratch = hy.PrefillScratch(max_rows=Rm, max_k=max(g.inter, g.hidden, g.lin_v,
                                                                opt.scratch_taps * g.hidden),
                                         max_rowscaled_n=max([g.hidden] + rowscaled), device=dev)
        mk = lambda pws: self.linear_cls(pws, V, self.scratch, device=dev, opt=opt.linear)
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
        if opt.decode_fp4:   # NVFP4 images of the FP8 projections for the rows path (value-changing, opt-in)
            for d in self.gemms:
                for kind in opt.decode_fp4:
                    for gm in (d[kind].parts if kind in d else []):
                        pw = gm.w
                        if pw.fmt == hy.FP8 and pw.row_scale is not None and pw.dense_rows is None:
                            pw.rows_copy = hy.nvfp4_rows_copy(pw)
            torch.cuda.synchronize()
        # execution order on the rows path: each GEMM prefetches the start of the next one's weights into L2
        seq = []
        for d in self.gemms:
            seq += [d["qkvz"]] + ([d["ab"]] if "ab" in d else []) + [d["out"]] if "qkvz" in d else [d["qkv"], d["o"]]
            seq += [d["gu"], d["down"]]
        seq.append(self.head)
        if opt.prefetch:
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

    def _norm_quant(self, op, lin, w_norm, R, sh, acc=None, rs=None):
        """RMSNorm of self.h (after h += acc * rs when given) into lin's long-row operand op = lin.operand()."""
        fmt, gscale, seg = op
        d, g = lin.scratch, self.g
        hy.call("frt_hy_norm_quant", fmt, _p(acc) if acc is not None else None, _p(rs) if rs is not None else None,
                2 if acc is not None else 0, _p(self.h), g.hidden, _p(w_norm), g.eps, 1.0, R, g.hidden,
                _p(gscale) if gscale is not None else None, _p(d.xq), _p(d.xsf), _p(d.xscale),
                (ctypes.c_float * 4)(*seg), _p(d.alpha), sh, 1)

    @staticmethod
    def _acc_ok(lin) -> bool:
        pw = lin.parts[0].w
        return (len(lin.parts) == 1 and pw.row_scale is not None and len(pw.segments) == 1 and pw.fmt == hy.FP8
                and lin.opt.fp8_long != "w8a16" and lin.scratch is not None)

    # readers of the input projections' output (the arguments of their C entries, the stream last); another target
    # may route them (models/qwen3_5/pipeline_thor.py). `to`: the long-row output projection (_out_long) that reads
    # the gated output next, when there is one (a target may hand it its operand directly)
    attn_runs_parallel = False     # _prefill_attn keeps scratch between calls: the runs' attention one after another

    def _wy_run_bytes(self, R: int) -> int:
        """The WY workspace region of one run of R rows (runs side by side each take one)."""
        return (int(hy.lib().frt_hy_gdn_wy_ws_bytes(R, self.g.lin_v_heads)) + 255) // 256 * 256

    @contextlib.contextmanager
    def serial_runs(self):
        """Programs made inside run a shared pass's runs one after another, whatever the options say (the same
        values): for a pass that is launched kernel by kernel, and for a CUDA graph captured while a server's other
        threads use the device (it then takes no other stream in)."""
        self._serial_runs = True
        try:
            yield
        finally:
            self._serial_runs = False

    def runs_idle(self):
        """Before a CUDA graph is captured of a pass whose runs go side by side: wait for what their streams still
        run. A capture takes those streams in, and a kernel still in flight there (launched before the capture, the
        one the first captured kernel of that stream would depend on) is outside it: the capture is then invalid."""
        for st in self.seg_streams or ():
            st.synchronize()

    def _fork_runs(self, s, n: int, body):
        """body(i, stream) for runs 0 .. n - 1 of rows(segs=...): run 0 on the current stream s, the others each on
        a stream of its own. They start when s's work so far is done, and s goes on when they are (in a CUDA graph:
        n branches between two nodes)."""
        side = self.seg_streams[: n - 1]
        for i, st in enumerate(side, 1):
            st.wait_stream(s)
            with torch.cuda.stream(st):
                body(i, st)
        body(0, s)
        for st in side:
            s.wait_stream(st)

    def _long_state(self, kind: str, R: int) -> bool:
        """An R-row call of this operation takes its long-row kernel (DecoderOptions.long_state)."""
        return R > VERIFY_ROWS and kind in self.opt.long_state

    def _rmsnorm(self, x, w_norm, out, R, sh):
        """RMSNorm of the rows x [R, H] into out."""
        H = self.g.hidden
        long = self._long_state("norm", R) and self.rms == "frt_hy_rmsnorm_strided"
        hy.call("frt_hy_rmsnorm_rows" if long else self.rms, _p(x), H, _p(w_norm), _p(out), H, R, H, self.g.eps, 1.0,
                sh, 1)

    def _silu_mul(self, gu, pqs, out, R, sh):
        """bf16(bf16(silu(gate)) * up) of gu [R, 2 I] into out [R, I], times pqs per column when given."""
        I = self.g.inter
        if self._long_state("silu", R):
            hy.call("frt_hy_silu_mul_rows", _p(gu), gu.stride(0), _p(pqs) if pqs is not None else None, _p(out), I, R,
                    I, sh, 1)
        elif pqs is not None:
            hy.call("frt_hy_silu_mul_scaled", _p(gu), gu.stride(0), _p(pqs), _p(out), I, R, I, sh, 1)
        else:
            hy.call("frt_hy_silu_mul", _p(gu), gu.stride(0), _p(out), I, R, I, sh, 1)

    def _attn_prep(self, lin, R, *args):
        hy.call("frt_hy_attn_prep", *args, 1)

    def _gdn_conv_run(self, lin, R, *args):
        hy.call("frt_hy_gdn_conv_run", *args, 1)

    def _gdn_wy(self, lin, R, ab_col, *args):
        hy.call(self.gdn_wy_fn, *args, 1)

    def _gated_norm(self, lin, R, z_col, *args, to=None):
        hy.call("frt_hy_gated_norm", *args, 1)

    def _attn_gate(self, lin, R, *args, to=None):
        hy.call("frt_hy_attn_gate", *args, 1)

    def _out_long(self, lin, x, R, s):
        """The per-row-scaled output projection of R > 16 rows ahead of the post norm: (FP32 product, row scales) for
        _norm_quant to add into the residual, or (None, None) when the target updated self.h itself."""
        return lin.long_acc(x, R, s)

    def _mlp_long(self, L, gm, R, s) -> bool:
        """Gate|up, activation and down of R > 16 rows once the post-attention norm wrote gate|up's operand into the
        scratch; True when the target ran them (another target may fuse them: models/qwen3_5/pipeline_thor.py)."""
        return False

    def _prefill_attn(self, j, R, T, sh, seg=None):
        """The long-row attention of layer j: R queries against T keys (the cached rows and their own). seg
        (r0, sequence, index): the queries are rows r0.. of the row buffers and the keys that sequence's (rows of
        several sequences in one call: rows(segs=...))."""
        g = self.g
        if getattr(self, "pf_o", None) is None:
            Rm = self.Rm
            sms = torch.cuda.get_device_properties(self.dev).multi_processor_count
            items = max(4 * Rm * g.heads, 2 * sms * 64)
            self.pf_o = torch.empty(items * g.head_dim, dtype=F32, device=self.dev)
            self.pf_ml = torch.empty(items * 2, dtype=F32, device=self.dev)
            self.pf_ctr = torch.zeros(((Rm + 15) // 16) * g.kv_heads, dtype=I32, device=self.dev)
        # splits 0: the kernel's automatic choice (stream-K once a cached prefix exists); whole-SM blocks: launched
        # without PDL
        q, kc, vc, out = _p(self.q), self.k_cache, self.v_cache, _p(self.mix)
        if seg is not None:
            r0, b, _ = seg
            q, kc, vc, out = _rp(self.q, r0), b.k_cache, b.v_cache, _rp(self.mix, r0)
        hy.call("frt_hy_attn_prefill", q, g.heads * g.head_dim, _p(kc[j]), _p(vc[j]), out, self.mix.stride(0),
                _p(self.pf_o), _p(self.pf_ml), _p(self.pf_ctr), R, T, g.heads, g.kv_heads, g.head_dim, 0, self.scale,
                sh, 0)

    def _attn_decode(self, L, j, seq, qkv, R, out, part, pos3, sh) -> bool:
        """Layer j's attention of R <= VERIFY_ROWS rows over sequence seq's cache, from the projection's output (address
        qkv) to the gated output (address out), in the target's own kernels; part: the partials scratch. False: none
        here, the caller launches attn_prep and the rows attention (hybrid_sm100: DecoderOptions.attn_tma)."""
        return False

    def _attn_split(self, R):
        """(keys per split, splits, target splits) of the rows attention for R rows."""
        if self.opt.attn_target_splits:
            return ATTN_CHUNK, self.max_splits, hy.attn_target_splits(self.g.kv_heads)
        if self.opt.attn_chunk_small and R <= ATTN_SMALL_ROWS:
            return self.chunk_small, self.max_splits_small, 0
        return ATTN_CHUNK, self.max_splits, 0

    def _gemm(self, lin, x, y, R, epi, s):
        lin(x, y, R, epi, s)

    def _gdn_step(self, L, j, lin_out, mode, qkvz, qk, vb, ab, ab_lo, R, s, bound, run, par) -> int:
        """The state step of DeltaNet layer j for R <= 16 rows from the projection's rows on (opt.gdn_step): 1 with the
        gated rows in self.gated, 2 when the output projection's operand is written too (lin_out.call_operand)."""
        g = self.g
        op = lin_out.rows_operand(R, qkvz.device) if self.opt.gdn_step == 2 else None
        okw = {} if op is None else dict(operand=op.kind, op_rows=R, xq=_p(op.xq), xsf=_p(op.xsf),
                                         gs=_p(op.gs) if op.kind == 2 else None, xgs=_p(op.xgs) if op.kind == 2 else None)
        K = g.lin_v

        def step(b, r, n, sh):   # rows r .. r + n - 1 on b's states. They were last written a pass ago: read early
            hy.gdn_step(sh, x=_rp(qkvz, r), z=_rp(qkvz, r) + 2 * g.lin_qkv, ab=_rp(ab, r), ldx=qkvz.stride(0),
                        ldab=ab.stride(0), ab_lo=ab_lo, R=n, kh=g.lin_k_heads, vh=g.lin_v_heads, mode=mode,
                        state_early=1, conv_w=_p(L.conv_w), conv_state=_p(b.conv_state[j]),
                        rec_state=_p(b.rec_state[j]), neg_exp_a=_p(L.neg_exp_a), dt_bias=_p(L.dt_bias),
                        norm_w=_p(L.norm_w), eps=g.eps, qk=_rp(qk, r), v=_rp(vb, r), ldv=vb.stride(0),
                        mix=_p(self.mix) + r * K * 2, gated=_p(self.gated) + r * K * 2,
                        op_row=r, pdl=1, **okw)
        if bound is None:
            step(self, 0, R, s.cuda_stream)
        elif par:
            self._fork_runs(s, len(bound), lambda i, st: step(bound[i], i * run, run, st.cuda_stream))
        else:
            for i, b in enumerate(bound):
                step(b, i * run, run, s.cuda_stream)
        return 2 if op else 1

    # ------------------------------------------------------------------------------------------ programs
    def rows(self, R: int, mode: int, pos3: bool = False, parity: int = 0, pending: torch.Tensor | None = None,
             snaps=(), last_row_out: bool = False, bound=None, segs=None, run: int = 1):
        """Kernel calls appending R rows (embeddings in self.h[:R]). pos3: per-row (T, H, W) positions in
        self.pos3 (prompt rows with images); else text rows at self.pos + r. PEEK: the rows are kept in
        verification set `parity`; pending (device int): first fold that many rows of the other set (lazy fold).
        snaps (COMMIT): [(r, views)], 0 < r < R: the DeltaNet states after the first r rows are copied into
        views["deltanet_recurrent"][j] / views["deltanet_conv"][j] (a state capture inside the chunk).
        last_row_out: only the last row's output is wanted (a prompt whose logits are read at its end): the last
        layer's MLP runs for that row alone, which ends in self.h[0] (the other rows' outputs have no reader: later
        rows read the cached K / V and the recurrent state, both fixed before the last MLP).
        bound (COMMIT, R <= 4, text rows): row r belongs to another sequence, bound[r] (conv_state, rec_state,
        k_cache, v_cache, kv_len, pos as this decoder's): the projections and MLPs run once over the R rows, the
        state kernels once per row on that sequence's state, each exactly as in a 1-row call.
        run (with bound): every sequence has `run` consecutive rows, rows i * run .. of bound[i] (R = len(bound) *
        run <= 16): the state kernels once per sequence over its rows, as in a call of `run` rows. Whether a row of
        the projections and MLPs has the bits of that call is the target's to say (its kernels at both row counts).
        segs (COMMIT, long rows): [(sequence, cached rows)], the R rows are len(segs) equal runs, run i the rows of
        sequence i (as bound's; cached rows: its host count before these rows): the projections, norms and MLPs run
        once over all R rows, the state kernels (DeltaNet conv and recurrence, attention keys and the attention)
        once per run on its sequence's state. last_row_out: the runs' last rows end in self.h[0 .. len(segs))."""
        if bound is not None and (mode != hy.COMMIT or len(bound) * run != R or len(bound) > 4 or pos3 or snaps
                                  or not 1 <= run or R > VERIFY_ROWS):
            raise ValueError("bound rows: COMMIT, the same number of text rows per sequence, at most 4 sequences "
                             "and 16 rows")
        Rs = R
        if segs is not None:
            Rs = R // len(segs)
            if (mode != hy.COMMIT or bound is not None or snaps or pending is not None or Rs * len(segs) != R
                    or Rs <= VERIFY_ROWS or self.opt.gdn_long != "wy" or not self.opt.norm_quant):
                raise ValueError("segs: COMMIT of equal runs longer than a verification block, on the WY long rows")
        snaps = sorted((r, v) for r, v in snaps if 0 < r < R) if mode == hy.COMMIT else []
        g, w, H = self.g, self.w, self.g.hidden
        o = self.opt
        last = g.layers - 1
        if last_row_out and (last in self.taps or R < 2):
            last_row_out = False
        if mode == hy.PEEK and R > VERIFY_ROWS:
            raise ValueError("PEEK rows are verification rows (<= 16)")
        calls = []
        s_of = lambda: torch.cuda.current_stream()
        fork = not getattr(self, "_serial_runs", False)
        par = fork and segs is not None and len(segs) > 1 and o.seg_parallel         # the runs side by side
        par_b = fork and bound is not None and len(bound) > 1 and o.bound_parallel   # ... the bound sequences
        qkvz_n = self.qkvz_n
        attn_n = g.attn_q + 2 * g.attn_kv
        abo = g.lin_qkv + g.lin_v            # a / b columns inside the fused projection output
        for i, L in enumerate(w.layers):
            gm = self.gemms[i]

            def layer(i=i, L=L, gm=gm):
                s = s_of()
                sh = s.cuda_stream
                gdn = L.kind == "linear_attention"
                long_ops = o.norm_quant and R > VERIFY_ROWS
                lin_in, lin_out = (gm["qkvz"], gm["out"]) if gdn else (gm["qkv"], gm["o"])
                op_in = lin_in.operand() if long_ops and (not gdn or self.ab_fused) else None
                pre_in = op_in is not None and op_in[0] == hy.FP8
                op_gu = gm["gu"].operand() if long_ops else None
                fuse_mid = (op_gu is not None and op_gu[0] == hy.NVFP4 and self._acc_ok(lin_out)
                            and not (last_row_out and i == last))
                in_norm = not pre_in and lin_in.norm_ok(R) and (not gdn or self.ab_fused)   # norm inside qkvz / qkv
                if pre_in:
                    self._norm_quant(op_in, lin_in, L.in_norm, R, sh)
                elif not in_norm:
                    self._rmsnorm(self.h, L.in_norm, self.xn, R, sh)

                def project_in(y):
                    if pre_in:
                        lin_in.long_prequant(y, R, hy.EPI_BF16, s)
                    elif in_norm:
                        lin_in.call_norm(self.h, y, R, (L.in_norm, g.eps, 1.0), hy.EPI_BF16, s)
                    else:
                        self._gemm(lin_in, self.xn, y, R, hy.EPI_BF16, s)
                acc_rs = None
                if gdn:
                    j = self.gdn_index[i]
                    if mode == hy.PEEK:
                        vs = self.v_sets[parity]
                        qkvz, qk, vb, ab = vs["qkvz"][j], vs["qk"][j], vs["v"][j], vs["ab"][j]
                    else:
                        qkvz, qk, vb, ab = self.big[:, :qkvz_n], self.qk, self.vbuf, self.ab
                    project_in(qkvz)
                    if self.ab_fused:
                        ab, ab_lo = qkvz[:, abo:], (2 * g.lin_v_heads if L.ab_terms == 2 else 0)
                    else:
                        self._gemm(gm["ab"], self.xn, ab, R, hy.EPI_BF16, s)
                        ab_lo = 0
                    lazy = mode == hy.PEEK and pending is not None
                    wy = o.gdn_long == "wy" and mode == hy.COMMIT and R > VERIFY_ROWS and not snaps
                    stepped = 0
                    if o.gdn_step and R <= VERIFY_ROWS and not lazy and not snaps:   # the whole state step, one launch
                        stepped = self._gdn_step(L, j, lin_out, mode, qkvz, qk, vb, ab, ab_lo, R, s, bound, run, par_b)
                    elif lazy:   # previous verification's accepted rows (other set) folded first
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
                    elif wy and segs is not None:   # each run on its sequence's conv state
                        def conv_run(si, sh_):
                            b, r0 = segs[si][0], si * Rs
                            self._gdn_conv_run(lin_in, Rs, _rp(qkvz, r0), qkvz.stride(0), _p(L.conv_w),
                                               _p(b.conv_state[j]), _rp(qk, r0), 1, _rp(vb, r0), vb.stride(0), Rs,
                                               g.lin_qkv, g.lin_k_heads, mode, sh_)

                        def wy_run(si, sh_, ws=0):
                            b, r0 = segs[si][0], si * Rs
                            self._gdn_wy(lin_in, Rs, abo, _rp(qk, r0), _rp(vb, r0), vb.stride(0), _rp(ab, r0),
                                         ab.stride(0), ab_lo, _p(L.neg_exp_a), _p(L.dt_bias), _p(b.rec_state[j]),
                                         _p(self.mix) + r0 * g.lin_v * 2, Rs, g.lin_k_heads, g.lin_v_heads,
                                         _p(self.gdn_wy_ws) + ws, sh_)
                        if par:   # the runs side by side: a run's conv, then its recurrence in its own workspace
                            wsb = self._wy_run_bytes(Rs)
                            self._fork_runs(s, len(segs), lambda si, st: (conv_run(si, st.cuda_stream),
                                                                           wy_run(si, st.cuda_stream, si * wsb)))
                        else:
                            for si in range(len(segs)):
                                conv_run(si, sh)
                    elif wy:   # conv by row windows (bitwise the row conv), q / k written in BF16 for the WY form
                        self._gdn_conv_run(lin_in, R, _p(qkvz), qkvz.stride(0), _p(L.conv_w),
                                           _p(self.conv_state[j]), _p(qk), 1, _p(vb), vb.stride(0), R, g.lin_qkv,
                                           g.lin_k_heads, mode, sh)
                    elif bound is not None:   # each row (run of rows) on its sequence's conv state
                        def conv_b(i_, sh_):
                            b, r = bound[i_], i_ * run
                            if o.gdn_conv1 and run == 1:
                                hy.call("frt_hy_gdn_conv1", _rp(qkvz, r), qkvz.stride(0), _p(L.conv_w),
                                        _p(b.conv_state[j]), _rp(qk, r), _rp(vb, r), vb.stride(0), g.lin_qkv,
                                        g.lin_k_heads, sh_, 1)
                            else:
                                hy.call("frt_hy_gdn_conv", _rp(qkvz, r), qkvz.stride(0), _p(L.conv_w),
                                        _p(b.conv_state[j]), _rp(qk, r), _rp(vb, r), vb.stride(0), run, None,
                                        g.lin_qkv, g.lin_k_heads, mode, sh_, 1)

                        def recur_b(i_, sh_):
                            b, r = bound[i_], i_ * run
                            hy.call("frt_hy_gdn_recur", _rp(qk, r), _rp(vb, r), vb.stride(0), _rp(ab, r), ab.stride(0),
                                    ab_lo, _p(L.neg_exp_a), _p(L.dt_bias), _p(b.rec_state[j]),
                                    _p(self.mix) + r * g.lin_v * 2, run, None, g.lin_k_heads, g.lin_v_heads,
                                    hy.COMMIT, sh_, 1)
                        if par_b:   # the sequences side by side: a sequence's conv, then its recurrence
                            self._fork_runs(s, len(bound), lambda i_, st: (conv_b(i_, st.cuda_stream),
                                                                            recur_b(i_, st.cuda_stream)))
                        else:
                            for i_ in range(len(bound)):
                                conv_b(i_, sh)
                    elif o.gdn_conv1 and mode == hy.COMMIT and R == 1:
                        hy.call("frt_hy_gdn_conv1", _p(qkvz), qkvz.stride(0), _p(L.conv_w), _p(self.conv_state[j]),
                                _p(qk), _p(vb), vb.stride(0), g.lin_qkv, g.lin_k_heads, sh, 1)
                    else:
                        hy.call("frt_hy_gdn_conv", _p(qkvz), qkvz.stride(0), _p(L.conv_w), _p(self.conv_state[j]),
                                _p(qk), _p(vb), vb.stride(0), R, None, g.lin_qkv, g.lin_k_heads, mode, sh, 1)
                    if stepped:
                        pass
                    elif lazy:
                        hy.call("frt_hy_gdn_recur_lazy", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                                _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(self.mix), R,
                                g.lin_k_heads, g.lin_v_heads, _p(ps["qk"][j]), _p(ps["v"][j]), p_ab, _p(pending),
                                _p(pq), pq.stride(0), _p(self.conv_state[j]), g.lin_qkv, sh, 1)
                    elif snaps:
                        pass   # committed segment by segment above
                    elif wy and segs is not None:   # each run on its sequence's recurrent state
                        if not par:
                            for si in range(len(segs)):
                                wy_run(si, sh)
                    elif wy:
                        self._gdn_wy(lin_in, R, abo, _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                                     _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(self.mix), R,
                                     g.lin_k_heads, g.lin_v_heads, _p(self.gdn_wy_ws), sh)
                    elif bound is not None:   # each row (run of rows) on its sequence's recurrent state
                        if not par_b:
                            for i_ in range(len(bound)):
                                recur_b(i_, sh)
                    elif mode == hy.COMMIT:
                        self._recur_commit(L, j, qk, vb, ab, ab_lo, self.mix, R, sh)
                    else:
                        hy.call("frt_hy_gdn_recur", _p(qk), _p(vb), vb.stride(0), _p(ab), ab.stride(0), ab_lo,
                                _p(L.neg_exp_a), _p(L.dt_bias), _p(self.rec_state[j]), _p(self.mix), R, None,
                                g.lin_k_heads, g.lin_v_heads, mode, sh, 1)
                    if not stepped:
                        self._gated_norm(lin_in, R, g.lin_qkv, _p(self.mix), _p(qkvz) + g.lin_qkv * 2, qkvz.stride(0),
                                         _p(L.norm_w), _p(self.gated), R, g.lin_v_heads, g.eps, sh,
                                         to=lin_out if fuse_mid else None)
                    if fuse_mid:
                        acc_rs = self._out_long(lin_out, self.gated[:, : g.lin_v], R, s)
                    elif stepped == 2:
                        lin_out.call_operand(self.h, R, hy.EPI_ADD, s)
                    else:
                        self._gemm(gm["out"], self.gated[:, : g.lin_v], self.h, R, hy.EPI_ADD, s)
                else:
                    j = self.attn_index[i]
                    big = self.big[:, :attn_n]
                    project_in(big)
                    if bound is not None:   # each row (run of rows) on its sequence's K / V cache, length, position
                        hd2 = g.heads * g.head_dim * 2

                        def attn_b(i_, sh_, part=0):
                            b, r = bound[i_], i_ * run
                            op, ml = self.part_runs[part]
                            if self._attn_decode(L, j, b, _rp(big, r), run, _p(self.gated) + r * hd2, (op, ml), None, sh_):
                                return
                            hy.call("frt_hy_attn_prep", _rp(big, r), big.stride(0), _p(L.q_norm), _p(L.k_norm),
                                    _rp(self.q, r), _p(b.k_cache[j]), _p(b.v_cache[j]), _p(b.kv_len), None, _p(b.pos),
                                    _p(w.inv_freq), run, g.heads, g.kv_heads, g.head_dim, g.rotary_dim, g.eps, sh_, 1)
                            hy.call("frt_hy_attn_rows_gated", _rp(self.q, r), _p(b.k_cache[j]), _p(b.v_cache[j]),
                                    _p(b.kv_len), _p(self.gated) + r * hd2, _p(op), _p(ml), run,
                                    g.heads, g.kv_heads, g.head_dim, *self._attn_split(run), self.scale, _rp(big, r),
                                    big.stride(0), sh_, 1)
                        if par_b:   # the sequences side by side, each with its own partials
                            self._fork_runs(s, len(bound), lambda i_, st: attn_b(i_, st.cuda_stream, i_))
                        else:
                            for i_ in range(len(bound)):
                                attn_b(i_, sh)
                    elif segs is not None:   # each run on its sequence's K / V cache, length and positions
                        if not (o.prefill_attn and g.heads == 4 * g.kv_heads and g.head_dim == 256):
                            raise ValueError("segs: the long-row attention kernel (prefill_attn)")
                        def attn_run(si, sh_):
                            (b, cached), r0 = segs[si], si * Rs
                            self._attn_prep(lin_in, Rs, _rp(big, r0), big.stride(0), _p(L.q_norm), _p(L.k_norm),
                                            _rp(self.q, r0), _p(b.k_cache[j]), _p(b.v_cache[j]), _p(b.kv_len),
                                            _rp(self.pos3, r0) if pos3 else None, _p(b.pos), _p(w.inv_freq), Rs,
                                            g.heads, g.kv_heads, g.head_dim, g.rotary_dim, g.eps, sh_)
                            self._prefill_attn(j, Rs, cached + Rs, sh_, seg=(r0, b, si))
                        if par and self.attn_runs_parallel:
                            self._fork_runs(s, len(segs), lambda si, st: attn_run(si, st.cuda_stream))
                        else:
                            for si in range(len(segs)):
                                attn_run(si, sh)
                        self._attn_gate(lin_in, R, _p(self.mix), _p(big), big.stride(0), _p(self.gated), R,
                                        g.heads, g.head_dim, sh, to=lin_out if fuse_mid else None)
                    elif R <= VERIFY_ROWS and self._attn_decode(L, j, self, _p(big), R, _p(self.gated),
                                                                (self.o_part, self.ml_part),
                                                                self.pos3 if pos3 else None, sh):
                        pass
                    else:
                        self._attn_prep(lin_in, R, _p(big), big.stride(0), _p(L.q_norm), _p(L.k_norm), _p(self.q),
                                        _p(self.k_cache[j]), _p(self.v_cache[j]), _p(self.kv_len),
                                        _p(self.pos3) if pos3 else None, _p(self.pos), _p(w.inv_freq), R, g.heads,
                                        g.kv_heads, g.head_dim, g.rotary_dim, g.eps, sh)
                        if R <= VERIFY_ROWS:   # split-KV rows attention, output gate fused into its combine
                            hy.call("frt_hy_attn_rows_gated", _p(self.q), _p(self.k_cache[j]), _p(self.v_cache[j]),
                                    _p(self.kv_len), _p(self.gated), _p(self.o_part), _p(self.ml_part), R, g.heads,
                                    g.kv_heads, g.head_dim, *self._attn_split(R), self.scale, _p(big), big.stride(0),
                                    sh, 1)
                        else:
                            T = self.host_len + R
                            if o.prefill_attn and g.heads == 4 * g.kv_heads and g.head_dim == 256:
                                self._prefill_attn(j, R, T, sh)
                            else:
                                if self.fa2 is None:
                                    self.fa2 = _Fa2()
                                self.fa2.causal(_p(self.q), _p(self.k_cache[j]), _p(self.v_cache[j]), _p(self.mix),
                                                _p(self.lse), R, T, g.heads, g.kv_heads, g.head_dim, self.scale, sh)
                            self._attn_gate(lin_in, R, _p(self.mix), _p(big), big.stride(0), _p(self.gated), R,
                                            g.heads, g.head_dim, sh, to=lin_out if fuse_mid else None)
                    if fuse_mid:
                        acc_rs = self._out_long(lin_out, self.gated[:, : g.heads * g.head_dim], R, s)
                    else:
                        self._gemm(gm["o"], self.gated[:, : g.heads * g.head_dim], self.h, R, hy.EPI_ADD, s)
                rr = R
                if last_row_out and i == last:          # dead rows: only the last row's MLP has a reader
                    for si in range(R // Rs):           # (a run's last row: row si)
                        self.h[si:si + 1].copy_(self.h[(si + 1) * Rs - 1:(si + 1) * Rs])
                    rr = R // Rs
                gu = self.big[:, : 2 * g.inter]
                swiglu = not fuse_mid and gm["gu"].swiglu_ok(rr)      # gate|up writes the activation (BF16 weights)
                small_gu = swiglu or (not fuse_mid and gm["gu"].rows_gu_ok(rr))
                if fuse_mid:
                    self._norm_quant(op_gu, gm["gu"], L.post_norm, R, sh, acc=acc_rs[0], rs=acc_rs[1])
                    if self._mlp_long(L, gm, R, s):     # gate|up, activation and down run by the target
                        if i in self.taps:
                            self._tap(i, rr)
                        return
                    gm["gu"].long_prequant(gu, R, hy.EPI_BF16, s)
                elif swiglu:
                    if o.gu_rows_norm and self.rms == "frt_hy_rmsnorm_strided" and gm["gu"].norm_ok(rr):
                        gm["gu"].call_swiglu(self.h, L.down_pqs, self.act, rr, (L.post_norm, g.eps, 1.0), s)
                    else:
                        self._rmsnorm(self.h, L.post_norm, self.xn, rr, sh)
                        gm["gu"].call_swiglu(self.xn, L.down_pqs, self.act, rr, None, s)
                elif small_gu and o.gu_norm and rr <= 4:   # RMSNorm + gate|up + SiLU, one kernel
                    gm["gu"].rows_gu(self.h, rr, L.down_pqs, self.act, s, norm=(L.post_norm, g.eps, 1.0))
                elif (o.fp4_fused_ops and gm["gu"].fp4_static_ok(rr) and L.down_pqs is not None
                      and gm["down"].fp4_static_ok(rr)):
                    pg, pd = gm["gu"].parts[0].w, gm["down"].parts[0].w
                    qg, qd = gm["gu"].fp4_operand(self.h.device), gm["down"].fp4_operand(self.h.device)
                    hy.call("frt_hy_norm_quant_rows_fp4_static", _p(self.h), H, rr, H, _p(L.post_norm), g.eps, 1.0,
                            _p(self.xn), H, _p(pg.act_scale), _p(qg.xq), _p(qg.xsf), _p(qg.xgs), sh, 1)
                    if gm["gu"].swiglu_fp4_ok(gm["down"], rr):
                        gm["gu"].call_swiglu_fp4(gm["down"], L.down_pqs, rr, s)
                    else:
                        gm["gu"].call_quantized(gu, rr, hy.EPI_BF16, s)
                        hy.call("frt_hy_silu_quant_rows_fp4_static", _p(gu), gu.stride(0), _p(L.down_pqs), rr, g.inter,
                                _p(pd.act_scale), _p(qd.xq), _p(qd.xsf), _p(qd.xgs), sh, 1)
                    gm["down"].call_quantized(self.h, rr, hy.EPI_ADD, s)
                    if i in self.taps:
                        self._tap(i, rr)
                    return
                elif (o.gu_rows_norm and not small_gu and self.rms == "frt_hy_rmsnorm_strided"
                      and gm["gu"].norm_ok(rr)):
                    gm["gu"].call_norm(self.h, gu, rr, (L.post_norm, g.eps, 1.0), hy.EPI_BF16, s)
                else:
                    self._rmsnorm(self.h, L.post_norm, self.xn, rr, sh)
                    if small_gu:   # gate|up straight into the activation (rows_gu.cu)
                        gm["gu"].rows_gu(self.xn, rr, L.down_pqs, self.act, s)
                    else:
                        self._gemm(gm["gu"], self.xn, gu, rr, hy.EPI_BF16, s)
                if small_gu:
                    self._gemm(gm["down"], self.act, self.h, rr, hy.EPI_ADD, s)
                elif not (o.mlp_fused_quant and L.down_pqs is not None
                          and gm["down"].mlp_down(gu, L.down_pqs, self.h, rr, hy.EPI_ADD, s)):
                    if gm["down"].silu_ok(rr):   # the activation inside the down projection's kernel
                        gm["down"].call_silu(gu, L.down_pqs, self.h, rr, hy.EPI_ADD, s)
                    else:
                        self._silu_mul(gu, L.down_pqs, self.act, rr, sh)
                        self._gemm(gm["down"], self.act, self.h, rr, hy.EPI_ADD, s)
                if i in self.taps:
                    self._tap(i, rr)
            calls.append(layer)
        return calls

    def _tap(self, i: int, rows: int):
        """Layer i's hidden rows into the taps buffer (the features a drafter reads)."""
        self.taps_buf[:rows, self.taps.index(i)].copy_(self.h[:rows])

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
            hy.call(self.rms, _p(self.h), H, _p(self.w.final_norm), _p(self.hn), H, R, H, g.eps, 1.0, s, 1)
            self._gemm(self.head, self.hn, self.logits, R, hy.EPI_F32, torch.cuda.current_stream())
            if argmax:
                hy.call("frt_hy_argmax", _p(self.logits), self.logits.stride(0), R, g.vocab, _p(self.argmax_out),
                        _p(self.am_pv), _p(self.am_pi), _p(self.am_cnt), self.am_slices, s, 1)
        return [run]

    def head_norm(self, R: int):
        """The final norm of head_rows alone: rows 0..R-1 of h into hn."""
        g, H = self.g, self.g.hidden

        def run():
            s = torch.cuda.current_stream().cuda_stream
            hy.call(self.rms, _p(self.h), H, _p(self.w.final_norm), _p(self.hn), H, R, H, g.eps, 1.0, s, 1)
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
                    ab, lda, ab_lo = _p(vs["qkvz"][j]) + 2 * abo, qkvz_n, (2 * g.lin_v_heads if L.ab_terms == 2 else 0)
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
        terms = {self.w.layers[i].ab_terms for i in g.gdn_layers}
        if len(terms) != 1:
            raise ValueError("fold_layers: DeltaNet layers with different a / b encodings")
        if self.ab_fused:
            ab, ab_ls, lda, ab_lo = (_p(vs["qkvz"]) + 2 * abo, V * qkvz_n, qkvz_n,
                                     2 * g.lin_v_heads if terms == {2} else 0)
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
