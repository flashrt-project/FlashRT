"""Ora robot policy on SM 10.0 (B200): one resident episode, the official streaming semantics, native FlashRT
kernels.

The step program is the RTX one (models/ora/program_rtx.py, ``OraRtx``) with the tcgen05 hardware parts of the
Thor program (models/ora/pipeline_thor.py, ``OraThor``), built for sm_100a
(:mod:`flash_rt.hardware.blackwell.hybrid_sm100`).
"""
from __future__ import annotations

import dataclasses
import functools
import json
import os

import torch

from flash_rt.hardware.blackwell import hybrid_sm100
from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.models.ora.pipeline_thor import OraThor, ora_thor_options
from flash_rt.models.ora.program_rtx import LONG_STATE
from flash_rt.models.qwen3_5.pipeline_thor import HybridDecoderThor

# NVFP4 calls of this many rows or more (up to hybrid_sm100.UMMA_MAX_ROWS) run W4A4 on the tcgen05 rows GEMM
# (csrc/hybrid_sm100/rows_umma.cu) with the checkpoint's calibrated activation scales -- the numerics of the long rows
# and of the verification rounds, now also of every decode row and tail row of the MLPs (1: the default; an action turn
# 10.5 -> 9.2 ms). VALUE-CHANGING against 0, which keeps BF16 activations on the weight-only rows GEMM (Thor's path):
# measured on held-out probes next to a minimal perturbation, and in the closed loop (docs/ora_b200_sm100.md)
FP4_ROWS = int(os.environ.get("FRT_SM100_FP4_ROWS", "1"))


# VALUE-CHANGING, off by default: FP8 calls of this many rows or more (up to 16) run W8A8 with MXFP8 activations (the
# long rows' operand) on the tcgen05 rows GEMM; 0: BF16 activations on the weight-only rows GEMM (with Thor's NVFP4
# images of the projections in the action passes)
FP8_ROWS = int(os.environ.get("FRT_SM100_FP8_ROWS", "0"))


# shared passes (several sessions' rows in one decoder pass): each session's state kernels on a stream of its own,
# beside the other sessions' -- the long rows of a shared observation (SEG: 7.9 -> 6.3 ms a session's observation
# rows in a group of four) and the rows of a shared action turn and of the shared tails (BOUND: 4.3 -> 3.5 ms a
# session's action turn). Same values; 0: one session after another
SEG_PARALLEL = int(os.environ.get("FRT_SM100_SEG_PARALLEL", "1"))
BOUND_PARALLEL = int(os.environ.get("FRT_SM100_BOUND_PARALLEL", "1"))


# the attention of decode calls of this many rows or more (1: all; 5: the verification rounds; 0: none), and of the
# drafter's blocks, by frt_hy_attn_rows_tma: the new rows' queries and keys, the attention and its output gate in two
# launches fed by TMA instead of three (the same values)
ATTN_TMA = int(os.environ.get("FRT_SM100_ATTN_TMA", "5"))


# the certified text head of the verify rounds with its int8 copy streamed by TMA (the same tokens): 1 FP16 products, 2
# integer products; CERT_BOXED: the copy stored in the order it is streamed
CERT_TMA = int(os.environ.get("FRT_SM100_CERT_TMA", "2"))
CERT_BOXED = int(os.environ.get("FRT_SM100_CERT_BOXED", "1"))


# the verify round's program (all the same values): SPEC_CTX the drafter's context beside the layers after the last tap
# and the head; SPEC_PUT the round's result to the host by a kernel beside the drafter instead of a copy in front of it;
# SPEC_AHEAD (with SPEC_PUT) the next round launched behind the running one; DRAFT_BEGIN a draft block's first rows and
# their norm in one kernel instead of six launches
SPEC_CTX = int(os.environ.get("FRT_SM100_SPEC_CTX", "0"))
SPEC_PUT = int(os.environ.get("FRT_SM100_SPEC_PUT", "1"))
SPEC_AHEAD = int(os.environ.get("FRT_SM100_SPEC_AHEAD", "0"))
# a reasoning turn outside its rounds: TEXT_ENDS the work before the first round (steady observations) and the closing rows
# from CUDA graphs instead of launched kernel by kernel; TEXT_AHEAD think_end() returns with the closing rows launched
TEXT_ENDS = int(os.environ.get("FRT_SM100_TEXT_ENDS", "1"))
CTX_EARLY = int(os.environ.get("FRT_SM100_CTX_EARLY", "0"))   # OraRtx.context_early (+0.2 GB: a second long-row scratch)
TEXT_AHEAD = int(os.environ.get("FRT_SM100_TEXT_AHEAD", "0"))
# the drafter's candidate selection by frt_hy_df_topk_v3 (the same drafts)
DRAFT_SELECT = int(os.environ.get("FRT_SM100_DRAFT_SELECT", "1"))
# the whole embedding table on the device (+1.9 GiB): a round's text rows, and the drafter's anchor row, otherwise come
# from host memory
EMBED_DEVICE = int(os.environ.get("FRT_SM100_EMBED_DEVICE", "0"))
DRAFT_BEGIN = int(os.environ.get("FRT_SM100_DRAFT_BEGIN", "1"))


# the long rows' state kernels made for this card's 148 SMs (DecoderOptions.long_umma; the same values): 1 all of them, or
# a comma list of gdn, attn, gated; 0: Thor's. On a B200, a 1069-row observation's prefill: 9.81 ms with Thor's, 7.78 with
# gdn (the DeltaNet in two launches on tcgen05), 9.66 with attn, 9.81 with gated (no gain: not in the default), 7.62 with
# gdn and attn
LONG_KINDS = ("gdn", "attn", "gated")
_LR = os.environ.get("FRT_SM100_LONG_ROWS", "gdn,attn").strip()
LONG_ROWS = (LONG_KINDS if _LR == "1" else ()) if _LR in ("", "0", "1") else tuple(_LR.split(","))
if set(LONG_ROWS) - set(LONG_KINDS):
    raise ValueError(f"FRT_SM100_LONG_ROWS={_LR}: 0, 1 or a comma list of {', '.join(LONG_KINDS)}")
# "gdn": the state rows a block of the scan owns, 32 or 64 (speed only): for one session's run alone (128 blocks on the 148
# SMs), and for the runs of several sessions side by side (64 blocks each)
LONG_VB = tuple(int(v) for v in os.environ.get("FRT_SM100_LONG_VB", "32,64").split(","))


class HybridDecoderSm100(HybridDecoderThor):
    ROWS_FP4 = True
    linear_cls = hybrid_sm100.Linear
    dynamic_prefill = bool(int(os.environ.get("FRT_SM100_PREFILL_GRAPH", "1")))

    def _tap(self, i: int, rows: int):
        """The same rows on the library's copy (frt_hy_copy_rows): the shared passes' graphs are pointed at other
        sessions before a replay (OraSm100.group_rebind), and a graph that is cannot hold PyTorch's strided copy --
        the unused bytes of its functor are stale addresses off the host stack (GraphRebind.check refuses it)."""
        h, t = self.h, self.taps_buf
        dst = t[:, self.taps.index(i)]
        hy.call("frt_hy_copy_rows", h.data_ptr(), h.stride(0), dst.data_ptr(), t.stride(0), rows, h.shape[1],
                torch.cuda.current_stream().cuda_stream, 1)


    # ---- long rows (DecoderOptions.long_umma)
    def _long(self, kind: str, R: int) -> bool:
        return kind in self.opt.long_umma and R > hy.Linear.ROWS_MAX

    def _long_gdn(self, R: int) -> bool:
        g = self.g
        return (self._long("gdn", R) and self.gdn_wy_fn == "frt_hy_gdn_recur_wyf" and g.lin_v_heads == 2 * g.lin_k_heads
                and g.lin_k_dim == g.lin_v_dim == 128)

    _side_runs = 1      # sessions whose state kernels run side by side with the one being launched

    def _fork_runs(self, s, n: int, body):
        self._side_runs = n
        try:
            super()._fork_runs(s, n, body)
        finally:
            self._side_runs = 1

    def _wy_run_bytes(self, R: int) -> int:
        n = super()._wy_run_bytes(R)
        if "gdn" in self.opt.long_umma and self.g.lin_v_heads == 2 * self.g.lin_k_heads:
            n = max(n, (hybrid_sm100.gdn_long_umma_ws_bytes(R, self.g.lin_k_heads, self.g.lin_v_heads) + 255) // 256 * 256)
        return n

    def _gdn_conv_run(self, lin, R, *args):
        """With the recurrence of the same rows (the next _gdn_wy on them): one call makes q, k and v where it uses them."""
        if not self._long_gdn(R) or args[11] != hy.COMMIT:
            return super()._gdn_conv_run(lin, R, *args)
        x, ldx, w, state, qk = args[:5]
        self.__dict__.setdefault("_conv_runs", {})[qk] = dict(x=x, ldx=ldx, rs=self._rs(lin, R), conv_w=w, conv_state=state)

    def _gdn_wy(self, lin, R, ab_col, *args):
        conv = self.__dict__.get("_conv_runs", {}).pop(args[0], None)
        if conv is None:
            return super()._gdn_wy(lin, R, ab_col, *args)
        _, _, _, ab, lda, ab_lo, nea, dtb, rec, out, R_, kh, vh, ws, sh = args
        hybrid_sm100.gdn_long_umma(sh, **conv, ab=ab, ldab=lda, ab_lo=ab_lo, neg_exp_a=nea, dt_bias=dtb, rec_state=rec,
                                   ab_rs=self._rs(lin, R, ab_col) if self.ab_fused else None, out=out, ws=ws, R=R_, kh=kh, vh=vh,
                                   vb=LONG_VB[self._side_runs > 1])

    def _attn_prep(self, lin, R, *args):
        if not self._long("attn", R) or (self.g.head_dim, self.g.rotary_dim) != (256, 64):
            return super()._attn_prep(lin, R, *args)
        hy.call("frt_hy_attn_prep_long", *args[:-1], self._rs(lin, R), args[-1], 1)

    def _gated_norm(self, lin, R, z_col, *args, to=None):
        if not self._long("gated", R):
            return super()._gated_norm(lin, R, z_col, *args, to=to)
        o, z, ldz, w, out, R_, heads, eps, sh = args
        rs = self._rs(lin, R, z_col)
        op = self._out_operand(to, R, heads * 128)
        if op is not None:   # straight into the output projection's MXFP8 operand
            hy.call("frt_hy_gated_norm_long_mx8", o, z, ldz, rs, w, R_, heads, eps, *op, sh, 1)
            self._prequant = to
        else:
            hy.call("frt_hy_gated_norm_long", o, z, ldz, rs, w, out, R_, heads, eps, sh, 1)

    def _attn_decode(self, L, j, seq, qkv, R, out, part, pos3, sh) -> bool:
        if not 0 < self.opt.attn_tma <= R:
            return False
        g = self.g
        chunk, splits, target = self._attn_split(R)
        if target:
            return False
        hybrid_sm100.attn_rows_tma(
            sh, qkv=qkv, ldq=self.big.stride(0), q_norm=L.q_norm.data_ptr(), k_norm=L.k_norm.data_ptr(),
            k=seq.k_cache[j].data_ptr(), v=seq.v_cache[j].data_ptr(), slots=self.max_seq, base=seq.kv_len.data_ptr(),
            pos3=pos3.data_ptr() if pos3 is not None else None, pos=seq.pos.data_ptr(), inv_freq=self.w.inv_freq.data_ptr(),
            rot=g.rotary_dim, eps=g.eps, out=out, o_part=part[0].data_ptr(), ml_part=part[1].data_ptr(), R=R,
            heads=g.heads, kv_heads=g.kv_heads, D=g.head_dim, chunk=chunk, max_splits=splits, scale=self.scale)
        return True


def ora_sm100_options(unquantized: bool = False):
    """The tcgen05 paths of the Thor program; FRT_SM100_OPT (JSON: DecoderOptions fields, "linear.<field>" for
    LinearOptions) overrides fields for experiments.
    unquantized: the options of the unquantized (BF16) release, whose long rows and decode rows run the generic BF16
    kernels: the long-row forms of the state kernels (a 1069-row prefill 17.1 -> 15.9 ms on a B200) and the activation
    in the gate | up product's epilogue up to 4 rows (an action turn 15.6 -> 15.3 ms). The same values; the
    variables of ora_options (FRT_ORA_LONG_STATE, FRT_ORA_ROWS_SWIGLU) still decide when they are set.
    Its rows products of every row count take the rows kernel with a CTA cluster per output tile
    (LinearOptions.bf16_cluster_rows; another order of the sums; a verification round 5.36 -> 4.72 ms, an action turn
    14.30 -> 13.51 ms): a session's action turn and tails and the ones sessions share are on the one kernel, with the
    activation of gate | up in its own epilogue. FRT_SM100_UMMA_CLUSTER, when it is set, decides in its place (its
    BF16 bit and FRT_SM100_UMMA_CLUSTER_MIN_ROWS; 13: the verification rounds alone)."""
    o = ora_thor_options()
    o = dataclasses.replace(o, linear=dataclasses.replace(o.linear, fp4_rows=FP4_ROWS, fp8_rows=FP8_ROWS),
                            seg_parallel=o.seg_parallel or bool(SEG_PARALLEL),
                            bound_parallel=o.bound_parallel or bool(BOUND_PARALLEL), attn_tma=ATTN_TMA,
                            long_umma=LONG_ROWS,
                            gdn_step=int(os.environ.get("FRT_ORA_GDN_STEP", "2")))   # (the same values; 0: the old kernels)
    if unquantized and "FRT_ORA_LONG_STATE" not in os.environ:
        o = dataclasses.replace(o, long_state=LONG_STATE)
    if unquantized and "FRT_ORA_ROWS_SWIGLU" not in os.environ:
        o = dataclasses.replace(o, linear=dataclasses.replace(o.linear, rows_swiglu=4))
    if unquantized and "FRT_SM100_UMMA_CLUSTER" not in os.environ:
        o = dataclasses.replace(o, linear=dataclasses.replace(o.linear, bf16_cluster_rows=1))
    # the FP8 x BF16 kernel at every row count takes the action passes too, on the checkpoint's own FP8 weights: no NVFP4
    # images of them are made (FRT_ORA_DECODE_FP4, when it is set, decides)
    if hybrid_sm100.UMMA_E4M3 and hybrid_sm100.UMMA_E4M3_MIN_ROWS <= 1 and "FRT_ORA_DECODE_FP4" not in os.environ:
        o = dataclasses.replace(o, decode_fp4=())
    ov = json.loads(os.environ.get("FRT_SM100_OPT", "{}"))
    lin = {k[7:]: v for k, v in ov.items() if k.startswith("linear.")}
    top = {k: (tuple(v) if isinstance(v, list) else v) for k, v in ov.items() if not k.startswith("linear.")}
    if lin:
        o = dataclasses.replace(o, linear=dataclasses.replace(o.linear, **lin))
    return dataclasses.replace(o, **top)


class OraSm100(OraThor):
    options = staticmethod(ora_sm100_options)
    backend = hybrid_sm100.BACKEND
    decoder_cls = HybridDecoderSm100
    # vision: FA4's own tiles with two Q tiles per CTA (4.74 ms against 5.13 with Thor's 128 x 64 on a B200, the three
    # cameras of the real preset); prefill keeps 128 x 96 (9.79 against 9.88 ms)
    vision_fa4 = {"q_stage": 2}
    # the unquantized release's BF16 tower with its attention on FA4 too (the three cameras of the real preset:
    # 8.6 -> 5.3 ms; the RTX tower's attention kernel is built on mma.sync, 4.6 ms of the 8.6 here); 0: that kernel
    bf16_tower_fa4 = bool(int(os.environ.get("FRT_SM100_BF16_TOWER_FA4", "1")))
    # ... and its LayerNorms by rows (the same values; the three cameras of the real preset 5.55 -> 5.35 ms)
    bf16_tower_norm_rows = bool(int(os.environ.get("FRT_ORA_BF16_TOWER_NORM_ROWS", "1")))
    # the unquantized release's a | b projections in the qkv | z weight: one product a layer instead of two (an action
    # turn 15.6 -> 15.0 ms, a verification round 6.28 -> 6.06). a and b take the wide product's partial sums: against
    # the two weights, teacher-forced on 48 held-out turns, the action slots' top-1 agrees on 0.995 (a 2^-9
    # perturbation of the tower's output: 0.927) and the text rows' on 0.9947 (0.9928); 0: the two weights
    bf16_ab_packed = bool(int(os.environ.get("FRT_ORA_BF16_AB_PACKED", "1")))
    # a verify round's fold in one launch beside the drafter (5.00 -> 4.78 ms a round, same bytes)
    spec_side_fold = bool(int(os.environ.get("FRT_SM100_SIDE_FOLD", "1")))
    spec_side_context = bool(SPEC_CTX)
    spec_put_host = bool(SPEC_PUT)
    spec_ahead = bool(SPEC_PUT and SPEC_AHEAD)
    text_ends_graph = bool(TEXT_ENDS)
    text_end_ahead = bool(TEXT_AHEAD)
    context_early = bool(CTX_EARLY)
    drafter_linear_cls = hybrid_sm100.Linear   # the drafter's 16-row calls keep the long-row path too
    # shared observations (OraRtx.observe_batch): the sessions' cameras through the tower in one pass (3.7 ms a
    # session alone, 2.75 ms each for four). Here a session's bits are those of its own observe(): the long-row GEMMs
    # (CUTLASS tiles, cuBLASLt) and FA4 were measured to give a row the same bits at the rows of one to four sessions
    batch_vision = bool(int(os.environ.get("FRT_SM100_BATCH_VISION", "1")))
    observe_batch_exact = True
    # the tails of a shared action turn in one pass: the short-row kernels at 3 rows and at 3 rows per session
    tail_batch_exact = True
    # the serial text step (no drafter) from its graph: 3.63 -> 3.18 ms a token
    text_step_graph = bool(int(os.environ.get("FRT_SM100_TEXT_GRAPH", "1")))
    # the shared passes' graphs: one per group size, pointed at the group's sessions before a replay, so every group
    # of any number of robots has its graph with the sessions' state kernels side by side (0: one graph per group,
    # FRT_ORA_OBS_BATCH_GRAPHS of them). Needs a torch whose CUDAGraph keeps its cudaGraph_t
    group_rebind = (bool(int(os.environ.get("FRT_SM100_GROUP_REBIND", "1")))
                    and hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"))

    # The unquantized release in a fleet shares its observations like the quantized ones (0: every robot's observation
    # a pass of its own). What once ended in an illegal address under four clients was a session's K / V cache read
    # past its rows while it still held what the allocator had left there (sessions_rtx.OraSession zeroes it now)
    bf16_obs_batch = bool(int(os.environ.get("FRT_SM100_BF16_OBS_BATCH", "1")))

    def observe_batch_ok(self, n: int) -> bool:
        if self._checkpoint_bf16 and not self.bf16_obs_batch:
            return False
        return super().observe_batch_ok(n)

    def __init__(self, *args, **kwargs):
        # the options are the pair's: the unquantized release takes some of its own (ora_sm100_options)
        policy_dir = args[0] if args else kwargs["policy_dir"]
        self._checkpoint_bf16 = self.unquantized(policy_dir)
        self.options = functools.partial(ora_sm100_options, unquantized=self._checkpoint_bf16)
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_100a")   # FA4's own target, before its runtime is imported
        # FA4's general SM100 forward kernel at head dim 256 too (the one Thor runs; its dedicated two-CTA kernel
        # for 256 is not part of the vendored subset's forward entry)
        os.environ.setdefault("FLASH_ATTENTION_ARCH", "sm_110a")
        if EMBED_DEVICE:
            kwargs.setdefault("embed_on_host", False)
        super().__init__(*args, **kwargs)
        if self.drafter is not None and self.spec_ctx is not None and FP8_ROWS and any(
                p.w.fmt == hy.FP8 for L in self.drafter.layers for p in L["kv"].parts):
            self.spec_ctx = None      # the context's K / V projection would share its operand scratch with the decoder's
        if self.opt.attn_tma and self.drafter is not None:
            self.drafter.ring_attn = hybrid_sm100.attn_rows_tma
        if DRAFT_SELECT and self.drafter is not None:
            self.drafter.select_fn = "frt_hy_df_topk_v3"
        if DRAFT_BEGIN and self.drafter is not None:
            self.drafter.block_begin = hybrid_sm100.drafter_block_begin(self.drafter, self.embed_map, self.embed_cache)
        if CERT_TMA:
            hybrid_sm100.cert_head_tma(self.cert, int_products=CERT_TMA == 2, boxed=bool(CERT_BOXED))

    def _make_decoder(self, w, max_seq, device):
        dec = super()._make_decoder(w, max_seq, device)
        if int(os.environ.get("FRT_SM100_RTX_LONG", "0")):   # experiment: the RTX long-row DeltaNet kernels
            for gm in dec.gemms:
                for k in ("qkvz", "qkv"):
                    if gm.get(k) is not None:
                        gm[k].defer_rowscale = False
            dec.gdn_wy_fn = "frt_hy_gdn_recur_wy16"
        return dec
