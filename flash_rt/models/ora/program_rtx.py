"""Ora robot policy on RTX SM120: one resident episode, the official streaming semantics, native kernels.

A turn starts with an observation (3 cameras + 20-d state): the turn's 917 rows (opening turn: + prompt) are
appended to the hybrid decoder after the preserved context. The first generated token is the route: a greedy argmax
of FP32 scores restricted to [<think>, 4096 action ids, <|robot_task_done|>].

* action route: 5 FSQ tokens (slot 0 = the route token, greedy; slots 1-4 top-25 sampling at the adaptive action
  temperature, with the progressive repeat guard), appended as 4 single rows + one 3-row tail
  [token 4, <|im_end|>, \\n]; then the turn is evicted from attention (K/V length and positions return to the
  preserved prefix). The DeltaNet state is never rolled back: it absorbs every row, as the official runtime does.
* text route: text (ids < 248077 or task-done, BF16-rounded logits) until <|im_end|>, then \\n; the turn is
  preserved. Greedy by default; at a text temperature each token is a top-k sample (set_text_sampling, or a turn's
  own options), and with the drafter the verify round is speculative sampling against its drafts.

The protocol's other turns run on the same program: an observation without the state text (proprioception off),
and an operator's chat (observe(text=..., reply=...): the text route is forced, with or without reasoning, with the
cameras or as text alone; task-done is not a chat token). A chat with uploaded media is a prefix prepared by the host
(observe_prefix: token ids, positions, vision tokens of any size from vision_embed, K / V lifetimes per segment); an
assistant turn written by someone else is appended as if generated (append_assistant).

Device counters: decoder ``kv_len`` (K/V rows, = preserved + transient) and ``pos`` (rotary position of the next
text row). Host mirrors: ``preserved_len`` / ``preserved_end``.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.models.ora.fsq import FsqDecoder, drop_blas_workspaces
from flash_rt.models.ora.image_rtx import CameraPrep, smart_resize
from flash_rt.models.ora.layout import OraLayout
from flash_rt.models.ora.vision_rtx import VisionTowerRtx
from flash_rt.models.qwen3_5.pipeline_rtx import DecoderOptions, HybridDecoderRtx
from flash_rt.models.qwen3_5.weights_rtx import load_decoder

BF16, F32, I32, I64 = torch.bfloat16, torch.float32, torch.int32, torch.int64


def _p(t: torch.Tensor) -> int:
    return t.data_ptr()


# steady-turn embedding rows from a device copy (the rest of the host table through UVA)
EMBED_CACHE = int(os.environ.get("FRT_ORA_EMBED_CACHE", "1"))
# action slots: select_index + repeat guard in one kernel per slot (frt_hy_topk_sample_guard); the Exp(1) draws of
# torch.multinomial stay torch's (drawn in the same order before the slots)
FUSED_SAMPLER = int(os.environ.get("FRT_ORA_FUSED_SAMPLER", "1"))
# verify rounds: the text head's masked greedy argmax certified from an int8 copy (frt_hy_cert_argmax: bitwise the
# BF16 head's, reading ~half the bytes); 2: an int4 stage first, the int8 copy only for the rows it keeps
CERT_HEAD = int(os.environ.get("FRT_ORA_CERT_HEAD", "1"))
# verify rounds: the integer bookkeeping (\n after <|im_end|>, acceptance, kept rows, finish, counters) as three
# small kernels instead of ~25 torch ops
FUSED_ACCEPT = int(os.environ.get("FRT_ORA_FUSED_ACCEPT", "1"))
# drafter: top-k + selector walk in the fast form (the same drafts, fewer serial steps)
FAST_SELECT = int(os.environ.get("FRT_ORA_FAST_SELECT", "1"))
# shared observations: the most groups of sessions that keep a CUDA graph of their own (further groups are launched)
OBS_BATCH_GRAPHS = int(os.environ.get("FRT_ORA_OBS_BATCH_GRAPHS", "512"))
# graphs captured while turns are served (a turn's first occurrence): only the capturing thread is held to the
# capture's rules -- a server's other threads (decoding the next request's frames) go on using the device
LAZY_CAPTURE = "thread_local"
# shared observations: the sessions' cameras through the vision tower in one pass (0: a pass per session). Off on
# SM 12.0: its tower's attention and split-K GEMMs give an image values that depend on how many images the pass holds
# (6e-2 relative between one and two observations)
BATCH_VISION = int(os.environ.get("FRT_ORA_BATCH_VISION", "0"))


LONG_STATE = ("norm", "silu", "gated", "conv")


def long_state(v: str) -> tuple:
    """FRT_ORA_LONG_STATE: "0" none, "1" every one, or a comma list of DecoderOptions.long_state's names."""
    names = LONG_STATE if v.strip() == "1" else tuple(k.strip() for k in v.split(",") if k.strip() not in ("", "0"))
    if set(names) - set(LONG_STATE):
        raise ValueError(f"FRT_ORA_LONG_STATE={v!r}: a comma list of {', '.join(LONG_STATE)}, 0 or 1")
    return names


def ora_options() -> DecoderOptions:
    """The decoder / Linear paths Ora runs: the official runtime's numerics (W4A4 with the checkpoint's calibrated
    activation scales on 9..16-row and long NVFP4 calls, MXFP8 W8A8 on long FP8 calls, the BF16-input WY DeltaNet on
    long rows) and the fusions measured on Ora's shapes (docs/ora_rtx_sm120.md, Options). FRT_ORA_* override some for
    experiments."""
    env = lambda k, d: os.environ.get(k, d)
    on = lambda k: bool(int(env(k, "1")))
    lin = hy.LinearOptions(
        fp4_rows=9 if on("FRT_ORA_FP4_UNITS") else 0, lt_nvfp4_from=16, nvfp4_act=env("FRT_ORA_NVFP4_ACT", "static"),
        fp8_long=env("FRT_ORA_FP8_LONG", "w8a8"), rowscale_bf16=True, lt_split_k=True, rows_gu=on("FRT_ORA_ROWS_GU"),
        rows_norm=on("FRT_ORA_ROWS_NORM"), tpb_short=True, kb=1, gemm_pdl_rows=int(env("FRT_ORA_GEMM_PDL_ROWS", "1")),
        rows_silu=int(env("FRT_ORA_ROWS_SILU", "0")), rows_swiglu=int(env("FRT_ORA_ROWS_SWIGLU", "0")))
    return DecoderOptions(
        linear=lin, gdn_long="wy" if on("FRT_ORA_GDN_WY") else "row", attn_target_splits=False, attn_chunk_small=32,
        prefill_attn=on("FRT_ORA_PREFILL_ATTN"), norm_quant=True, mlp_fused_quant=True,
        fp4_fused_ops=on("FRT_ORA_FP4_FUSED_OPS"), gu_norm=on("FRT_ORA_GU_NORM"), prefetch=False, rmsnorm="strided",
        scratch_taps=8, gdn_conv1=on("FRT_ORA_GDN_CONV1"), gdn_step=int(env("FRT_ORA_GDN_STEP", "0")),
        seg_parallel=bool(int(env("FRT_ORA_SEG_PARALLEL", "0"))), bound_parallel=bool(int(env("FRT_ORA_BOUND_PARALLEL", "0"))),
        long_state=long_state(env("FRT_ORA_LONG_STATE", "0")))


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
    # the hardware parts: a program for another target subclasses OraRtx and makes its own (models/ora/pipeline_thor.py)
    options = staticmethod(ora_options)
    backend = "sm120"       # the hybrid library its kernels are bound to (one architecture per process: hy.claim)
    # the unquantized release's a | b projections inside the qkv | z weight (weights_rtx.bf16_ab_packed: other partial
    # sums in a and b); None: FRT_ORA_BF16_AB_PACKED, off
    bf16_ab_packed = None
    # verify rounds: the DeltaNet states of the kept rows in one launch on a second stream, beside the drafter's
    # context and next drafts (same bytes as the per-layer fold in line; joined before the round ends)
    spec_side_fold = False
    # verify rounds: the drafter's context over the round's rows on a stream of its own from the last tapped layer on,
    # beside the layers after it and the text head (it reads the tapped rows and the cache length the round began with,
    # nothing the acceptance decides); joined before the next drafts
    spec_side_context = False
    # where that stream is joined: before the text head (a head whose blocks take whole SMs and the context's last kernels
    # would otherwise wait for each other), or only before the next drafts
    spec_context_join_head = True
    # verify rounds: the round's result to the host by a kernel's plain stores (frt_hy_put_host_seq), on the side
    # stream where there is one, instead of a copy between the acceptance and the next drafts
    spec_put_host = False
    # verify rounds from the graph (with spec_put_host): think_round() returns when the round's result is on the host,
    # while the device still folds the states and drafts the next block; the next round is launched behind them
    spec_ahead = False
    # reasoning turns: the work before the first verify round (the steady observation's rows into the drafter's context,
    # the first drafts) and after the last one (the closing rows and their context) from CUDA graphs
    text_ends_graph = False
    # think_end() returns once the closing rows are launched: the turn's text is complete, and the cache length and the
    # rope position they leave are counted on the host instead of read back
    text_end_ahead = False
    # turns whose route is known to be text before their rows are appended (an episode's opening turn, an operator chat
    # reply that reasons first): the rows go into the drafter's context on a stream of their own as soon as the last
    # tapped layer has run, beside the layers after it, the route head and the host's read of the route
    context_early = False
    drafter_linear_cls = None   # the drafter's Linear (None: hy.Linear); a target may route its rows calls
    batch_vision = bool(BATCH_VISION)    # observe_batch: the sessions' cameras through the tower in one pass
    # the unquantized release (config.json: ora_precision bf16) runs the tower in BF16 as well, the numerics of the
    # official BF16 runtime; 0: the card's own tower for it too, as for the quantized pairs
    bf16_tower = bool(int(os.environ.get("FRT_ORA_BF16_TOWER", "1")))
    # act_finish_batch gives each session the state its own tail leaves: the target's short-row kernels give a row
    # the same bits in a call of 3 rows and in one of 3 rows per session. A target that has measured it says so
    # (FRT_ORA_TAIL_BATCH=1: declared for an experiment)
    tail_batch_exact = bool(int(os.environ.get("FRT_ORA_TAIL_BATCH", "0")))
    # think() (serial text, no drafter): a token's kernels from a CUDA graph instead of launched one by one from the
    # host (same values; the token still comes back to the host each step)
    text_step_graph = bool(int(os.environ.get("FRT_ORA_TEXT_GRAPH", "0")))
    # the shared passes' CUDA graphs (action slots, tails, observation rows): one per group size, pointed at the
    # group's session buffers before a replay (core/cuda_graph_rebind.py), instead of one per group of sessions.
    # Same values; every group has a graph, whatever the number of sessions. Off: one graph per group
    group_rebind = bool(int(os.environ.get("FRT_ORA_GROUP_REBIND", "0")))
    # the host's part of a robot turn while the device works, not between its stages: observe(act=True) launches the
    # action program as soon as it has read an action route; act() launches the sampling state's update and the eviction
    # behind the tail instead of after its wait, and the sampling state it reports comes with them (act_sampling). The
    # same kernels in the same stream order: same values
    host_ahead = bool(int(os.environ.get("FRT_ORA_HOST_AHEAD", "0")))

    @property
    def observe_batch_exact(self) -> bool:
        """Does observe_batch give each session the bits of its own observe()? The program's structure does (every
        state kernel runs per session on its own state); what remains is whether the long-row GEMMs and the tower
        give a row the same bits whatever the row count. Here: only where the long rows take cuBLASLt's plain result
        (lt_split_k 0: split-K's split follows the rows, and the other settings have not been measured) and the
        tower runs per session. A target that has measured its own build says so on its class (OraSm100).
        Not with the unquantized release: its long rows are the vendor's dense BF16 GEMM, and a row's bits there
        follow the row count (measured on SM 12.0: two sessions' rows in one call are not each session's own)."""
        return not self.opt.linear.lt_split_k and not self.batch_vision and not self.unquantized(self.dir)

    def _make_decoder(self, w, max_seq: int, device):
        return HybridDecoderRtx(w, max_seq=max_seq, prefill_chunk=self.turn_rows_max, taps=self.taps, device=device,
                                opt=self.opt)

    @staticmethod
    def turn_rows_for(L, camera_shapes) -> int:
        """Rows the prefill buffers hold for these cameras: a turn is the cameras' image tokens, the state and the
        turn's fixed text (119 rows), and in an episode's first turn the task prompt. 1024 rows hold three 450 x 600
        cameras (798 image tokens) with a prompt of about a hundred tokens; larger cameras get what they need with the
        same room for the prompt, in steps of 64. A turn with more rows (a longer prompt, a long chat message) is
        appended in chunks of this size."""
        image = 0
        for h, w in camera_shapes:
            hh, ww = smart_resize(h, w, L.patch * L.merge)
            image += (hh // L.patch) * (ww // L.patch) // L.merge ** 2
        return max(1024, -(-(image + 224) // 64) * 64)

    @staticmethod
    def unquantized(policy_dir) -> bool:
        """Is this the unquantized release (config.json: ora_precision bf16)?"""
        return json.loads((Path(policy_dir) / "config.json").read_text()).get("ora_precision") == "bf16"

    def _bf16_tower(self, policy_dir) -> bool:
        """Does this checkpoint take the BF16 tower? (the unquantized release, unless bf16_tower is off)"""
        return self.bf16_tower and self.unquantized(policy_dir)

    def _make_vision(self, policy_dir, device):
        return VisionTowerRtx(policy_dir, self.prep.grids, device, fp8=False if self._bf16_tower(policy_dir) else None)

    def _same_tower(self, grids):
        """A tower of the model's own kind over other grids."""
        v = self.vision
        if type(v) is VisionTowerRtx:
            return VisionTowerRtx(self.dir, grids, self.dev, fp8=v.use_fp8)
        return type(v)(self.dir, grids, self.dev)     # (the target's tower class)

    def _make_vision_batch(self, sessions: int):
        """(camera preprocessing, tower, run()) for the cameras of `sessions` observations in one pass: the same
        tower over their images (an image attends to itself only), built when a batch of that size first comes."""
        L = self.L
        prep = CameraPrep([tuple(f.shape[:2]) for f in self.prep.frames] * sessions, L.patch, L.merge, L.tpatch,
                          self.dev)
        tower = self._same_tower(prep.grids)
        tower.inp = prep.patches

        def run():
            prep.run()
            return tower.forward()
        return prep, tower, run

    def __init__(self, policy_dir, drafter_dir=None, max_seq: int = 16384, camera_shapes=((450, 600),) * 3,
                 action_temperature: float = 0.05, action_top_k: int = 25, max_text_tokens: int = 2048,
                 embed_on_host: bool = True, device="cuda", max_turn_rows: int | None = None):
        """max_turn_rows: rows one turn may hold (cameras, state, prompt); default turn_rows_for(camera_shapes)."""
        t0 = time.perf_counter()
        hy.claim(self.backend)
        self._prefill_graphs, self._prefill_g = False, {}
        self.dir = Path(policy_dir)
        self.dev = torch.device(device)
        self.L = L = OraLayout(policy_dir)
        self.taps = ()
        if drafter_dir is not None:
            self.taps = tuple(json.loads((Path(drafter_dir) / "config.json").read_text())["dflash_config"]
                              ["target_layer_ids"])
        w = load_decoder(policy_dir, device, ab_packed=self.bf16_ab_packed)
        if embed_on_host:
            # the token embedding table (2 GB BF16) lives in page-locked host memory: kernels gather rows through
            # UVA (a turn embeds ~120 text rows, decode rows 1-16), freeing device memory for weight units
            w.embed = w.embed.cpu().pin_memory()
            torch.cuda.empty_cache()
        self.w = w
        self.opt = self.options()
        if len(camera_shapes) != len(L.CAMERAS):
            raise ValueError(f"{len(L.CAMERAS)} cameras expected")
        self.turn_rows_max = int(max_turn_rows) if max_turn_rows else self.turn_rows_for(L, camera_shapes)
        self.dec = self._make_decoder(w, max_seq, device)
        self.g = w.geo
        H = self.g.hidden
        # cameras -> patches -> vision tower (shared input buffer)
        self.prep = CameraPrep(camera_shapes, L.patch, L.merge, L.tpatch, device)
        self.mgrids = tuple(self.prep.merged_grids)
        self.vision = self._make_vision(policy_dir, device)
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
                                                         [(N, 1.0)])], 16, self.dec.scratch, device=self.dev,
                                      opt=self.opt.linear)
        self.route_head = mk(nr, 0)
        self.action_head = mk(L.n_action, 1)            # rows 1..4096 = the action ids, contiguous
        self.n_route = len(rid)
        self.route_scores = torch.zeros(1, nr, dtype=F32, device=self.dev)
        self.action_scores = torch.zeros(1, L.n_action, dtype=F32, device=self.dev)
        self.batch_scores = torch.zeros(4, L.n_action, dtype=F32, device=self.dev)   # act_batch: a row per session
        self.batch_route = torch.zeros(4, nr, dtype=F32, device=self.dev)            # observe_batch: likewise
        self.host_route = torch.zeros(8, dtype=I64, pin_memory=True)    # route tokens, then the guard slots
        self.host_btemp = torch.zeros(4, dtype=F32, pin_memory=True)
        self.batch_graphs = {}                       # (session indices) -> the captured batched action slots
        self.session_k = None                        # the action top-k the sessions were made for (fixed by them)
        self.fsq = FsqDecoder(self.dir / "action_tokenizer.pt", L.action0, device)
        # sampling state (device): adaptive temperature, repeat guard
        self.k_action = action_top_k
        self.t_base = self.t_base0 = action_temperature
        # episode sessions (sessions_rtx.py): the session whose state is in the live buffers, the session whose
        # drafter context is live, and whether dec.taps_buf still holds the last observe()'s rows
        self.active = self.draft_owner = None
        self._taps_fresh = False
        self._think = None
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
        self.host_chunk = torch.zeros(L.horizon, 20, dtype=F32, pin_memory=True)
        self.host_trig = torch.zeros((), dtype=torch.bool, pin_memory=True)
        self.host_samp = (torch.zeros(2, dtype=F32, pin_memory=True), torch.zeros(2, dtype=I64, pin_memory=True))
        self._act_begun = self._samp_ev = None     # host_ahead: an action turn launched by observe(); act_sampling's event
        self.max_text = max_text_tokens
        # text sampling: greedy unless set_text_sampling / a turn's options say otherwise; the device side of
        # frt_hy_text_sample is made on first use (_text_sampler)
        self.text_T, self.text_k = 0.0, 1
        self._text = None
        self._vision_any = None            # the tower for uploaded media of any size (vision_embed), made on first use
        # text head mask (ids >= text_vocab except done)
        self.text_host = torch.zeros(1, dtype=I64, pin_memory=True)       # think(): the step graph's token
        self.text_mask = torch.zeros(self.g.vocab, dtype=torch.bool, device=self.dev)
        self.text_mask[L.text_vocab:] = True
        self.text_mask[L.done] = False
        self.frames_host = [torch.zeros(h, w, 3, dtype=torch.uint8, pin_memory=True) for h, w in camera_shapes]
        self.graphs = {}
        self.embed_map = self.embed_cache = None
        if embed_on_host:
            self._embed_hot(L)
        self.drafter = self.cert = None
        if drafter_dir is not None:
            from flash_rt.models.dflash2.drafter_rtx import DFlash2DrafterRtx
            hp = self.w.head[0]
            head_bf16 = hp.data.view(BF16).view(hp.N, hp.K)[: self.g.vocab]
            self.drafter = DFlash2DrafterRtx(drafter_dir, self.w.embed, None, self.g.vocab, device=device,
                                             scratch=self._drafter_scratch(), max_ctx_rows=self.dec.Rm, max_seq=max_seq,
                                             target_head=head_bf16, lin_opt=self.opt.linear,
                                             fast_select=bool(FAST_SELECT), rmsnorm=self.opt.rmsnorm,
                                             linear_cls=self.drafter_linear_cls)
            B = self.drafter.B
            self.spec_B = B
            self.spec_stat = torch.zeros(4 + B, dtype=I64, device=self.dev)     # kept, accepted, finish, bonus, drafts
            self.spec_host = torch.zeros(4 + B, dtype=I64, pin_memory=True)
            self.n_commit = torch.zeros(1, dtype=I32, device=self.dev)
            self.old_len = torch.zeros(1, dtype=I64, device=self.dev)
            self.ar = torch.arange(B, device=self.dev, dtype=I64)
            self.feats = self.dec.taps_buf.view(self.dec.taps_buf.shape[0], -1)
            self.spec_side = torch.cuda.Stream(device=self.dev) if self.spec_side_fold else None
            self.spec_ctx = torch.cuda.Stream(device=self.dev) if self.spec_side_context else None
            self.ctx_early = torch.cuda.Stream(device=self.dev) if self.context_early else None
            self.ctx_pos = torch.zeros(1, dtype=I64, device=self.dev)            # the context rows' first position
            self.spec_seq = torch.zeros(1, dtype=I64, device=self.dev)           # rounds put on the host (spec_put_host)
            self.spec_host_seq = torch.zeros(4 + B + 1, dtype=I64, pin_memory=True)   # spec_stat, then that count
            self.cert = (hy.CertHead(hp, L.text_vocab, L.done, device=device, two_stage=CERT_HEAD == 2,
                                     opt=self.opt.linear) if CERT_HEAD else None)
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
        self._think = None
        self._taps_fresh = False
        self._act_begun = None

    # ------------------------------------------------------------------------------------------ sessions
    def new_session(self, seed: int | None = None):
        """A fresh episode state, parked (sessions_rtx.OraSession). seed: its own random stream for action
        sampling (None: the process-wide generator). The action top-k is fixed from the first session on: every
        session's sampling buffers are sized for it and the shared action turns are built for it."""
        from flash_rt.models.ora.sessions_rtx import OraSession, reserve_drafter
        self.session_k = self.k_action
        s = OraSession(self, seed)
        reserve_drafter(self, s)
        return s

    def activate(self, session):
        """Bind the model to session: the active session's state is parked, session's is loaded (device copies in
        stream order). Call between units only: observe() (+ think_begin()), act(), think_round(), think_end()."""
        from flash_rt.models.ora import sessions_rtx as ss
        if session is self.active:
            return
        if self.active is not None:
            ss.park(self, self.active)
        ss.load(self, session)
        self.active = session
        self._taps_fresh = False
        held = getattr(session, "turn_taps", None)
        if held:                                   # observe_batch left this session on a text route
            self._turn_taps, session.turn_taps = held, None
            self._taps_fresh = True

    def deactivate(self):
        """Park the active session: every session's state is then in its own buffers (act_batch runs on those)."""
        if self.active is not None:
            from flash_rt.models.ora import sessions_rtx as ss
            ss.park(self, self.active)
            self.active = None
            self._taps_fresh = False

    def reset_session(self, seed: int | None = None):
        """Start a new episode on the active session: reset(), a fresh drafter context and random stream."""
        from flash_rt.models.ora import sessions_rtx as ss
        self.reset()
        self.t_base = self.t_base0
        self.temp.fill_(self.t_base)
        ss.renew(self, self.active, seed)

    def _drafter_scratch(self):
        """The long-row scratch of the drafter's Linears: the decoder's, or its own where the context runs beside the
        decoder's long rows."""
        d = self.dec
        if not self.context_early:
            return d.scratch
        return hy.PrefillScratch(max_rows=d.Rm, max_k=max(self.g.inter, max(len(self.taps), 1) * self.g.hidden),
                                 max_rowscaled_n=max(self.g.inter * 2, 3 * self.g.hidden), device=self.dev)

    def _own_drafter(self):
        """The drafter's context (rings, anchor, drafts) belongs to the active session from here on."""
        if self.active is not None and self.draft_owner is not self.active:
            from flash_rt.models.ora import sessions_rtx as ss
            ss.own_drafter(self, self.active)

    def set_action_sampling(self, temperature: float, top_k: int | None):
        """Base action temperature / top-k of later action turns. The temperature belongs to the active session
        (parked and loaded with it); a base that differs from the current one restarts the adaptive temperature at
        it (the official backend's rule), the same base leaves it where the repeat guard put it. Top-k is the
        model's: part of the captured action graph, and with sessions the size of every session's sampling
        buffers, so it cannot change once either exists."""
        if top_k is not None and top_k != self.k_action:
            if "action" in self.graphs:
                raise ValueError(f"action top-k is fixed at {self.k_action} once the action graph is captured "
                                 f"(got {top_k})")
            if self.session_k is not None:
                raise ValueError(f"action top-k is fixed at {self.session_k} once sessions exist (got {top_k})")
            self.k_action = top_k
        if temperature != self.t_base:               # a new base: the adaptive temperature starts from it again
            self.t_base = float(temperature)
            self.temp.fill_(self.t_base)

    def sampling_state(self) -> tuple:
        """(action temperature, repeat-guard slot) for the next action turn (host values; synchronizes)."""
        return float(self.temp.item()), int(self.repeat_slot.item())

    def act_sampling(self) -> tuple:
        """After act() with host_ahead: (the sampling state the turn used, the one it left), each as sampling_state();
        waits for the turn's last rows."""
        self._samp_ev.synchronize()
        t, s = self.host_samp
        return (float(t[0]), int(s[0])), (float(t[1]), int(s[1]))

    # ------------------------------------------------------------------------------------------ text sampling
    TEXT_ROWS = 16      # rows of one frt_hy_text_sample call (a verify block)

    def set_text_sampling(self, temperature: float, top_k: int | None = None):
        """Text sampling of later text turns that do not name their own (think / think_begin / think_spec):
        temperature 0 is the greedy text; above 0 every token is a sample of the top_k BF16-rounded scores at that
        temperature (the official text sampler), drawn from the device generator (a session's own stream when it has
        one). With the drafter a verify round keeps each draft with the target's probability of it and otherwise
        draws without it: the text is distributed as the target's own samples."""
        self.text_T, self.text_k = self._text_options(temperature, top_k)

    def _text_options(self, temperature, top_k) -> tuple:
        T = self.text_T if temperature is None else float(temperature)
        k = self.text_k if top_k is None else int(top_k)
        if not T >= 0:
            raise ValueError(f"text temperature {temperature!r}")
        kmax = hy.lib().frt_hy_text_sample_max_k()
        if T > 0 and not 1 <= k <= kmax:
            raise ValueError(f"text top-k at a temperature is 1..{kmax} (got {k})")
        return T, k

    def _text_mode(self, temperature, top_k, keep_done: bool):
        """None: the greedy text with task-done allowed (the certified head / masked argmax). Else (T, k, kept id)
        for frt_hy_text_sample: a temperature, or a chat reply (task-done masked: kept id -1)."""
        T, k = self._text_options(temperature, top_k)
        if T == 0 or k == 1:
            T, k = 0.0, 1
        if T == 0 and keep_done:
            return None
        return (T, k, int(self.L.done) if keep_done else -1)

    def _text_sampler(self) -> dict:
        if self._text is None:
            R = self.TEXT_ROWS
            n = hy.lib().frt_hy_text_sample_scratch(R, self.g.vocab)
            z = lambda shape, dt: torch.zeros(shape, dtype=dt, device=self.dev)
            self._text = dict(cv=z(n, F32), ci=z(n, I32), cfg=z(2, I32), temp=z((), F32), u=z(2 * R, F32),
                              out=z(R, I64), set=None)
        return self._text

    def _text_set(self, mode: tuple):
        """The settings of the next frt_hy_text_sample launch (device values, stream ordered) and, at a temperature,
        its uniforms from the device generator."""
        t = self._text_sampler()
        if t["set"] != mode:
            T, k, keep = mode
            t["temp"].fill_(T)
            t["cfg"].copy_(torch.tensor([k, keep], dtype=I32))
            t["set"] = mode
        if mode[0] > 0:
            t["u"].uniform_()

    def _text_tokens(self, R: int, drafts=None) -> torch.Tensor:
        """frt_hy_text_sample on the first R rows of dec.logits: the token after each (drafts: the R - 1 drafts of a
        verify block; None: rows without a draft)."""
        t, lg = self._text, self.dec.logits
        hy.call("frt_hy_text_sample", _p(lg), lg.stride(0), R, self.g.vocab, self.L.text_vocab, _p(t["cfg"]),
                _p(t["temp"]), _p(drafts) if drafts is not None else 0, R - 1 if drafts is not None else 0,
                _p(t["u"]), _p(t["cv"]), _p(t["ci"]), _p(t["out"]), torch.cuda.current_stream().cuda_stream, 1)
        return t["out"]

    def finish_done(self):
        """The route was task-done: the turn stays in the context, the episode is over."""
        self._finish(preserve=True)

    # ------------------------------------------------------------------------------------------ capsules
    _CAPSULE_DEVICE = ("conv_state", "rec_state", "kv_len", "pos")
    _CAPSULE_MODEL = ("temp", "prev", "repeat_slot", "triggered", "tokens", "route_tok")

    def _capsule_buffers(self) -> dict:
        """The device buffers of a capsule: those of an earlier capsule that no one holds any more, else new ones. A
        caller holds the capsule (the dict) for as long as it may restore it, so its buffers are taken again when
        their tensors would have been freed -- and a turn boundary makes no device allocation (the recurrent state
        alone is tens of MB: a block the allocator's cache often does not have, and then a call to the device in the
        middle of serving)."""
        pool = self.__dict__.setdefault("_capsules", [])
        for c in pool:
            if sys.getrefcount(c) == 3:              # the pool, this name, the call's argument: no holder
                return c
        c = {k: torch.empty_like(getattr(self.dec, k)) for k in self._CAPSULE_DEVICE}
        c.update({k: torch.empty_like(getattr(self, k)) for k in self._CAPSULE_MODEL})
        pool.append(c)
        return c

    def capsule(self) -> dict:
        """The episode state at a turn boundary: recurrent / conv state, counters, sampling state (device copies,
        stream ordered) and host bookkeeping. K / V rows past the preserved prefix need no copy: restoring the
        counters makes them invisible."""
        d = self.dec
        c = self._capsule_buffers()
        for k in self._CAPSULE_DEVICE:
            c[k].copy_(getattr(d, k))
        for k in self._CAPSULE_MODEL:
            c[k].copy_(getattr(self, k))
        c["host"] = (d.host_len, self.preserved_len, self.preserved_end, self.opening, getattr(self, "turn_rows", 0),
                     getattr(self, "decode_start", 0), self.t_base)
        # a session with its own random stream: the stream too, so undone work leaves no trace
        own = self.active is not None and self.active.rng is not None
        c["rng"] = torch.cuda.get_rng_state(self.dev) if own else None
        return c

    def restore(self, c: dict):
        d = self.dec
        for k in self._CAPSULE_DEVICE:
            getattr(d, k).copy_(c[k])
        for k in self._CAPSULE_MODEL:
            getattr(self, k).copy_(c[k])
        self._act_begun = None
        (d.host_len, self.preserved_len, self.preserved_end, self.opening, self.turn_rows, self.decode_start,
         self.t_base) = c["host"]
        if c.get("rng") is not None:
            torch.cuda.set_rng_state(c["rng"], self.dev)

    def _set_len(self, n: int):
        self.dec.kv_len.fill_(n)
        self.dec.host_len = n

    def _room(self, n: int, rows: int):
        """Before writing cache rows n .. n + rows - 1 (text rows, a verify block, a turn's tail): they must fit."""
        if n + rows > self.dec.max_seq:
            raise RuntimeError("token_limit: context full")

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
            drop_blas_workspaces()                     # (the tower's torch products)
            with torch.cuda.graph(g, stream=s):
                self._vision()
        torch.cuda.current_stream().wait_stream(s)
        self.graphs["vision"] = g

    def _final_norm_row(self, src_row: int, rows: int = 1):
        d, g = self.dec, self.g
        if src_row:
            d.h[:rows].copy_(d.h[src_row:src_row + rows])
        hy.call(self.dec.rms, _p(d.h), g.hidden, _p(self.w.final_norm), _p(d.hn), g.hidden, rows, g.hidden,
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

    def _embed_hot(self, L):
        """Device copy of the embedding rows every steady turn reads (observation template text, state digits,
        action ids, turn tail, route tokens); the rest of the host table is gathered through UVA. +34 MB."""
        tpl = L.turn(self.mgrids, None)
        text = tpl.ids[tpl.ids != L.image_pad]
        ids = np.unique(np.concatenate([text, L.digit0 + np.arange(10), np.arange(L.action0, L.action0 + L.n_action),
                                        [L.im_end, L.newline, L.done], np.asarray(L.route_ids)]).astype(np.int64))
        self.embed_map = torch.full((self.g.vocab,), -1, dtype=I32, device=self.dev)
        self.embed_map[torch.from_numpy(ids).to(self.dev)] = torch.arange(len(ids), dtype=I32, device=self.dev)
        self.embed_cache = self.w.embed[torch.from_numpy(ids)].to(self.dev)

    def _embed(self, R: int, skip_id: int = -1):
        """dec.h[:R] = embeddings of dec.ids[:R] (rows with id skip_id untouched)."""
        d, s = self.dec, torch.cuda.current_stream().cuda_stream
        if EMBED_CACHE and self.embed_map is not None:
            hy.call("frt_hy_embed_cached", _p(d.ids), _p(self.embed_map), _p(self.embed_cache), _p(self.w.embed),
                    _p(d.h), self.g.hidden, R, self.g.hidden, skip_id, s, 1)
        elif skip_id >= 0:
            hy.call("frt_hy_embed_skip", _p(d.ids), _p(self.w.embed), _p(d.h), self.g.hidden, R, self.g.hidden,
                    skip_id, s, 1)
        else:
            hy.call("frt_hy_embed", _p(d.ids), _p(self.w.embed), _p(d.h), self.g.hidden, R, self.g.hidden, s, 1)

    def _append_rows(self, R: int):
        """Append R rows whose token ids are in dec.ids[:R] at positions dec.pos .. (text rows)."""
        d = self.dec
        self._embed(R)
        d.run(d.rows(R, hy.COMMIT))
        d.kv_len.add_(R)
        d.pos.add_(R)

    def _action_program(self):
        """Slots 1..4 and the tail, from self.tokens[0] (the guarded route token); device only."""
        self._action_slots()
        self._action_tail()

    def _fused_sampler_ok(self) -> bool:
        return bool(FUSED_SAMPLER) and 2 <= self.k_action <= 32 and self.k_action < self.L.n_action

    def _action_slots(self):
        """Slots 1..4 from self.tokens[0] (the guarded route token); the FSQ decoder's input."""
        d, zero = self.dec, torch.zeros((), dtype=F32, device=self.dev)
        H = self.L.horizon
        if self._fused_sampler_ok():
            return self._action_slots_fused()
        for s in range(1, self.L.horizon):
            d.ids[:1].copy_(self.tokens[s - 1:s].to(I32))
            self._append_rows(1)
            if self.action_head.norm_ok(1):   # final norm inside the head kernel (d.hn is not written)
                self.action_head.call_norm(d.h, self.action_scores, 1, (self.w.final_norm, self.g.eps, 1.0), hy.EPI_F32)
            else:
                self._final_norm_row(0)
                self.action_head(d.hn, self.action_scores, 1, hy.EPI_F32)
            cand = self.action_ids.index_select(0, select_index(self.action_scores, self.temp, self.k_action)
                                                .reshape(1)).reshape(())
            self.tokens[s] = self._guard(self.action_scores, s, cand, self.temp, self.k_action)
        self.fsq.tokens.copy_(self.tokens)

    def _action_slots_fused(self):
        """_action_slots with each slot's sampling + guard in one kernel. torch.multinomial(p, 1) on the [1, k] top-k
        probabilities is argmax(p / q) with q = empty_like(p).exponential_(1) (its only generator use): the 2 draws
        per slot (sample, guard's sample) come from torch in that order, all before the first slot (nothing else
        draws in between), so the generator stream and every value are those of select_index + _guard."""
        d, H, k = self.dec, self.L.horizon, self.k_action
        # the draws' buffer of this top-k, kept for good: a captured action graph holds its address, so a turn at
        # another top-k (act(top_k=)) must not free it
        qs = self.__dict__.setdefault("_sample_qs", {})
        q = qs.get(k)
        if q is None:
            q = qs[k] = torch.empty(2 * (H - 1), 1, k, dtype=F32, device=self.dev)
        self.sample_q = q
        for i in range(2 * (H - 1)):
            q[i].exponential_(1)
        sh = torch.cuda.current_stream().cuda_stream
        d.ids[:1].copy_(self.tokens[0:1].to(I32))
        for s in range(1, H):
            self._append_rows(1)
            if self.action_head.norm_ok(1):
                self.action_head.call_norm(d.h, self.action_scores, 1, (self.w.final_norm, self.g.eps, 1.0), hy.EPI_F32)
            else:
                self._final_norm_row(0)
                self.action_head(d.hn, self.action_scores, 1, hy.EPI_F32)
            hy.call("frt_hy_topk_sample_guard", _p(self.action_scores), self.L.n_action, k, _p(self.temp),
                    _p(q[2 * (s - 1)]), _p(q[2 * (s - 1) + 1]), _p(self.action_ids), _p(self.tokens), _p(self.prev),
                    _p(self.repeat_slot), _p(self.triggered), s, _p(d.ids) if s < H - 1 else None, sh, 1)
        self.fsq.tokens.copy_(self.tokens)

    def _action_tail(self):
        """The turn's last rows [token 4, <|im_end|>, \\n] (state only: the action is already decided)."""
        d = self.dec
        d.ids[:1].copy_(self.tokens[-1:].to(I32))
        d.ids[1:3].copy_(self.tail_ids)
        self._append_rows(3)

    def _act_batch_slots(self, sessions):
        """Slots 1..4 of R parked sessions at once, one row each (device only): the GEMMs read their weights once for
        the R rows; the state kernels, the sampler and the guard run per row on that session's own state and draws
        (session.q), exactly as in _action_slots_fused."""
        d, H, k, R = self.dec, self.L.horizon, self.k_action, len(sessions)
        refs = [s.refs for s in sessions]
        sh = torch.cuda.current_stream().cuda_stream
        Hd, eps = self.g.hidden, self.g.eps
        for r, s in enumerate(sessions):
            d.ids[r:r + 1].copy_(s.model["tokens"][0:1].to(I32))
        for slot in range(1, H):
            self._embed(R)
            d.run(d.rows(R, hy.COMMIT, bound=refs))
            for b in refs:
                b.kv_len.add_(1)
                b.pos.add_(1)
            # final norm, then the head (from 2 rows the norm is its own kernel: the same bits as inside the head)
            hy.call(d.rms, _p(d.h), Hd, _p(self.w.final_norm), _p(d.hn), Hd, R, Hd, eps, 1.0, sh, 1)
            self.action_head(d.hn, self.batch_scores, R, hy.EPI_F32)
            for r, s in enumerate(sessions):
                st = s.model
                hy.call("frt_hy_topk_sample_guard", _p(self.batch_scores) + r * self.L.n_action * 4, self.L.n_action, k,
                        _p(st["temp"]), _p(s.q[2 * (slot - 1)]), _p(s.q[2 * (slot - 1) + 1]), _p(self.action_ids),
                        _p(st["tokens"]), _p(st["prev"]), _p(st["repeat_slot"]), _p(st["triggered"]), slot,
                        _p(d.ids) + 4 * r if slot < H - 1 else None, sh, 1)

    def batch_ok(self, n: int) -> bool:
        """Can n sessions' action turns share their weight passes? (2..4 rows: the decode GEMMs give each row the
        bits of a 1-row call; the per-row sampler is the fused one act() runs.)"""
        return 2 <= n <= 4 and self._fused_sampler_ok()

    def tail_batch_ok(self, n: int) -> bool:
        """Can n sessions' tails after a shared action turn run in one pass? (2..4 sessions, three rows each.)"""
        return 2 <= n <= 4

    def _act_batch_tail(self, sessions):
        """The tail rows [token 4, <|im_end|>, \\n] of several parked sessions in one pass (device only): the GEMMs
        read their weights once for all the rows, the state kernels run per session over its three rows, as in
        _action_tail."""
        d = self.dec
        refs = [s.refs for s in sessions]
        for i, s in enumerate(sessions):
            d.ids[3 * i:3 * i + 1].copy_(s.model["tokens"][-1:].to(I32))
            d.ids[3 * i + 1:3 * i + 3].copy_(self.tail_ids)
        self._embed(3 * len(sessions))
        d.run(d.rows(3 * len(sessions), hy.COMMIT, bound=refs, run=3))
        for b in refs:
            b.kv_len.add_(3)
            b.pos.add_(3)

    def _check_draws(self, sessions):
        """The sampler reads k draws per slot from each session's buffer: the buffers must be sized for the model's k."""
        for s in sessions:
            if s.q.shape[-1] != self.k_action:
                raise ValueError(f"session {s.index}: sampling buffers for top-k {s.q.shape[-1]}, the model's is "
                                 f"{self.k_action}")

    def capture_action_batches(self, sessions, sizes=(2, 3, 4)):
        """CUDA graphs of the batched action slots for every group of the given (fresh, parked) sessions; their
        state is cleared afterwards. The graphs address the sessions' own buffers, so one per group -- or, with
        group_rebind, one per group size (given more sessions than a group has, it then serves sessions made later
        too)."""
        import itertools
        self._check_draws(sessions)
        self.deactivate()
        sessions = sorted(sessions, key=lambda s: s.index)
        for n in sizes:
            if n > len(sessions) or not self.batch_ok(n):
                continue
            if self.group_rebind:                    # one graph for every group of n sessions
                self._group_template(("slots", n), sessions, n, self._act_batch_slots)
                continue
            for grp in itertools.combinations(sessions, n):
                st = torch.cuda.Stream(device=self.dev)
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    self._act_batch_slots(grp)
                    self.dec.runs_idle()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=st):
                        self._act_batch_slots(grp)
                torch.cuda.current_stream().wait_stream(st)
                self.batch_graphs[tuple(s.index for s in grp)] = g
        for s in sessions:
            s.clear(self)
        torch.cuda.synchronize()

    @torch.no_grad()
    def act_batch(self, sessions, timing: dict | None = None) -> list:
        """The action slots of several sessions (each after its observe() returned an action route) in shared weight
        passes: per session what act() computes up to the FSQ decode. Every session then needs act_finish() (its
        turn's tail rows, adaptive sampling state, eviction) before its next turn. Returns a TurnResult per session."""
        tm = timing if timing is not None else {}
        if not self.batch_ok(len(sessions)):
            raise ValueError("act_batch: 2..4 sessions")
        self._check_draws(sessions)
        H = self.L.horizon
        self.deactivate()
        order = sorted(sessions, key=lambda s: s.index)
        for s in order:                              # each session's draws from its own stream, in act()'s order
            if s.rng is not None:
                torch.cuda.set_rng_state(s.rng, self.dev)
            for i in range(2 * (H - 1)):
                s.q[i].exponential_(1)
            if s.rng is not None:
                s.rng = torch.cuda.get_rng_state(self.dev)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        ev[0].record()
        g = self.batch_graphs.get(tuple(s.index for s in order))
        if g is not None:
            g.replay()
        elif not self._group_replay(("slots", len(order)), order):
            self._act_batch_slots(order)
        ev[1].record()
        out = {}
        for s in order:
            self.fsq.tokens.copy_(s.model["tokens"])
            chunk = self.fsq.decode()
            self.host_tok[:H].copy_(s.model["tokens"], non_blocking=True)
            self.host_chunk.copy_(chunk, non_blocking=True)
            self.host_trig.copy_(s.model["triggered"], non_blocking=True)
            torch.cuda.current_stream().synchronize()
            out[s.index] = TurnResult("action", self.host_tok[:H].tolist(),
                                      self.L.action_unnormalize(self.host_chunk.numpy().copy()), tm,
                                      bool(self.host_trig))
            s.rows += H - 1                          # the slots' rows are in its K / V
        tm["action_ms"] = ev[0].elapsed_time(ev[1])
        return [out[s.index] for s in sessions]

    @torch.no_grad()
    def act_finish(self):
        """After act_batch(), on the active session: the turn's tail rows, the adaptive temperature and guard slot,
        eviction (what act() does after the FSQ decode)."""
        if "tail" in self.graphs:
            self.graphs["tail"].replay()
        else:
            self._action_tail()
        self.temp.copy_(torch.where(self.triggered, (self.temp + 0.1).clamp(max=1.0),
                                    (self.temp - 0.1).clamp(min=self.t_base)))
        self.repeat_slot.copy_(torch.where(self.triggered, (self.repeat_slot - 1).clamp(min=0),
                                           (self.repeat_slot + 1).clamp(max=self.L.horizon - 1)))
        self.prev.copy_(self.tokens)
        self._finish(preserve=False)

    # ------------------------------------------------------------------------------------------ shared observations
    def observe_batch_ok(self, n: int) -> bool:
        """Can n sessions' steady observation turns share their weight passes? (2..4 sessions whose rows fit the
        prefill buffers together: a model made with max_turn_rows of n turns.)"""
        d = self.dec
        rows = len(self.L.turn(self.mgrids, None).ids)
        return (2 <= n <= 4 and n * rows <= d.Rm and d.opt.gdn_long == "wy" and d.opt.norm_quant
                and d.opt.prefill_attn and bool(FUSED_SAMPLER))

    def _vision_batch(self, sessions: int):
        held = self.__dict__.setdefault("_vision_b", {})
        if sessions not in held:
            prep, tower, run = self._make_vision_batch(sessions)
            held[sessions] = dict(prep=prep, tower=tower, run=run, graph=None, warm=False)
        return held[sessions]

    def _taps_of(self, s, R: int, k: int | None = None):
        """s's own buffer for the features of a turn of R rows (made once; capture_observe_batches makes it before
        serving), filled with batch position k's rows when k is given: a turn on a text route keeps its rows'
        features until think_begin(), and a clone per such turn was a device allocation in a request."""
        buf = getattr(s, "taps_rows", None)
        if buf is None or buf.shape[0] != R:
            buf = s.taps_rows = torch.empty_like(self.feats[:R])
        if k is not None:
            buf.copy_(self.feats[k * R:(k + 1) * R])
        return buf

    def _batch_frames(self, k: int):
        """Pinned staging buffers of batch position k's cameras (position 0: the solo turn's)."""
        held = self.__dict__.setdefault("_frames_host_b", {0: self.frames_host})
        if k not in held:
            held[k] = [torch.empty_like(t).pin_memory() for t in self.frames_host]
        return held[k]

    def _observe_batch_rows(self, sessions, R: int, image_rows, cached):
        """The kernels of len(sessions) observations of R rows each (device only): embeddings of dec.ids, each
        session's tower output into its image rows, the rows committed -- the projections, norms and MLPs once over
        all rows, the state kernels per session on its parked state -- then per session the cache length, the route
        scores of its last row and its guarded route token."""
        d, L, S = self.dec, self.L, len(sessions)
        sh = torch.cuda.current_stream().cuda_stream
        self._embed(S * R, L.image_pad)
        for si, s in enumerate(sessions):
            o = 0
            for row, n in image_rows:
                d.h[si * R + row:si * R + row + n].copy_(s.vision[o:o + n])
                o += n
        d.run(d.rows(S * R, hy.COMMIT, pos3=True, last_row_out=True,
                     segs=[(s.refs, c) for s, c in zip(sessions, cached)]))
        for s in sessions:
            s.refs.kv_len.add_(R)
        # route: the last rows are rows 0 .. S - 1 of dec.h (the norm is its own kernel from 2 rows: the same bits
        # as inside the head), then per session the argmax and the slot-0 guard on its own state
        Hd = self.g.hidden
        hy.call(d.rms, _p(d.h), Hd, _p(self.w.final_norm), _p(d.hn), Hd, S, Hd, self.g.eps, 1.0, sh, 1)
        self.route_head(d.hn, self.batch_route, S, hy.EPI_F32)
        ld = self.batch_route.stride(0) * 4
        for si, s in enumerate(sessions):
            st = s.model
            hy.call("frt_hy_route_guard", _p(self.batch_route) + si * ld, self.n_route, _p(self.route_ids_dev),
                    L.n_action, _p(self.action_ids), int(L.action0), _p(st["prev"]), _p(st["repeat_slot"]),
                    _p(st["triggered"]), _p(st["route_tok"]), _p(st["tokens"]), sh, 1)

    def _observe_batch_run(self, sessions, R: int, image_rows, cached):
        """_observe_batch_rows, from a CUDA graph where the decoder's long rows do not depend on host values
        (dec.dynamic_prefill) and the program's graphs are in use: one graph per group of sessions (it addresses
        their buffers), captured before serving (capture_observe_batches) or the second time a group size comes
        (the first time its kernels are launched, which also makes every plan of that row count). Only a graph
        captured before serving has the sessions' runs side by side (DecoderOptions.seg_parallel): next to a
        server's other threads such a capture came out invalid, and launched kernel by kernel the stream switches
        cost more than the overlap gives. Elsewhere the runs go one after another (the same values)."""
        key = (tuple(s.index for s in sessions), R, tuple(image_rows))
        held = self.__dict__.setdefault("_obs_batch_g", {})
        warm = self.__dict__.setdefault("_obs_batch_warm", set())
        g = held.get(key)
        if g is None and self._group_replay(("obs", len(sessions), R, tuple(image_rows)), sessions):
            return
        if g is None and self._prefill_graphs and getattr(self.dec, "dynamic_prefill", False) \
                and (len(sessions), R) in warm and len(held) < OBS_BATCH_GRAPHS:
            self.dec.runs_idle()
            st = torch.cuda.Stream(device=self.dev)
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st), self.dec.serial_runs():
                # this occurrence is launched on the capture's stream, then the same kernels are recorded: a kernel
                # may make a workspace at a stream's first launch, which a capture cannot be
                self._observe_batch_rows(sessions, R, image_rows, cached)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=st, capture_error_mode=LAZY_CAPTURE):
                    self._observe_batch_rows(sessions, R, image_rows, cached)
            torch.cuda.current_stream().wait_stream(st)
            held[key] = g
            return
        if g is not None:
            g.replay()
        else:        # launched: its runs one after another (side by side they cost the host a stream switch each)
            with self.dec.serial_runs():
                self._observe_batch_rows(sessions, R, image_rows, cached)
            warm.add((len(sessions), R))

    @torch.no_grad()
    def observe_batch(self, sessions, images, states, timing: dict | None = None, reuse=None,
                      info: list | None = None) -> list:
        """Steady observation turns of several sessions in shared weight passes: per session what observe(frames,
        state) computes for a robot turn that is not its episode's first (no prompt, no operator text, the
        program's cameras). The batch runs on the sessions' parked state (no session is active meanwhile). images:
        per session the cameras' frames; states: per session its state; reuse: per session whether its frames are
        the last encoded ones (the tower output is reused). Returns the route token per session (host ints). A
        session whose route is the text route holds its rows' features for think_begin() (sessions_rtx.load).
        info (a list): per session a dict of what a caller would read from the bound model after observe() --
        sampling (action temperature, guard slot), preserved_len, turn_rows, t_base -- is appended."""
        tm = timing if timing is not None else {}
        S = len(sessions)
        if not self.observe_batch_ok(S):
            raise ValueError("observe_batch: 2..4 sessions whose turns fit the prefill buffers together")
        d, L = self.dec, self.L
        self.deactivate()                             # every session's state and host values are its parked ones
        order = sorted(range(S), key=lambda i: sessions[i].index)
        ss_ = [sessions[i] for i in order]
        tpl = L.turn(self.mgrids, None, True, None, None)
        ids = [L.turn_ids(tpl, states[i]) for i in order]
        R = len(ids[0])
        for s in ss_:
            if s.host["opening"] or s.host["_think"] is not None:
                raise ValueError("observe_batch: steady robot turns only (an episode's first turn goes alone)")
        if any(len(x) != R for x in ids):
            raise ValueError("observe_batch: turns of different lengths")
        for s in ss_:
            self._room(s.host["preserved_len"], R + 2 * L.horizon)
        checked = [None if reuse is not None and reuse[i] else self.prep.check(images[i]) for i in order]
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        ev[0].record()
        together = self.batch_vision and not (reuse is not None and any(reuse))
        if together:                                  # every session's cameras through the tower in one pass
            vb, C = self._vision_batch(S), len(self.prep.frames)
            for k, i in enumerate(order):
                stage = self._batch_frames(k)
                for c, im in enumerate(checked[k]):
                    if torch.is_tensor(im):
                        vb["prep"].frames[k * C + c].copy_(im, non_blocking=True)
                    else:
                        stage[c].numpy()[...] = im
                        vb["prep"].frames[k * C + c].copy_(stage[c], non_blocking=True)
            if vb["graph"] is None and vb["warm"] and "vision" in self.graphs:
                st = torch.cuda.Stream(device=self.dev)
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    vb["graph"] = torch.cuda.CUDAGraph()
                    drop_blas_workspaces()
                    with torch.cuda.graph(vb["graph"], stream=st, capture_error_mode=LAZY_CAPTURE):
                        vb["run"]()
                torch.cuda.current_stream().wait_stream(st)
            if vb["graph"] is not None:
                vb["graph"].replay()
            else:
                vb["run"]()
                vb["warm"] = True
            T = self.vision.result.shape[0]
            for k, s in enumerate(ss_):
                s.vision.copy_(vb["tower"].result[k * T:(k + 1) * T])
        for k, i in enumerate(order):                 # ... or each session's through the tower, into its buffer
            s = ss_[k]
            if together or checked[k] is None:
                continue
            stage = self._batch_frames(k)             # a staging buffer of its own: the upload is asynchronous and
            for c, im in enumerate(checked[k]):      # the next session's frames must not land in it meanwhile
                if torch.is_tensor(im):
                    self.prep.frames[c].copy_(im, non_blocking=True)
                else:
                    stage[c].numpy()[...] = im
                    self.prep.frames[c].copy_(stage[c], non_blocking=True)
            if "vision" in self.graphs:
                self.graphs["vision"].replay()
            else:
                self._vision()
            s.vision.copy_(self.vision.result)
        ev[1].record()
        cached = []
        for k, s in enumerate(ss_):
            h = s.host
            d.ids[k * R:(k + 1) * R].copy_(torch.from_numpy(ids[k].astype(np.int32)), non_blocking=True)
            d.pos3[k * R:(k + 1) * R].copy_(torch.from_numpy((tpl.pos3 + h["preserved_end"]).astype(np.int32)),
                                            non_blocking=True)
            s.refs.kv_len.fill_(h["preserved_len"])     # the last action turn's rows leave the cache
            cached.append(h["preserved_len"])
        self._observe_batch_run(ss_, R, tpl.image_rows, cached)
        ev[2].record()
        for k, s in enumerate(ss_):                   # the guard's draw, from each session's own stream
            if getattr(self, "route_q", None) is None:
                self.route_q = torch.empty(1, L.n_action, dtype=F32, device=self.dev)
            if s.rng is not None:
                torch.cuda.set_rng_state(s.rng, self.dev)
            self.route_q.exponential_(1)
            if s.rng is not None:
                s.rng = torch.cuda.get_rng_state(self.dev)
            h = s.host
            s.host_len = s.rows = h["preserved_len"] + R
            h["turn_rows"] = R
            h["decode_start"] = h["preserved_end"] + tpl.span
            s.refs.pos.fill_(h["decode_start"])
            self.host_route[k:k + 1].copy_(s.model["route_tok"].view(1), non_blocking=True)
            self.host_route[4 + k:5 + k].copy_(s.model["repeat_slot"].view(1), non_blocking=True)
            self.host_btemp[k:k + 1].copy_(s.model["temp"].view(1), non_blocking=True)
        ev[3].record()
        torch.cuda.current_stream().synchronize()
        tm["vision_ms"] = ev[0].elapsed_time(ev[1])
        tm["prefill_ms"] = ev[1].elapsed_time(ev[2])
        tm["route_ms"] = ev[2].elapsed_time(ev[3])
        out, inf = [0] * S, [None] * S
        for k, i in enumerate(order):
            t = int(self.host_route[k])
            out[i] = t
            s = ss_[k]
            inf[i] = dict(sampling=(float(self.host_btemp[k]), int(self.host_route[4 + k])),
                          preserved_len=s.host["preserved_len"], turn_rows=R, t_base=s.host["t_base"])
            s.turn_taps = None
            if not L.is_action(t) and self.drafter is not None:      # a text turn: its rows' features, kept for it
                s.turn_taps = [(self._taps_of(s, R, k), R, s.host["preserved_len"])]
        if info is not None:
            info.extend(inf)
        return out

    def capture_observe_batches(self, sessions, sizes=(2, 3, 4)):
        """Before turns are served, for shared observations of the given (fresh, parked) sessions: what would
        otherwise be made at a first use -- the tower over each group size's cameras and its graph, the long rows'
        plans at each size, the graph of every group and of every group's tails in one pass (as long as
        OBS_BATCH_GRAPHS allows: a further group is launched, its sessions' runs one after another; with
        group_rebind one graph per group size, for every group), each session's tail graph. Every observation
        launched here starts on cleared sessions -- the passes append to the sessions' caches, and a context that
        holds one turn does not hold the turns of three group sizes -- and the sessions' state is cleared
        afterwards."""
        import itertools
        self.deactivate()
        d, L = self.dec, self.L
        sessions = sorted(sessions, key=lambda s: s.index)
        tpl = L.turn(self.mgrids, None, True, None, None)
        R = len(tpl.ids)
        dyn = self._prefill_graphs and getattr(d, "dynamic_prefill", False)
        held = self.__dict__.setdefault("_obs_batch_g", {})
        warm = self.__dict__.setdefault("_obs_batch_warm", set())
        if self.drafter is not None:
            for s in sessions:                     # what a first use would otherwise make in a request: a session's
                self._taps_of(s, R)                # feature rows, a batch position's pinned staging buffers
        for S in sizes:
            if S > len(sessions) or not self.observe_batch_ok(S):
                continue
            for k in range(S):
                self._batch_frames(k)
            if self.batch_vision:
                vb = self._vision_batch(S)
                vb["run"]()
                vb["warm"] = True
                if vb["graph"] is None and "vision" in self.graphs:
                    st = torch.cuda.Stream(device=self.dev)
                    st.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(st):
                        vb["graph"] = torch.cuda.CUDAGraph()
                        drop_blas_workspaces()
                        with torch.cuda.graph(vb["graph"], stream=st):
                            vb["run"]()
                    torch.cuda.current_stream().wait_stream(st)
            for k in range(S):
                d.ids[k * R:(k + 1) * R].copy_(torch.from_numpy(tpl.ids.astype(np.int32)))
                d.pos3[k * R:(k + 1) * R].copy_(torch.from_numpy(tpl.pos3.astype(np.int32)))
            self._room(R, 2 * (L.horizon - 1))     # a turn, its tail, and the tail launched once more for its graph
            for s in sessions:
                s.clear(self)
            self._observe_batch_rows(sessions[:S], R, tpl.image_rows, [0] * S)     # launched once: every plan
            warm.add((S, R))
            if "tail" in self.graphs and self.tail_batch_exact and self.tail_batch_ok(S):
                tb = self.__dict__.setdefault("_tail_batch_g", {})     # the groups' tails in one pass
                self._act_batch_tail(sessions[:S])
                self.__dict__.setdefault("_tail_batch_warm", set()).add(S)
                if self.group_rebind:
                    self._group_template(("tail", S), sessions, S, self._act_batch_tail)
                for grp in itertools.combinations(sessions, S):
                    if len(tb) >= OBS_BATCH_GRAPHS or self.group_rebind:
                        break
                    st = torch.cuda.Stream(device=self.dev)
                    st.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(st):
                        self._act_batch_tail(grp)      # (a kernel's per-stream workspace: before the capture)
                        d.runs_idle()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=st):
                            self._act_batch_tail(grp)
                    torch.cuda.current_stream().wait_stream(st)
                    tb[tuple(s.index for s in grp)] = g
            if not dyn:
                continue
            if self.group_rebind:
                for s in sessions:     # (the template's launch is another observation: on fresh sessions again)
                    s.clear(self)
                self._group_template(("obs", S, R, tuple(tpl.image_rows)), sessions, S,
                                     lambda grp: self._observe_batch_rows(grp, R, tpl.image_rows, [0] * len(grp)))
                continue
            for grp in itertools.combinations(sessions, S):
                if len(held) >= OBS_BATCH_GRAPHS:
                    break
                d.runs_idle()
                st = torch.cuda.Stream(device=self.dev)
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=st):
                        self._observe_batch_rows(grp, R, tpl.image_rows, [0] * S)
                torch.cuda.current_stream().wait_stream(st)
                held[(tuple(s.index for s in grp), R, tuple(tpl.image_rows))] = g
        if "tail" in self.graphs:
            tails = self.__dict__.setdefault("_tail_parked", {})
            for s in sessions:
                st = torch.cuda.Stream(device=self.dev)
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st), self._on_session(s):
                    self._action_tail()              # (a kernel's per-stream workspace: before the capture)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=st):
                        self._action_tail()
                torch.cuda.current_stream().wait_stream(st)
                tails[s.index] = g
        for s in sessions:
            s.clear(self)
        torch.cuda.synchronize()

    def _group_template(self, key, sessions, S: int, body):
        """One CUDA graph of body(group) for every group of S sessions (group_rebind): launched once and captured
        on the first S of `sessions` -- its sessions' runs side by side where the options say so -- and pointed at
        a group's buffers before a replay (_group_replay). Where there are more sessions it is checked against a capture on the last
        S (GraphRebind.check): the two differ in the addresses of OraSession.buffers(), moved, and in nothing else
        that a replay on other sessions would get wrong."""
        from flash_rt.core.cuda_graph_rebind import GraphRebind

        # one stream for a launch and both captures: a kernel may keep a workspace per stream -- it is made at the
        # stream's first launch, which a capture cannot be, and its address is in the graph
        st = torch.cuda.Stream(device=self.dev)
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            body(sessions[:S])
        torch.cuda.current_stream().wait_stream(st)

        def capture(grp):
            self.dec.runs_idle()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                g = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(g, stream=st):
                    body(grp)
                g.instantiate()
            torch.cuda.current_stream().wait_stream(st)
            return g

        first = sessions[:S]
        # what a launch leaves unset in its parameters (padding; a vendor kernel's unused fields) is host stack:
        # captured twice under two fills, those bytes are the ones that differ (GraphRebind's `unset`)
        with hy.stack_filled(0xA5A5A5A5A5A5A5A5) as filled:
            g = capture(first)
        unset = None
        if filled:
            with hy.stack_filled(0x5A5A5A5A5A5A5A5A):
                unset = capture(first)
        rb = GraphRebind(g, [t for s in first for t in s.buffers()],
                         set_nodes=getattr(hy.lib(), "frt_hy_graph_set_nodes", None), unset=unset)
        del unset
        only = None
        if len(sessions) > S:
            rb.check(capture(sessions[-S:]), [t for s in sessions[-S:] for t in s.buffers()])
        else:                                        # nothing to check it against: it stays its own group's graph
            only = tuple(s.index for s in first)
        self.__dict__.setdefault("_group_g", {})[key] = (g, rb, only)

    def _group_replay(self, key, sessions) -> bool:
        """The group's pass from the graph of its size (group_rebind), if there is one."""
        held = self.__dict__.get("_group_g")
        if not held or key not in held:
            return False
        g, rb, only = held[key]
        if only is not None and tuple(s.index for s in sessions) != only:
            return False
        rb.apply([t for s in sessions for t in s.buffers()])
        g.replay()
        return True

    def wait(self):
        """Until the kernels launched so far have run (a caller that times a stage whose last launches return
        at once: a parked session's tail)."""
        torch.cuda.current_stream().synchronize()

    @contextlib.contextmanager
    def _on_session(self, s):
        """The decoder's state names and the turn's tokens are the parked session's buffers while kernels are
        launched or captured here: they then address that session's state, and nothing is copied."""
        d, r = self.dec, s.refs
        names = ("conv_state", "rec_state", "k_cache", "v_cache", "kv_len", "pos")
        keep, tok = [getattr(d, k) for k in names], self.tokens
        for k in names:
            setattr(d, k, getattr(r, k))
        self.tokens = s.model["tokens"]
        try:
            yield
        finally:
            for k, v in zip(names, keep):
                setattr(d, k, v)
            self.tokens = tok

    @torch.no_grad()
    def act_finish_parked(self, s):
        """act_finish() for a parked session, after act_batch(): the turn's tail rows on the session's own buffers
        (a CUDA graph per session where the action graphs are in use, captured the first time), its adaptive
        temperature and guard slot, eviction. No session is bound, nothing is copied."""
        if self.active is s:
            raise ValueError("act_finish_parked: the session is the active one (act_finish())")
        if "tail" in self.graphs:
            held = self.__dict__.setdefault("_tail_parked", {})
            g = held.get(s.index)
            if g is None:
                st = torch.cuda.Stream(device=self.dev)
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st), self._on_session(s):
                    self._action_tail()              # launched on the capture's stream, then recorded
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=st, capture_error_mode=LAZY_CAPTURE):
                        self._action_tail()
                torch.cuda.current_stream().wait_stream(st)
                held[s.index] = g
            else:
                g.replay()
        else:
            with self._on_session(s):
                self._action_tail()
        self._finish_parked(s)

    def _finish_parked(self, s):
        """After a parked session's tail rows: its adaptive temperature and guard slot, eviction."""
        m, h, H = s.model, s.host, self.L.horizon
        m["temp"].copy_(torch.where(m["triggered"], (m["temp"] + 0.1).clamp(max=1.0),
                                    (m["temp"] - 0.1).clamp(min=h["t_base"])))
        m["repeat_slot"].copy_(torch.where(m["triggered"], (m["repeat_slot"] - 1).clamp(min=0),
                                           (m["repeat_slot"] + 1).clamp(max=H - 1)))
        m["prev"].copy_(m["tokens"])
        s.refs.kv_len.fill_(h["preserved_len"])        # the action turn's rows leave the cache
        s.host_len = s.rows = h["preserved_len"]

    @torch.no_grad()
    def act_finish_batch(self, sessions):
        """act_finish_parked() for several sessions after their act_batch(): their tail rows in one pass
        (_act_batch_tail; from the group's CUDA graph where the action graphs are in use: captured before serving,
        capture_observe_batches, or the second time a group size comes -- as _observe_batch_run, with the sessions'
        state kernels side by side only in a graph captured before serving), then each session's adaptive
        temperature, guard slot and eviction. A group that finds the graph table full (OBS_BATCH_GRAPHS) takes
        act_finish_parked() per session. No session is bound. Whether a session's state is bit for bit its own
        tail's: tail_batch_exact."""
        if not self.tail_batch_ok(len(sessions)):
            raise ValueError("act_finish_batch: 2..4 sessions")
        if any(self.active is s for s in sessions):
            raise ValueError("act_finish_batch: a session is the active one (act_finish())")
        order = sorted(sessions, key=lambda s: s.index)
        key = tuple(s.index for s in order)
        held = self.__dict__.setdefault("_tail_batch_g", {})
        warm = self.__dict__.setdefault("_tail_batch_warm", set())
        g = held.get(key)
        room = len(held) < OBS_BATCH_GRAPHS
        if g is None and self._group_replay(("tail", len(key)), order):
            for s in order:
                self._finish_parked(s)
            return
        if g is None and "tail" in self.graphs and len(key) in warm and room:
            self.dec.runs_idle()
            st = torch.cuda.Stream(device=self.dev)
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st), self.dec.serial_runs():
                self._act_batch_tail(order)          # launched on the capture's stream, then recorded
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=st, capture_error_mode=LAZY_CAPTURE):
                    self._act_batch_tail(order)
            torch.cuda.current_stream().wait_stream(st)
            held[key] = g
        elif g is not None:
            g.replay()
        elif "tail" in self.graphs and not room:
            # a group beyond the graph table: each session's tail from its own graph. Launched kernel by kernel the
            # one pass is bound by the host: 6.5 ms for four sessions in a process of its own, 30 ms next to a
            # server's other threads (their four graphs: 13 ms)
            for s in order:
                self.act_finish_parked(s)
            return
        else:
            with self.dec.serial_runs():
                self._act_batch_tail(order)
            warm.add(len(key))
        for s in order:
            self._finish_parked(s)

    def capture_action(self):
        s = torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream())
        snap = self._snapshot()
        with torch.cuda.stream(s):
            self._action_slots()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                self._action_slots()
            self._action_tail()
            gt = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gt, stream=s):
                self._action_tail()
        torch.cuda.current_stream().wait_stream(s)
        self._restore(snap)
        self.graphs["action"] = g
        self.graphs["tail"] = gt
        self.fsq.capture()

    def capture_all(self):
        """CUDA graphs of the fixed-shape programs: cameras + vision tower, action slots + tail (+ FSQ), the
        DFlash 2 verify round (greedy, and with the text sampler) and, where text_step_graph is set, the serial text
        step. Device state is restored after each capture."""
        torch.cuda.synchronize()
        self.capture_vision()
        self.capture_action()
        if self.drafter is not None:
            self.capture_spec()
            self.capture_spec(sample=True)
            if self.text_ends_graph:
                self.capture_text_ends()
        if self.text_step_graph:
            self.capture_text_step()
            self.capture_text_step(sample=True)
        self._prefill_graphs = True       # the steady observation's rows: captured when that turn first comes
        torch.cuda.synchronize()

    def _prefill_rows(self, R: int, image_rows, early: bool = False):
        """The kernels of an observation's R rows: embeddings (dec.ids), the tower's tokens into the image rows, the
        committed rows, the cache length."""
        d = self.dec
        self._embed(R, self.L.image_pad)
        tok, o = self.vision.result, 0
        for row, n in image_rows:
            d.h[row:row + n].copy_(tok[o:o + n])
            o += n
        layers = d.rows(R, hy.COMMIT, pos3=True, last_row_out=True)
        if early:                                    # context_early: the tapped rows are complete here
            k, st = max(d.taps) + 1, self.ctx_early
            d.run(layers[:k])
            layers = layers[k:]
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                self.ctx_pos.fill_(self.preserved_len)
                self.drafter.context(self.feats, R, self.ctx_pos)
        d.run(layers)
        d.kv_len.add_(R)

    def _prefill(self, R: int, image_rows, steady: bool, early: bool = False):
        """_prefill_rows, as a CUDA graph for the steady robot turn (no prompt, no operator text: the same rows every
        observation) where the decoder's long rows do not depend on host values (dec.dynamic_prefill) and the
        program's graphs are in use (capture_all): captured at the turn's first occurrence, same values."""
        key = (R, tuple(image_rows))
        g = self._prefill_g.get(key)
        if g is None and steady and self._prefill_graphs and getattr(self.dec, "dynamic_prefill", False):
            s = torch.cuda.Stream(device=self.dev)
            s.wait_stream(torch.cuda.current_stream())
            snap = self._snapshot()
            with torch.cuda.stream(s):
                self._prefill_rows(R, image_rows)        # eager once (every kernel loaded), then the same rows again
                self._restore(snap)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s, capture_error_mode=LAZY_CAPTURE):
                    self._prefill_rows(R, image_rows)
            torch.cuda.current_stream().wait_stream(s)
            self._restore(snap)
            self._prefill_g[key] = g
        if g is not None:
            g.replay()
        else:
            self._prefill_rows(R, image_rows, early)

    def _snapshot(self):
        d = self.dec
        return [t.clone() for t in (d.conv_state, d.rec_state, d.kv_len, d.pos, self.temp, self.prev,
                                    self.repeat_slot, self.triggered, self.tokens)]

    def _restore(self, snap):
        d = self.dec
        for dst, src in zip((d.conv_state, d.rec_state, d.kv_len, d.pos, self.temp, self.prev, self.repeat_slot,
                             self.triggered, self.tokens), snap):
            dst.copy_(src)

    def _route_token(self):
        """The route token of the turn just appended (its last row's output is row 0 of dec.h): FP32 restricted
        scores, greedy, with the repeat guard of slot 0; into self.route_tok / self.tokens[0] (device only)."""
        d, L = self.dec, self.L
        if FUSED_SAMPLER and self.route_head.norm_ok(1):
            # final norm inside the head kernel; argmax + slot-0 guard in one kernel. The guard's draw runs at
            # temperature 0 (its value is the argmax), but torch.multinomial still draws Exp(1) over the n_action
            # probabilities: the same draw keeps the generator where select_index leaves it.
            self.route_head.call_norm(d.h, self.route_scores, 1, (self.w.final_norm, self.g.eps, 1.0), hy.EPI_F32)
            if getattr(self, "route_q", None) is None:
                self.route_q = torch.empty(1, L.n_action, dtype=F32, device=self.dev)
            self.route_q.exponential_(1)
            hy.call("frt_hy_route_guard", _p(self.route_scores), self.n_route, _p(self.route_ids_dev), L.n_action,
                    _p(self.action_ids), int(L.action0), _p(self.prev), _p(self.repeat_slot), _p(self.triggered),
                    _p(self.route_tok), _p(self.tokens), torch.cuda.current_stream().cuda_stream, 1)
        else:
            self._final_norm_row(0)                        # last_row_out: the turn's last row is row 0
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

    # ------------------------------------------------------------------------------------------ turn
    def _encode(self, images):
        """The checked frames into the tower's buffers, and the tower."""
        for i, im in enumerate(images):
            if torch.is_tensor(im):
                self.prep.frames[i].copy_(im, non_blocking=True)
            else:
                self.frames_host[i].numpy()[...] = im
                self.prep.frames[i].copy_(self.frames_host[i], non_blocking=True)
        if "vision" in self.graphs:
            self.graphs["vision"].replay()
        else:
            self._vision()

    @torch.no_grad()
    def encode_ahead(self, images) -> tuple:
        """The cameras of the next observe() through the vision tower now, before the rest of that turn is prepared.
        Touches nothing of the episode but the tower's output. -> what observe(ahead=) takes; an observation that does
        not take it encodes its own frames (reuse_vision: these)."""
        images = self.prep.check(images)
        ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        ev[0].record()
        self._encode(images)
        ev[1].record()
        return ev

    @torch.no_grad()
    def observe(self, images, state: np.ndarray | None, prompt: str | None = None, timing: dict | None = None,
                reuse_vision: bool = False, text: str | None = None, reply: str | None = None,
                other_cameras: bool = False, ahead: tuple | None = None, act: bool = False):
        """Append an observation turn and select the route token. images: one HWC uint8 array (or device tensor) per
        camera, of the camera's shape (CameraPrep.check: ValueError before anything is written). reuse_vision: the
        frames are byte-equal to the last encoded ones (the tower output is reused; the frames are not read).
        state None: the turn has no state text (proprioception off).
        other_cameras: frames of other sizes than the program's cameras are served (an episode that declares its
        own cameras; the caller has checked them against that declaration) on the general path: preprocessing for
        their size, vision_embed, the turn appended in chunks (observe_prefix). Without it they are refused.

        Operator chat: text follows the prompt in the user message; images None (with state None) is a turn of the
        text alone. reply "think": the text route is forced (the reply reasons first); "direct": the assistant turn
        opens with the template's empty reasoning block, whose last token is the route. reply None is a robot turn:
        the model's route, the opening turn reasoning first.
        ahead: encode_ahead()'s of these same frames, the last ones given to the tower (they are not read here).
        act: on an action route of a robot turn act() follows with the model's top-k: its device work is launched from
        here, before this returns.
        Returns the route token id (host int)."""
        cams = images is not None
        if not cams and (state is not None or text is None or reuse_vision):
            raise ValueError("a turn without cameras is operator text alone")
        if reply not in (None, "think", "direct"):
            raise ValueError(f"reply {reply!r}")
        if cams and other_cameras and self._other_cameras(images):
            return self._observe_other(images, state, prompt, timing, text, reply)
        if cams and not reuse_vision and ahead is None:
            images = self.prep.check(images)
        tm = timing if timing is not None else {}
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        d, L = self.dec, self.L
        tpl = L.turn(self.mgrids if cams else (), prompt if self.opening else None, state is not None, text,
                     "direct" if reply == "direct" else None)
        ids = L.turn_ids(tpl, state)
        R = len(ids)
        self._room(self.preserved_len, R + 2 * L.horizon)   # the turn and an action turn's rows
        if ahead is not None:
            ev[:2] = ahead                    # the tower is on its way, or done
        else:
            ev[0].record()
            if cams and not reuse_vision:
                self._encode(images)
            ev[1].record()
        if R > d.Rm:
            # more rows than the prefill buffer holds (a long task prompt or chat message): the turn is appended in
            # chunks (observe_prefix) with the tower's tokens; a larger max_turn_rows keeps such turns in one chunk
            ev[1].synchronize()
            tm["vision_ms"] = ev[0].elapsed_time(ev[1])
            tok, media, o = self.vision.result, [], 0
            for row, n in tpl.image_rows:
                media.append((row, tok[o:o + n]))
                o += n
            forced = None if reply is None else (L.think if reply == "think" else int(tpl.forced))
            return self.observe_prefix(ids, tpl.pos3, None, media, forced=forced, timing=tm, route=reply is None)
        # rows: token embeddings (text rows only: the image rows come from the tower)
        d.ids[:R].copy_(torch.from_numpy(ids.astype(np.int32)), non_blocking=True)
        d.pos3[:R].copy_(torch.from_numpy((tpl.pos3 + self.preserved_end).astype(np.int32)), non_blocking=True)
        self._set_len(self.preserved_len)
        steady = prompt is None and text is None and reply is None
        early = (self.drafter is not None and self.ctx_early is not None and not steady
                 and (reply == "think" or (reply is None and self.opening)))
        if early:
            self._own_drafter()
        self._prefill(R, tpl.image_rows, steady, early)
        self._ctx_rows = R if early else 0           # rows already on their way into the drafter's context
        d.host_len += R
        self.turn_rows = R
        self._turn_taps = None
        self.decode_start = self.preserved_end + tpl.span
        d.pos.fill_(self.decode_start)
        ev[2].record()
        # route: FP32 restricted scores, greedy; opening turn forced to <think> unless task-done
        self._route_token()
        ev[3].record()
        self.host_tok[:1].copy_(self.route_tok.view(1), non_blocking=True)
        torch.cuda.current_stream().synchronize()
        t = int(self.host_tok[0])
        if act and self.host_ahead and steady and not self.opening and L.is_action(t):
            self._act_begun = self._act_launch(self.k_action)
        tm["vision_ms"] = ev[0].elapsed_time(ev[1])
        tm["prefill_ms"] = ev[1].elapsed_time(ev[2])
        tm["route_ms"] = ev[2].elapsed_time(ev[3])
        if reply is not None:                       # operator chat: the text route, whatever the scores say
            t = L.think if reply == "think" else int(tpl.forced)
            self.route_tok.fill_(t)
        elif self.opening and t != L.done:
            t = L.think
            self.route_tok.fill_(t)
        self.opening = False
        self._taps_fresh = True
        return t

    def _act_launch(self, k: int) -> list:
        """act()'s device work: the slots, the FSQ decode, the copies to the host, the turn's tail rows; with host_ahead
        what follows them on the device too. -> the events before, between and after the parts act() waits for."""
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        ev[0].record()
        if k != self.k_action:
            keep, self.k_action = self.k_action, k
            try:
                self._action_slots()
            finally:
                self.k_action = keep
        elif "action" in self.graphs:
            self.graphs["action"].replay()
        else:
            self._action_slots()
        ev[1].record()
        chunk = self.fsq.decode()
        self.host_tok[: self.L.horizon].copy_(self.tokens, non_blocking=True)
        self.host_chunk.copy_(chunk, non_blocking=True)
        self.host_trig.copy_(self.triggered, non_blocking=True)
        ev[2].record()
        # the turn's tail rows run while the action is published (stream order keeps the next turn after them)
        if "tail" in self.graphs:
            self.graphs["tail"].replay()
        else:
            self._action_tail()
        if self.host_ahead:
            t, s = self.host_samp
            t[0:1].copy_(self.temp.view(1), non_blocking=True)
            s[0:1].copy_(self.repeat_slot.view(1), non_blocking=True)
            self._act_close()
            t[1:2].copy_(self.temp.view(1), non_blocking=True)
            s[1:2].copy_(self.repeat_slot.view(1), non_blocking=True)
            self._samp_ev = torch.cuda.Event()
            self._samp_ev.record()
        return ev

    def _act_close(self):
        """Adaptive temperature and guard slot for the next action turn, its previous tokens, eviction."""
        self.temp.copy_(torch.where(self.triggered, (self.temp + 0.1).clamp(max=1.0),
                                    (self.temp - 0.1).clamp(min=self.t_base)))
        self.repeat_slot.copy_(torch.where(self.triggered, (self.repeat_slot - 1).clamp(min=0),
                                           (self.repeat_slot + 1).clamp(max=self.L.horizon - 1)))
        self.prev.copy_(self.tokens)
        self._finish(preserve=False)

    @torch.no_grad()
    def act(self, timing: dict | None = None, top_k: int | None = None) -> TurnResult:
        """After an action route: the remaining slots, FSQ decode, eviction. top_k: this turn's action top-k when it
        is not the model's (0: the whole action vocabulary): the slots then run eagerly instead of from the captured
        graph, which holds the model's top-k."""
        tm = timing if timing is not None else {}
        k = self.k_action if top_k is None else int(top_k)
        if k < 0:
            raise ValueError(f"action top-k {top_k!r}")
        ev, self._act_begun = self._act_begun, None
        if ev is None:
            ev = self._act_launch(k)
        elif k != self.k_action:
            raise ValueError(f"this turn's slots were launched with top-k {self.k_action} (observe(act=True)), not {k}")
        ev[2].synchronize()
        tm["action_ms"] = ev[0].elapsed_time(ev[1])
        tm["fsq_ms"] = ev[1].elapsed_time(ev[2])
        toks = self.host_tok[: self.L.horizon].tolist()
        actions = self.L.action_unnormalize(self.host_chunk.numpy())
        repeated = bool(self.host_trig)
        if not self.host_ahead:
            self._act_close()
        return TurnResult("action", toks, actions, tm, repeated)

    # ------------------------------------------------------------------------------------------ uploaded media
    def vision_embed(self, patches: torch.Tensor, grids) -> torch.Tensor:
        """Vision tokens of media of any size (an uploaded image, a video's temporal patches): patches
        [sum gh * gw, 3 * tp * p * p] normalized as the processor's pixel_values, patch grids (gh, gw) per image ->
        [sum gh * gw / merge^2, hidden] BF16 (models/ora/vision_any.py: the tower in PyTorch on its BF16 weights)."""
        if self._vision_any is None:
            from flash_rt.models.ora.vision_any import VisionAny
            self._vision_any = VisionAny(self.dir, self.vision, self.dev)
        return self._vision_any.encode(patches, grids)

    def _prefix_room(self, segs):
        """The cache rows a turn of these segments needs, checked as a whole before its first row is written
        (observe()'s rule: the turn and an action turn's rows). Kept segments accumulate; a segment that leaves
        attention needs its rows only while it is appended, on top of what is kept by then."""
        kv = peak = self.preserved_len
        for b, e, kept in segs:
            peak = max(peak, kv + (e - b))
            if kept:
                kv += e - b
        self._room(self.preserved_len, peak - self.preserved_len + 2 * self.L.horizon)

    def _other_cameras(self, images) -> bool:
        """The frames are one per camera, HWC uint8, but not all of the program's camera sizes."""
        cams = self.prep.cams
        try:
            shapes = [tuple(int(x) for x in im.shape) for im in images]
        except (AttributeError, TypeError):
            return False
        return (len(shapes) == len(cams) and all(len(sh) == 3 and sh[2] == 3 for sh in shapes)
                and any(sh[:2] != (c.H, c.W) for sh, c in zip(shapes, cams)))

    def _observe_other(self, images, state, prompt, timing, text, reply) -> int:
        """observe() for frames of other sizes: their own preprocessing (CameraPrep for the sizes, kept for the
        last few), the general vision tower, the turn's layout for their grids, appended in chunks."""
        tm = timing if timing is not None else {}
        L = self.L
        shapes = tuple((int(im.shape[0]), int(im.shape[1])) for im in images)
        preps = self.__dict__.setdefault("_preps", {})
        prep = preps.get(shapes)
        if prep is None:
            if len(preps) >= 4:
                preps.clear()
            prep = preps[shapes] = CameraPrep(shapes, L.patch, L.merge, L.tpatch, self.dev)
        frames = prep.check(images)
        tpl = L.turn(tuple(prep.merged_grids), prompt if self.opening else None, state is not None, text,
                     "direct" if reply == "direct" else None)
        ids = L.turn_ids(tpl, state)
        self._prefix_room([(0, len(ids), True)])     # token_limit before the frames are read or anything is written
        t0 = time.perf_counter()
        for i, im in enumerate(frames):
            prep.frames[i].copy_(im if torch.is_tensor(im) else torch.from_numpy(np.ascontiguousarray(im)))
        prep.run()
        tokens = self.vision_embed(prep.patches, prep.grids)
        torch.cuda.current_stream().synchronize()
        tm["vision_ms"] = (time.perf_counter() - t0) * 1e3
        media, o = [], 0
        for row, n in tpl.image_rows:
            media.append((row, tokens[o:o + n]))
            o += n
        forced = None if reply is None else (L.think if reply == "think" else tpl.forced)
        tok = self.observe_prefix(ids, tpl.pos3, None, media, forced=forced, timing=tm, route=reply is None)
        tm.setdefault("route_ms", 0.0)
        return tok

    @torch.no_grad()
    def observe_prefix(self, ids, pos3, segments=None, media=(), forced: int | None = None,
                       timing: dict | None = None, route: bool = False) -> int:
        """Append a turn prepared by the host and force the text route: a chat with uploaded media, or without an
        observation. ids [n]: the turn's tokens through the open assistant header. pos3 [n, 3]: their M-RoPE
        positions relative to the turn's start. media: [(first row, tokens [k, hidden])]: the vision tokens of the
        image / video pad rows (vision_embed). segments [(begin, stop, kept)]: consecutive K / V lifetimes covering
        the n rows; a segment that is not kept leaves attention once it is appended (a video's earlier temporal
        patches, as in training), the DeltaNet state keeps every row; the last one is kept. forced: the route token
        (default <think>; a reply without reasoning: the last token of the empty reasoning block). route: a robot
        turn: the model selects the route as observe() does (the opening turn reasons first) instead of a forced one.
        Rows are appended in chunks of the prefill buffer; kept ones go into the drafter context. The room for the
        whole turn (and an action turn's rows) is checked before the first row: token_limit leaves the episode as it
        was. Returns the route."""
        tm = timing if timing is not None else {}
        d, L = self.dec, self.L
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        n = len(ids)
        pos3 = np.asarray(pos3, dtype=np.int64)
        if pos3.shape != (n, 3) or n < 1:
            raise ValueError(f"positions {pos3.shape} for {n} tokens")
        if route and segments is not None:
            raise ValueError("a robot turn is one segment: kept as a whole on a text route, evicted on an action")
        segs = [(0, n, True)] if segments is None else [(int(b), int(e), bool(k)) for b, e, k in segments]
        if segs[0][0] != 0 or segs[-1][1] != n or not segs[-1][2] or any(
                a[1] != b[0] or a[0] >= a[1] for a, b in zip(segs, segs[1:] + [(n, n + 1, True)])):
            raise ValueError("segments must cover the rows in order and end with a kept one")
        media = sorted((int(r), t) for r, t in media)
        if any(r < 0 or r + t.shape[0] > n or t.shape[1] != self.g.hidden for r, t in media):
            raise ValueError("media rows outside the turn")
        self._prefix_room(segs)                  # token_limit before anything is written
        t0 = time.perf_counter()
        base = self.preserved_end
        kv = self.preserved_len
        self._set_len(kv)
        if self.drafter is not None and not route:
            self._own_drafter()
        rows_last, held = 0, []
        for b, e, kept in segs:
            for c0 in range(b, e, d.Rm):
                c1 = min(c0 + d.Rm, e)
                R, last = c1 - c0, c1 == n
                d.ids[:R].copy_(torch.from_numpy(ids[c0:c1].astype(np.int32)), non_blocking=True)
                self._embed(R)
                for r, t in media:                                       # the media rows of this chunk
                    lo, hi = max(r, c0), min(r + t.shape[0], c1)
                    if lo < hi:
                        d.h[lo - c0:hi - c0].copy_(t[lo - r:hi - r])
                d.pos3[:R].copy_(torch.from_numpy((pos3[c0:c1] + base).astype(np.int32)), non_blocking=True)
                d.run(d.rows(R, hy.COMMIT, pos3=True, last_row_out=route and last))
                d.kv_len.add_(R)
                if route:                 # a robot turn: nothing is kept before its route is known, and its
                    if self.drafter is not None and c1 - c0 < n:   # chunks' features wait for a text route
                        held.append((self.feats[:R].clone(), R, kv))
                elif kept and not last:
                    if self.drafter is not None:
                        self._ingest(R, kv)
                    self.preserved_len = kv + R
                kv += R
                d.host_len = kv
                rows_last = R
            if not kept:                                                 # the segment leaves attention
                kv = self.preserved_len
                self._set_len(kv)
        # the rows still to go into the drafter context (think_begin): a chat's last chunk, a robot turn's whole
        self.turn_rows = n if route else rows_last
        self._turn_taps = held or None
        self.decode_start = base + int(pos3.max()) + 1
        d.pos.fill_(self.decode_start)
        if route:
            self._route_token()                  # (the last chunk's last row is row 0: last_row_out)
            self.host_tok[:1].copy_(self.route_tok.view(1), non_blocking=True)
            torch.cuda.current_stream().synchronize()
            tok = int(self.host_tok[0])
            if self.opening and tok != L.done:
                tok = L.think
                self.route_tok.fill_(tok)
        else:
            tok = L.think if forced is None else int(forced)
            self.route_tok.fill_(tok)
        self.opening = False
        self._taps_fresh = True
        torch.cuda.current_stream().synchronize()
        tm["prefill_ms"] = (time.perf_counter() - t0) * 1e3
        tm.setdefault("vision_ms", 0.0)
        tm.setdefault("route_ms", 0.0)
        return tok

    @torch.no_grad()
    def append_assistant(self, tokens) -> None:
        """Right after observe(): the assistant turn written by someone else, appended as if it had been generated
        (tokens: the route token <think>, the text, <|im_end|>, \\n). Nothing is decoded; the turn is preserved and
        goes into the drafter context."""
        d, L = self.dec, self.L
        toks = [int(t) for t in tokens]
        if len(toks) < 3 or toks[-2:] != [L.im_end, L.newline]:
            raise ValueError("an assistant turn ends with <|im_end|> and a newline")
        if not self._taps_fresh:
            raise RuntimeError("append_assistant() must follow this session's observe()")
        self._room(d.host_len, len(toks))        # token_limit before the first of its rows
        if self.drafter is not None:
            self._own_drafter()
            self._ingest_turn()                                             # this turn's observation rows
        self.route_tok.fill_(toks[0])
        n = d.host_len
        for c0 in range(0, len(toks), d.Rm):
            chunk = toks[c0:c0 + d.Rm]
            R = len(chunk)
            n0 = int(d.kv_len.item())
            d.ids[:R].copy_(torch.tensor(chunk, dtype=I32, device=self.dev))
            self._append_rows(R)
            if self.drafter is not None:
                self._ingest(R, n0)
            n += R
        torch.cuda.current_stream().synchronize()
        self._taps_fresh = False
        self._finish(preserve=True)

    def _text_step(self, sample: bool = False):
        """One serial text token (device only): the row of dec.ids[0] appended, the head, the token after it --
        greedy: the masked argmax of the BF16-rounded scores; sample: frt_hy_text_sample on the device's settings and
        uniforms (_text_set) -- written to dec.ids[0] for the next step and sent to text_host."""
        d = self.dec
        self._append_rows(1)
        self._final_norm_row(0)
        d.head(d.hn, d.logits, 1, hy.EPI_F32)
        nxt = self._text_tokens(1)[:1] if sample else self._masked_argmax(1)
        d.ids[:1].copy_(nxt.to(I32))
        self.text_host.copy_(nxt, non_blocking=True)

    def capture_text_step(self, sample: bool = False):
        """Capture the serial text step (state restored afterwards): graph "text1", with the sampler "text1_s"."""
        if sample:
            self._text_sampler()
        snap = self._snapshot()
        s = torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self.dec.ids[:1].fill_(int(self.L.newline))
            self._text_step(sample)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                self._text_step(sample)
        torch.cuda.current_stream().wait_stream(s)
        self._restore(snap)
        self.graphs["text1_s" if sample else "text1"] = g

    @torch.no_grad()
    def think(self, on_tokens=None, timing: dict | None = None, temperature: float | None = None,
              top_k: int | None = None, keep_done: bool = True) -> TurnResult:
        """After a text route (<think>): text until <|im_end|> (then \\n); the turn is preserved. temperature /
        top_k: this turn's text sampling (None: set_text_sampling's). keep_done False: task-done is not a token of
        this turn (an operator chat reply)."""
        tm = timing if timing is not None else {}
        d, L = self.dec, self.L
        mode = self._text_mode(temperature, top_k, keep_done)
        t0 = time.perf_counter()
        out = [int(self.route_tok)]
        cur = out[0]
        n = d.host_len                   # cache rows (through this turn's observation)
        step = self.graphs.get("text1" if mode is None else "text1_s") if self.text_step_graph else None
        while True:
            self._room(n, 1)
            if step is not None:         # the token's kernels from their graph (the previous token is in dec.ids[0])
                if len(out) == 1:
                    d.ids[:1].fill_(cur)
                if mode is not None:
                    self._text_set(mode)
                step.replay()
                n += 1
                torch.cuda.current_stream().synchronize()
                nxt = int(self.text_host[0])
            else:
                d.ids[:1].fill_(cur)
                self._append_rows(1)
                n += 1
                self._final_norm_row(0)
                d.head(d.hn, d.logits, 1, hy.EPI_F32)
                if mode is None:
                    lg = d.logits[0, : self.g.vocab].to(BF16).float().masked_fill(self.text_mask, float("-inf"))
                    nxt = int(lg.argmax())
                else:
                    self._text_set(mode)
                    nxt = int(self._text_tokens(1)[0])
            out.append(nxt)
            if on_tokens:
                on_tokens([nxt])
            if nxt == L.done:            # emitted, not appended; the episode ends
                self._finish(preserve=True)
                tm["text_ms"] = (time.perf_counter() - t0) * 1e3
                return TurnResult("done", out, timing=tm)
            if nxt == L.im_end:
                self._room(n, 2)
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

    # ------------------------------------------------------------------------------------------ DFlash 2 text
    def _masked_argmax(self, R: int) -> torch.Tensor:
        """Greedy text token of the first R rows of dec.logits: BF16-rounded scores, ids >= the text vocabulary masked
        (except task-done); ties to the lower id."""
        lg = self.dec.logits[:R, : self.g.vocab].to(BF16).float().masked_fill(self.text_mask, float("-inf"))
        return lg.argmax(-1)

    def _spec_cycle(self, sample: bool = False):
        """One verify round (device only): anchor + 15 drafts in PEEK mode, exact greedy acceptance, Ora stops.
        sample: the target's token after each row comes from frt_hy_text_sample (its settings and uniforms are
        device values: _text_set) instead of the greedy argmax, which makes the same acceptance speculative sampling."""
        d, L, D, B = self.dec, self.L, self.drafter, self.spec_B
        im_end, nl, done = L.im_end, L.newline, L.done
        drafts = D.drafts
        sh = torch.cuda.current_stream().cuda_stream
        if FUSED_ACCEPT:
            hy.call("frt_hy_df_round_prep", _p(drafts), _p(D.anchor), _p(d.ids), B - 1, im_end, nl, sh, 1)
        else:
            prev_end = torch.cat([torch.zeros(1, dtype=torch.bool, device=self.dev), drafts[:-1] == im_end])
            drafts.copy_(torch.where(prev_end, torch.full_like(drafts, nl), drafts))  # \n forced after <|im_end|>
            d.ids[:B].copy_(torch.cat([D.anchor, drafts]).to(I32))
        self._embed(B)
        layers, ctx = d.rows(B, hy.PEEK), self.spec_ctx if FUSED_ACCEPT else None
        if ctx is not None:                                               # the taps are complete: the context beside the rest
            k = max(d.taps) + 1
            d.run(layers[:k])
            layers = layers[k:]
            ctx.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(ctx):
                self.ctx_pos.copy_(d.kv_len)                              # (kv_len moves after the join below)
                D.context(self.feats, B, self.ctx_pos)
        d.run(layers)
        if ctx is not None and self.spec_context_join_head:
            torch.cuda.current_stream().wait_stream(ctx)
        if sample:                                                        # [B]: target token after row i
            d.run(d.head_rows(B, argmax=False))
            am = self._text_tokens(B, drafts)
        elif self.cert is not None:
            d.run(d.head_norm(B))
            am = self.cert(d.hn, B)
        else:
            d.run(d.head_rows(B, argmax=False))
            am = self._masked_argmax(B)
        if FUSED_ACCEPT:
            hy.call("frt_hy_df_round_accept", _p(am), _p(drafts), B, im_end, done, _p(self.n_commit),
                    _p(self.spec_stat), _p(D.anchor), _p(d.kv_len), _p(self.old_len), sh, 1)
            side, cur = self.spec_side, torch.cuda.current_stream()
            if side is not None:
                side.wait_stream(cur)
                with torch.cuda.stream(side):
                    if self.spec_put_host:
                        self._put_round()
                    vh = d.g.lin_v_heads                     # two blocks a layer where the head count allows
                    d.run(d.fold_layers(self.n_commit, hpb=vh // 2 if vh % 2 == 0 else vh))
            else:
                d.run(d.fold(self.n_commit))
            if ctx is None:
                D.context(self.feats, B, self.old_len)
            elif not self.spec_context_join_head:
                cur.wait_stream(ctx)
            hy.call("frt_hy_df_round_advance", _p(d.kv_len), _p(d.pos), _p(self.n_commit), _p(D.anchor_pos), sh, 1)
            if not self.spec_put_host:
                self.spec_host.copy_(self.spec_stat, non_blocking=True)
            elif side is None:
                self._put_round()
            D.draft()
            if side is not None:
                cur.wait_stream(side)
            return
        acc = torch.cumprod((drafts == am[: B - 1]).to(I64), 0)          # accepted drafts prefix
        a = acc.sum()
        idx = torch.arange(B - 1, device=self.dev, dtype=I64)
        big = torch.full_like(idx, 1 << 20)
        first_end = torch.where((drafts == im_end) & (acc > 0), idx, big).min()
        first_done = torch.where((drafts == done) & (acc > 0), idx, big).min()
        bonus = am.gather(0, a.view(1)).reshape(())
        # kept rows (anchor = row 0, draft i = row i + 1)
        kept = a + 1
        end_first = first_end < first_done
        kept = torch.where(end_first & (first_end < B - 2), first_end + 3,               # through the forced \n
                           torch.where(end_first & (first_end == B - 2), torch.full_like(kept, B), kept))
        kept = torch.where(~end_first & (first_done < big[0]), first_done + 1, kept)      # done: not kept
        finish = torch.where(end_first & (first_end < B - 2), 1,                         # complete in the block
                 torch.where(end_first, 2,                                                 # \n to append
                 torch.where(first_done < big[0], 3,                                       # task done
                 torch.where(bonus == im_end, 4, torch.where(bonus == done, 3, 0)))))      # bonus stop
        self.n_commit.copy_(kept.to(I32).view(1))
        d.run(d.fold(self.n_commit))
        self.old_len.copy_(d.kv_len.to(I64))
        D.context(self.feats, B, self.old_len)
        d.kv_len.add_(self.n_commit)
        d.pos.add_(self.n_commit)
        D.anchor.copy_(bonus.view(1))
        D.anchor_pos.copy_(d.kv_len.to(I64))
        self.spec_stat[0] = kept
        self.spec_stat[1] = a
        self.spec_stat[2] = finish
        self.spec_stat[3] = bonus
        self.spec_stat[4:4 + B - 1].copy_(drafts)
        self.spec_host.copy_(self.spec_stat, non_blocking=True)
        D.draft()

    def _put_round(self):
        hy.call("frt_hy_put_host_seq", _p(self.spec_stat), self.spec_host_seq.data_ptr(), self.spec_stat.numel(),
                _p(self.spec_seq), torch.cuda.current_stream().cuda_stream, 1)

    def capture_spec(self, sample: bool = False):
        """Capture the verify round (state restored afterwards). sample: the round with the text sampler (graph
        "spec_s": text at a temperature, chat replies)."""
        D = self.drafter
        cycle = self._spec_cycle
        if sample:
            self._text_sampler()
            cycle = lambda: self._spec_cycle(True)
        snap = self._snapshot() + [t.clone() for t in (D.anchor, D.anchor_pos, D.drafts)]
        s = torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            cycle()
            if self.spec_ctx is not None:     # the capture takes the round's streams in: nothing may be in flight there
                torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                cycle()
        torch.cuda.current_stream().wait_stream(s)
        self._restore(snap[:9])
        for dst, src in zip((D.anchor, D.anchor_pos, D.drafts), snap[9:]):
            dst.copy_(src)
        self.graphs["spec_s" if sample else "spec"] = g

    def _ingest(self, rows: int, first_pos: int):
        """Drafter context of the last appended rows (their target features are in taps_buf[:rows])."""
        self.old_len.fill_(first_pos)
        self.drafter.context(self.feats, rows, self.old_len)

    def _ingest_turn(self):
        """The rows of the turn observe() just appended, into the drafter context: one chunk straight from the tap
        buffer, a turn appended in several chunks from the features held for it (observe_prefix)."""
        held = getattr(self, "_turn_taps", None)
        if not held:
            return self._ingest(self.turn_rows, self.preserved_len)
        for feats, rows, first in held:
            self.feats[:rows].copy_(feats)
            self._ingest(rows, first)
        self._turn_taps = None

    def _first_drafts(self):
        """The first drafts of a text turn: the block after the route token, at the cache's end."""
        d, D = self.dec, self.drafter
        D.anchor.copy_(self.route_tok.view(1))
        D.anchor_pos.copy_(d.kv_len.to(I64))
        D.draft()

    def _begin_rows(self, R: int):
        """think_begin()'s device work for the R rows observe() appended (old_len: the first one's position)."""
        self.drafter.context(self.feats, R, self.old_len)
        self._first_drafts()

    def _close_rows(self, n: int):
        """think_end()'s: the last n of <|im_end|>, \\n appended, and their rows into the drafter's context."""
        d = self.dec
        d.ids[:n].copy_(self.tail_ids[2 - n:])
        self.old_len.copy_(d.kv_len)
        self._append_rows(n)
        self.drafter.context(self.feats, n, self.old_len)

    def capture_text_ends(self):
        """Graphs "begin<R>" (R: the rows of the steady observation), "begin" (the first drafts alone: turns of other
        lengths) and "close1" / "close2"; state restored after."""
        D, L = self.drafter, self.L
        R = len(L.turn(self.mgrids, None, True, None, None).ids)
        bodies = {f"close{n}": (lambda n=n: self._close_rows(n)) for n in (1, 2)}
        bodies["begin"] = self._first_drafts
        if R <= self.dec.Rm:
            bodies[f"begin{R}"] = lambda: self._begin_rows(R)
        snap = self._snapshot() + [t.clone() for t in (D.anchor, D.anchor_pos, D.drafts)]
        s = torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for key, body in bodies.items():
                self.old_len.zero_()
                body()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s, capture_error_mode=LAZY_CAPTURE):
                    body()
                self.graphs[key] = g
        torch.cuda.current_stream().wait_stream(s)
        self._restore(snap[:9])
        for dst, src in zip((D.anchor, D.anchor_pos, D.drafts), snap[9:]):
            dst.copy_(src)

    @torch.no_grad()
    def think_begin(self, temperature: float | None = None, top_k: int | None = None, keep_done: bool = True):
        """Start a DFlash 2 text turn right after observe() returned a text route (before another session is
        activated: the turn's rows are still in dec.taps_buf): they go into the drafter context, first drafts.
        temperature / top_k: this turn's text sampling (None: set_text_sampling's). keep_done False: task-done is
        not a token of this turn (an operator chat reply)."""
        if not self._taps_fresh:
            raise RuntimeError("think_begin() must follow this session's observe()")
        mode = self._text_mode(temperature, top_k, keep_done)
        d, D = self.dec, self.drafter
        t0 = time.perf_counter()
        self._own_drafter()
        early = getattr(self, "_ctx_rows", 0) == self.turn_rows and self.ctx_early is not None
        g = None if early or getattr(self, "_turn_taps", None) else self.graphs.get(f"begin{self.turn_rows}")
        if g is not None:
            self.old_len.fill_(self.preserved_len)
            g.replay()
        else:
            if early:
                torch.cuda.current_stream().wait_stream(self.ctx_early)
            else:
                self._ingest_turn()                                     # this turn's observation rows
            if "begin" in self.graphs:
                self.graphs["begin"].replay()
            else:
                self._first_drafts()
        self._ctx_rows = 0
        # host state of the turn: tokens so far, rounds, finish code, cache rows (through the observation; now)
        self._think = dict(out=[int(self.route_tok)], cycles=0, finish=0, n=d.host_len, n0=d.host_len, t0=t0, mode=mode)

    @torch.no_grad()
    def think_round(self) -> list:
        """One verify round; returns the tokens it added (the turn's text is complete once think_done())."""
        th, L, B = self._think, self.L, self.spec_B
        self._own_drafter()
        self._room(th["n"], B)           # a round writes its B rows at the cache's end (the kept ones stay)
        mode = th.get("mode")
        if mode is not None:             # the turn's sampler settings and this round's uniforms
            self._text_set(mode)
        key = "spec" if mode is None else "spec_s"
        put = self.spec_put_host and FUSED_ACCEPT
        ahead = put and self.spec_ahead and key in self.graphs and th["cycles"] > 0
        if put and not ahead:            # the count of this round: every round before it is on the host
            torch.cuda.current_stream().synchronize()
        want = int(self.spec_host_seq[-1]) + 1
        if key in self.graphs:
            self.graphs[key].replay()
        elif mode is None:
            self._spec_cycle()
        else:
            self._spec_cycle(True)
        if ahead:
            self._await_round(want)
        else:
            torch.cuda.current_stream().synchronize()
        th["cycles"] += 1
        h = (self.spec_host_seq[:-1] if put else self.spec_host).tolist()
        kept, a, finish, bonus, drafts = h[0], h[1], h[2], h[3], h[4:]
        th["n"] += kept
        th["finish"] = finish
        new = drafts[: kept - 1] if finish in (1, 2, 3) else drafts[:a] + [bonus]
        if finish == 3 and bonus == L.done and kept == a + 1:
            new = drafts[:a] + [bonus]
        elif finish == 3:
            new = drafts[: kept - 1] + [L.done]
        if finish == 4:
            new = drafts[:a] + [bonus]
        th["out"].extend(new)
        if len(th["out"]) >= self.max_text:
            raise RuntimeError("text turn exceeded max_text_tokens")
        return new

    def _await_round(self, want: int):
        """Until round number `want` is on the host (its last kernels may still run)."""
        seen, t0, n = self.spec_host_seq.numpy(), time.perf_counter(), 0
        while int(seen[-1]) != want:
            n += 1
            if n & 0x3FF == 0:
                time.sleep(0)
                if time.perf_counter() - t0 > 10.0:
                    torch.cuda.current_stream().synchronize()     # raises what the device raised
                    raise RuntimeError(f"verify round {want} did not report (count {int(seen[-1])})")

    def think_done(self) -> bool:
        return self._think["finish"] != 0

    @torch.no_grad()
    def think_end(self, timing: dict | None = None) -> TurnResult:
        """The rows the last round left uncommitted, then the turn is preserved."""
        tm = timing if timing is not None else {}
        th, d, L = self._think, self.dec, self.L
        self._own_drafter()
        out, finish = th["out"], th["finish"]
        tail = {2: [L.newline], 4: [L.im_end, L.newline]}.get(finish, [])
        if tail:                                                          # rows not committed by the round
            self._room(th["n"], len(tail))
            g = self.graphs.get(f"close{len(tail)}")
            if g is not None:
                g.replay()
            else:
                n0 = int(d.kv_len.item())
                d.ids[: len(tail)].copy_(torch.tensor(tail, dtype=I32, device=self.dev))
                self._append_rows(len(tail))
                self._ingest(len(tail), n0)
            out.append(L.newline)
        if self.text_end_ahead:
            tm["text_ms"] = (time.perf_counter() - th["t0"]) * 1e3
            tm["cycles"] = th["cycles"]
            tm["tokens"] = len(out)
            d.host_len = self.preserved_len = th["n"] + len(tail)
            self.preserved_end = self.decode_start + d.host_len - th["n0"]
            self._think = None
            return TurnResult("done" if finish == 3 else "text", out, timing=tm)
        torch.cuda.current_stream().synchronize()
        tm["text_ms"] = (time.perf_counter() - th["t0"]) * 1e3
        tm["cycles"] = th["cycles"]
        tm["tokens"] = len(out)
        self._finish(preserve=True)
        self._think = None
        return TurnResult("done" if finish == 3 else "text", out, timing=tm)

    @torch.no_grad()
    def think_spec(self, on_tokens=None, timing: dict | None = None, temperature: float | None = None,
                   top_k: int | None = None, keep_done: bool = True) -> TurnResult:
        """Text turn with DFlash 2: the prompt rows of this turn go into the drafter context, then verify rounds."""
        self.think_begin(temperature, top_k, keep_done)
        while not self.think_done():
            new = self.think_round()
            if on_tokens:
                on_tokens(new)
        return self.think_end(timing)

    def _finish(self, preserve: bool):
        d = self.dec
        if preserve:
            n = int(d.kv_len.item())
            self.preserved_end = int(d.pos.item())
            self.preserved_len = n
            d.host_len = n
        else:
            self._set_len(self.preserved_len)
