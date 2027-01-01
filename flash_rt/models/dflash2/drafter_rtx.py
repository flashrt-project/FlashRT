"""DFlash 2 drafter (block diffusion drafts + candidate selector) for a resident target sequence, RTX SM120.

Semantics follow vLLM's ``DFlash2Qwen3ForCausalLM`` / ``DFlash2Speculator`` (greedy):

* context: for every committed target position, the target's hidden states after the configured layers
  (``target_layer_ids``) are concatenated, projected by ``fc`` and normalised (``hidden_norm``); each layer's
  K / V of that row (k_norm, RoPE at the token index) is kept in a ring of ``RING`` slots;
* a draft block is [anchor, mask x (B-1)] at positions p .. p+B-1, embedded with the target's embedding table;
  each of the drafter's layers runs norm -> dynamic grouped convolution (2 taps over the block) -> attention
  (the block's queries see the block and the context keys at positions < p within the sliding window) ->
  convolution -> residual, then the same around the SwiGLU MLP;
* the mask rows' final states go through the target's LM head: the top-k logits per row are the candidates; the
  selector scores edges (predecessor codebook x projected hidden x successor codebook + unary logit) and walks
  greedily from the anchor.

Everything has fixed shapes and reads positions from device counters, so ``context(R)`` and ``draft()`` can be
captured in CUDA graphs. ``context`` and ``draft`` run on libflashrt_hybrid_sm120 kernels (FP8 or NVFP4 large
weights); ``_context_reference`` / ``draft_reference`` keep the PyTorch form they are checked against.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

BF16, F32, I32, I64 = torch.bfloat16, torch.float32, torch.int32, torch.int64
RING = 4096


class DFlash2DrafterRtx:
    block_begin = None   # the target's own first step of draft() (hybrid_sm100.drafter_block_begin; the same values)
    select_fn = "frt_hy_df_topk_v2"   # the fast_select entry (a target may name its own with the same arguments)
    ring_attn = None   # the target's own attention of a block over a ring, its queries, keys and values made in it
    #                    (hybrid_sm100.attn_rows_tma; the same values)

    def __init__(self, drafter_dir, target_embed: torch.Tensor, head_fn, target_vocab: int, device="cuda",
                 scratch: "hy.PrefillScratch | None" = None, max_ctx_rows: int = 1024, vocab_ids=None,
                 fp4: bool = False, max_seq: int = 16384, target_head: torch.Tensor | None = None,
                 lin_opt: "hy.LinearOptions | None" = None, fast_select: bool = False, rmsnorm: str = "vec",
                 linear_cls=None):
        """head_fn(x [R, H] bf16 view, logits [R, V] fp32 out, R): the target LM head (rows GEMM), or its rows of a
        draft vocabulary: then vocab_ids [V] (ascending token ids) maps logit columns to tokens and V = len.
        Linears are FP8 E4M3 with one scale per output row (rows GEMM); fp4: fc / attention / MLP weights NVFP4
        instead. scratch: for long contexts. lin_opt: the Linears' options (the target's). fast_select: the top-k +
        selector walk in the fast form (frt_hy_df_topk_v2: the same drafts, fewer serial steps). rmsnorm: "vec" or
        "strided" (see DecoderOptions.rmsnorm; the target's).

        Ora exports (config key ``ora``): the mixed one (FP8 per-row q / o / fc, BF16 k / v / convs / selector, NVFP4
        MLPs with swizzled block scales) or the FP8 one (every linear but the convs FP8 per row, gate and up stored
        apart), a learned mask embedding for the block's mask rows,
        sliding layers causal inside the block, full layers over the whole kept context (rings of max_seq); the draft
        head is the target head's rows at ``draft_vocab.safetensors`` (FP8 per row; pass the target BF16 head as
        ``target_head``) and head_fn is then unused."""
        d = Path(drafter_dir)
        cfg = json.loads((d / "config.json").read_text())
        dc = cfg["dflash_config"]
        self.cfg = cfg
        self.H = cfg["hidden_size"]
        self.L = cfg["num_hidden_layers"]
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.inter = cfg["intermediate_size"]
        self.eps = float(cfg["rms_norm_eps"])
        self.theta = float(cfg["rope_parameters"]["rope_theta"])
        self.window = int(cfg.get("sliding_window") or 0)
        self.B = int(dc["block_size"])
        self.mask_id = int(dc["mask_token_id"])
        self.taps = list(dc["target_layer_ids"])
        self.topk = int(dc["selector_top_k"])
        self.ktaps = int(dc["conv_kernel_size"])
        self.gs = int(dc["conv_group_size"])
        self.G = self.H // self.gs
        self.softcap = float(dc.get("final_logit_softcapping") or 0.0)
        self.emb_scale = float(dc.get("input_embedding_scale", 1.0))
        if cfg.get("is_causal", False):
            raise ValueError("DFlash 2 drafter: causal drafters not supported")
        self.ora = "ora" in cfg
        self.layer_types = list(cfg.get("layer_types") or ["sliding_attention"] * self.L)
        self.dev = torch.device(device)
        self.embed = target_embed
        self.head_fn = head_fn
        self.V = target_vocab if vocab_ids is None else int(vocab_ids.numel())
        self.vmap = None if vocab_ids is None else vocab_ids.to(device=device, dtype=torch.int32).contiguous()
        from safetensors import safe_open
        with safe_open(str(d / "model.safetensors"), "pt", device=str(self.dev)) as f:
            t = {k: f.get_tensor(k) for k in f.keys()}
        g = lambda l, n: t[f"layers.{l}.{n}"]
        mk = linear_cls or hy.Linear               # a target's own Linear (its rows calls), as its decoder's
        lin = lambda *w: mk(list(w), hy.Linear.ROWS_MAX, scratch, device=self.dev, opt=lin_opt)
        self.fast_select = fast_select
        self.rms = "frt_hy_rmsnorm" if rmsnorm == "vec" else "frt_hy_rmsnorm_strided"
        if self.ora:
            return self._init_ora(t, lin, scratch, max_ctx_rows, max_seq, target_head, d)
        big = hy.pack_nvfp4 if fp4 else hy.pack_fp8_rows   # the weights that dominate the drafter's bytes
        self.fc = lin(big(t["fc.weight"]))
        self.hidden_norm, self.norm = t["hidden_norm.weight"], t["norm.weight"]
        self.sel_proj = lin(hy.pack_fp8_rows(t["candidate_selector.hidden_projection.weight"]))
        self.pred_cb = t["candidate_selector.predecessor_codebook"]
        self.succ_cb = t["candidate_selector.successor_codebook"]
        self.layers = []
        nq = self.nh * self.hd
        for l in range(self.L):
            qkv = big(torch.cat([g(l, "self_attn.q_proj.weight"), g(l, "self_attn.k_proj.weight"),
                                 g(l, "self_attn.v_proj.weight")], 0))
            self.layers.append(dict(
                in_norm=g(l, "input_layernorm.weight"), post_norm=g(l, "post_attention_layernorm.weight"),
                qkv=lin(qkv), kv=lin(hy.rows_view(qkv, nq)),
                o=lin(big(g(l, "self_attn.o_proj.weight"))), q_norm=g(l, "self_attn.q_norm.weight"),
                k_norm=g(l, "self_attn.k_norm.weight"),
                gu=lin(big(torch.cat([g(l, "mlp.gate_proj.weight"), g(l, "mlp.up_proj.weight")], 0))),
                down=lin(big(g(l, "mlp.down_proj.weight"))),
                ac_base=g(l, "attention_conv.base_kernel"),
                ac_proj=lin(hy.pack_fp8_rows(g(l, "attention_conv.kernel_projection.weight"))),
                mc_base=g(l, "mlp_conv.base_kernel"),
                mc_proj=lin(hy.pack_fp8_rows(g(l, "mlp_conv.kernel_projection.weight")))))
            for k in [k for k in t if k.startswith(f"layers.{l}.")]:
                del t[k]
            torch.cuda.empty_cache()
        del t
        self.rings = [RING] * self.L
        self._buffers(max_ctx_rows)

    def _buffers(self, max_ctx_rows):
        z = lambda *s, dt=BF16: torch.zeros(*s, dtype=dt, device=self.dev)
        if len(set(self.rings)) == 1:   # one tensor [layer][ring][kv_heads][hd] (state captures copy it whole)
            self.ring_k = z(self.L, self.rings[0], self.nkv, self.hd)
            self.ring_v = z(self.L, self.rings[0], self.nkv, self.hd)
        else:                           # per-layer rings (Ora: sliding windows and full layers)
            self.ring_k = [z(r, self.nkv, self.hd) for r in self.rings]
            self.ring_v = [z(r, self.nkv, self.hd) for r in self.rings]
        self.ring_pos = torch.full((self.rings[0],), -(1 << 30), dtype=I64, device=self.dev)
        self.inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.hd, 2, dtype=F32, device=self.dev) / self.hd))
        self.anchor = z(1, dt=I64)       # token
        self.anchor_pos = z(1, dt=I64)   # its position (token index)
        self.pos32 = z(1, dt=I32)
        self.att_chunk = 256
        spans = [self.window] + [r for r, t_ in zip(self.rings, self.layer_types) if t_ == "full_attention"] + [1]
        self.att_splits = (max(spans) + self.B + self.att_chunk - 1) // self.att_chunk
        if not self.ora:   # split capacity: fixed 256-key splits, or more of them when sized on the device
            self.att_splits = max(32, self.att_splits)
        nq = self.nh * self.hd
        self.att_o = z(self.att_splits * self.B * self.nh * self.hd, dt=F32)
        self.att_ml = z(self.att_splits * self.B * self.nh * 2, dt=F32)
        self.att_out = z(self.B, self.nh, self.hd)
        # kernel-path buffers (block of B rows; context of up to max_ctx_rows rows)
        B, H, kvs = self.B, self.H, self.nkv * self.hd
        self.ids32 = z(B, dt=I32)
        self.x, self.hb, self.u = z(B, H), z(B, H), z(B, H)
        self.coef = z(B, 2 * self.ktaps * self.G)
        self.qkv_b = z(B, nq + 2 * kvs)
        self.q_out = z(B, self.nh, self.hd)
        self.o, self.m = z(B, H), z(B, H)
        self.gu_b, self.act = z(B, 2 * self.inter), z(B, self.inter)
        self.hid = z(B - 1, self.sel_proj.N)
        self.top_slices = 128
        self.top_pv = z((B - 1) * self.top_slices * 16, dt=F32)
        self.top_pi = z((B - 1) * self.top_slices * 16, dt=I32)
        self.sel_scratch = z(16 * 16 * 16 + 16 * 16 + 16, dt=F32)   # frt_hy_df_topk_v2: step score tables + candidates
        self.ctx_c, self.ctx_cn = z(max_ctx_rows, H), z(max_ctx_rows, H)
        self.ctx_kv = z(max_ctx_rows, 2 * kvs)
        self.use_kernels = True
        self.drafts = z(self.B - 1, dt=I64)
        self.ids_out = None   # optional int32 [B]: anchor, drafts written by draft() (a verifier's row ids)
        self.logits = z(self.B - 1, self.head.N if self.ora else self.V, dt=F32)
        self.mask_ids = torch.full((self.B - 1,), self.mask_id, dtype=I64, device=self.dev)
        self.brow = torch.arange(self.B, device=self.dev, dtype=I64)

    def _init_ora(self, t, lin, scratch, max_ctx_rows, max_seq, target_head, d):
        from safetensors import safe_open

        def bf16(w):
            return hy.PackedWeight(hy.BF16, hy._flat(w.to(BF16)), None, w.shape[0], w.shape[1], [(w.shape[0], 1.0)])

        def rows(*names):
            """The linears `names` stacked along their outputs as one weight, as the export stores them: FP8 with a
            scale per output row (the FP8 export; the mixed export for some of them) or BF16 (the mixed export for
            the others; every linear of the unquantized export)."""
            ws = [t[n + ".weight"] for n in names]
            if all(w.dtype == torch.float8_e4m3fn for w in ws):
                w = torch.cat([w.view(torch.uint8) for w in ws], 0)
                rs = torch.cat([t[n + ".row_scale"].float() for n in names]).contiguous()
                return hy.PackedWeight(hy.FP8, hy._flat(w), None, w.shape[0], w.shape[1], [(w.shape[0], None)],
                                       row_scale=rs)
            if any(w.dtype == torch.float8_e4m3fn for w in ws):
                raise ValueError(f"{names}: FP8 and BF16 linears on one input")
            return bf16(torch.cat(ws, 0))

        def nvfp4(name):
            w = t[name + ".packed_weight"]
            N, K = w.shape[0], 2 * w.shape[1]
            pw = hy.PackedWeight(hy.NVFP4, hy._flat(w), t[name + ".block_scale"].contiguous(), N, K,
                                 [(N, 1.0 / float(t[name + ".weight_quant"]))])
            pw.act_scale = (1.0 / t[name + ".input_quant"].float()).reshape(1).contiguous()
            return hy.make_units(pw)

        def mlp(l):
            """(gate | up, down): the mixed export's calibrated NVFP4 pair, or the FP8 export's three FP8 linears."""
            if f"layers.{l}.mlp.gate_up_proj.packed_weight" in t:
                return lin(nvfp4(f"layers.{l}.mlp.gate_up_proj")), lin(nvfp4(f"layers.{l}.mlp.down_proj"))
            return (lin(rows(f"layers.{l}.mlp.gate_proj", f"layers.{l}.mlp.up_proj")),
                    lin(rows(f"layers.{l}.mlp.down_proj")))

        # the unquantized export: every linear in BF16, and the draft head then too
        unquantized = (all(w.dtype != torch.float8_e4m3fn for w in t.values())
                       and not any(k.endswith(".packed_weight") for k in t))
        self.fc = lin(rows("fc"))
        self.hidden_norm, self.norm = t["hidden_norm.weight"], t["norm.weight"]
        self.mask_embedding = t["mask_embedding"].to(BF16).reshape(1, -1)
        self.sel_proj = lin(rows("candidate_selector.hidden_projection"))
        self.pred_cb = t["candidate_selector.predecessor_codebook.weight"]
        self.succ_cb = t["candidate_selector.successor_codebook.weight"]
        self.layers = []
        for l in range(self.L):
            g = lambda n: t[f"layers.{l}.{n}"]
            kv = rows(f"layers.{l}.self_attn.k_proj", f"layers.{l}.self_attn.v_proj")
            gu, down = mlp(l)
            self.layers.append(dict(
                in_norm=g("input_layernorm.weight"), post_norm=g("post_attention_layernorm.weight"),
                qkv=lin(rows(f"layers.{l}.self_attn.q_proj"), kv), kv=lin(kv),
                o=lin(rows(f"layers.{l}.self_attn.o_proj")), q_norm=g("self_attn.q_norm.weight"),
                k_norm=g("self_attn.k_norm.weight"), gu=gu, down=down,
                ac_base=g("attention_conv.base_kernel"), ac_proj=lin(bf16(g("attention_conv.kernel_projection.weight"))),
                mc_base=g("mlp_conv.base_kernel"), mc_proj=lin(bf16(g("mlp_conv.kernel_projection.weight")))))
        del t
        # draft head: the target head's rows at the draft vocabulary, FP8 per row (the unquantized export: as they
        # are, BF16); logit column -> token id
        with safe_open(str(d / "draft_vocab.safetensors"), "pt", device=str(self.dev)) as f:
            ids = f.get_tensor("ids").to(torch.int64)
        if target_head is None:
            raise ValueError("Ora drafter: pass the target's BF16 head (target_head)")
        head = target_head.index_select(0, ids)
        self.head = lin(bf16(head) if unquantized else hy.pack_fp8_rows(head))
        self.vmap = ids.to(I32).contiguous()
        self.head_fn = lambda x, y, R: self.head(x, y, R, hy.EPI_F32)
        p2 = lambda n: 1 << (n - 1).bit_length()
        self.rings = [p2(self.window + self.B) if lt == "sliding_attention" else p2(max_seq + self.B)
                      for lt in self.layer_types]
        torch.cuda.empty_cache()
        self._buffers(max_ctx_rows)

    @property
    def nbytes(self) -> int:
        n = self.fc.nbytes + self.sel_proj.nbytes + 2 * (self.pred_cb.numel() + self.succ_cb.numel())
        for L in self.layers:
            n += sum(v.nbytes for k, v in L.items() if isinstance(v, hy.Linear) and k != "kv")
        return n

    def _lin(self, lin, x, R, out_cols=None):
        y = torch.empty(R, lin.N, dtype=BF16, device=self.dev) if out_cols is None else out_cols
        lin(x, y, R)
        return y

    # ------------------------------------------------------------------------------------------- pieces
    def _rms(self, x, w):
        x32 = x.float()
        y = (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(BF16)
        return y * w

    def _rope(self, x, pos):
        """x [R, heads, hd] at positions pos [R] (rotate halves, cos / sin rounded to BF16)."""
        fr = pos.to(F32)[:, None] * self.inv_freq[None, :]
        c = torch.cat([fr, fr], -1).cos().to(BF16)[:, None, :]
        s = torch.cat([fr, fr], -1).sin().to(BF16)[:, None, :]
        h = self.hd // 2
        rot = torch.cat([-x[..., h:], x[..., :h]], -1)
        return (x * c + rot * s)

    def _conv(self, x, coef, base):
        """Grouped dynamic convolution over the block: x [B, H], coef [B, taps, G], base [taps, H]."""
        B, H = x.shape
        blocks = x.float().view(B, self.G, self.gs)
        co = base.float().view(1, self.ktaps, self.G, self.gs) + coef.float().unsqueeze(-1)
        out = co[:, 0] * blocks
        for tap in range(1, self.ktaps):
            shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
            out = out + co[:, tap] * shifted
        return out.view(B, H).to(BF16)

    # ------------------------------------------------------------------------------------------- context
    def context(self, feats: torch.Tensor, R: int, first_pos: torch.Tensor):
        """Context K / V of R committed rows at positions first_pos + r. feats [>= R, taps * H]: the target's
        hidden states after the target layers, a row's features contiguous."""
        if not self.use_kernels:
            return self._context_reference(feats, R, first_pos)
        sh = torch.cuda.current_stream().cuda_stream
        H, kvs = self.H, self.nkv * self.hd
        c, cn, kv = self.ctx_c[:R], self.ctx_cn[:R], self.ctx_kv[:R]
        self.fc(feats[:R], c, R)
        hy.call(self.rms, c.data_ptr(), H, self.hidden_norm.data_ptr(), cn.data_ptr(), H, R, H, self.eps, 0.0,
                sh, 1)
        for l, L in enumerate(self.layers):
            L["kv"](cn, kv, R)
            hy.call("frt_hy_df_qk", kv.data_ptr(), 2 * kvs, 0, kvs, L["q_norm"].data_ptr(), L["k_norm"].data_ptr(),
                    None, self.ring_k[l].data_ptr(), self.ring_v[l].data_ptr(), first_pos.data_ptr(),
                    self.ring_pos.data_ptr() if l == 0 else None, R, self.nh, self.nkv, self.hd, self.rings[l],
                    self.inv_freq.data_ptr(), self.eps, sh, 1)

    def _context_reference(self, feats, R, first_pos):
        f = feats[:R]
        c = self._rms(self._lin(self.fc, f, R), self.hidden_norm)
        pos = first_pos + torch.arange(R, device=self.dev, dtype=I64)
        slot = pos % RING
        kvs = self.nkv * self.hd
        for l, L in enumerate(self.layers):
            kv = self._lin(L["kv"], c, R)
            k = self._rms(kv[:, :kvs].view(R, self.nkv, self.hd), L["k_norm"])
            k = self._rope(k, pos)
            v = kv[:, kvs:].view(R, self.nkv, self.hd)
            self.ring_k[l].index_copy_(0, slot, k)
            self.ring_v[l].index_copy_(0, slot, v)
        self.ring_pos.index_copy_(0, slot, pos)

    # ------------------------------------------------------------------------------------------- draft
    def _block_begin(self, B: int, H: int, sh: int):
        """The block's rows (anchor, masks) into x, their first norm into hb, the anchor's position into pos32."""
        self.ids32[:1].copy_(self.anchor)
        self.ids32[1:].fill_(self.mask_id)
        # Ora: only the anchor row comes from the (host) table; the mask rows are the learned mask embedding
        hy.call("frt_hy_embed", self.ids32.data_ptr(), self.embed.data_ptr(), self.x.data_ptr(), H, 1 if self.ora else B,
                H, sh, 1)
        if self.ora:                                   # mask rows: the learned mask embedding
            self.x[1:].copy_(self.mask_embedding.expand(B - 1, H))
        hy.call(self.rms, self.x.data_ptr(), H, self.layers[0]["in_norm"].data_ptr(), self.hb.data_ptr(), H,
                B, H, self.eps, 0.0, sh, 1)
        self.pos32.copy_(self.anchor_pos)

    @torch.no_grad()
    def draft(self):
        """Drafts for the block anchored at (self.anchor, self.anchor_pos) -> self.drafts [B-1]."""
        if not self.use_kernels:
            return self.draft_reference()
        sh = torch.cuda.current_stream().cuda_stream
        B, H, nq, kvs = self.B, self.H, self.nh * self.hd, self.nkv * self.hd
        ntap = self.ktaps * self.G
        if self.block_begin is not None:
            self.block_begin()
        else:
            self._block_begin(B, H, sh)
        ldc = self.coef.shape[1]
        for l, L in enumerate(self.layers):
            L["ac_proj"](self.hb, self.coef, B)
            hy.call("frt_hy_df_conv", self.hb.data_ptr(), H, self.coef.data_ptr(), ldc, 0, L["ac_base"][0].data_ptr(),
                    self.u.data_ptr(), None, None, None, B, H, self.G, self.eps, sh, 1)
            L["qkv"](self.u, self.qkv_b, B)
            full = self.layer_types[l] == "full_attention"
            # Ora: sliding layers see their window and the block causally; full layers the whole kept context and
            # the block bidirectionally. Other exports: every layer windowed, block bidirectional.
            fn = "frt_hy_attn_ring_causal" if (self.ora and not full) else "frt_hy_attn_ring"
            win = self.rings[l] - B if full else (self.window - 1 if self.window else 1 << 30)
            if self.ring_attn is not None and self.ora:
                self.ring_attn(sh, window=win, causal=int(not full), qkv=self.qkv_b.data_ptr(), ldq=self.qkv_b.shape[1],
                               k_off=nq, v_off=nq + kvs, q_norm=L["q_norm"].data_ptr(), k_norm=L["k_norm"].data_ptr(),
                               inv_freq=self.inv_freq.data_ptr(), eps=self.eps, k=self.ring_k[l].data_ptr(),
                               v=self.ring_v[l].data_ptr(), slots=self.rings[l], base=self.pos32.data_ptr(),
                               out=self.att_out.data_ptr(), o_part=self.att_o.data_ptr(), ml_part=self.att_ml.data_ptr(),
                               R=B, heads=self.nh, kv_heads=self.nkv, D=self.hd, chunk=self.att_chunk,
                               max_splits=self.att_splits, scale=self.hd ** -0.5)
            else:
                hy.call("frt_hy_df_qk", self.qkv_b.data_ptr(), self.qkv_b.shape[1], nq, nq + kvs, L["q_norm"].data_ptr(),
                        L["k_norm"].data_ptr(), self.q_out.data_ptr(), self.ring_k[l].data_ptr(),
                        self.ring_v[l].data_ptr(), self.anchor_pos.data_ptr(), None, B, self.nh, self.nkv, self.hd,
                        self.rings[l], self.inv_freq.data_ptr(), self.eps, sh, 1)
                hy.call(fn, self.q_out.data_ptr(), self.ring_k[l].data_ptr(), self.ring_v[l].data_ptr(),
                        self.pos32.data_ptr(), self.att_out.data_ptr(), self.att_o.data_ptr(), self.att_ml.data_ptr(),
                        B, self.nh, self.nkv, self.hd, win, self.rings[l], self.att_chunk, self.att_splits,
                        0 if self.ora else hy.attn_target_splits(self.nkv), self.hd ** -0.5, sh, 1)
            L["o"](self.att_out.view(B, nq), self.o, B)
            hy.call("frt_hy_df_conv", self.o.data_ptr(), H, self.coef.data_ptr(), ldc, ntap, L["ac_base"][1].data_ptr(),
                    None, self.x.data_ptr(), L["post_norm"].data_ptr(), self.hb.data_ptr(), B, H, self.G, self.eps,
                    sh, 1)
            L["mc_proj"](self.hb, self.coef, B)
            hy.call("frt_hy_df_conv", self.hb.data_ptr(), H, self.coef.data_ptr(), ldc, 0, L["mc_base"][0].data_ptr(),
                    self.u.data_ptr(), None, None, None, B, H, self.G, self.eps, sh, 1)
            L["gu"](self.u, self.gu_b, B)
            hy.call("frt_hy_silu_mul", self.gu_b.data_ptr(), 2 * self.inter, self.act.data_ptr(), self.inter, B,
                    self.inter, sh, 1)
            L["down"](self.act, self.m, B)
            nxt = self.layers[l + 1]["in_norm"] if l + 1 < self.L else self.norm
            hy.call("frt_hy_df_conv", self.m.data_ptr(), H, self.coef.data_ptr(), ldc, ntap, L["mc_base"][1].data_ptr(),
                    None, self.x.data_ptr(), nxt.data_ptr(), self.hb.data_ptr(), B, H, self.G, self.eps, sh, 1)
        hn = self.hb[1:]
        self.head_fn(hn, self.logits, B - 1)
        self.sel_proj(hn, self.hid, B - 1)
        args = (self.logits.data_ptr(), B - 1, self.logits.shape[1], self.top_slices, self.top_pv.data_ptr(),
                self.top_pi.data_ptr(), self.hid.data_ptr(), self.pred_cb.data_ptr(), self.succ_cb.data_ptr(),
                self.anchor.data_ptr(), self.drafts.data_ptr(), None, self.hid.shape[1], self.softcap,
                self.vmap.data_ptr() if self.vmap is not None else None,
                self.ids_out.data_ptr() if self.ids_out is not None else None)
        if self.fast_select:
            hy.call(self.select_fn, *args, self.sel_scratch.data_ptr(), sh, 1)
        else:
            hy.call("frt_hy_df_topk", *args, sh, 1)
        return self.drafts

    @torch.no_grad()
    def draft_reference(self):
        """PyTorch form of draft() (validation)."""
        B, H = self.B, self.H
        ids = torch.cat([self.anchor, self.mask_ids])
        x = self.embed[ids]
        if self.emb_scale != 1.0:
            x = (x.float() * self.emb_scale).to(BF16)
        p = self.anchor_pos
        qpos = p + self.brow
        self.pos32.copy_(p)
        bslot = qpos % RING
        nq = self.nh * self.hd
        kvs = self.nkv * self.hd
        for l, L in enumerate(self.layers):
            res = x
            h = self._rms(x, L["in_norm"])
            coef = self._lin(L["ac_proj"], h, B).view(B, 2, self.ktaps, self.G)
            h = self._conv(h, coef[:, 0], L["ac_base"][0])
            qkv = self._lin(L["qkv"], h, B)
            q = self._rope(self._rms(qkv[:, :nq].view(B, self.nh, self.hd), L["q_norm"]), qpos)
            k = self._rope(self._rms(qkv[:, nq:nq + kvs].view(B, self.nkv, self.hd), L["k_norm"]), qpos)
            v = qkv[:, nq + kvs:].view(B, self.nkv, self.hd)
            # the block's keys / values go into the ring at their positions (committed rows overwrite them later)
            self.ring_k[l].index_copy_(0, bslot, k)
            self.ring_v[l].index_copy_(0, bslot, v)
            hy.call("frt_hy_attn_ring", q.contiguous().data_ptr(), self.ring_k[l].data_ptr(), self.ring_v[l].data_ptr(),
                    self.pos32.data_ptr(), self.att_out.data_ptr(), self.att_o.data_ptr(), self.att_ml.data_ptr(),
                    B, self.nh, self.nkv, self.hd, self.window - 1 if self.window else 1 << 30, RING,
                    self.att_chunk, self.att_splits, hy.attn_target_splits(self.nkv), self.hd ** -0.5,
                    torch.cuda.current_stream().cuda_stream, 1)
            a = self.att_out.view(B, nq)
            a = self._lin(L["o"], a.contiguous(), B)
            a = self._conv(a, coef[:, 1], L["ac_base"][1])
            x = res + a
            res = x
            h = self._rms(x, L["post_norm"])
            coef = self._lin(L["mc_proj"], h, B).view(B, 2, self.ktaps, self.G)
            h = self._conv(h, coef[:, 0], L["mc_base"][0])
            gu = self._lin(L["gu"], h, B)
            m = self._lin(L["down"], (F.silu(gu[:, : self.inter]) * gu[:, self.inter:]).contiguous(), B)
            m = self._conv(m, coef[:, 1], L["mc_base"][1])
            x = res + m
        hn = self._rms(x, self.norm)[1:].contiguous()          # mask rows
        self.head_fn(hn, self.logits, B - 1)
        lg = self.logits
        if self.softcap > 0:
            lg = torch.tanh(lg / self.softcap) * self.softcap
        vals, cand = torch.topk(lg, self.topk, dim=-1)           # [B-1, k]
        if self.vmap is not None:
            cand = self.vmap[cand].long()
        hid = self._lin(self.sel_proj, hn, B - 1)                # [B-1, rank]
        succ = self.succ_cb[cand]                               # [B-1, k, rank]
        pred_ids = torch.cat([self.anchor.expand(1, self.topk), cand[:-1]], 0)
        pred = self.pred_cb[pred_ids]                           # [B-1, k(prev), rank]
        scores = vals[:, None, :] + torch.einsum("lpr,lcr->lpc", (pred * hid[:, None, :]).float(), succ.float())
        prev = torch.zeros(1, dtype=I64, device=self.dev)
        out = []
        for s in range(B - 1):
            row = scores[s].index_select(0, prev)[0]            # [k]
            idx = torch.argmax(row).view(1)
            out.append(cand[s].index_select(0, idx))
            prev = idx
        self.drafts.copy_(torch.cat(out))
        return self.drafts
