"""FlashRT — RDT2-FM flow-expert denoise step (H100 / SM90, BF16).

One module-level pointer function per denoise step, CUDA-graph safe
(no torch ops, no allocation, no sync inside). The frontend captures one
graph per step (the 5-step Euler schedule is deterministic, so the
per-step timestep embedding is baked at capture time) and replays the
5 graphs per ``infer()``.

Architecture (adapted from RDT2, Apache-2.0, thu-ml/RDT2:
``models/rdt/model.py``, ``models/rdt/blocks.py``,
``models/rdt/attention.py``, ``models/rdt_runner.py``):

* 14 RDT blocks, hidden 1024, SwiGLU ffn 2816, 8 Q / 4 KV heads x 128.
* sequence: 24 action tokens + 4 learnable register tokens = 28 rows.
* per layer: adaLN self-attention + gated residual, cross-attention
  into the Qwen2.5-VL per-layer K/V cache + gated residual, adaLN
  SwiGLU FFN + gated residual. No RoPE in the expert (positions come
  from the learned ``x_pos_emb``; the VLM adds its own to the cache).
* adaLN condition: ``SiLU(cat(t_emb, state_c))`` — one shared 2048-wide
  vector per step, broadcast over all 28 rows. The frontend stages it
  as 28 identical rows (``t28`` constant per step, ``state28`` rewritten
  per infer), so each site's style GEMM emits (28, 3072) rows directly
  consumable by ``ada_rms_norm_style`` (``[scale | shift | gate]`` per
  row; the spec reorders the upstream ``[shift, scale, gate]`` chunks).
* cross-attention reads the VLM K/V cache staged into the backend's
  per-layer slabs (expert layer i <-> VLM layer i, ``selected_layers``
  [0..13]); the expert's own ``cross_attn.wkv`` / ``norm_k`` /
  ``cond_norm`` are never used on this path.
* bias-free expert linears run through ``bf16_nt_bias`` with a shared
  zero-bias buffer: adding 0.0 in the fp32 epilogue is exact identity,
  and the entry keeps fp32 split-K accumulation.
* the SwiGLU gate uses the ungated ``silu_mul_hf_bf16`` entry
  (``bf16(bf16(silu(g)) * u)``, the upstream torch double-round);
  ``molmo_silu_mul_bf16`` is gated behind the MolmoAct2 build flag.

Per-step constants (computed eagerly by the frontend with torch BF16
ops on the spec-loaded weights, matching upstream op order):

* ``t28[step]``: (28, 1024) — the timestep embedder output for the
  step's bf16-accumulated t, expanded over the 28 rows.
* ``dt``: 1/5 as a python float (upstream multiplies the velocity by
  the same scalar).

Numerics deltas vs upstream (quantified in ``docs/rdt2_sm90.md``):
fused styled-RMSNorm / gate-residual / Euler single-rounding vs upstream
bf16 intermediate roundings, FA2 vs SDPA accumulation order, cuBLASLt
vs torch GEMM algorithm choice.
"""

from __future__ import annotations

D = 1024           # expert hidden dim
FF = 2816          # SwiGLU ffn dim (ceil(int(2*4096/3)/256)*256)
NH = 8             # query heads
NKV = 4            # kv heads (GQA 2:1)
HD = 128           # head dim
NUM_LAYERS = 14
H = 24             # action chunk tokens
R = 4              # register tokens
T = H + R          # 28 sequence rows
ACT = 20           # action / state dim
FINAL_FF = 4096    # FinalLayer timm Mlp hidden dim
EPS = 1e-5

_ROW = D * 2       # bytes per 1024-wide row


def rdt2_step_forward(
    fvk, gemm, bufs, w, attn, *,
    dt: float, ctx_len: int, stream: int = 0,
) -> None:
    """One flow-matching Euler step: 14 RDT blocks + head + Euler update.

    Args:
        dt: Euler step size (1/5), baked into the captured graph.
        ctx_len: VLM K/V cache length, baked into the captured graph.
        bufs: int-pointer dict of activation buffers AND this step's
            ``t28`` (28, 1024) timestep-embedding constant pointer.
        w: int-pointer dict of spec-loaded weights (per-layer lists).
    """
    zb = bufs["zero_bias"]
    x = bufs["x"]                       # (28, 1024) residual
    tmp = bufs["tmp"]                   # (28, 1024) norm scratch
    proj = bufs["proj"]                 # (28, 1024) o-proj scratch
    c28 = bufs["c28"]                   # (28, 2048) SiLU(cat(t, state))
    sty_a, sty_c, sty_m = bufs["sty_a"], bufs["sty_c"], bufs["sty_m"]

    # ── entry: act_adaptor (mlp3x_silu) + registers + pos emb ──
    gemm.bf16_nt_bias(bufs["act"], w["a0_w"], bufs["act_tmp"], w["a0_b"],
                      H, D, ACT, stream)
    fvk.silu_bf16(bufs["act_tmp"], H * D, stream)
    gemm.bf16_nt_bias(bufs["act_tmp"], w["a2_w"], bufs["act_proj"], w["a2_b"],
                      H, D, D, stream)
    fvk.silu_bf16(bufs["act_proj"], H * D, stream)
    gemm.bf16_nt_bias(bufs["act_proj"], w["a4_w"], x, w["a4_b"],
                      H, D, D, stream)
    fvk.gpu_copy(x + H * _ROW, w["reg"], R * _ROW, stream)
    fvk.residual_add(x, w["xpos"], T * D, stream)
    # adaLN condition: SiLU(cat(t_emb, state_c)), broadcast over 28 rows.
    fvk.concat2_bf16(bufs["t28"], bufs["state28"], c28, T, D, D, stream)
    fvk.silu_bf16(c28, T * 2 * D, stream)

    for li in range(attn.num_layers):
        ps = attn.get_slot_ptrs("rdt_self", li)
        pc = attn.get_slot_ptrs("rdt_cross", li)
        aw, ab = w["ada_w"][li], w["ada_b"][li]

        # ── three per-site style GEMMs on reordered weight slices ──
        gemm.bf16_nt_bias(c28, aw, sty_a, ab, T, 3 * D, 2 * D, stream)
        gemm.bf16_nt_bias(c28, aw + 3 * D * 2 * D * 2, sty_c,
                          ab + 3 * D * 2, T, 3 * D, 2 * D, stream)
        gemm.bf16_nt_bias(c28, aw + 6 * D * 2 * D * 2, sty_m,
                          ab + 6 * D * 2, T, 3 * D, 2 * D, stream)

        # ── adaLN self-attention (per-head QK RMSNorm, no RoPE) ──
        fvk.ada_rms_norm_style(x, w["n1_w"][li], sty_a, tmp, bufs["gate"],
                               T, D, EPS, stream)
        gemm.bf16_nt_bias(tmp, w["sa_q_w"][li], ps["Q"], zb, T, D, D, stream)
        gemm.bf16_nt_bias(tmp, w["sa_k_w"][li], ps["K"], zb,
                          T, NKV * HD, D, stream)
        gemm.bf16_nt_bias(tmp, w["sa_v_w"][li], ps["V"], zb,
                          T, NKV * HD, D, stream)
        fvk.rms_norm(ps["Q"], w["sa_nq"][li], ps["Q"], T * NH, HD, EPS, stream)
        fvk.rms_norm(ps["K"], w["sa_nk"][li], ps["K"], T * NKV, HD, EPS, stream)
        attn.run("rdt_self", li, T, stream=stream)
        gemm.bf16_nt_bias(ps["O"], w["sa_o_w"][li], proj, zb, T, D, D, stream)
        fvk.gate_mul_residual_out_bf16_g1d(x, proj, sty_a + 2 * _ROW, x,
                                           T, D, stream)

        # ── cross-attention into the staged VLM K/V cache ──
        fvk.ada_rms_norm_style(x, w["n2_w"][li], sty_c, tmp, bufs["gate"],
                               T, D, EPS, stream)
        gemm.bf16_nt_bias(tmp, w["ca_q_w"][li], pc["Q"], zb, T, D, D, stream)
        fvk.rms_norm(pc["Q"], w["ca_nq"][li], pc["Q"], T * NH, HD, EPS, stream)
        attn.run("rdt_cross", li, T, kv_seq=ctx_len, stream=stream)
        gemm.bf16_nt_bias(pc["O"], w["ca_o_w"][li], proj, zb, T, D, D, stream)
        fvk.gate_mul_residual_out_bf16_g1d(x, proj, sty_c + 2 * _ROW, x,
                                           T, D, stream)

        # ── adaLN SwiGLU FFN: w2(silu(w1(x)) * w3(x)) ──
        fvk.ada_rms_norm_style(x, w["n3_w"][li], sty_m, tmp, bufs["gate"],
                               T, D, EPS, stream)
        gemm.bf16_nt_bias(tmp, w["ff1_w"][li], bufs["ff1"], zb, T, FF, D, stream)
        gemm.bf16_nt_bias(tmp, w["ff3_w"][li], bufs["ff3"], zb, T, FF, D, stream)
        fvk.silu_mul_hf_bf16(bufs["ff1"], bufs["ff3"], bufs["ff1"],
                             T * FF, False, stream)
        gemm.bf16_nt_bias(bufs["ff1"], w["ff2_w"][li], proj, zb, T, D, FF, stream)
        fvk.gate_mul_residual_out_bf16_g1d(x, proj, sty_m + 2 * _ROW, x,
                                           T, D, stream)

    # ── FinalLayer: styled RMSNorm + Mlp(1024, 4096, 20) ──
    gemm.bf16_nt_bias(c28, w["fada_w"], bufs["sty_f"], w["fada_b"],
                      T, 3 * D, 2 * D, stream)
    fvk.ada_rms_norm_style(x, w["fn_w"], bufs["sty_f"], tmp, bufs["gate"],
                           T, D, EPS, stream)
    gemm.bf16_nt_bias(tmp, w["f1_w"], bufs["ffin"], w["f1_b"],
                      T, FINAL_FF, D, stream)
    fvk.silu_bf16(bufs["ffin"], T * FINAL_FF, stream)
    gemm.bf16_nt_bias(bufs["ffin"], w["f2_w"], bufs["vel"], w["f2_b"],
                      T, ACT, FINAL_FF, stream)
    # Euler on the 24 action rows (registers ride along, then discarded).
    fvk.euler_step_bf16_out(bufs["act"], bufs["vel"], bufs["act"],
                            dt, H * ACT, stream)


__all__ = ["rdt2_step_forward", "D", "FF", "NH", "NKV", "HD", "NUM_LAYERS",
           "H", "R", "T", "ACT", "FINAL_FF", "EPS"]