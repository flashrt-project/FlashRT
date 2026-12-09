"""FlashRT — OpenWAM-alpha joint DiT denoise step (H100 / SM90, BF16).

One module-level pointer function per denoise step, CUDA-graph safe
(no torch ops, no allocation, no sync inside). The frontend captures one
graph per step (the sigma schedule is deterministic, so every per-step
constant — time modulation, Euler dt, inactive-noise sigma — is baked at
capture time) and replays the 10 graphs per ``infer()``.

Architecture (adapted from OpenWAM, Apache-2.0:
``openwam/model/video_backbone/wan/models/dit.py``,
``openwam/model/action_backbone/separate_action_dit.py``,
``openwam/model/architectures/dual_system/mot_driver.py``):

* video stream: 1080 tokens x 3072 (Wan2.2-TI2V-5B, 30 layers, 24h x 128)
* action stream: 32 tokens x 1024, attention projected to 3072
* per layer: adaLN self-attn (2 unmasked FA2 calls, see
  ``attn_backend_openwam``) + gated residual, cross-attn into the cached
  (text + proprio) context + plain residual, adaLN FFN + gated residual.
* video latent stays in TOKEN layout (1080, 192) for the whole loop:
  patchify is a GEMM, Euler is elementwise, first-frame clamp is a
  120-row copy. Feature order (ph, pw, c) matches upstream
  ``unpatchify`` (``b (f h w) (x y z c)``); the spec permutes the Conv3d
  patch weight to the same order so the patchify GEMM consumes the
  tokens directly.

Per-step constants (computed eagerly by the frontend with torch BF16 ops
on the spec-loaded weights, matching upstream op order):

* ``mod_v[step]``: (2, 6, 3072) per-layer-added modulation chunks —
  row 0 = first-frame (t=0), row 1 = sampled t. Only 2 distinct token
  timesteps exist per step (TI2V per-token conditioning), so every adaLN
  / gate runs as two broadcast calls on rows [0:120] and [120:1080].
* ``mod_a[step]``: (6, 1024) action modulation (per-sample broadcast).
* ``head_ss[step]``: (2, 2, 3072) head shift/scale rows (head.modulation
  + time embedding e, NOT the projected t_mod).

Action inactive dims (unified dims 10..79 for LIBERO) ride the analytic
noise path: the decoder GEMM only emits the 10 active dims, and the
inactive block is rewritten to ``noise * sigma_next`` each step
(``euler_step`` from a zero buffer). Upstream computes then discards the
inactive velocity — mathematically identical.
"""

from __future__ import annotations

VD = 3072          # video hidden dim
AD = 1024          # action hidden dim
VFF = 14336        # video ffn dim
AFF = 4096         # action ffn dim
NH = 24            # attention heads (both streams)
HD = 128           # head dim
VT = 1080          # video tokens
FF = 120           # first-frame video tokens
AT = 32            # action tokens
ACT_RAW = 10       # active unified action dims (LIBERO)
ACT_UNIFIED = 80
EPS = 1e-6

_VROW = VD * 2     # bytes per video row
_AROW = AD * 2


def openwam_context_forward(
    fvk, gemm, bufs, w, attn, *, ctx_len: int, stream: int = 0,
) -> None:
    """Compute per-layer cross-attention K/V from the compact context.

    Runs ONCE per infer() (eager): the context is constant across all
    denoise steps, so K/V are cached in the backend's per-layer slabs.
    ``bufs`` supplies ``vctx`` (ctx_len, 3072) and ``actx``
    (ctx_len, 1024) — the two text-embedding MLP outputs.
    """
    rb = attn.row_bytes
    for li in range(attn.num_layers):
        pv = attn.get_slot_ptrs("wan_cross", li)
        pa = attn.get_slot_ptrs("act_cross", li)
        gemm.bf16_nt_bias(bufs["vctx"], w["v_ca_k_w"][li], pv["K"],
                          w["v_ca_k_b"][li], ctx_len, VD, VD, stream)
        fvk.rms_norm(pv["K"], w["v_ca_nk"][li], pv["K"], ctx_len, VD, EPS, stream)
        gemm.bf16_nt_bias(bufs["vctx"], w["v_ca_v_w"][li], pv["V"],
                          w["v_ca_v_b"][li], ctx_len, VD, VD, stream)
        gemm.bf16_nt_bias(bufs["actx"], w["a_ca_k_w"][li], pa["K"],
                          w["a_ca_k_b"][li], ctx_len, VD, AD, stream)
        fvk.rms_norm(pa["K"], w["a_ca_nk"][li], pa["K"], ctx_len, VD, EPS, stream)
        gemm.bf16_nt_bias(bufs["actx"], w["a_ca_v_w"][li], pa["V"],
                          w["a_ca_v_b"][li], ctx_len, VD, AD, stream)


def openwam_step_forward(
    fvk, gemm, bufs, w, attn, *,
    dt: float, sigma_next: float, ctx_len: int, stream: int = 0,
) -> None:
    """One joint denoise step: 30 MoT layers + heads + Euler updates.

    Args:
        dt: ``sigma_next - sigma`` for this step (both streams, sync mode).
        sigma_next: next sigma — scales the analytic inactive-action noise.
        ctx_len: compact cross-attention context length (text prefix + 1
            proprio token), baked into the captured graph.
        bufs: int-pointer dict of activation buffers AND this step's
            constant pointers (``mod_v`` (2,6,3072) per layer added
            modulation, ``mod_a`` (6,1024), ``head_ss`` (2,2,3072)).
        w: int-pointer dict of spec-loaded weights (per-layer lists).
    """
    sq = attn.get_slot_ptrs("owam_ff", 0)
    q_ptr, k_ptr, v_ptr, o_ptr = sq["Q"], sq["K"], sq["V"], sq["O"]
    a_off = VT * _VROW                     # action rows in the unified slab
    ff_off = FF * _VROW

    vx = bufs["vid_x"]                     # (1080, 3072) residual
    vt = bufs["vid_tmp"]                   # (1080, 3072) norm scratch
    vf = bufs["vid_ff"]                    # (1080, 14336)
    vp = bufs["vid_proj"]                  # (1080, 3072) o-proj scratch
    ax = bufs["act_x"]                     # (32, 1024) residual
    at = bufs["act_tmp"]
    af = bufs["act_ff"]                    # (32, 4096)
    ap = bufs["act_proj"]                  # (32, 1024)

    # ── entry: assemble action latents + encode both streams ──
    fvk.concat2_bf16(bufs["act_a"], bufs["act_i"], bufs["act_in"],
                     AT, ACT_RAW, ACT_UNIFIED - ACT_RAW, stream)
    gemm.bf16_nt_bias(bufs["act_in"], w["act_enc_w"], ax, w["act_enc_b"],
                      AT, AD, ACT_UNIFIED, stream)
    gemm.bf16_nt_bias(bufs["vid_lat"], w["patch_w"], vx, w["patch_b"],
                      VT, VD, 192, stream)

    for li in range(attn.num_layers):
        # per-step modulation: row 0 = first frame (t=0), row 1 = t
        mv = bufs["mod_v"][li]             # ptr to (2, 6, 3072)
        ma = bufs["mod_a"][li]             # ptr to (6, 1024)
        # chunk order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
        c0, c1 = mv, mv + 6 * _VROW        # row 0 / row 1 bases

        # ── video adaLN-1 (two broadcast ranges) ──
        fvk.ada_layer_norm_bf16(vx, c0 + _VROW, c0, vt, FF, VD, EPS, stream)
        fvk.ada_layer_norm_bf16(vx + ff_off, c1 + _VROW, c1, vt + ff_off,
                                VT - FF, VD, EPS, stream)
        # ── video q/k/v into unified slab rows 0:1080 ──
        gemm.bf16_nt_bias(vt, w["v_sa_q_w"][li], q_ptr, w["v_sa_q_b"][li],
                          VT, VD, VD, stream)
        gemm.bf16_nt_bias(vt, w["v_sa_k_w"][li], k_ptr, w["v_sa_k_b"][li],
                          VT, VD, VD, stream)
        gemm.bf16_nt_bias(vt, w["v_sa_v_w"][li], v_ptr, w["v_sa_v_b"][li],
                          VT, VD, VD, stream)
        fvk.rms_norm(q_ptr, w["v_sa_nq"][li], q_ptr, VT, VD, EPS, stream)
        fvk.rms_norm(k_ptr, w["v_sa_nk"][li], k_ptr, VT, VD, EPS, stream)
        fvk.rope_apply_bf16_to_bf16(q_ptr, bufs["rope_re"], bufs["rope_im"],
                                    q_ptr, 1, VT, NH, HD, VT, stream)
        fvk.rope_apply_bf16_to_bf16(k_ptr, bufs["rope_re"], bufs["rope_im"],
                                    k_ptr, 1, VT, NH, HD, VT, stream)

        # ── action adaLN-1 + q/k/v into slab rows 1080:1112 ──
        fvk.ada_layer_norm_bf16(ax, ma + _AROW, ma, at, AT, AD, EPS, stream)
        gemm.bf16_nt_bias(at, w["a_sa_q_w"][li], q_ptr + a_off,
                          w["a_sa_q_b"][li], AT, VD, AD, stream)
        gemm.bf16_nt_bias(at, w["a_sa_k_w"][li], k_ptr + a_off,
                          w["a_sa_k_b"][li], AT, VD, AD, stream)
        gemm.bf16_nt_bias(at, w["a_sa_v_w"][li], v_ptr + a_off,
                          w["a_sa_v_b"][li], AT, VD, AD, stream)
        fvk.rms_norm(q_ptr + a_off, w["a_sa_nq"][li], q_ptr + a_off,
                     AT, VD, EPS, stream)
        fvk.rms_norm(k_ptr + a_off, w["a_sa_nk"][li], k_ptr + a_off,
                     AT, VD, EPS, stream)
        fvk.rope_apply_bf16_to_bf16(q_ptr + a_off, bufs["arope_re"],
                                    bufs["arope_im"], q_ptr + a_off,
                                    1, AT, NH, HD, AT, stream)
        fvk.rope_apply_bf16_to_bf16(k_ptr + a_off, bufs["arope_re"],
                                    bufs["arope_im"], k_ptr + a_off,
                                    1, AT, NH, HD, AT, stream)

        # ── joint self-attention: 2 unmasked FA2 calls ──
        attn.run("owam_ff", li, FF, stream=stream)
        attn.run("owam_joint", li, VT - FF + AT, kv_seq=VT + AT, stream=stream)

        # ── video o-proj + gated residual (gate(x, g, r) = x + g*r) ──
        gemm.bf16_nt_bias(o_ptr, w["v_sa_o_w"][li], vp, w["v_sa_o_b"][li],
                          VT, VD, VD, stream)
        fvk.gate_mul_residual_out_bf16_g1d(vx, vp, c0 + 2 * _VROW, vx,
                                           FF, VD, stream)
        fvk.gate_mul_residual_out_bf16_g1d(vx + ff_off, vp + ff_off,
                                           c1 + 2 * _VROW, vx + ff_off,
                                           VT - FF, VD, stream)
        # ── action o-proj + gated residual ──
        gemm.bf16_nt_bias(o_ptr + a_off, w["a_sa_o_w"][li], ap,
                          w["a_sa_o_b"][li], AT, AD, VD, stream)
        fvk.gate_mul_residual_out_bf16_g1d(ax, ap, ma + 2 * _AROW, ax,
                                           AT, AD, stream)

        # ── video cross-attn (K/V cached per infer) + plain residual ──
        pc = attn.get_slot_ptrs("wan_cross", li)
        fvk.layer_norm(vx, w["v_n3_w"][li], w["v_n3_b"][li], vt,
                       VT, VD, EPS, stream)
        gemm.bf16_nt_bias(vt, w["v_ca_q_w"][li], pc["Q"], w["v_ca_q_b"][li],
                          VT, VD, VD, stream)
        fvk.rms_norm(pc["Q"], w["v_ca_nq"][li], pc["Q"], VT, VD, EPS, stream)
        attn.run("wan_cross", li, VT, kv_seq=ctx_len, stream=stream)
        gemm.bf16_nt_bias(pc["O"], w["v_ca_o_w"][li], vp, w["v_ca_o_b"][li],
                          VT, VD, VD, stream)
        fvk.residual_add(vx, vp, VT * VD, stream)
        # ── action cross-attn + plain residual ──
        pa = attn.get_slot_ptrs("act_cross", li)
        fvk.layer_norm(ax, w["a_n3_w"][li], w["a_n3_b"][li], at,
                       AT, AD, EPS, stream)
        gemm.bf16_nt_bias(at, w["a_ca_q_w"][li], pa["Q"], w["a_ca_q_b"][li],
                          AT, VD, AD, stream)
        fvk.rms_norm(pa["Q"], w["a_ca_nq"][li], pa["Q"], AT, VD, EPS, stream)
        attn.run("act_cross", li, AT, kv_seq=ctx_len, stream=stream)
        gemm.bf16_nt_bias(pa["O"], w["a_ca_o_w"][li], ap, w["a_ca_o_b"][li],
                          AT, AD, VD, stream)
        fvk.residual_add(ax, ap, AT * AD, stream)

        # ── video adaLN-2 + FFN + gated residual ──
        fvk.ada_layer_norm_bf16(vx, c0 + 4 * _VROW, c0 + 3 * _VROW, vt,
                                FF, VD, EPS, stream)
        fvk.ada_layer_norm_bf16(vx + ff_off, c1 + 4 * _VROW, c1 + 3 * _VROW,
                                vt + ff_off, VT - FF, VD, EPS, stream)
        gemm.bf16_nt_bias(vt, w["v_ffn1_w"][li], vf, w["v_ffn1_b"][li],
                          VT, VFF, VD, stream)
        fvk.gelu_inplace(vf, VT * VFF, stream)
        gemm.bf16_nt_bias(vf, w["v_ffn2_w"][li], vp, w["v_ffn2_b"][li],
                          VT, VD, VFF, stream)
        fvk.gate_mul_residual_out_bf16_g1d(vx, vp, c0 + 5 * _VROW, vx,
                                           FF, VD, stream)
        fvk.gate_mul_residual_out_bf16_g1d(vx + ff_off, vp + ff_off,
                                           c1 + 5 * _VROW, vx + ff_off,
                                           VT - FF, VD, stream)
        # ── action adaLN-2 + FFN + gated residual ──
        fvk.ada_layer_norm_bf16(ax, ma + 4 * _AROW, ma + 3 * _AROW, at,
                                AT, AD, EPS, stream)
        gemm.bf16_nt_bias(at, w["a_ffn1_w"][li], af, w["a_ffn1_b"][li],
                          AT, AFF, AD, stream)
        fvk.gelu_inplace(af, AT * AFF, stream)
        gemm.bf16_nt_bias(af, w["a_ffn2_w"][li], ap, w["a_ffn2_b"][li],
                          AT, AD, AFF, stream)
        fvk.gate_mul_residual_out_bf16_g1d(ax, ap, ma + 5 * _AROW, ax,
                                           AT, AD, stream)

    # ── video head: adaLN (modulation + e) + Linear(3072, 192) ──
    hs = bufs["head_ss"]                   # (2, 2, 3072): [row][shift|scale]
    fvk.ada_layer_norm_bf16(vx, hs + _VROW, hs, vt, FF, VD, EPS, stream)
    fvk.ada_layer_norm_bf16(vx + ff_off, hs + 3 * _VROW, hs + 2 * _VROW,
                            vt + ff_off, VT - FF, VD, EPS, stream)
    gemm.bf16_nt_bias(vt, w["head_w"], bufs["vel_v"], w["head_b"],
                      VT, 192, VD, stream)
    # ── video Euler + first-frame clamp (token rows 0:120) ──
    fvk.euler_step_bf16_out(bufs["vid_lat"], bufs["vel_v"], bufs["vid_lat"],
                            dt, VT * 192, stream)
    fvk.gpu_copy(bufs["vid_lat"], bufs["cond_tok"], FF * 192 * 2, stream)

    # ── action decode (active dims only) + Euler ──
    gemm.bf16_nt_bias(ax, w["act_dec_w"], bufs["vel_a"], w["act_dec_b"],
                      AT, ACT_RAW, AD, stream)
    fvk.euler_step_bf16_out(bufs["act_a"], bufs["vel_a"], bufs["act_a"],
                            dt, AT * ACT_RAW, stream)
    # inactive dims: analytic noise * sigma_next (zeros + noise*sigma)
    fvk.euler_step_bf16_out(bufs["zeros_i"], bufs["act_noise_i"],
                            bufs["act_i"], sigma_next,
                            AT * (ACT_UNIFIED - ACT_RAW), stream)


__all__ = ["openwam_step_forward", "openwam_context_forward",
           "VD", "AD", "VFF", "AFF", "NH", "HD", "VT", "FF", "AT",
           "ACT_RAW", "ACT_UNIFIED", "EPS"]