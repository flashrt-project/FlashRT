"""FlashRT — DreamZero causal Wan DiT forward (H100 / SM90, BF16).

One module-level pointer function per forward, CUDA-graph safe (no torch
ops, no allocation, no sync inside). The frontend captures one graph per
(AR cache position x CFG branch) — 8 graphs — and replays them inside the
16-step UniPC loop; prefills run eagerly through the same function.

Architecture (adapted from DreamZero, Apache-2.0:
``groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py``):

* 40 causal Wan blocks, dim 5120, ffn 13824, 40 heads x 128.
* KV-cache inference runs ONE unmasked self-attention per layer over
  [cached observation video K/V, new video K/V, action+state register
  K/V] (see ``attn_backend_dreamzero``). Only video K/V are cached; the
  register K/V ride the slab tail and are overwritten by the next
  prefill. Denoised video never enters the cache.
* per layer: adaLN self-attn + gated residual, I2V cross-attn (text 512
  + CLIP 257, two unmasked FA2 calls SUMMED before o) + plain residual,
  adaLN FFN + gated residual.
* video latent stays in TOKEN layout (1760, 64) for the whole loop:
  patchify is a GEMM over the 36-channel [x; y] concat (144 features in
  ``(ph, pw, c)`` order, matching upstream ``unpatchify``). The UniPC
  scheduler runs eagerly between replays (upstream scheduler object);
  its math is elementwise, so the token layout is carried through it.

Per-forward constants (computed eagerly by the frontend with torch BF16
ops on the spec-loaded weights, matching upstream op order):

* ``mod[l]``: (3, 6, 5120) per-layer-added modulation chunks — row 0 =
  video timestep, row 1 = action timestep, row 2 = state timestep (=
  action). Only 3 distinct token timesteps exist per step, so every
  adaLN / gate runs as three broadcast ranges (video / action / state).
  Prefill (t=0, no register) uses row 0 for the whole sequence.
* ``head_ss``: (2, 5120) head shift/scale (head.modulation + time
  embedding e, NOT the projected t_mod).
* ``rope_re/im``: (1809, 64) fp32 tables — video 3D freqs at the current
  start frame, then the action/state 1D register freqs for this chunk.

The action/state register encoders and the action decoder's ReLU MLP
run eagerly (register) / in-pointer (decoder) respectively; CFG combine
and the UniPC step are eager torch between graph replays.
"""

from __future__ import annotations

DIM = 5120         # hidden dim
FF = 13824         # ffn dim
NL = 40            # layers
NH = 40            # attention heads
HD = 128           # head dim
FT = 880           # tokens per latent frame (22 x 40)
NF = 2             # new latent frames per chunk
VT = NF * FT       # 1760 new video tokens
ACT = 48           # action register tokens
ST = 1             # state register tokens
REG = ACT + ST     # 49
QT = VT + REG      # 1809 max query rows
PATCH_FLAT = 144   # 36ch x (1,2,2) patch features
TXT = 512          # text context rows
IMG = 257          # CLIP context rows
EPS = 1e-6

_ROW = DIM * 2     # bytes per hidden row
_FFROW = FF * 2


def dreamzero_context_forward(
    fvk, gemm, bufs, w, attn, *, branch: int, stream: int = 0,
) -> None:
    """Compute per-layer cross-attention K/V for one CFG branch.

    Runs ONCE per call (eager): the context (text embedding + CLIP
    embedding) is constant across all prefills and denoise steps, so
    K/V are cached in the backend's per-layer per-branch slabs.
    ``bufs`` supplies ``ctx_txt`` (512, 5120) and ``ctx_img``
    (257, 5120) — the text-embedding / img_emb MLP outputs.
    """
    for li in range(attn.num_layers):
        pt = attn.get_slot_ptrs("dz_cross_txt", li, branch=branch)
        pi = attn.get_slot_ptrs("dz_cross_img", li, branch=branch)
        gemm.bf16_nt_bias(bufs["ctx_txt"], w["ca_k_w"][li], pt["K"],
                          w["ca_k_b"][li], TXT, DIM, DIM, stream)
        fvk.rms_norm(pt["K"], w["ca_nk"][li], pt["K"], TXT, DIM, EPS, stream)
        gemm.bf16_nt_bias(bufs["ctx_txt"], w["ca_v_w"][li], pt["V"],
                          w["ca_v_b"][li], TXT, DIM, DIM, stream)
        gemm.bf16_nt_bias(bufs["ctx_img"], w["ca_k_img_w"][li], pi["K"],
                          w["ca_k_img_b"][li], IMG, DIM, DIM, stream)
        fvk.rms_norm(pi["K"], w["ca_nk_img"][li], pi["K"], IMG, DIM, EPS, stream)
        gemm.bf16_nt_bias(bufs["ctx_img"], w["ca_v_img_w"][li], pi["V"],
                          w["ca_v_img_b"][li], IMG, DIM, DIM, stream)


def dreamzero_step_forward(
    fvk, gemm, bufs, w, attn, *,
    vid_rows: int, cache_rows: int, reg_rows: int, branch: int,
    stream: int = 0,
) -> None:
    """One causal Wan forward: 40 blocks + head (+ action decoder).

    Args:
        vid_rows: new video token rows (880 first prefill, else 1760).
        cache_rows: cached observation video rows already in the slab
            (0/880/2640/4400/6160); new K/V are written at this offset.
        reg_rows: 49 for denoise (action+state register), 0 for prefill.
        branch: CFG branch (0 = cond, 1 = uncond) — selects K/V slabs.
        bufs: int-pointer dict of activation buffers AND this forward's
            constant pointers (``mod`` (3,6,5120) per layer, ``head_ss``
            (2,5120), ``rope_re/im`` (1809,64), ``vel_v``/``vel_a``
            per-branch output pointer lists).
        w: int-pointer dict of spec-loaded weights (per-layer lists).
    """
    q_rows = vid_rows + reg_rows
    kv_seq = cache_rows + q_rows
    kv_off = cache_rows * _ROW
    act_off = vid_rows * _ROW
    st_off = (vid_rows + ACT) * _ROW

    # Self-attn Q/O slabs are SHARED across layers (attention is sequential
    # within the layer loop); only K/V are per-layer cache slabs, so their
    # pointers must be recomputed for each li below.
    ps = attn.get_slot_ptrs("dz_self", 0, branch=branch)
    q_ptr, o_ptr = ps["Q"], ps["O"]

    x = bufs["x"]                    # (1809, 5120) residual
    tmp = bufs["tmp"]                # (1809, 5120) norm scratch
    ff = bufs["ff"]                  # (1809, 13824)
    proj = bufs["proj"]              # (1809, 5120) o-proj scratch

    # ── entry: [x; y] channel concat + patchify GEMM into video rows ──
    fvk.concat2_bf16(bufs["x_tok"], bufs["y_tok"], bufs["vid_in"],
                     vid_rows, 64, 80, stream)
    gemm.bf16_nt_bias(bufs["vid_in"], w["patch_w"], x, w["patch_b"],
                      vid_rows, DIM, PATCH_FLAT, stream)

    for li in range(attn.num_layers):
        psl = attn.get_slot_ptrs("dz_self", li, branch=branch)
        k_ptr = psl["K"] + kv_off
        v_ptr = psl["V"] + kv_off
        m = bufs["mod"][li]          # (3, 6, 5120): video/action/state rows
        r0, r1, r2 = m, m + 6 * _ROW, m + 12 * _ROW
        # chunk order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

        # ── adaLN-1 (video / action / state broadcast ranges) ──
        fvk.ada_layer_norm_bf16(x, r0 + _ROW, r0, tmp, vid_rows, DIM, EPS, stream)
        if reg_rows:
            fvk.ada_layer_norm_bf16(x + act_off, r1 + _ROW, r1, tmp + act_off,
                                    ACT, DIM, EPS, stream)
            fvk.ada_layer_norm_bf16(x + st_off, r2 + _ROW, r2, tmp + st_off,
                                    ST, DIM, EPS, stream)
        # ── q/k/v: Q into shared slab, K/V into cache slab at the tail ──
        gemm.bf16_nt_bias(tmp, w["sa_q_w"][li], q_ptr, w["sa_q_b"][li],
                          q_rows, DIM, DIM, stream)
        gemm.bf16_nt_bias(tmp, w["sa_k_w"][li], k_ptr, w["sa_k_b"][li],
                          q_rows, DIM, DIM, stream)
        gemm.bf16_nt_bias(tmp, w["sa_v_w"][li], v_ptr, w["sa_v_b"][li],
                          q_rows, DIM, DIM, stream)
        fvk.rms_norm(q_ptr, w["sa_nq"][li], q_ptr, q_rows, DIM, EPS, stream)
        fvk.rms_norm(k_ptr, w["sa_nk"][li], k_ptr, q_rows, DIM, EPS, stream)
        fvk.rope_apply_bf16_to_bf16(q_ptr, bufs["rope_re"], bufs["rope_im"],
                                    q_ptr, 1, q_rows, NH, HD, q_rows, stream)
        fvk.rope_apply_bf16_to_bf16(k_ptr, bufs["rope_re"], bufs["rope_im"],
                                    k_ptr, 1, q_rows, NH, HD, q_rows, stream)

        # ── ONE unmasked self-attention over [cache, new video, register] ──
        attn.run("dz_self", li, q_rows, kv_seq=kv_seq, branch=branch,
                 stream=stream)

        # ── o-proj + gated residual ──
        gemm.bf16_nt_bias(o_ptr, w["sa_o_w"][li], proj, w["sa_o_b"][li],
                          q_rows, DIM, DIM, stream)
        fvk.gate_mul_residual_out_bf16_g1d(x, proj, r0 + 2 * _ROW, x,
                                           vid_rows, DIM, stream)
        if reg_rows:
            fvk.gate_mul_residual_out_bf16_g1d(x + act_off, proj + act_off,
                                               r1 + 2 * _ROW, x + act_off,
                                               ACT, DIM, stream)
            fvk.gate_mul_residual_out_bf16_g1d(x + st_off, proj + st_off,
                                               r2 + 2 * _ROW, x + st_off,
                                               ST, DIM, stream)

        # ── I2V cross-attn: text + CLIP, SUMMED before o, plain residual ──
        pt = attn.get_slot_ptrs("dz_cross_txt", li, branch=branch)
        pi = attn.get_slot_ptrs("dz_cross_img", li, branch=branch)
        fvk.layer_norm(x, w["n3_w"][li], w["n3_b"][li], tmp,
                       q_rows, DIM, EPS, stream)
        gemm.bf16_nt_bias(tmp, w["ca_q_w"][li], pt["Q"], w["ca_q_b"][li],
                          q_rows, DIM, DIM, stream)
        fvk.rms_norm(pt["Q"], w["ca_nq"][li], pt["Q"], q_rows, DIM, EPS, stream)
        attn.run("dz_cross_txt", li, q_rows, kv_seq=TXT, branch=branch,
                 stream=stream)
        attn.run("dz_cross_img", li, q_rows, kv_seq=IMG, branch=branch,
                 stream=stream)
        fvk.residual_add(pt["O"], pi["O"], q_rows * DIM, stream)
        gemm.bf16_nt_bias(pt["O"], w["ca_o_w"][li], proj, w["ca_o_b"][li],
                          q_rows, DIM, DIM, stream)
        fvk.residual_add(x, proj, q_rows * DIM, stream)

        # ── adaLN-2 + FFN + gated residual ──
        fvk.ada_layer_norm_bf16(x, r0 + 4 * _ROW, r0 + 3 * _ROW, tmp,
                                vid_rows, DIM, EPS, stream)
        if reg_rows:
            fvk.ada_layer_norm_bf16(x + act_off, r1 + 4 * _ROW, r1 + 3 * _ROW,
                                    tmp + act_off, ACT, DIM, EPS, stream)
            fvk.ada_layer_norm_bf16(x + st_off, r2 + 4 * _ROW, r2 + 3 * _ROW,
                                    tmp + st_off, ST, DIM, EPS, stream)
        gemm.bf16_nt_bias(tmp, w["ffn1_w"][li], ff, w["ffn1_b"][li],
                          q_rows, FF, DIM, stream)
        fvk.gelu_inplace(ff, q_rows * FF, stream)
        gemm.bf16_nt_bias(ff, w["ffn2_w"][li], proj, w["ffn2_b"][li],
                          q_rows, DIM, FF, stream)
        fvk.gate_mul_residual_out_bf16_g1d(x, proj, r0 + 5 * _ROW, x,
                                           vid_rows, DIM, stream)
        if reg_rows:
            fvk.gate_mul_residual_out_bf16_g1d(x + act_off, proj + act_off,
                                               r1 + 5 * _ROW, x + act_off,
                                               ACT, DIM, stream)
            fvk.gate_mul_residual_out_bf16_g1d(x + st_off, proj + st_off,
                                               r2 + 5 * _ROW, x + st_off,
                                               ST, DIM, stream)

    # ── video head: adaLN (modulation + e) + Linear(5120, 64) ──
    hs = bufs["head_ss"]             # (2, 5120): [shift | scale]
    fvk.ada_layer_norm_bf16(x, hs + _ROW, hs, tmp, vid_rows, DIM, EPS, stream)
    gemm.bf16_nt_bias(tmp, w["head_w"], bufs["vel_v"][branch], w["head_b"],
                      vid_rows, 64, DIM, stream)

    # ── action decoder: Linear(5120,1024) + ReLU + Linear(1024,32) ──
    if reg_rows:
        gemm.bf16_nt_bias(x + act_off, w["ad1_w"], bufs["adec_tmp"],
                          w["ad1_b"], ACT, 1024, DIM, stream)
        fvk.relu_inplace_bf16(bufs["adec_tmp"], ACT * 1024, stream)
        gemm.bf16_nt_bias(bufs["adec_tmp"], w["ad2_w"], bufs["vel_a"][branch],
                          w["ad2_b"], ACT, 32, 1024, stream)


__all__ = ["dreamzero_step_forward", "dreamzero_context_forward",
           "DIM", "FF", "NL", "NH", "HD", "FT", "NF", "VT", "ACT", "ST",
           "REG", "QT", "PATCH_FLAT", "TXT", "IMG", "EPS"]