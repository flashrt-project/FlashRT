"""Declarative weight spec for OpenWAM-alpha (Wan2.2-TI2V-5B + ActionDiT).

Target: H100 / SM90 BF16 (``OpenwamTorchFrontendRtxSm90``).

Checkpoint layout (``checkpoint_step_*.safetensors``, all BF16):

* ``video_backbone.dit.blocks.{i}.``  — 30 Wan DiT blocks, dim 3072,
  ffn 14336, 24 heads x 128. norm1/norm2 are no-affine LayerNorms and
  carry no weights.
* ``action_backbone.blocks.{i}.``     — 30 ActionDiT blocks, dim 1024,
  ffn 4096; attention projects into the shared 3072 space.
* singletons: patch/time/text/head embeddings for both streams plus
  ``proprio_encoder``.

Every GEMM weight is kept **as stored** ``(N, K)`` (nn.Linear layout):
the SM90 pipeline runs ``GemmRunner.bf16_nt_bias`` (cuBLASLt TN path,
``D(M,N) = A(M,K) @ B(N,K)^T + bias``), so no transpose transform is
needed. ``patch_embedding.weight`` is permuted ``(3072,48,1,2,2) ->
(3072,1,2,2,48) -> (3072,192)``: the token-layout patchify GEMM consumes
latent tokens in the HEAD's ``(ph, pw, c)`` feature order (upstream
``unpatchify``: ``b (f h w) (x y z c)``), so the Conv3d weight's
``(c, ph, pw)`` axes are permuted to match. ``modulation`` tensors stay
``(1,6,D)`` / ``(1,2,D)``; the pipeline indexes them as flat ``(6,D)`` /
``(2,D)`` (same contiguous memory).

Not part of this spec: ``video_backbone.text_encoder.*`` (umT5-xxl) and
``video_backbone.vae.*`` — those stay in the upstream OpenWAM modules
owned by the frontend (one-shot encode per call, outside the graph).

Weight math adapted from OpenWAM (Apache-2.0):
``openwam/model/video_backbone/wan/models/dit.py`` and
``openwam/model/action_backbone/separate_action_dit.py``.
"""

from __future__ import annotations

from flash_rt.executors.weight_loader import Item, LayerBlock, ModelWeightSpec
from flash_rt.executors.torch_weights import Attr, TensorList, ToBf16

NUM_LAYERS = 30
VIDEO_DIM = 3072
ACTION_DIM = 1024
PATCH_FLAT = 48 * 1 * 2 * 2  # 192


class _PatchifyLayout:
    """Conv3d patch weight -> token-GEMM weight in ``(ph, pw, c)`` order.

    ``(3072,48,1,2,2) -> (3072,1,2,2,48) -> (3072,192)``: the video latent
    tokens carry the head/unpatchify feature order ``(x y z c)``, so the
    conv's ``(c, kt, kh, kw)`` axes are permuted to ``(kt, kh, kw, c)``.
    """

    def apply(self, x, ctx):
        return (x.reshape(VIDEO_DIM, 48, 1, 2, 2)
                .permute(0, 2, 3, 4, 1)
                .reshape(VIDEO_DIM, PATCH_FLAT)
                .contiguous())


def _video_block() -> LayerBlock:
    lp = "video_backbone.dit.blocks.{i}"
    items = []
    for proj in ("q", "k", "v", "o"):
        items.append(Item(f"sa_{proj}_w", f"{lp}.self_attn.{proj}.weight",
                          [ToBf16()], TensorList(f"_v_sa_{proj}_w")))
        items.append(Item(f"sa_{proj}_b", f"{lp}.self_attn.{proj}.bias",
                          [ToBf16()], TensorList(f"_v_sa_{proj}_b")))
    for nk in ("q", "k"):
        items.append(Item(f"sa_n{nk}", f"{lp}.self_attn.norm_{nk}.weight",
                          [ToBf16()], TensorList(f"_v_sa_n{nk}")))
    for proj in ("q", "k", "v", "o"):
        items.append(Item(f"ca_{proj}_w", f"{lp}.cross_attn.{proj}.weight",
                          [ToBf16()], TensorList(f"_v_ca_{proj}_w")))
        items.append(Item(f"ca_{proj}_b", f"{lp}.cross_attn.{proj}.bias",
                          [ToBf16()], TensorList(f"_v_ca_{proj}_b")))
    for nk in ("q", "k"):
        items.append(Item(f"ca_n{nk}", f"{lp}.cross_attn.norm_{nk}.weight",
                          [ToBf16()], TensorList(f"_v_ca_n{nk}")))
    items += [
        Item("n3_w", f"{lp}.norm3.weight", [ToBf16()], TensorList("_v_n3_w")),
        Item("n3_b", f"{lp}.norm3.bias", [ToBf16()], TensorList("_v_n3_b")),
        Item("ffn1_w", f"{lp}.ffn.0.weight", [ToBf16()], TensorList("_v_ffn1_w")),
        Item("ffn1_b", f"{lp}.ffn.0.bias", [ToBf16()], TensorList("_v_ffn1_b")),
        Item("ffn2_w", f"{lp}.ffn.2.weight", [ToBf16()], TensorList("_v_ffn2_w")),
        Item("ffn2_b", f"{lp}.ffn.2.bias", [ToBf16()], TensorList("_v_ffn2_b")),
        Item("mod", f"{lp}.modulation", [ToBf16()], TensorList("_v_mod")),
    ]
    return LayerBlock(prefix_fmt="", num_layers=NUM_LAYERS, items=items,
                      name="video_dit")


def _action_block() -> LayerBlock:
    lp = "action_backbone.blocks.{i}"
    items = []
    for proj in ("q", "k", "v", "o"):
        items.append(Item(f"sa_{proj}_w", f"{lp}.self_attn.{proj}.weight",
                          [ToBf16()], TensorList(f"_a_sa_{proj}_w")))
        items.append(Item(f"sa_{proj}_b", f"{lp}.self_attn.{proj}.bias",
                          [ToBf16()], TensorList(f"_a_sa_{proj}_b")))
    for nk in ("q", "k"):
        items.append(Item(f"sa_n{nk}", f"{lp}.self_attn.norm_{nk}.weight",
                          [ToBf16()], TensorList(f"_a_sa_n{nk}")))
    for proj in ("q", "k", "v", "o"):
        items.append(Item(f"ca_{proj}_w", f"{lp}.cross_attn.{proj}.weight",
                          [ToBf16()], TensorList(f"_a_ca_{proj}_w")))
        items.append(Item(f"ca_{proj}_b", f"{lp}.cross_attn.{proj}.bias",
                          [ToBf16()], TensorList(f"_a_ca_{proj}_b")))
    for nk in ("q", "k"):
        items.append(Item(f"ca_n{nk}", f"{lp}.cross_attn.norm_{nk}.weight",
                          [ToBf16()], TensorList(f"_a_ca_n{nk}")))
    items += [
        Item("n3_w", f"{lp}.context_attn_norm.weight",
             [ToBf16()], TensorList("_a_n3_w")),
        Item("n3_b", f"{lp}.context_attn_norm.bias",
             [ToBf16()], TensorList("_a_n3_b")),
        Item("ffn1_w", f"{lp}.ffn.0.weight", [ToBf16()], TensorList("_a_ffn1_w")),
        Item("ffn1_b", f"{lp}.ffn.0.bias", [ToBf16()], TensorList("_a_ffn1_b")),
        Item("ffn2_w", f"{lp}.ffn.2.weight", [ToBf16()], TensorList("_a_ffn2_w")),
        Item("ffn2_b", f"{lp}.ffn.2.bias", [ToBf16()], TensorList("_a_ffn2_b")),
        Item("mod", f"{lp}.modulation", [ToBf16()], TensorList("_a_mod")),
    ]
    return LayerBlock(prefix_fmt="", num_layers=NUM_LAYERS, items=items,
                      name="action_dit")


def _singletons() -> list[Item]:
    v = "video_backbone.dit"
    a = "action_backbone"
    return [
        Item("patch_w", f"{v}.patch_embedding.weight",
             [_PatchifyLayout(), ToBf16()], Attr("_patch_w")),
        Item("patch_b", f"{v}.patch_embedding.bias",
             [ToBf16()], Attr("_patch_b")),
        Item("vt_e1_w", f"{v}.time_embedding.0.weight",
             [ToBf16()], Attr("_vt_e1_w")),
        Item("vt_e1_b", f"{v}.time_embedding.0.bias",
             [ToBf16()], Attr("_vt_e1_b")),
        Item("vt_e2_w", f"{v}.time_embedding.2.weight",
             [ToBf16()], Attr("_vt_e2_w")),
        Item("vt_e2_b", f"{v}.time_embedding.2.bias",
             [ToBf16()], Attr("_vt_e2_b")),
        Item("vt_proj_w", f"{v}.time_projection.1.weight",
             [ToBf16()], Attr("_vt_proj_w")),
        Item("vt_proj_b", f"{v}.time_projection.1.bias",
             [ToBf16()], Attr("_vt_proj_b")),
        Item("vctx1_w", f"{v}.text_embedding.0.weight",
             [ToBf16()], Attr("_vctx1_w")),
        Item("vctx1_b", f"{v}.text_embedding.0.bias",
             [ToBf16()], Attr("_vctx1_b")),
        Item("vctx2_w", f"{v}.text_embedding.2.weight",
             [ToBf16()], Attr("_vctx2_w")),
        Item("vctx2_b", f"{v}.text_embedding.2.bias",
             [ToBf16()], Attr("_vctx2_b")),
        Item("head_w", f"{v}.head.head.weight", [ToBf16()], Attr("_head_w")),
        Item("head_b", f"{v}.head.head.bias", [ToBf16()], Attr("_head_b")),
        Item("head_mod", f"{v}.head.modulation",
             [ToBf16()], Attr("_head_mod")),
        Item("act_enc_w", f"{a}.action_encoder.weight",
             [ToBf16()], Attr("_act_enc_w")),
        Item("act_enc_b", f"{a}.action_encoder.bias",
             [ToBf16()], Attr("_act_enc_b")),
        Item("act_dec_w", f"{a}.action_decoder.weight",
             [ToBf16()], Attr("_act_dec_w")),
        Item("act_dec_b", f"{a}.action_decoder.bias",
             [ToBf16()], Attr("_act_dec_b")),
        Item("actx1_w", f"{a}.text_embedding.0.weight",
             [ToBf16()], Attr("_actx1_w")),
        Item("actx1_b", f"{a}.text_embedding.0.bias",
             [ToBf16()], Attr("_actx1_b")),
        Item("actx2_w", f"{a}.text_embedding.2.weight",
             [ToBf16()], Attr("_actx2_w")),
        Item("actx2_b", f"{a}.text_embedding.2.bias",
             [ToBf16()], Attr("_actx2_b")),
        Item("at_e1_w", f"{a}.time_embedding.mlp.0.weight",
             [ToBf16()], Attr("_at_e1_w")),
        Item("at_e1_b", f"{a}.time_embedding.mlp.0.bias",
             [ToBf16()], Attr("_at_e1_b")),
        Item("at_e2_w", f"{a}.time_embedding.mlp.2.weight",
             [ToBf16()], Attr("_at_e2_w")),
        Item("at_e2_b", f"{a}.time_embedding.mlp.2.bias",
             [ToBf16()], Attr("_at_e2_b")),
        Item("at_proj_w", f"{a}.time_projection.proj.1.weight",
             [ToBf16()], Attr("_at_proj_w")),
        Item("at_proj_b", f"{a}.time_projection.proj.1.bias",
             [ToBf16()], Attr("_at_proj_b")),
        Item("proprio_w", "proprio_encoder.weight",
             [ToBf16()], Attr("_proprio_w")),
        Item("proprio_b", "proprio_encoder.bias",
             [ToBf16()], Attr("_proprio_b")),
    ]


def build_spec() -> ModelWeightSpec:
    """OpenWAM-alpha joint DiT: 30 video blocks + 30 action blocks + IO."""
    return ModelWeightSpec(
        framework="torch",
        blocks=[_video_block(), _action_block()],
        singletons=_singletons(),
    )


__all__ = ["build_spec", "NUM_LAYERS", "VIDEO_DIM", "ACTION_DIM", "PATCH_FLAT"]