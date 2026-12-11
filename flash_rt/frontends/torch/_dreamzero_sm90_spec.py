"""Declarative weight spec for DreamZero-AgiBot (causal Wan2.1-I2V 14B).

Target: H100 / SM90 BF16 (``DreamzeroTorchFrontendRtxSm90``).

Checkpoint layout (``GEAR-Dreams/DreamZero-AgiBot``, Apache-2.0, 10
safetensors shards; DiT keys under ``action_head.model.``):

* ``blocks.{i}.`` — 40 causal Wan blocks, dim 5120, ffn 13824,
  40 heads x 128. norm1/norm2 are no-affine LayerNorms (no weights);
  norm3 is affine (cross_attn_norm=True). Self-attn q/k/v/o + RMSNorm
  q/k; I2V cross-attn q/k/v/o + k_img/v_img + RMSNorm q/k/k_img.
* singletons: patch/time/text/head embeddings, CLIP ``img_emb`` MLPProj,
  and the CategorySpecific{Linear,MLP} state/action encoders + decoder.

nn.Linear GEMM weights are kept **as stored** ``(N, K)``: the SM90
pipeline runs ``GemmRunner.bf16_nt_bias`` (cuBLASLt TN path,
``D(M,N) = A(M,K) @ B(N,K)^T + bias``). Two documented layout folds:

* ``patch_embedding.weight`` ``(5120,36,1,2,2) -> (5120,144)`` in the
  head's ``(ph, pw, c)`` token order (upstream ``unpatchify``:
  ``b (f h w) (x y z c)``), so patchify is one GEMM;
* CategorySpecificLinear ``W`` ``(1,in,out)`` / ``b`` ``(1,out)`` fold
  to ``F.linear`` layout ``(out,in)`` / ``(out,)`` — upstream
  ``bmm(x, W[0]) + b[0]`` with embodiment id forced to 0.

``modulation`` tensors stay ``(1,6,D)`` / ``(1,2,D)``; the pipeline
indexes them as flat ``(6,D)`` / ``(2,D)`` (same contiguous memory).

Not part of this spec: ``action_head.text_encoder.*`` (umT5-xxl),
``action_head.image_encoder.*`` (CLIP) and ``action_head.vae.*`` —
those stay in upstream DreamZero modules owned by the frontend
(one-shot encodes per call, outside the graph), loaded from the SAME
AgiBot shards (no Wan-AI download).

Weight math adapted from DreamZero (Apache-2.0):
``groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py``
and ``groot/vla/model/dreamzero/modules/wan2_1_submodule.py``.
"""

from __future__ import annotations

import torch

from flash_rt.executors.weight_loader import Item, LayerBlock, ModelWeightSpec
from flash_rt.executors.torch_weights import Attr, TensorList, ToBf16

NUM_LAYERS = 40
DIM = 5120
FFN_DIM = 13824
IN_DIM = 36
NOISE_IN = 16                  # noisy video latent channels (x)
COND_IN = 20                   # 4 mask + 16 first-frame channels (y)
PATCH_FLAT = IN_DIM * 1 * 2 * 2  # 144


class _PatchifyLayout:
    """Conv3d patch weight -> token-GEMM weight matching ``concat2_bf16``.

    The pipeline concatenates the noise tokens (``_latent_to_tokens(x)``,
    16 channels -> 64 features) and the conditioning tokens (``y``, 20
    channels -> 80 features) as ``[noise | cond]``. Each half carries the
    head/unpatchify feature order ``(x y z c)`` = ``(kt, kh, kw, c)``, so
    the conv's ``(c, kt, kh, kw)`` axes are permuted per channel block:

    ``(5120,36,1,2,2) -> [ (5120,16,1,2,2)->(5120,1,2,2,16)->(5120,64)
                          | (5120,20,1,2,2)->(5120,1,2,2,20)->(5120,80) ]
                       -> (5120,144)``
    """

    def apply(self, x, ctx):
        noise = (x[:, :NOISE_IN].permute(0, 2, 3, 4, 1)
                 .reshape(DIM, NOISE_IN * 4).contiguous())
        cond = (x[:, NOISE_IN:].permute(0, 2, 3, 4, 1)
                .reshape(DIM, COND_IN * 4).contiguous())
        return torch.cat([noise, cond], dim=1)


class _CSLinearW:
    """CategorySpecificLinear W ``(1,in,out)`` -> ``(out,in)`` (bmm->linear)."""

    def apply(self, x, ctx):
        return x.reshape(x.shape[1], x.shape[2]).t().contiguous()


class _CSLinearB:
    """CategorySpecificLinear b ``(1,out)`` -> ``(out,)``."""

    def apply(self, x, ctx):
        return x.reshape(-1).contiguous()


def _block() -> LayerBlock:
    lp = "action_head.model.blocks.{i}"
    items = []
    for proj in ("q", "k", "v", "o"):
        items.append(Item(f"sa_{proj}_w", f"{lp}.self_attn.{proj}.weight",
                          [ToBf16()], TensorList(f"_sa_{proj}_w")))
        items.append(Item(f"sa_{proj}_b", f"{lp}.self_attn.{proj}.bias",
                          [ToBf16()], TensorList(f"_sa_{proj}_b")))
    for nk in ("q", "k"):
        items.append(Item(f"sa_n{nk}", f"{lp}.self_attn.norm_{nk}.weight",
                          [ToBf16()], TensorList(f"_sa_n{nk}")))
    for proj in ("q", "k", "v", "o", "k_img", "v_img"):
        items.append(Item(f"ca_{proj}_w", f"{lp}.cross_attn.{proj}.weight",
                          [ToBf16()], TensorList(f"_ca_{proj}_w")))
        items.append(Item(f"ca_{proj}_b", f"{lp}.cross_attn.{proj}.bias",
                          [ToBf16()], TensorList(f"_ca_{proj}_b")))
    for nk in ("q", "k", "k_img"):
        items.append(Item(f"ca_n{nk}", f"{lp}.cross_attn.norm_{nk}.weight",
                          [ToBf16()], TensorList(f"_ca_n{nk}")))
    items += [
        Item("n3_w", f"{lp}.norm3.weight", [ToBf16()], TensorList("_n3_w")),
        Item("n3_b", f"{lp}.norm3.bias", [ToBf16()], TensorList("_n3_b")),
        Item("ffn1_w", f"{lp}.ffn.0.weight", [ToBf16()], TensorList("_ffn1_w")),
        Item("ffn1_b", f"{lp}.ffn.0.bias", [ToBf16()], TensorList("_ffn1_b")),
        Item("ffn2_w", f"{lp}.ffn.2.weight", [ToBf16()], TensorList("_ffn2_w")),
        Item("ffn2_b", f"{lp}.ffn.2.bias", [ToBf16()], TensorList("_ffn2_b")),
        Item("mod", f"{lp}.modulation", [ToBf16()], TensorList("_mod_base")),
    ]
    return LayerBlock(prefix_fmt="", num_layers=NUM_LAYERS, items=items,
                      name="causal_wan")


def _singletons() -> list[Item]:
    d = "action_head.model"
    items = [
        Item("patch_w", f"{d}.patch_embedding.weight",
             [_PatchifyLayout(), ToBf16()], Attr("_patch_w")),
        Item("patch_b", f"{d}.patch_embedding.bias",
             [ToBf16()], Attr("_patch_b")),
        Item("head_w", f"{d}.head.head.weight", [ToBf16()], Attr("_head_w")),
        Item("head_b", f"{d}.head.head.bias", [ToBf16()], Attr("_head_b")),
        Item("head_mod", f"{d}.head.modulation",
             [ToBf16()], Attr("_head_mod")),
    ]
    for name, stem in (("txt1", "text_embedding.0"),
                       ("txt2", "text_embedding.2"),
                       ("te1", "time_embedding.0"),
                       ("te2", "time_embedding.2"),
                       ("tproj", "time_projection.1")):
        items.append(Item(f"{name}_w", f"{d}.{stem}.weight",
                          [ToBf16()], Attr(f"_{name}_w")))
        items.append(Item(f"{name}_b", f"{d}.{stem}.bias",
                          [ToBf16()], Attr(f"_{name}_b")))
    for i in (0, 1, 3, 4):
        items.append(Item(f"imgproj{i}_w", f"{d}.img_emb.proj.{i}.weight",
                          [ToBf16()], Attr(f"_imgproj{i}_w")))
        items.append(Item(f"imgproj{i}_b", f"{d}.img_emb.proj.{i}.bias",
                          [ToBf16()], Attr(f"_imgproj{i}_b")))
    for name, stem in (("st1", "state_encoder.layer1"),
                       ("st2", "state_encoder.layer2"),
                       ("ae1", "action_encoder.W1"),
                       ("ae2", "action_encoder.W2"),
                       ("ae3", "action_encoder.W3"),
                       ("ad1", "action_decoder.layer1"),
                       ("ad2", "action_decoder.layer2")):
        items.append(Item(f"{name}_w", f"{d}.{stem}.W",
                          [_CSLinearW(), ToBf16()], Attr(f"_{name}_w")))
        items.append(Item(f"{name}_b", f"{d}.{stem}.b",
                          [_CSLinearB(), ToBf16()], Attr(f"_{name}_b")))
    return items


def build_spec() -> ModelWeightSpec:
    """DreamZero-AgiBot causal Wan DiT: 40 blocks + IO/encoder singletons."""
    return ModelWeightSpec(
        framework="torch",
        blocks=[_block()],
        singletons=_singletons(),
    )


__all__ = ["build_spec", "NUM_LAYERS", "DIM", "FFN_DIM", "IN_DIM",
           "NOISE_IN", "COND_IN", "PATCH_FLAT", "_PatchifyLayout",
           "_CSLinearW", "_CSLinearB"]