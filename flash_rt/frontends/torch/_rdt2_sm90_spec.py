"""Declarative weight spec for the RDT2-FM flow-matching action expert.

Target: H100 / SM90 BF16 (``Rdt2TorchFrontendRtxSm90``).

Checkpoint layout (``robotics-diffusion-transformer/RDT2-FM``, all BF16):

* ``model.blocks.{i}.`` — 14 RDT blocks, hidden 1024, SwiGLU ffn 2816,
  8 Q / 4 KV heads x 128 (GQA 2:1), per-head QK RMSNorm(128).
* singletons: timestep embedder, FinalLayer, register tokens, action /
  state positional embeddings, and the two ``mlp3x_silu`` adaptors.

Every GEMM weight is kept **as stored** ``(N, K)`` (nn.Linear layout):
the SM90 pipeline runs ``GemmRunner.bf16_nt_bias`` (cuBLASLt TN path).
Three layout transforms adapt the expert to the fused kernels:

* ``_WkvSplit`` — upstream packs K and V into one ``wkv`` projection and
  unpacks with ``view(bs, seq, n_kv_heads, head_size, 2).unbind(-1)``;
  the split weights let each projection run as its own GEMM.
* ``_AdaLNStyleOrder`` — upstream chunks the adaLN output as
  ``[shift, scale, gate]`` per site; ``ada_rms_norm_style`` reads
  ``[scale | shift | gate]`` per row, so the 9 chunks are reordered
  ``[1,0,2, 4,3,5, 7,6,8]``. The pipeline then runs three (28, 3072)
  style GEMMs per layer on contiguous weight slices.
* ``_FinalStylePad`` — the FinalLayer emits only ``[shift, scale]``;
  reorder to ``[scale | shift]`` and zero-pad a gate chunk so the same
  styled-RMSNorm kernel serves the head.

NOT read by this spec (the KV-cache inference path never touches them):
``cond_norm.weight``, ``cross_attn.wkv.weight`` and
``cross_attn.norm_k.weight`` per block — cross-attention consumes the
Qwen2.5-VL per-layer K/V cache directly (``ck``/``cv`` path), skipping
the expert's own K/V projection and condition norm. The Qwen2.5-VL-7B
backbone itself stays in the upstream RDT2 modules owned by the
frontend (one-shot prefill per call, outside the graph).

Weight math adapted from RDT2 (Apache-2.0, thu-ml/RDT2):
``models/rdt/model.py``, ``models/rdt/blocks.py``,
``models/rdt/attention.py``, ``models/rdt_runner.py``.
"""

from __future__ import annotations

import torch

from flash_rt.executors.weight_loader import Item, LayerBlock, ModelWeightSpec
from flash_rt.executors.torch_weights import Attr, TensorList, ToBf16

NUM_LAYERS = 14
HIDDEN = 1024
NUM_KV_HEADS = 4
HEAD_DIM = 128

_STYLE_ORDER = [1, 0, 2, 4, 3, 5, 7, 6, 8]


class _WkvSplit:
    """Interleaved ``wkv`` weight -> one projection's ``(n_kv*hd, K)``.

    Upstream ``xkv.view(bs, seq, n_kv_heads, head_size, 2).unbind(-1)``
    alternates K/V at the innermost axis, so row ``((h*hd)+d)*2+which``
    of the stored weight belongs to projection ``which``.
    """

    def __init__(self, which: int, nkv: int = NUM_KV_HEADS,
                 hd: int = HEAD_DIM) -> None:
        self.which = int(which)
        self.nkv = int(nkv)
        self.hd = int(hd)

    def apply(self, x, ctx):
        return (x.reshape(self.nkv, self.hd, 2, x.shape[-1])[:, :, self.which, :]
                .reshape(self.nkv * self.hd, x.shape[-1]).contiguous())


class _AdaLNStyleOrder:
    """``[shift, scale, gate] x 3`` chunks -> ``[scale | shift | gate] x 3``."""

    def apply(self, x, ctx):
        return x.reshape(9, -1)[_STYLE_ORDER].reshape(x.shape).contiguous()


class _FinalStylePad:
    """``[shift, scale]`` -> ``[scale | shift | zeros]`` (one styled triple)."""

    def apply(self, x, ctx):
        c = x.shape[0] // 2
        body = x.reshape(2, c, *x.shape[1:])[[1, 0]]
        pad = torch.zeros(c, *x.shape[1:], dtype=x.dtype, device=x.device)
        return torch.cat([body, pad.unsqueeze(0)], dim=0).reshape(
            3 * c, *x.shape[1:]).contiguous()


def _expert_block() -> LayerBlock:
    lp = "model.blocks.{i}"
    items = [
        Item("n1_w", f"{lp}.attn_norm.weight", [ToBf16()], TensorList("_n1_w")),
        Item("sa_q_w", f"{lp}.attn.wq.weight", [ToBf16()], TensorList("_sa_q_w")),
        Item("sa_k_w", f"{lp}.attn.wkv.weight",
             [_WkvSplit(0), ToBf16()], TensorList("_sa_k_w")),
        Item("sa_v_w", f"{lp}.attn.wkv.weight",
             [_WkvSplit(1), ToBf16()], TensorList("_sa_v_w")),
        Item("sa_o_w", f"{lp}.attn.wo.weight", [ToBf16()], TensorList("_sa_o_w")),
        Item("sa_nq", f"{lp}.attn.norm_q.weight", [ToBf16()], TensorList("_sa_nq")),
        Item("sa_nk", f"{lp}.attn.norm_k.weight", [ToBf16()], TensorList("_sa_nk")),
        Item("n2_w", f"{lp}.cross_norm.weight", [ToBf16()], TensorList("_n2_w")),
        Item("ca_q_w", f"{lp}.cross_attn.wq.weight",
             [ToBf16()], TensorList("_ca_q_w")),
        Item("ca_o_w", f"{lp}.cross_attn.wo.weight",
             [ToBf16()], TensorList("_ca_o_w")),
        Item("ca_nq", f"{lp}.cross_attn.norm_q.weight",
             [ToBf16()], TensorList("_ca_nq")),
        Item("n3_w", f"{lp}.ffn_norm.weight", [ToBf16()], TensorList("_n3_w")),
        Item("ff1_w", f"{lp}.ffn.w1.weight", [ToBf16()], TensorList("_ff1_w")),
        Item("ff2_w", f"{lp}.ffn.w2.weight", [ToBf16()], TensorList("_ff2_w")),
        Item("ff3_w", f"{lp}.ffn.w3.weight", [ToBf16()], TensorList("_ff3_w")),
        Item("ada_w", f"{lp}.adaLN_modulation.1.weight",
             [_AdaLNStyleOrder(), ToBf16()], TensorList("_ada_w")),
        Item("ada_b", f"{lp}.adaLN_modulation.1.bias",
             [_AdaLNStyleOrder(), ToBf16()], TensorList("_ada_b")),
    ]
    return LayerBlock(prefix_fmt="", num_layers=NUM_LAYERS, items=items,
                      name="rdt_expert")


def _singletons() -> list[Item]:
    m = "model"
    items = [
        Item("t0_w", f"{m}.t_embedder.mlp.0.weight", [ToBf16()], Attr("_t0_w")),
        Item("t0_b", f"{m}.t_embedder.mlp.0.bias", [ToBf16()], Attr("_t0_b")),
        Item("t2_w", f"{m}.t_embedder.mlp.2.weight", [ToBf16()], Attr("_t2_w")),
        Item("t2_b", f"{m}.t_embedder.mlp.2.bias", [ToBf16()], Attr("_t2_b")),
        Item("fn_w", f"{m}.final_layer.ffn_norm.weight",
             [ToBf16()], Attr("_fn_w")),
        Item("f1_w", f"{m}.final_layer.ffn.fc1.weight",
             [ToBf16()], Attr("_f1_w")),
        Item("f1_b", f"{m}.final_layer.ffn.fc1.bias", [ToBf16()], Attr("_f1_b")),
        Item("f2_w", f"{m}.final_layer.ffn.fc2.weight",
             [ToBf16()], Attr("_f2_w")),
        Item("f2_b", f"{m}.final_layer.ffn.fc2.bias", [ToBf16()], Attr("_f2_b")),
        Item("fada_w", f"{m}.final_layer.adaLN_modulation.1.weight",
             [_FinalStylePad(), ToBf16()], Attr("_fada_w")),
        Item("fada_b", f"{m}.final_layer.adaLN_modulation.1.bias",
             [_FinalStylePad(), ToBf16()], Attr("_fada_b")),
        Item("reg", f"{m}.register_tokens", [ToBf16()], Attr("_reg")),
        Item("xpos", f"{m}.x_pos_emb", [ToBf16()], Attr("_xpos")),
        Item("spos", f"{m}.state_pos_emb", [ToBf16()], Attr("_spos")),
    ]
    for adaptor, prefix in (("act_adaptor", "a"), ("state_adaptor", "s")):
        for layer in (0, 2, 4):
            items.append(Item(f"{prefix}{layer}_w", f"{adaptor}.{layer}.weight",
                              [ToBf16()], Attr(f"_{prefix}{layer}_w")))
            items.append(Item(f"{prefix}{layer}_b", f"{adaptor}.{layer}.bias",
                              [ToBf16()], Attr(f"_{prefix}{layer}_b")))
    return items


def build_spec() -> ModelWeightSpec:
    """RDT2-FM flow expert: 14 blocks + embedder/head/adaptor singletons."""
    return ModelWeightSpec(
        framework="torch",
        blocks=[_expert_block()],
        singletons=_singletons(),
    )


__all__ = ["build_spec", "NUM_LAYERS", "HIDDEN", "NUM_KV_HEADS", "HEAD_DIM"]