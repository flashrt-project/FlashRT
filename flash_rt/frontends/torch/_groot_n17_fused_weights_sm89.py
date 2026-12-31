"""Weights and buffers of the fused GR00T N1.7 pipeline for SM89 (``pipeline_rtx_fused_sm89``).

The backbone's are those of ``_groot_n17_fused_weights.py``. The action head's
products have INT4 weights: every 32 inputs of an output share a whole number 1 ..
17, up to 768 inputs an FP32 scale, and the tensor cores multiply INT8 (code times
number), so that the memory traffic is halved and the arithmetic stays whole.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from flash_rt.frontends.torch._groot_n17_fused_weights import (
    _LANGUAGE, _VISION, _Held, _product, norm_constants, pack_bf16_matrix)
from flash_rt.models.groot_n17 import pipeline_rtx_fused_sm89 as P

_GROUP, _CHUNK, _LEVELS, _TOP = 32, 192, 7, 17


def balanced(get, vision: float = 0.5, language: float = 1.0):
    """The same model with other numbers: columns of a matrix that weigh more than
    the others are divided by their weight (to the given power), and what writes the
    operand multiplies by it, a normalization or a projection. An INT8 matrix with a
    scale per output then loses as much in one column as in another; the kernels and
    their time stay as they are. ``get``: name -> the checkpoint's tensor."""
    changed = {}

    def tensor(name):
        return changed[name] if name in changed else get(name).float()

    def balance(readers, writers, power, shared_by=1, width=1):
        rows = torch.cat([m / m.abs().amax(1, keepdim=True).clamp_min(1e-20) for m in map(tensor, readers)])
        g = rows.square().mean(0)
        if shared_by > 1:                                     # heads of queries that read the same head of values
            g = g.view(-1, shared_by, width).mean(1).flatten()
        g = g.sqrt().clamp_min(1e-9)
        g = (g / g.log().mean().exp()) ** power
        for name in writers:
            t = tensor(name)
            changed[name] = t * (g if t.dim() == 1 else g[:, None])
        if shared_by > 1:
            g = g.view(-1, 1, width).expand(-1, shared_by, -1).flatten()
        for name in readers:
            changed[name] = tensor(name) / g

    if vision:
        for i in range(P.V_LAYERS):
            block = f"{_VISION}blocks.{i}."
            balance([block + "attn.qkv.weight"], [block + "norm1.weight", block + "norm1.bias"], vision)
            balance([block + "mlp.linear_fc1.weight"], [block + "norm2.weight", block + "norm2.bias"], vision)
    if language:
        for i in range(P.L_LAYERS):
            layer = _LANGUAGE.format(i)
            balance([f"{layer}self_attn.{x}_proj.weight" for x in "qkv"], [layer + "input_layernorm.weight"], language)
            balance([f"{layer}mlp.{x}_proj.weight" for x in ("gate", "up")],
                    [layer + "post_attention_layernorm.weight"], language)
            balance([layer + "mlp.down_proj.weight"], [layer + "mlp.up_proj.weight"], language)
            balance([layer + "self_attn.o_proj.weight"], [layer + "self_attn.v_proj.weight"], language,
                    P.L_HEADS // P.L_KV_HEADS, P.L_HEAD)
    return lambda name: changed[name] if name in changed else get(name)


def quantize_int4(weight: torch.Tensor, part: int) -> tuple:
    """(codes -7 .. 7 [N, K], numbers 1 .. 17 [N, K / 32], scales [N, K / part])
    of a [N, K] matrix: of a few scales per part the one with the least squared
    error, and for each the best number of every group."""
    n, k = weight.shape
    x = weight.float().view(n, k // part, part // _GROUP, _GROUP)
    largest = x.abs().amax((-1, -2), keepdim=True).clamp_min(1e-20)
    best, least = None, None
    for i in range(9):
        scale = largest * (0.70 + 0.04 * i) / (_LEVELS * _TOP)
        error = torch.full_like(x[..., :1], math.inf)
        number = torch.ones_like(x[..., :1])
        for m in range(1, _TOP + 1):
            unit = scale * m
            e = ((x / unit).round_().clamp_(-_LEVELS, _LEVELS).mul_(unit).sub_(x)).square_().sum(-1, keepdim=True)
            number = torch.where(e < error, torch.full_like(number, m), number)
            error = torch.minimum(error, e)
        total = error.sum(-2, keepdim=True)
        if best is None:
            best, least = (scale, number), total
        else:
            better = total < least
            best = (torch.where(better, scale, best[0]), torch.where(better, number, best[1]))
            least = torch.minimum(total, least)
    scale, number = best
    codes = (x / (scale * number)).round().clamp(-_LEVELS, _LEVELS)
    return codes.view(n, k).to(torch.int8), number.view(n, k // _GROUP).to(torch.uint8), scale.view(n, k // part)


def dequantize_int4(codes: torch.Tensor, numbers: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The matrix a product multiplies with, fp64."""
    n, k = codes.shape
    whole = codes.double() * numbers.double().repeat_interleave(_GROUP, 1)
    return (whole.view(n, scales.shape[1], -1) * scales.double()[..., None]).view(n, k)


def pack_int4(codes: torch.Tensor, numbers: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Codes, numbers and scales in the order of ``groot_n17_sm89_w4_product.cuh``, bytes; whole lines of 128."""
    n, k = codes.shape
    # Words of 32 inputs, halves
    x = (codes.to(torch.int16) + 8).to(torch.uint8).view(n // 8, 8, k // _CHUNK, 6, 2, 4, 4)
    x = (x[:, :, :, :, 0] | x[:, :, :, :, 1] << 4).permute(0, 2, 1, 4, 3, 5)      # [.., column, lane % 4, word, byte]
    packed = torch.cat([half.reshape(n // 8, k // _CHUNK, -1) for half in (x[..., :4, :], x[..., 4:, :])], -1)
    beside = torch.zeros(n // 8, k // _CHUNK, 8, 8, dtype=torch.uint8, device=codes.device)
    beside[..., :6] = numbers.view(n // 8, 8, k // _CHUNK, 6).transpose(1, 2)
    out = torch.cat([packed.flatten(), beside.flatten(), scales.T.float().contiguous().view(torch.uint8).flatten()])
    return F.pad(out, (0, -out.numel() % 128))


def in_order_of_use(held: _Held, w: dict) -> None:
    """Lays the weights of all products into one tensor, in the order of their use, each from a new line of 128 bytes
    on, and an INT8 product's in the order in which its blocks read them. A product learns where the lines are it sends
    for (``ahead``, ``ahead_lines``): as many as it reads itself, ``P.SENT_AHEAD`` lines further on. The action head's
    layers are the last; their first launch finds that many."""
    order = P.WEIGHT_ORDER
    products = [(w["patch_embed"], order["patch_embed"])]
    products += [(layer[name], order["vit"][name]) for layer in w["vit"] for name in order["vit"]]
    products += [(m[name], order[name]) for name in ("fc1", "fc2") for m in w["mergers"]]
    products += [(layer[name], order[stack][name])
                 for stack in ("llm", "vlsa") for layer in w[stack] for name in order[stack]]
    products += [(w["text_kv"], order["kv"]), (w["image_kv"], order["kv"])]
    layers = {"weight": w["layers"]}
    tensors = {t.data_ptr(): t for t in held.tensors}

    def as_read(product, tile, stage, parts):
        n, k = tensors[product["weight"]].shape
        x = tensors[product["weight"]].view(n // tile, tile, parts, k // parts // stage, stage)
        return x.permute(3, 2, 0, 1, 4).contiguous().view(torch.uint8).flatten()

    sizes = [tensors[p["weight"]].numel() for p, _ in products] + [tensors[layers["weight"]].numel()]
    lines = [-(-size // 128) for size in sizes]
    firsts, end = [sum(lines[:i]) for i in range(len(lines))], sum(lines[:-1]) + P.SENT_AHEAD
    whole = torch.empty(sum(lines) * 128, dtype=torch.uint8, device=tensors[layers["weight"]].device)
    parts = list(zip((*products, (layers, None)), firsts, sizes, lines))
    for (product, shape), first, size, _ in parts:
        whole[first * 128:first * 128 + size] = as_read(product, *shape) if shape else tensors[product["weight"]]
    old = {product["weight"] for (product, _), *_ in parts}
    held.tensors = [t for t in held.tensors if t.data_ptr() not in old]
    start = held(whole)
    for (product, _), first, _, count in parts:
        product["weight"] = start + first * 128
        product["ahead"] = product["weight"] + P.SENT_AHEAD * 128
        product["ahead_lines"] = max(min(count, end - first - P.SENT_AHEAD), 0)
    w["layers"] = layers["weight"]


def _timestep(get, t: float, device) -> torch.Tensor:
    """The embedding all modulations are made from, behind its SiLU."""
    name = "action_head.model.timestep_encoder.timestep_embedder.linear_"
    angles = t * torch.exp(-math.log(10000.0) * torch.arange(128, dtype=torch.float32, device=device) / 127)
    x = torch.cat([angles.cos(), angles.sin()])
    x = F.silu(get(f"{name}1.weight").float() @ x + get(f"{name}1.bias").float())
    return F.silu(get(f"{name}2.weight").float() @ x + get(f"{name}2.bias").float())


def action_weights(get, held: _Held, *, steps: int, embodiment: int, horizon: int = P.HORIZON) -> dict:
    """The action head's part of ``w``.

    Args:
        get: checkpoint tensor by name, on the device.
        steps: denoising steps.
        embodiment: which of the state / action encoders and decoders.
    """
    D, blocks = P.A_WIDTH, "action_head.model.transformer_blocks."
    times = [int(s / steps * 1000) for s in range(steps)]
    embeddings = [_timestep(get, float(t), get("action_head.model.proj_out_1.bias").device) for t in times]

    def modulation(name, x):
        return (get(f"{name}.weight").float() @ x + get(f"{name}.bias").float()).chunk(2)

    scale_shift = [[modulation(f"{blocks}{li}.norm1.linear", x) for x in embeddings] for li in range(P.A_LAYERS)]
    packed, constants = [], [[] for _ in range(steps)]
    for li in range(P.A_LAYERS):
        at = f"{blocks}{li}."
        names = (["attn1.to_q"] if li % 2 == 0 else ["attn1.to_q", "attn1.to_k", "attn1.to_v"], ["attn1.to_out.0"],
                 ["ff.net.0.proj"], ["ff.net.2"])
        for which, parts in enumerate(names):
            weight = torch.cat([get(f"{at}{p}.weight") for p in parts]).float()
            bias = torch.cat([get(f"{at}{p}.bias") for p in parts]).float()
            codes, numbers, scales = quantize_int4(weight, P.A_PARTS[li % 2][which])
            packed.append(pack_int4(codes, numbers, scales))
            matrix = dequantize_int4(codes, numbers, scales)
            if which in (0, 2):                              # behind a norm
                modulations = scale_shift[li] if which == 0 else [(None, None)]
                pairs = norm_constants(matrix, 1.0, bias, modulations)
            elif which == 1:                                 # in front of the FFN's norm, which has no weight
                pairs = [(bias, torch.ones_like(bias))]
            else:                                            # behind the last layer nothing reads it
                pairs = [(bias, 1 + scale_shift[(li + 1) % P.A_LAYERS][s][0]) for s in range(steps)]
            for s in range(steps):
                constants[s] += pairs[s % len(pairs)]
    out = {f"{kind}_kv": _product(held, *(torch.cat([get(f"{blocks}{li}.attn1.{p}.{what}")
                                                     for li in range(first, P.A_LAYERS, 4) for p in ("to_k", "to_v")])
                                          for what in ("weight", "bias")))
           for kind, first in (("text", 0), ("image", 2))}
    out |= {"layers": held(torch.cat(packed)), "constants": [held(torch.cat(c)) for c in constants],
            "first_norm": [held(1 + scale_shift[0][s][0]) for s in range(steps)]}

    def mlp(name):
        return get(f"action_head.{name}.W")[embodiment].double(), get(f"action_head.{name}.b")[embodiment].double()

    # Output projection and first decoder layer; the output norm's scale goes into the matrix.
    (l1, b1), (l2, b2) = mlp("action_decoder.layer1"), mlp("action_decoder.layer2")
    po, pob = get("action_head.model.proj_out_2.weight").double().T, get("action_head.model.proj_out_2.bias").double()
    decode, decode_bias = po @ l1, pob @ l1 + b1
    out["decode_in"], out["decode_in_norm"] = [], []
    for x in embeddings:
        shift, scale = (v.double() for v in modulation("action_head.model.proj_out_1", x))
        matrix = (decode * (1 + scale)[:, None]).float().bfloat16().double()
        out["decode_in"].append(held(pack_bf16_matrix(matrix, 2)))
        out["decode_in_norm"].append({"norm_c1": held(matrix.sum(0).float()),
                                      "norm_c2": held((shift @ decode + decode_bias).float())})
    bias = torch.zeros(5 * 32, device=l2.device)             # filled up to whole blocks
    bias[:b2.numel()] = b2.float()
    out["decode_out"], out["decode_out_bias"] = held(pack_bf16_matrix(l2, 2, 32)), held(bias)
    # First two encoder layers: the action half of the second one's input; the timestep half is a constant.
    (w1, b1), (w2, b2), (w3, b3) = (mlp(f"action_encoder.W{i}") for i in (1, 2, 3))
    bias = b1 @ w2[:D] + b2
    rates = torch.exp(-torch.arange(D // 2, dtype=torch.float64, device=w1.device) * (math.log(10000.0) / (D // 2)))
    out["encode_in"] = held(pack_bf16_matrix(w1 @ w2[:D], 1))
    out["encode_in_bias"] = [held((bias + torch.cat([(t * rates).sin(), (t * rates).cos()]) @ w2[D:]).float())
                             for t in times]
    out["encode_out"] = held(pack_bf16_matrix(w3, 4))
    out["encode_out_bias"] = held((b3 + get("action_head.position_embedding.weight")[:horizon].double()).float())
    (l1, b1), (l2, b2) = mlp("state_encoder.layer1"), mlp("state_encoder.layer2")
    out["state_in"], out["state_in_bias"] = held(pack_bf16_matrix(l1, 1)), held(b1.float())
    out["state_out"], out["state_out_bias"] = held(pack_bf16_matrix(l2, 2)), held(b2.float())
    return out


# ── Buffers ──────────────────────────────────────────────────────────────

class FusedBuffers:
    """Device memory a call works in: tensors by name, and :attr:`pointers`, the ``b`` of the pipeline."""

    def __init__(self, device):
        i8, bf16, fp16, fp32, i64, u8 = (torch.int8, torch.bfloat16, torch.float16, torch.float32, torch.int64,
                                         torch.uint8)
        V, T, M = P.PATCHES, P.TOKENS, P.IMAGE_TOKENS
        self.tensors: dict = {}
        b = self.pointers = {}

        def add(name, *shape, dtype):
            self.tensors[name] = t = torch.zeros(*shape, dtype=dtype, device=device)
            return t.data_ptr()

        def single(name, *shape, dtype):
            b[name] = add(name, *shape, dtype=dtype)

        def operands(name, rows, widths, columns=64):
            """INT8 codes, and scales per ``columns`` columns and row."""
            return ([add(f"{name}_codes{i}", rows, n, dtype=i8) for i, n in enumerate(widths)],
                    [add(f"{name}_scales{i}", n // columns, rows, dtype=fp32) for i, n in enumerate(widths)])

        single("pictures", P.VIEWS, P.SIDE, P.SIDE, 3, dtype=u8)
        single("pixel_values", V, P.PATCH_VALUES, dtype=fp32)
        single("patches", V, P.PATCH_VALUES, dtype=i8)
        single("v_residual", V, P.V_WIDTH, dtype=fp16)
        b["v_codes"], b["v_scales"] = operands("v", V, (P.V_WIDTH, P.V_WIDTH, P.V_WIDTH, P.V_FFN))
        single("v_stats", P.STATS_SLOTS * V * P.STATS_STRIDE, dtype=u8)
        single("v_end_stats", V * P.STATS_STRIDE, dtype=u8)
        b["v_partials"] = [add(f"v_partials{i}", 32 * 2 * 128 * 64, dtype=fp32) for i in range(P.VIEWS)]
        single("v_qkv", V, 2 * P.V_WIDTH, dtype=i8)
        single("v_values", P.V_WIDTH, V, dtype=i8)
        single("v_qkv_scales", 3 * P.V_WIDTH // P.V_HEAD, V // 16, dtype=fp32)
        b["mergers"] = []
        for i in range(len(P.TAPS) + 1):
            codes, scales = operands(f"merger{i}", M, (P.MERGED, P.MERGED))
            b["mergers"].append({"codes": codes, "scales": scales})
        b["injected"] = [add(f"injected{i}", T, P.L_WIDTH, dtype=fp16) for i in range(len(P.TAPS))]

        single("token_ids_in", T, dtype=i64)
        single("token_ids", T + 1, dtype=i64)
        b["refused"] = b["token_ids"] + 8 * T                    # not 0: the ids given were no prompt of the layout
        single("t_residual", T, P.L_WIDTH, dtype=fp16)
        single("features", T, P.L_WIDTH, dtype=fp16)
        b["t_codes"], b["t_scales"] = operands("t", T, (P.L_WIDTH, P.L_WIDTH, P.L_WIDTH, P.S_FFN), columns=32)
        single("t_qkv", T, 3 * P.L_WIDTH, dtype=bf16)
        single("t_stats", P.STATS_SLOTS * T * P.STATS_STRIDE, dtype=u8)
        single("s_stats", P.STATS_SLOTS * T * P.STATS_STRIDE, dtype=u8)
        single("t_end_stats", T * P.STATS_STRIDE, dtype=u8)
        single("head_sums", 2 * P.HEAD_SUMS, dtype=u8)
        single("t_partials", 32 * 4 * 160 * 64, dtype=fp32)

        for kind, rows in (("text", P.MAX_TEXT), ("image", M)):
            single(f"{kind}_codes", rows, P.L_WIDTH, dtype=i8)
            single(f"{kind}_scales", P.L_WIDTH // 64, rows, dtype=fp32)
            single(f"{kind}_kv", rows, P.CROSS_VALUES, dtype=bf16)
        single("state", P.ACTION_VALUES, dtype=fp32)
        self.tensors["state_in"] = self.tensors["state"]         # the graph reads the caller's state as it is
        single("state_hidden", 1024, dtype=bf16)
        single("state_features", P.A_WIDTH, dtype=fp32)
        single("actions", P.HORIZON, P.ACTION_VALUES, dtype=fp32)
        single("encoder_hidden", P.HORIZON, P.A_WIDTH, dtype=bf16)
        single("action_memory", P.ACTION_MEMORY, dtype=u8)
        single("decoder_hidden", P.HORIZON, 1024, dtype=bf16)
        self.tensors["actions_out"] = torch.zeros(1, P.HORIZON, P.ACTION_VALUES, dtype=fp32, device=device)
        b["actions_out"] = self.tensors["actions_out"].data_ptr()

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.tensors[name]


__all__ = ["FusedBuffers", "action_weights", "balanced", "dequantize_int4", "in_order_of_use", "pack_int4",
           "quantize_int4"]
