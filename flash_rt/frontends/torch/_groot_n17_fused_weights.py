"""Weights and buffers of the fused GR00T N1.7 pipeline (``pipeline_rtx_fused``).

Everything is made from the checkpoint's BF16 tensors. The backbone's products
go to INT8 by rounding to the nearest step, one scale per output; the action
head's NVFP4 weights are the ones the NVFP4 frontend quantizes. What a norm that
was moved behind its product multiplies by is computed in fp64 and rounded once,
as are the encoder / decoder layers merged where nothing nonlinear lies between
them.
"""

from __future__ import annotations

import torch

from flash_rt.models.groot_n17 import pipeline_rtx_fused as P

_VISION = "backbone.model.model.visual."
_LANGUAGE = "backbone.model.model.language_model.layers.{}."
_SELF_ATTENTION = "action_head.vl_self_attention.transformer_blocks.{}."
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class _Held:
    """Keeps tensors alive; called with one, returns its address."""

    def __init__(self):
        self.tensors: list = []

    def __call__(self, tensor: torch.Tensor) -> int:
        tensor = tensor.contiguous()
        self.tensors.append(tensor)
        return tensor.data_ptr()


# ── INT8 products ────────────────────────────────────────────────────────

def quantize_int8(weight: torch.Tensor) -> tuple:
    """(INT8 [N, K], fp32 scale [N]) of a weight [N, K]."""
    weight = weight.float()
    scale = (weight.abs().amax(1) / 127).clamp_min(1e-12)
    return (weight / scale[:, None]).round().to(torch.int8), scale


def rotary_pairs(heads: int, width: int) -> torch.Tensor:
    """Output order in which the two dims a rotary embedding turns together
    (``i`` and ``i + width / 2`` of a head) lie side by side."""
    half = torch.arange(width // 2)
    pairs = torch.stack([half, half + width // 2], 1).view(-1)
    return (torch.arange(heads)[:, None] * width + pairs[None]).view(-1)


def _product(held: _Held, weight, bias=None, order=None) -> dict:
    codes, scale = quantize_int8(weight)
    if order is not None:
        codes, scale = codes[order], scale[order]
    bias = torch.zeros_like(scale) if bias is None else bias.float()
    return {"weight": held(codes), "weight_scale": held(scale), "bias": held(bias)}


def _normed_product(held: _Held, weight, bias, norm_weight, norm_bias, order=None) -> dict:
    """An INT8 product behind a LayerNorm: ``W w`` and ``W t + b``."""
    codes, scale = quantize_int8(weight)
    rounded = codes.double() * scale.double()[:, None]
    c1 = rounded @ norm_weight.double()
    c2 = rounded @ norm_bias.double() + bias.double()
    if order is not None:
        codes, scale, c1, c2 = codes[order], scale[order], c1[order], c2[order]
    return {"weight": held(codes), "weight_scale": held(scale),
            "norm_c1": held(c1.float()), "norm_c2": held(c2.float())}


def _side_by_side(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Eight outputs of the gate, eight of the other factor, and so on."""
    n = gate.shape[0]
    return torch.stack([gate.view(n // 8, 8, *gate.shape[1:]), up.view(n // 8, 8, *up.shape[1:])], 1).reshape(
        2 * n, *gate.shape[1:])


def rope_table(cos: torch.Tensor, sin: torch.Tensor, rows: int) -> torch.Tensor:
    """fp32 [rows + 1][head dim / 2][cos, sin] from the tables of the rows
    there are; the others and the last one, which values take, do not rotate."""
    half = cos.shape[-1] // 2
    table = torch.zeros(rows + 1, half, 2, dtype=torch.float32, device=cos.device)
    table[..., 0] = 1
    table[:cos.shape[0], :, 0], table[:cos.shape[0], :, 1] = cos[:, :half].float(), sin[:, :half].float()
    return table


def _patch_embedding(kernel: torch.Tensor, bias: torch.Tensor) -> tuple:
    """({weight, weight_scale, bias}, the operand's scales) of the product
    that embeds the patches.

    Both temporal halves of a patch are the same picture, so their weights are
    added. A pixel enters as ``q = pixel - 128``, exact; its value is
    ``(2 q + 1) / 255``. A weight takes two bytes, ``scale (high + low / 254)``,
    so that a patch is its 768 pixels twice."""
    kernel = kernel.double().sum(2).reshape(P.V_WIDTH, P.PATCH_VALUES // 2)
    scale = kernel.abs().amax(1) / 127
    high = (kernel / scale[:, None]).round()
    low = ((kernel / scale[:, None] - high) * 254).round().clamp(-127, 127)
    halves = torch.ones(P.PATCH_VALUES // 64, P.PATCHES, dtype=torch.float32, device=kernel.device)
    halves[P.PATCH_VALUES // 128:] = 1.0 / 254
    return {"weight": torch.cat([high, low], 1).to(torch.int8), "weight_scale": (scale * 2 / 255).float(),
            "bias": (kernel.sum(1) / 255 + bias.double()).float()}, halves


def backbone_weights(get, held: _Held, *, position: torch.Tensor, vit_cos, vit_sin) -> dict:
    """The backbone's part of ``w``. ``get``: name -> the checkpoint's tensor
    on the device; ``position``: the vision tower's position embedding on the
    grid of the views, [512, 1024]."""
    device = position.device

    def weight_bias(name):
        return get(f"{name}.weight"), get(f"{name}.bias")

    out = {}
    out["patch_embed"], scales = _patch_embedding(*weight_bias(_VISION + "patch_embed.proj"))
    out["patch_embed"] = {name: held(tensor) for name, tensor in out["patch_embed"].items()}
    out["patch_scales"] = held(scales)
    out["position"] = held(position.half())
    out["pixel_taps"] = held(torch.tensor(P.pixel_taps(), dtype=torch.int32, device=device))

    out["vit_rope"] = held(rope_table(vit_cos, vit_sin, P.PATCHES))
    turned = rotary_pairs(P.V_HEADS, P.V_HEAD)
    order = torch.cat([turned, turned + P.V_WIDTH, torch.arange(P.V_WIDTH) + 2 * P.V_WIDTH]).to(device)
    out["vit"] = []
    for i in range(P.V_LAYERS):
        block = f"{_VISION}blocks.{i}."
        norm1, norm2 = weight_bias(block + "norm1"), weight_bias(block + "norm2")
        out["vit"].append({
            "norm1": held(norm1[0].float()), "norm2": held(norm2[0].float()),
            "qkv": _normed_product(held, *weight_bias(block + "attn.qkv"), *norm1, order),
            "o": _product(held, *weight_bias(block + "attn.proj")),
            "ffn_up": _normed_product(held, *weight_bias(block + "mlp.linear_fc1"), *norm2),
            "ffn_down": _product(held, *weight_bias(block + "mlp.linear_fc2"))})

    out["mergers"] = []
    for name in [f"deepstack_merger_list.{t}" for t in range(len(P.TAPS))] + ["merger"]:
        norm = weight_bias(f"{_VISION}{name}.norm")
        out["mergers"].append({
            "norm": {"norm_weight": held(norm[0].float()), "norm_bias": held(norm[1].float())},
            "fc1": _product(held, *weight_bias(f"{_VISION}{name}.linear_fc1")),
            "fc2": _product(held, *weight_bias(f"{_VISION}{name}.linear_fc2"))})

    query, key = rotary_pairs(P.L_HEADS, P.L_HEAD), rotary_pairs(P.L_KV_HEADS, P.L_HEAD)
    order = torch.cat([query, key + P.L_WIDTH, torch.arange(P.L_WIDTH // 2) + 3 * P.L_WIDTH // 2]).to(device)
    out["llm"] = []
    for i in range(P.L_LAYERS):
        layer = _LANGUAGE.format(i)
        qkv = _product(held, torch.cat([get(f"{layer}self_attn.{x}_proj.weight") for x in "qkv"]), order=order)
        head_norms = torch.cat([get(f"{layer}self_attn.q_norm.weight").float().repeat(P.L_HEADS),
                                get(f"{layer}self_attn.k_norm.weight").float().repeat(P.L_KV_HEADS),
                                torch.ones(P.L_WIDTH // 2, dtype=torch.float32, device=device)])[order]
        (gate, gate_scale), (up, up_scale) = (quantize_int8(get(f"{layer}mlp.{x}_proj.weight")) for x in ("gate", "up"))
        out["llm"].append({
            "norm1": held(get(f"{layer}input_layernorm.weight").float()),
            "norm2": held(get(f"{layer}post_attention_layernorm.weight").float()),
            "qkv": {"weight": qkv["weight"], "weight_scale": qkv["weight_scale"], "head_norm_weight": held(head_norms)},
            "o": _product(held, get(f"{layer}self_attn.o_proj.weight")),
            "ffn_up": {"weight": held(_side_by_side(gate, up)),
                       "weight_scale": held(_side_by_side(gate_scale, up_scale))},
            "ffn_down": _product(held, get(f"{layer}mlp.down_proj.weight"))})

    norm = weight_bias("action_head.vlln")
    out["vlln"] = {"norm_weight": held(norm[0].float()), "norm_bias": held(norm[1].float())}
    out["vlsa"] = []
    for i in range(P.S_LAYERS):
        block = _SELF_ATTENTION.format(i)
        norm1, norm3 = weight_bias(block + "norm1"), weight_bias(block + "norm3")
        qkv = [torch.cat(parts) for parts in zip(*(weight_bias(f"{block}attn1.to_{x}") for x in "qkv"))]
        out["vlsa"].append({
            "norm1": held(norm1[0].float()), "norm2": held(norm3[0].float()),
            "qkv": _normed_product(held, *qkv, *norm1),
            "o": _product(held, *weight_bias(block + "attn1.to_out.0")),
            "ffn_up": _normed_product(held, *weight_bias(block + "ff.net.0.proj"), *norm3),
            "ffn_down": _product(held, *weight_bias(block + "ff.net.2"))})
    return out


# ── The action head: NVFP4 products, BF16 encoder and decoder ────────────

def unpack_nvfp4_weight(packed: torch.Tensor, sf_packed: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """fp64 [N, K] values (without the global scale) of a weight packed by
    ``nvfp4_skinny_pack_weight``: tiles of 8 columns by 128 of K, inside a tile
    the codes and scales in the order the tensor-core fragments read them."""
    codes = packed.view(n // 8, k // 128, 8, 4, 2, 2, 4)              # tile, chunk, column, lane, half, word, byte
    codes = codes.permute(0, 2, 1, 4, 5, 3, 6).reshape(n, k // 2).long()
    values = torch.tensor(_E2M1, device=packed.device, dtype=torch.float64)
    values = torch.stack([values[codes & 15], values[codes >> 4]], -1).reshape(n, k)
    sf = sf_packed.view(n // 8, k // 128, 8, 8).permute(0, 2, 1, 3).reshape(n, k // 16).int()
    exponent, mantissa = sf >> 3, (sf & 7).double()                   # UE4M3
    scale = torch.where(exponent == 0, mantissa / 8 * 2.0 ** -6, (1 + mantissa / 8) * torch.exp2(exponent.double() - 7))
    return values * scale.repeat_interleave(16, 1)


def pack_bf16_matrix(w_kn: torch.Tensor, groups: int, columns: int = 8) -> torch.Tensor:
    """A [K, N] matrix as the BF16 encoder / decoder kernels read it: K dealt
    to ``groups`` groups of warps and filled up to whole tiles of 16, N to
    ``columns``; the padding is zero."""
    k, n = w_kn.shape
    chunks, n_padded = -(-k // (16 * groups)) * groups, -(-n // columns) * columns
    padded = torch.zeros(n_padded, chunks * 16, dtype=torch.bfloat16, device=w_kn.device)
    padded[:n, :k] = w_kn.T.float().bfloat16()
    return padded.view(n_padded // 8, 8, chunks, 2, 4, 2).permute(0, 2, 1, 4, 3, 5).contiguous()


def norm_constants(weight: torch.Tensor, global_scale: float, bias: torch.Tensor, modulations) -> list:
    """(``W (1 + s)``, ``W t + b``), fp32 [N] each, per ``(scale, shift)``
    (``None``: no modulation) of a product behind a norm."""
    out = []
    for scale, shift in modulations:
        ones = torch.ones(weight.shape[1], dtype=torch.float64, device=weight.device)
        c1 = weight @ (ones if scale is None else 1 + scale.double().view(-1)) * global_scale
        c2 = bias.double() + (0 if shift is None else weight @ shift.double().view(-1) * global_scale)
        out.append((c1.float(), c2.float()))
    return out


def action_weights(held: _Held, *, sites: dict, scales, shifts, mlp: dict, position, time_embeddings, out_scales,
                   out_shifts) -> dict:
    """The action head's part of ``w``.

    Args:
        sites: ``qkv``, ``q``, ``o``, ``ff_up``, ``ff_down``: per layer
            ``(w_packed, sf_packed, w_gs, bias)`` tensors.
        scales, shifts: per step the 32 AdaLN scale / shift vectors.
        mlp: the encoder / decoder weights ([K, N], BF16) by the frontend's
            names, ``position`` the position embedding [40, 1536].
        time_embeddings: per step the encoder's timestep embedding [1536].
        out_scales, out_shifts: per step the output norm's modulation.
    """
    steps, D = len(scales), P.A_WIDTH

    def pair(constants):
        return {"norm_c1": held(constants[0]), "norm_c2": held(constants[1])}

    def behind_norm(site, n, modulations):
        packed, sf_packed, global_scale, bias = site
        weight = unpack_nvfp4_weight(packed, sf_packed, n, D)
        return [pair(c) for c in norm_constants(weight, float(global_scale), bias, modulations)]

    out = {kind: [dict(zip(("weight", "weight_sf", "weight_gs", "bias"), map(held, site))) for site in entries]
           for kind, entries in sites.items()}
    attention = [behind_norm(sites["qkv" if li % 2 else "q"][li // 2], 3 * D if li % 2 else D,
                             [(scales[s][li], shifts[s][li]) for s in range(steps)]) for li in range(P.A_LAYERS)]
    out["attention_norm"] = [[attention[li][s] for li in range(P.A_LAYERS)] for s in range(steps)]
    out["ffn_norm"] = [behind_norm(site, P.A_FFN, [(None, None)])[0] for site in sites["ff_up"]]
    out["scale_msa"] = [[held(t) for t in scales[s]] for s in range(steps)]

    w = {name: t.double() for name, t in mlp.items()}
    # Output projection and first decoder layer; the output norm's scale goes into the matrix.
    decode = w["po2"] @ w["dec_l1"]
    decode_bias = w["po2b"].view(-1) @ w["dec_l1"] + w["dec_l1b"].view(-1)
    out["decode_in"], out["decode_in_norm"] = [], []
    for scale, shift in zip(out_scales, out_shifts):
        matrix = (decode * (1 + scale.double().view(-1))[:, None]).float().bfloat16().double()
        out["decode_in"].append(held(pack_bf16_matrix(matrix, 2)))
        out["decode_in_norm"].append(pair((
            matrix.sum(0).float(), (shift.double().view(-1) @ decode + decode_bias).float())))
    decode_out_bias = torch.zeros(5 * 32, dtype=torch.float32, device=position.device)     # filled up to whole blocks
    decode_out_bias[:w["dec_l2b"].numel()] = w["dec_l2b"].view(-1).float()
    out["decode_out"], out["decode_out_bias"] = held(pack_bf16_matrix(w["dec_l2"], 2, 32)), held(decode_out_bias)
    # First two encoder layers: the action half of the second one's input; the timestep half is a constant.
    actions_half, time_half = w["ae_W2"][:D], w["ae_W2"][D:]
    bias = w["ae_b1"].view(-1) @ actions_half + w["ae_b2"].view(-1)
    out["encode_in"] = held(pack_bf16_matrix(w["ae_W1"] @ actions_half, 1))
    out["encode_in_bias"] = [held((bias + t.double().view(-1) @ time_half).float()) for t in time_embeddings]
    out["encode_out"] = held(pack_bf16_matrix(w["ae_W3"], 2))
    out["encode_out_bias"] = held((w["ae_b3"].view(1, -1) + position.double()).float())
    return out


# ── Buffers ──────────────────────────────────────────────────────────────

class FusedBuffers:
    """Device memory a call works in: tensors by name, and :attr:`pointers`,
    the ``b`` of the pipeline."""

    def __init__(self, device):
        i8, bf16, fp16, fp32, i32, i64, u8 = (torch.int8, torch.bfloat16, torch.float16, torch.float32, torch.int32,
                                              torch.int64, torch.uint8)
        V, T, M = P.PATCHES, P.TOKENS, P.IMAGE_TOKENS
        self.tensors: dict = {}

        def zeros(*shape, dtype):
            return torch.zeros(*shape, dtype=dtype, device=device)

        def add(name, *shape, dtype):
            self.tensors[name] = t = zeros(*shape, dtype=dtype)
            return t.data_ptr()

        def operands(name, rows, widths, columns=64):
            """INT8 codes, and scales per ``columns`` columns and row."""
            return ([add(f"{name}_codes{i}", rows, n, dtype=i8) for i, n in enumerate(widths)],
                    [add(f"{name}_scales{i}", n // columns, rows, dtype=fp32) for i, n in enumerate(widths)])

        def exchange(name, blocks_columns, box_rows, box_columns, parts, warps):
            """What the ``parts`` blocks of a tile hand each other."""
            blocks = blocks_columns * parts
            return (add(f"{name}_partials", blocks * box_rows * box_columns, dtype=fp32),
                    add(f"{name}_partial_flags", blocks * parts * warps, dtype=i32))

        b = self.pointers = {}
        b["pictures"] = add("pictures", P.VIEWS, P.SIDE, P.SIDE, 3, dtype=u8)
        b["patches"] = add("patches", V, P.PATCH_VALUES, dtype=i8)
        b["v_residual"] = add("v_residual", V, P.V_WIDTH, dtype=fp16)
        b["v_codes"], b["v_scales"] = operands("v", V, (P.V_WIDTH, P.V_WIDTH, P.V_WIDTH, P.V_FFN))
        b["v_stats"] = add("v_stats", P.STATS_SLOTS * V * P.STATS_STRIDE, dtype=u8)
        b["v_end_stats"] = add("v_end_stats", V * P.STATS_STRIDE, dtype=u8)
        b["v_tile_words"] = add("v_tile_words", 5 * P.V_LAYERS * P.VIEWS * P.TILE_WORDS, dtype=u8)
        b["v_partials"], b["v_partial_flags"] = zip(*(exchange(f"v{i}", 8 * 4, 64, 128, 2, 8) for i in range(P.VIEWS)))
        b["mergers"] = []
        for i in range(len(P.TAPS) + 1):
            codes, scales = operands(f"merger{i}", M, (P.MERGED, P.MERGED))
            b["mergers"].append({"codes": codes, "scales": scales})
        b["injected"] = [add(f"injected{i}", T, P.L_WIDTH, dtype=fp16) for i in range(len(P.TAPS))]

        b["t_residual"] = add("t_residual", T, P.L_WIDTH, dtype=fp16)
        b["features"] = add("features", T, P.L_WIDTH, dtype=fp16)
        b["t_codes"], b["t_scales"] = operands("t", T, (P.L_WIDTH, P.L_WIDTH, P.L_WIDTH, P.S_FFN), columns=32)
        b["t_qkv"] = add("t_qkv", T, 3 * P.L_WIDTH, dtype=bf16)
        b["t_stats"] = add("t_stats", P.STATS_SLOTS * T * P.STATS_STRIDE, dtype=u8)
        b["s_stats"] = add("s_stats", P.STATS_SLOTS * T * P.STATS_STRIDE, dtype=u8)
        b["t_end_stats"] = add("t_end_stats", T * P.STATS_STRIDE, dtype=u8)
        b["head_sums"] = add("head_sums", 2 * T * P.HEAD_SUMS_ROW, dtype=u8)
        b["t_partials"], b["t_partial_flags"] = exchange("t", 32, 160, 64, 5, 8)

        b["text_operand"] = add("text_operand", P.MAX_TEXT, P.L_WIDTH // 2, dtype=u8)
        b["text_operand_sf"] = add("text_operand_sf", P.MAX_TEXT, P.L_WIDTH // 16, dtype=u8)
        b["text_kv"] = add("text_kv", P.MAX_TEXT, P.CROSS_VALUES, dtype=bf16)
        b["image_operand"] = add("image_operand", M, P.L_WIDTH // 2, dtype=u8)
        b["image_operand_sf"] = add("image_operand_sf", M, P.L_WIDTH // 16, dtype=u8)
        b["image_kv"] = add("image_kv", M, P.CROSS_VALUES, dtype=bf16)

        rows, padded = P.ACTION_ROWS, P.ACTION_ROWS_PADDED
        b["state"] = add("state", 1, -(-P.STATE_BYTES // 16) * 8, dtype=bf16)            # whole units of 16 bytes
        b["state_hidden"] = add("state_hidden", 1, 1024, dtype=bf16)
        b["state_features"] = add("state_features", 1, P.A_WIDTH, dtype=bf16)
        b["actions"] = add("actions", P.HORIZON, P.ACTION_VALUES, dtype=bf16)
        b["a_residual"] = add("a_residual", rows, P.A_WIDTH, dtype=bf16)
        b["a_attention"] = add("a_attention", P.OPERAND_COPIES * P.OPERAND_BYTES, dtype=u8)
        b["a_operand"] = add("a_operand", P.OPERAND_COPIES * P.OPERAND_BYTES, dtype=u8)
        b["a_ffn"] = add("a_ffn", padded * P.A_FFN * 9 // 16, dtype=u8)                  # rows past the last stay zero
        b["a_qkv"] = add("a_qkv", rows, 3 * P.A_WIDTH, dtype=bf16)
        b["encoder_hidden"] = add("encoder_hidden", P.HORIZON, P.A_WIDTH, dtype=bf16)
        b["decoder_hidden"] = add("decoder_hidden", P.HORIZON, 1024, dtype=bf16)
        b["a_stats"] = add("a_stats", P.ACTION_STATS_SLOTS * rows * P.STATS_STRIDE, dtype=u8)
        b["zeros"] = add("zeros", P.A_WIDTH, dtype=bf16)
        # What a call on the device takes and gives, as it comes; the graph converts it.
        b["pixel_values"] = add("pixel_values", V, P.PATCH_VALUES, dtype=fp32)
        b["token_ids_in"] = add("token_ids_in", T, dtype=i64)
        b["state_in"] = add("state_in", P.ACTION_VALUES, dtype=fp32)
        b["actions_out"] = add("actions_out", 1, P.HORIZON, P.ACTION_VALUES, dtype=fp32)
        b["token_ids"] = add("token_ids", T + 1, dtype=i64)
        b["refused"] = b["token_ids"] + 8 * T                      # behind them: whether one was outside the vocabulary
        # Last on purpose: in front of the others these make a call a few microseconds slower.
        b["v_qkv"] = [add(f"v_qkv{i}", V, 2 * P.V_WIDTH, dtype=i8) for i in range(2)]             # queries, keys
        b["v_values"] = [add(f"v_values{i}", P.V_WIDTH, V, dtype=i8) for i in range(2)]
        b["v_qkv_scales"] = [add(f"v_qkv_scales{i}", 3 * P.V_WIDTH // P.V_HEAD, V // 16, dtype=fp32) for i in range(2)]
        self.tensors["one"] = torch.ones(1, dtype=torch.float32, device=device)
        b["one"] = self.tensors["one"].data_ptr()

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.tensors[name]


__all__ = ["FusedBuffers", "action_weights", "backbone_weights", "norm_constants", "pack_bf16_matrix",
           "quantize_int8", "rope_table", "rotary_pairs", "unpack_nvfp4_weight"]
