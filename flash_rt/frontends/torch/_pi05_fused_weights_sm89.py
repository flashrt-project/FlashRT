"""Weights and buffers of the fused Pi0.5 pipeline for SM89 (``pipeline_rtx_fused_sm89``).

Everything is made from the checkpoint's tensors in FP32; nothing is calibrated.
The vision tower's and the language model's products go to INT8 with one scale per
output, the action expert's to INT4: every 32 inputs of an output share a whole
number 1 .. 17, the output one FP32 scale. What a norm that was moved behind its
product multiplies by, and the action expert's modulations at every denoising step,
are computed here once.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from flash_rt.models.pi05 import pipeline_rtx_fused_sm89 as P

_MODEL = "paligemma_with_expert.paligemma."
_VISION = _MODEL + "model.vision_tower.vision_model."
_LANGUAGE = _MODEL + "model.language_model."
_ACTION = "paligemma_with_expert.gemma_expert.model."
_GROUP, _LEVELS, _TOP = 32, 7, 17
_SLAB_COLUMNS, _SLAB_INPUTS = 32, 128        # of a warp's part of an INT4 product


class Held:
    """Keeps tensors alive; called with one, returns its address."""

    def __init__(self):
        self.tensors: list = []

    def __call__(self, tensor: torch.Tensor) -> int:
        tensor = tensor.contiguous()
        self.tensors.append(tensor)
        return tensor.data_ptr()


def rotary_pairs(weight: torch.Tensor, heads: int) -> torch.Tensor:
    """A projection's outputs with the two that a rotary embedding turns together side by side."""
    n, k = weight.shape
    return weight.reshape(heads, 2, n // heads // 2, k).transpose(1, 2).reshape(n, k)


def rope_table(rows: int, device) -> torch.Tensor:
    """FP32 [rows, head / 2, (cos, sin)]."""
    rates = 1.0 / (10000 ** (torch.arange(0, P.L_HEAD, 2, dtype=torch.float64, device=device) / P.L_HEAD))
    angles = (torch.arange(rows, dtype=torch.float64, device=device)[:, None] * rates).float()
    return torch.stack([angles.cos(), angles.sin()], -1)


def balanced(matrices: list, power: float) -> tuple:
    """The matrices that read an operand with their columns divided by how much they
    weigh (to the given power), and those numbers: what writes the operand multiplies by
    them. An INT8 matrix with a scale per output then loses as much in one column as in
    another; the kernels and their time stay as they are."""
    weigh = torch.stack([m.square().mean(0) for m in matrices]).mean(0).sqrt().clamp_min(1e-8)
    by = (weigh / weigh.log().mean().exp()) ** power
    return [m / by for m in matrices], by


# ── INT8 products ────────────────────────────────────────────────────────

def quantize_int8(weight: torch.Tensor) -> tuple:
    """(INT8 [N, K], fp32 scale [N]) of a weight [N, K]."""
    scale = weight.abs().amax(1).clamp_min(1e-30) / 127
    return (weight / scale[:, None]).round().to(torch.int8), scale


def _tiles(codes: torch.Tensor, columns: int) -> torch.Tensor:
    """[N, K] in the order in which blocks with ``columns`` outputs each read them: 64 inputs at a time."""
    n, k = codes.shape
    return codes.view(n // columns, columns, k // 64, 64).transpose(1, 2)


def _in_parts(parts: int, columns: int, rest: int) -> torch.Tensor:
    """Outputs in the order of ``parts`` blocks, that have ``columns`` of the first ones and ``rest`` of the last."""
    block = torch.arange(parts)[:, None]
    return torch.cat([block * columns + torch.arange(columns),
                      parts * columns + block * rest + torch.arange(rest)], 1).flatten()


def vision_weights(get, held: Held) -> dict:
    """The vision tower's part of ``w``. ``get``: name -> the checkpoint's tensor, FP32 on the device."""
    device = get(_VISION + "post_layernorm.weight").device
    width, heads, head, columns = P.V_WIDTH, P.V_HEADS, P.V_HEAD, P.V_FFN_COLUMNS
    residual = _in_parts(16, 64, 8).to(device)                          # the residual's columns, as they lie
    hidden = _in_parts(32, 128, 8).to(device)
    attended = torch.cat([(torch.arange(heads)[:, None] * head + torch.arange(64)).flatten(),
                          (torch.arange(heads)[:, None] * head + 64 + torch.arange(head - 64)).flatten()]).to(device)

    def filled_up(x):
        return torch.cat([x, x.new_zeros(columns - x.shape[0], *x.shape[1:])])

    def product(weight, tile, order=None):
        codes, scale = quantize_int8(weight)
        if order is not None:
            codes, scale = codes[order], scale[order]
        arguments = {"weight": held(_tiles(codes, tile)), "weight_scale": held(scale), "lines": codes.numel() // 128}
        return arguments, codes.float() * scale[:, None]

    def behind_a_norm(matrices, bias, norm, tile, order=None):
        """(the product's arguments, what the norm's writer multiplies the residual by)"""
        matrices, by = balanced(matrices, 0.5)
        arguments, rounded = product(torch.cat(matrices), tile, order)
        weight, shift = get(norm + ".weight") * by, get(norm + ".bias") * by
        arguments["norm_c1"] = held(rounded @ weight)
        arguments["norm_c2"] = held(rounded @ shift + (bias if order is None else bias[order]))
        return arguments, held(weight[residual])

    # Pixels p stand for 2 p / 255 - 1; the products take p - 128 in two INT8 halves of the weights.
    kernel = get(_VISION + "embeddings.patch_embedding.weight").permute(0, 2, 3, 1).reshape(width, -1)[residual]
    bias = get(_VISION + "embeddings.patch_embedding.bias")[residual]
    scaled = kernel * (2 / 255)
    scale = scaled.abs().amax(1) / (127 * 256 + 127)
    whole = (scaled / scale[:, None]).round().clamp(-32639, 32639).int()
    low = ((whole + 128) & 255) - 128
    codes = torch.cat([F.pad(x, (0, 640 - x.shape[1])) for x in ((whole - low) // 256, low)], 1).to(torch.int8)
    position = get(_VISION + "embeddings.position_embedding.weight").repeat(P.VIEWS, 1)[:, residual]
    cells = position.view(P.PATCHES // 16, 2, 8, width // 8, 4, 2).permute(0, 3, 2, 4, 1, 5)
    w = {"patch_embed": {
        "weight": held(_tiles(codes, 72)), "weight_scale": held(scale), "position": held(cells.half()),
        "bias": held(bias + (256 / 255 - 1) * kernel.sum(1)),
        "input_scale": held(torch.tensor([256.0] * 10 + [1.0] * 10, device=device).repeat_interleave(P.PATCHES))}}

    w["layers"] = []
    for i in range(P.V_LAYERS):
        at = f"{_VISION}encoder.layers.{i}."
        qkv, norm1 = behind_a_norm([get(f"{at}self_attn.{x}_proj.weight") for x in "qkv"],
                                   torch.cat([get(f"{at}self_attn.{x}_proj.bias") for x in "qkv"]),
                                   at + "layer_norm1", 216)
        o, _ = product(get(at + "self_attn.out_proj.weight")[:, attended], 72, residual)
        up, norm2 = behind_a_norm([filled_up(get(at + "mlp.fc1.weight"))], filled_up(get(at + "mlp.fc1.bias")),
                                  at + "layer_norm2", 136, hidden)
        down, _ = product(filled_up(get(at + "mlp.fc2.weight").T).T, 144, residual)
        o["bias"] = held(get(at + "self_attn.out_proj.bias")[residual])
        down["bias"] = held(get(at + "mlp.fc2.bias")[residual])
        w["layers"].append({"qkv": qkv, "o": o, "up": up, "down": down, "norm1": norm1, "norm2": norm2})
    projector = _MODEL + "model.multi_modal_projector.linear."
    w["project"], w["end_norm"] = behind_a_norm([get(projector + "weight")], get(projector + "bias"),
                                                _VISION + "post_layernorm", 128)
    return w


def language_weights(get, held: Held) -> list:
    """The language model's part of ``w``: its layers."""
    layers = []
    for i in range(P.L_LAYERS):
        at = f"{_LANGUAGE}layers.{i}."
        q, k, v, o = (get(f"{at}self_attn.{x}_proj.weight") for x in "qkvo")
        gate, up, down = (get(f"{at}mlp.{x}_proj.weight") for x in ("gate", "up", "down"))
        (q, k, v), by1 = balanced([rotary_pairs(q, P.L_HEADS), rotary_pairs(k, 1), v], 1.0)
        (o,), by_o = balanced([o], 1.0)
        (gate, up), by2 = balanced([gate, up], 1.0)
        (down,), by_down = balanced([down], 1.0)

        def product(codes, scale, columns):
            return {"weight": held(_tiles(codes, columns)), "weight_scale": held(scale)}

        codes, scale = quantize_int8(torch.cat([q, k, v]))
        scale[:P.L_WIDTH] *= P.LOG2E / math.sqrt(P.L_HEAD)              # queries: the softmax takes powers of two
        layer = {"qkv": product(codes, scale, 64), "o": product(*quantize_int8(o), 64), "o_weight": held(by_o),
                 "norm1": held((1 + get(at + "input_layernorm.weight")) * by1),
                 "norm2": held((1 + get(at + "post_attention_layernorm.weight")) * by2)}
        codes, scale = quantize_int8(torch.cat([gate, up]))
        scale[P.L_FFN:] *= by_down
        order = torch.arange(2 * P.L_FFN, device=codes.device).view(2, -1, 8, 8).permute(1, 2, 0, 3).flatten()
        layer["up"] = product(codes[order], scale[order], 128)          # eight gates, their eight ups
        layer["down"] = product(*quantize_int8(down), 128)
        layers.append(layer)
    return layers


# ── The action expert ────────────────────────────────────────────────────

def quantize_int4(weight: torch.Tensor) -> tuple:
    """(codes -7 .. 7 [N, K], numbers 1 .. 17 [N, K / 32], scale [N]) of a [N, K]
    matrix: of a few scales per output the one with the least squared error."""
    n, k = weight.shape
    x = weight.view(n, k // _GROUP, _GROUP)
    largest = x.abs().amax(-1)
    best = least = None
    for top in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
        unit = largest.amax(-1, keepdim=True).clamp_min(1e-30) * top / (_LEVELS * _TOP)
        numbers = (largest * top / _LEVELS / unit).round().clamp(1, _TOP)
        step = (unit * numbers)[..., None]
        codes = (x / step).round().clamp(-_LEVELS, _LEVELS)
        error = (codes * step - x).square().sum((1, 2))
        found = [codes, numbers, unit[:, 0]]
        if best is None:
            best, least = found, error
        else:
            better = error < least
            best = [torch.where(better.view(-1, *[1] * (a.dim() - 1)), a, b) for a, b in zip(found, best)]
            least = torch.minimum(error, least)
    return best[0].view(n, k).to(torch.int8), best[1].to(torch.uint8), best[2]


def _slab_order(slabs: int, blocks: int, part) -> torch.Tensor:
    """[slab][block][warp] -> which 32 outputs and which 128 inputs lie there."""
    return torch.tensor([[[part(s, b, w) for w in range(8)] for b in range(blocks)] for s in range(slabs)])


def _slab_orders() -> tuple:
    """Of queries, keys and values; the attention's output; the FFN's gate and up; its down."""
    return (_slab_order(1, 80, lambda s, b, w: (b, w)),
            _slab_order(1, 64, lambda s, b, w: (b // 4 * 2 + w // 4, b % 4 * 4 + w % 4)),
            _slab_order(4, 64, lambda s, b, w: (b * 4 + s, w)),
            _slab_order(2, 64, lambda s, b, w: (b // 4 * 2 + s, b % 4 * 8 + w)))


def pack_int4(codes: torch.Tensor, numbers: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Codes and numbers in the order of ``pi05_sm89_action.cuh``, bytes."""
    n, k = codes.shape
    rows, runs = n // _SLAB_COLUMNS, k // _SLAB_INPUTS
    x = (codes + 8).to(torch.uint8).view(rows, 4, 8, runs, 4, 2, 4, 4)
    x = x[..., 0, :, :] | x[..., 1, :, :] << 4
    x = x.permute(0, 3, 1, 2, 5, 4, 6).reshape(rows, runs, -1)
    beside = numbers.view(rows, 4, 8, runs, 4).permute(0, 3, 2, 1, 4).reshape(rows, runs, -1)
    order = order.to(codes.device)
    return torch.cat([x, beside], -1)[order[..., 0], order[..., 1]].flatten()


def modulations(get, steps: int) -> list:
    """Per denoising step: ([(scale, shift, gate) of both norms] of every layer, (scale, shift) of the last norm)."""
    device = get("time_mlp_in.bias").device
    periods = 4e-3 * (4.0 / 4e-3) ** torch.linspace(0, 1, P.A_WIDTH // 2, dtype=torch.float64, device=device)

    def linear(x, name):
        return F.linear(x, get(name + ".weight"), get(name + ".bias"))

    out = []
    for step in range(steps):
        angles = (1.0 - step / steps) / periods * 2 * math.pi
        x = torch.cat([angles.sin(), angles.cos()]).float()
        x = F.silu(linear(F.silu(linear(x, "time_mlp_in")), "time_mlp_out"))
        layers = [[linear(x, f"{_ACTION}layers.{i}.{norm}.dense").chunk(3)
                   for norm in ("input_layernorm", "post_attention_layernorm")] for i in range(P.A_LAYERS)]
        out.append((layers, linear(x, _ACTION + "norm.dense").chunk(3)[:2]))
    return out


def action_weights(get, held: Held, *, steps: int) -> dict:
    """The action expert's part of ``w``."""
    orders, styles = _slab_orders(), modulations(get, steps)
    device = styles[0][1][0].device
    # Gates and ups of 64 units next to each other
    order = torch.arange(2 * P.A_FFN, device=device).view(2, -1, 64).transpose(0, 1).flatten()
    constants, packed = torch.zeros(steps, P.A_LAYERS, P.ACTION_CONSTANTS, device=device), []
    turned = torch.ones(P.L_WIDTH + 2 * P.L_HEAD, device=device)
    turned[:P.L_WIDTH] = P.LOG2E / math.sqrt(P.L_HEAD)                  # queries
    for i in range(P.A_LAYERS):
        at = f"{_ACTION}layers.{i}."
        q, k, v, o = (get(f"{at}self_attn.{x}_proj.weight") for x in "qkvo")
        qkv = torch.cat([rotary_pairs(q, P.L_HEADS), rotary_pairs(k, 1), v])
        gate_up = torch.cat([get(f"{at}mlp.{x}_proj.weight") for x in ("gate", "up")])[order]
        parts = [quantize_int4(m) for m in (qkv, o, gate_up, get(at + "mlp.down_proj.weight"))]
        packed += [pack_int4(codes, numbers, order_) for (codes, numbers, _), order_ in zip(parts, orders)]
        s_qkv, s_o, s_up, s_down = (scale for _, _, scale in parts)
        for step, (layers, end) in enumerate(styles):
            (_, shift1, gate1), (scale2, shift2, gate2) = layers[i]
            after = layers[i + 1][0][0] if i + 1 < P.A_LAYERS else end[0]
            constants[step, i] = torch.cat([s_qkv * turned, (qkv @ shift1) * turned, s_o * gate1, 1 + scale2, s_up,
                                            gate_up @ shift2, s_down * gate2, 1 + after])
    weight = torch.cat(packed)
    assert weight.numel() == P.A_LAYERS * P.ACTION_LAYER_BYTES
    out, out_bias = get("action_out_proj.weight"), get("action_out_proj.bias")
    return {"weight": held(weight), "constants": held(constants),
            "first_norm_weight": held(torch.stack([1 + layers[0][0][0] for layers, _ in styles])),
            "in_weight": held(get("action_in_proj.weight")), "in_bias": held(get("action_in_proj.bias")),
            "out_weight": held(out), "out_bias": held(torch.stack([end[1] @ out.T + out_bias for _, end in styles]))}


# ── Buffers ──────────────────────────────────────────────────────────────

class FusedBuffers:
    """What the launches of a call read and write. ``shared``: addresses that every
    prompt uses; :meth:`of`: those of a prompt length's layout, made on first use."""

    def __init__(self, device):
        self.device, self.tensors, self._layouts = device, [], {}
        rows, new = P.PATCHES, self._new
        b = self.shared = {
            "pictures": new(P.PICTURE_BYTES), "patches": new(20 * rows * 64), "v_residual": new(rows * P.V_WIDTH * 2),
            "v_stats": new(P.V_STATS_SLOTS * rows * P.STATS_STRIDE),
            "v_partials": new(P.V_PARTIALS * rows * P.V_WIDTH * 2),
            "v_tails_attention": new(2 * rows * 32), "v_tails_o": new(2 * rows * 32), "v_tails_up": new(4 * rows * 32),
            "v_tails_down": new(2 * rows * 32), "v_query_key": new(32 * rows * 80), "v_values": new(P.V_WIDTH * rows),
            "v_attention_scales": new(3 * P.V_HEADS * rows // 16 * 4),
            "noise": new(P.ACTION_BYTES), "actions": new(P.ACTION_BYTES), "action_memory": new(P.ACTION_MEMORY),
            "refused": new(16)}
        for name, width in (("normed1", P.V_WIDTH), ("normed2", P.V_WIDTH), ("attended", P.V_WIDTH),
                            ("hidden", P.V_FFN_COLUMNS)):
            b[f"v_{name}"], b[f"v_{name}_scales"] = new(rows * width), new(rows * (width // 64) * 4)

    def _new(self, size: int) -> int:
        self.tensors.append(torch.zeros(size, dtype=torch.uint8, device=self.device))
        return self.tensors[-1].data_ptr()

    def of(self, text_tokens: int) -> dict:
        """All addresses, for prompts of ``text_tokens`` tokens; ``prefix_rows``: the tensor at ``prefix``."""
        cells, tiles = layout = P.language_tiles(text_tokens)
        if layout not in self._layouts:
            rows, new = tiles * cells * 16, self._new
            scales = (rows + 128 * tiles) * 4                           # of a block of columns, with a tile's gaps
            prefix = torch.zeros(rows, P.L_WIDTH, dtype=torch.float16, device=self.device)
            key_bytes, value_bytes = rows * P.L_HEAD + 8192, (rows // 32 + 2) * 8192
            b = {"prefix_rows": prefix, "prefix": prefix.data_ptr(), "l_residual": new(rows * P.L_WIDTH * 2),
                 "l_stats": new(P.L_STATS_SLOTS * rows * P.STATS_STRIDE),
                 "l_partials_o": new(P.L_PARTIALS * rows * P.L_WIDTH * 2),
                 "l_partials_down": new(P.L_PARTIALS * rows * P.L_WIDTH * 2),
                 "l_query": new(rows * P.L_WIDTH), "l_query_scales": new(4 * P.L_HEADS * P.SCALE_CELLS * 4),
                 "key_bytes": key_bytes, "value_bytes": value_bytes, "key": new(P.L_LAYERS * key_bytes),
                 "value": new(P.L_LAYERS * value_bytes), "key_scale": new(P.L_LAYERS * 4 * P.SCALE_CELLS * 4),
                 "value_scale": new(P.L_LAYERS * 4 * P.SCALE_CELLS * 4)}
            for name, width, columns in (("normed1", P.L_WIDTH, 64), ("normed2", P.L_WIDTH, 256),
                                         ("attended", P.L_WIDTH, 64), ("hidden", P.L_FFN, 64)):
                b[f"l_{name}"], b[f"l_{name}_scales"] = new(rows * width), new(width // columns * scales)
            self._layouts[layout] = b
        return {**self.shared, **self._layouts[layout]}


__all__ = ["FusedBuffers", "Held", "action_weights", "balanced", "language_weights", "modulations", "pack_int4",
           "quantize_int4", "quantize_int8", "rope_table", "rotary_pairs", "vision_weights"]
