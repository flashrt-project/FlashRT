"""Weights and constants of the fused NVFP4 Pi0.5 pipeline (``pipeline_rtx_fused_nvfp4``).

Everything is made from the checkpoint's own tensors in FP32, a layer at a time:

* :class:`Checkpoint` reads a layer as the kernels see it: the two dims a rotary
  embedding turns together side by side, the vision tower's weights without
  their mean over the columns of the residual they write to.
* :func:`measure` runs the vision tower and the language model in FP32 on
  sample frames and returns a power of two for every operand.
* :class:`Weights` quantizes and lays out the weights, and works out the
  constants the gains enter.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P

_MODEL = "paligemma_with_expert.paligemma"
_VISION = f"{_MODEL}.model.vision_tower.vision_model"
_LANGUAGE = f"{_MODEL}.model.language_model"
_EXPERT = "paligemma_with_expert.gemma_expert.model"
_TOKEN_TABLES = (f"{_LANGUAGE}.embed_tokens.weight", f"{_MODEL}.lm_head.weight")  # the same one; where both are there, the first
EXPERT_GAIN = 16.0  # of the expert's attention outputs, FFN activations and first operand (kOperandGain of the kernels)


# ── The checkpoint ───────────────────────────────────────────────────────

def _rotary_pairs(weight, heads):
    """Outputs ``i`` and ``i + width / 2`` of a head side by side."""
    n, k = weight.shape
    return weight.reshape(heads, 2, n // heads // 2, k).transpose(1, 2).reshape(n, k)


def _without_mean(weight_and_bias):
    return tuple(t - t.mean(0, keepdim=True) for t in weight_and_bias)


class Checkpoint:
    """FP32 tensors on ``device``, read when asked for, of a safetensors file
    or a mapping with the same names."""

    def __init__(self, source, device):
        from flash_rt.executors.torch_weights import _autodetect_strip_prefix
        from flash_rt.frontends.torch.pi05_rtx import _StateReader
        self._reader, self.device = _StateReader(source), device
        self._names = set(self._reader.keys())
        self._prefix = _autodetect_strip_prefix(self._names)

    def _read(self, name: str, dtype) -> torch.Tensor:
        # A copy in any case: a mapping's tensors stay the caller's, who may write to them.
        return self._reader.get_tensor(self._prefix + name).to(self.device, dtype, copy=True)

    def __call__(self, name: str) -> torch.Tensor:
        return self._read(name, torch.float32)

    def linear(self, name: str) -> tuple:
        return self(f"{name}.weight"), self(f"{name}.bias")

    def token_table(self) -> torch.Tensor:
        name = next((n for n in _TOKEN_TABLES if self._prefix + n in self._names), _TOKEN_TABLES[-1])
        return self._read(name, torch.bfloat16)

    def patches(self) -> tuple:
        """Weight [1152, 3, 14, 14], bias and position table [256, 1152]."""
        position = self(f"{_VISION}.embeddings.position_embedding.weight")
        return (*_without_mean(self.linear(f"{_VISION}.embeddings.patch_embedding")),
                position - position.mean(-1, keepdim=True))

    def vision_layer(self, i: int) -> dict:
        name = f"{_VISION}.encoder.layers.{i}."
        layer = {x: self.linear(f"{name}self_attn.{x}_proj") for x in "qkv"}
        layer.update(o=_without_mean(self.linear(f"{name}self_attn.out_proj")), up=self.linear(f"{name}mlp.fc1"),
                     down=_without_mean(self.linear(f"{name}mlp.fc2")), norm1=self.linear(f"{name}layer_norm1"),
                     norm2=self.linear(f"{name}layer_norm2"))
        return layer

    def vision_end(self) -> tuple:
        """(weight, bias) of the last norm and of the projection."""
        return self.linear(f"{_VISION}.post_layernorm"), self.linear(f"{_MODEL}.model.multi_modal_projector.linear")

    def _gemma_layer(self, name: str) -> dict:
        layer = {x: self(f"{name}self_attn.{x}_proj.weight") for x in "qkvo"}
        layer.update({x: self(f"{name}mlp.{x}_proj.weight") for x in ("gate", "up", "down")})
        layer["q"], layer["k"] = _rotary_pairs(layer["q"], P.HEADS), _rotary_pairs(layer["k"], 1)
        return layer

    def language_layer(self, i: int) -> dict:
        name = f"{_LANGUAGE}.layers.{i}."
        return dict(self._gemma_layer(name), norm1=1 + self(f"{name}input_layernorm.weight"),
                    norm2=1 + self(f"{name}post_attention_layernorm.weight"))

    def expert_layer(self, i: int) -> dict:
        name = f"{_EXPERT}.layers.{i}."
        return dict(self._gemma_layer(name), style1=self.linear(f"{name}input_layernorm.dense"),
                    style2=self.linear(f"{name}post_attention_layernorm.dense"))

    def expert_ends(self) -> dict:
        ends = {name: self.linear(name) for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")}
        return dict(ends, style=self.linear(f"{_EXPERT}.norm.dense"))


# ── Gains ────────────────────────────────────────────────────────────────

def rope(rows: int, first: int, device) -> tuple:
    """cos and sin [rows, 128] of the positions from ``first`` on."""
    frequency = 1.0 / 10000 ** (torch.arange(0, P.HEAD, 2, dtype=torch.float64, device=device) / P.HEAD)
    angle = (torch.arange(first, first + rows, dtype=torch.float64, device=device)[:, None] * frequency).float()
    return angle.cos(), angle.sin()


def _turn(x, turns):
    cos, sin = turns
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


def _rms_scale(x):
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + P.EPS)


def _gelu(x):
    return F.gelu(x, approximate="tanh")


class _Largest(dict):
    def see(self, **operands):
        for name, x in operands.items():
            self[name] = max(self.get(name, 0.0), float(x.abs().amax()))

    def gains(self) -> dict:
        """The powers of two that bring the largest values to at most 512."""
        return {name: 2.0 ** math.floor(math.log2(512 / max(x, 2.0 ** -40))) for name, x in self.items()}


def _vision_layer(l, x, largest):
    x1 = x * l["norm1"][0]
    n = x1 * _rms_scale(x) + l["norm1"][1]
    q, k, v = (F.linear(n, *l[c]).view(P.VIEWS, -1, P.V_HEADS, P.V_HEAD).transpose(1, 2) for c in "qkv")
    mixed = ((q @ k.transpose(-1, -2) / math.sqrt(P.V_HEAD)).softmax(-1) @ v).transpose(1, 2).reshape(x.shape)
    x = x + F.linear(mixed, *l["o"])
    x2 = x * l["norm2"][0]
    hidden = _gelu(F.linear(x2 * _rms_scale(x) + l["norm2"][1], *l["up"]))
    largest.see(qkv=x1, q=q, k=k, o=mixed, up=x2, down=hidden)
    return x + F.linear(hidden, *l["down"])


def _language_layer(l, x, largest, last, *, turns=None):
    x1 = x * l["norm1"]
    if turns is None:
        turns = rope(x.shape[0], 0, x.device)
    n = x1 * _rms_scale(x)
    k = _turn(n @ l["k"].T, turns)
    largest.see(qkv=x1, k=k)
    if last:
        return x
    q = _turn((n @ l["q"].T).view(-1, P.HEADS, P.HEAD).transpose(0, 1), turns)
    mixed = ((q @ k.T / math.sqrt(P.HEAD)).softmax(-1) @ (n @ l["v"].T)).transpose(0, 1).reshape(x.shape)
    x = x + mixed @ l["o"].T
    x2 = x * l["norm2"]
    n = x2 * _rms_scale(x)
    hidden = _gelu(n @ l["gate"].T) * (n @ l["up"].T)
    largest.see(q=q, o=mixed, up=x2, down=hidden)
    return x + hidden @ l["down"].T


def _measure_vision(checkpoint, frames, tap=None):
    """Full tower, with an optional observer of the residual entering a layer."""
    device, gains = checkpoint.device, {"vision": [], "language": []}
    weight, bias, position = checkpoint.patches()
    xs = []
    for pictures, _ in frames:
        pixels = (torch.as_tensor(pictures).to(device).float() / 127.5 - 1).permute(0, 3, 1, 2)
        xs.append((F.conv2d(pixels, weight, bias, stride=14).flatten(2).transpose(1, 2) + position).flatten(0, 1))
    for i in range(P.V_LAYERS):
        if tap is not None:
            tap(i, xs)
        layer, largest = checkpoint.vision_layer(i), _Largest()
        xs = [_vision_layer(layer, x, largest) for x in xs]
        gains["vision"].append(largest.gains())
    (norm, shift), projection = checkpoint.vision_end()
    largest = _Largest()
    for x in xs:
        largest.see(end=x * norm)
    gains["vision_end"] = largest.gains()["end"]
    table = checkpoint.token_table()
    xs = [torch.cat([F.linear(x * norm * _rms_scale(x) + shift, *projection),
                     table[torch.as_tensor(ids, device=device).long()].float() * math.sqrt(P.L_WIDTH)])
          for x, (_, ids) in zip(xs, frames)]
    return gains, xs


def measure(checkpoint: Checkpoint, frames) -> dict:
    """The gains of every operand of the vision tower and the language model.

    ``frames``: (pictures uint8 [2, 224, 224, 3], token ids) each. The model
    runs in FP32, with one layer's weights on the device at a time.
    """
    gains, xs = _measure_vision(checkpoint, frames)
    for i in range(P.LAYERS):
        layer, largest = checkpoint.language_layer(i), _Largest()
        xs = [_language_layer(layer, x, largest, i == P.LAYERS - 1) for x in xs]
        gains["language"].append(largest.gains())
    return gains


# ── NVFP4 ────────────────────────────────────────────────────────────────

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _scale_codes(x):
    """UE4M3 codes nearest to ``x``, ties to even; at most 448."""
    x = x.double().clamp(0, 448)
    e = torch.floor(torch.log2(x.clamp_min(2.0 ** -20))).clamp(-6, 8)
    return torch.where(x < 2.0 ** -6, (x * 512).round(), (e + 6) * 8 + (x / torch.exp2(e - 3)).round()).to(torch.uint8)


def _scale_values(codes):
    e, m = codes.int() >> 3, (codes.int() & 7).float()
    return torch.where(e == 0, m / 512, (1 + m / 8) * torch.exp2(e.float() - 7))


def quantize_nvfp4(weight: torch.Tensor, tries: int = 17) -> tuple:
    """(codes [N, K] of 4 bits, scale codes [N, K / 16], global scale) of a
    weight [N, K].

    Of ``tries`` scales for every block of 16, the one with the least squared
    error: from the one that puts the block's largest value on 6 to the one
    that puts it on 4 and cuts it off."""
    n, k = weight.shape
    blocks = weight.view(n, k // 16, 16)
    largest = blocks.abs().amax(-1)
    unit = float(largest.amax()) / 6 / 448
    values, best = torch.tensor(_E2M1, dtype=torch.float32, device=weight.device), None
    for t in range(tries):
        scales = _scale_codes(largest / unit / (6 - 2.4 * t / (tries - 1) if t < tries - 1 else 4))
        by = _scale_values(scales)[..., None]
        x = torch.where(by > 0, blocks / unit / by.clamp_min(1e-30), 0.0).clamp(-6, 6)
        a = x.abs()
        codes = torch.where(a < 2, (a * 2).round(), torch.where(a < 4, a.round() + 2, (a / 2).round() + 4)).to(torch.uint8)
        error = (values[codes.long()] * x.sign() * by * unit - blocks).square().sum(-1)
        codes |= (x < 0).to(torch.uint8) << 3
        if best is None:
            best = [error, codes, scales]
        else:
            better = error < best[0]
            best = [torch.where(better, error, best[0]), torch.where(better[..., None], codes, best[1]),
                    torch.where(better, scales, best[2])]
    return best[1].reshape(n, k), best[2], unit


def _by_lane(weight):
    """A quantized weight as the lanes of a warp read it: codes [128 of K][32
    columns][half][8 pieces][32 lanes ..] and scales; the two layouts below
    differ in what lies next to what."""
    codes, scales, unit = quantize_nvfp4(weight)
    n, k = codes.shape
    groups, stages = n // 32, k // 128
    codes = (codes[:, 0::2] | codes[:, 1::2] << 4).view(groups, 2, 2, 8, stages, 2, 2, 4, 4)
    scales = scales.view(groups, 4, 8, stages, 2, 4)
    return codes.permute(4, 0, 5, 1, 3, 7, 2, 6, 8), scales.permute(3, 0, 4, 2, 1, 5), (stages, groups), unit


def wide_weight(weight: torch.Tensor) -> tuple:
    """(bytes, global scale) for the kernels of the vision tower and the
    language model: [128 of K][32 columns][half of K][1024 B codes, 128 B scales]."""
    codes, scales, shape, unit = _by_lane(weight)
    return torch.cat([codes.reshape(*shape, 2, 1024), scales.reshape(*shape, 2, 128)], -1).flatten(), unit


def expert_weight(weight: torch.Tensor) -> tuple:
    """(codes, scales, global scale) for the kernels of the expert: [32
    columns][16 of them][128 of K][32 lanes][half of K][8 B], and the scales
    [32 columns][8 of them][128 of K][8 rows][half of K][4 B]."""
    codes, scales, shape, unit = _by_lane(weight)
    codes = codes.reshape(*shape, 2, 2, 32, 2, 8).permute(1, 3, 5, 0, 4, 2, 6)
    return codes.reshape(-1), scales.reshape(*shape, 2, 8, 4, 4).permute(1, 4, 0, 3, 2, 5).reshape(-1), unit


# ── Layouts ──────────────────────────────────────────────────────────────

def _by_columns(x):
    """[N] -> [16 columns][4 lanes][2 pieces][2]: a number for every column."""
    return x.float().view(-1, 2, 4, 2).permute(0, 2, 1, 3)


def _by_rows(x):
    """[rows, N] -> [16 columns][16 rows][lane][half][4 numbers], filled up
    with zeros to whole tiles."""
    rows, n = x.shape
    tiles = -(-rows // P.TILE)
    return F.pad(x, (0, 0, 0, tiles * P.TILE - rows)).view(tiles, 2, 8, n // 16, 2, 4, 2).permute(3, 0, 2, 5, 1, 4, 6)


def _in_turns(a, b):
    """Eight rows of ``a``, eight of ``b``, and so on."""
    return torch.stack([a.unflatten(0, (-1, 8)), b.unflatten(0, (-1, 8))], 1).flatten(0, 2)


def _head_pairs(device):
    """The vision tower's 1152 columns, 72 a head: of every two heads the first
    64 of either, then the last eight of both."""
    pair = torch.cat([torch.arange(64), torch.arange(72, 136), torch.arange(64, 72), torch.arange(136, 144)])
    return (torch.arange(P.V_HEADS // 2)[:, None] * 144 + pair).flatten().to(device)


class Weights:
    """Every weight and constant the kernels read, on the checkpoint's device."""

    def __init__(self, checkpoint: Checkpoint, grid: tuple):
        self.device, self._kept = checkpoint.device, []
        self._vision = [self._vision_layer(checkpoint.vision_layer(i)) for i in range(P.V_LAYERS)]
        self._patches, self._end = self._patch_embedding(*checkpoint.patches()), self._projection(*checkpoint.vision_end())
        self._language = [self._language_layer(checkpoint.language_layer(i), i) for i in range(P.LAYERS)]
        table = checkpoint.token_table()
        self.vocabulary, self._table = table.shape[0], self._keep(table)
        self._expert = self._expert_model(checkpoint, grid)
        self._scaled: list = []

    def _keep(self, tensor) -> int:
        tensor = tensor.contiguous()
        self._kept.append(tensor)
        return tensor.data_ptr()

    def _scale(self, tensor) -> int:
        """Keeps what the gains entered."""
        tensor = tensor.contiguous()
        self._scaled.append(tensor)
        return tensor.data_ptr()

    def _wide(self, weight) -> tuple:
        packed, unit = wide_weight(weight)
        return self._keep(packed), unit

    # ── What no gain enters ───────────────────────────────────────────────

    def _vision_layer(self, l) -> dict:
        order, ffn = _head_pairs(self.device), P.V_FFN - l["up"][0].shape[0]
        shift = l["norm1"][1]
        return {
            "qkv": self._wide(torch.cat([l[x][0][order] for x in "qkv"])),
            "constants": {x: (l[x][0] @ shift + l[x][1])[order] for x in "qkv"},
            "o": self._wide(l["o"][0][:, order]), "o_bias": self._keep(_by_columns(l["o"][1] / 8)),
            "up": self._wide(F.pad(l["up"][0], (0, 0, 0, ffn))),
            "up_constants": self._keep(_by_columns(F.pad(l["up"][0] @ l["norm2"][1] + l["up"][1], (0, ffn)) / 2)),
            "down": self._wide(F.pad(l["down"][0], (0, ffn))), "down_bias": self._keep(_by_columns(l["down"][1] / 8)),
            "norm1": l["norm1"][0], "norm2": l["norm2"][0]}

    def _patch_embedding(self, weight, bias, position) -> dict:
        """Weights of 16 bits, in two halves of 8, for pixels less 128; a row
        of a patch, 42 values, is filled up to 48. What that leaves over, half
        a pixel step, goes into the table of positions."""
        wide = weight.new_zeros(P.V_WIDTH, 14, 48)
        wide[..., :42] = weight.permute(0, 2, 3, 1).flatten(2)
        wide = wide.flatten(1)
        scale = wide.abs().amax(1) / (127 * 256)
        whole = (wide / scale[:, None]).round()
        low = (whole + 128) % 256 - 128
        halves = [x.to(torch.int8).view(P.V_WIDTH // 8, 8, 21, 2, 4, 4).permute(0, 2, 1, 4, 3, 5).flatten(2)
                  for x in ((whole - low) / 256, low)]
        start = position.repeat(P.VIEWS, 1) + (bias + weight.flatten(1).sum(1) * 0.5 / 127.5)
        return {"weight": self._keep(torch.stack(halves, 2)), "column_scales": self._keep(_by_columns(scale / 127.5 / 8)),
                "table": self._keep((_by_rows(start) / 8).half())}

    def _projection(self, norm, projection) -> dict:
        weight, bias = projection
        return {"weight": self._wide(weight), "constants": self._keep(_by_columns((weight @ norm[1] + bias) / 8)),
                "norm": norm[0]}

    def _language_layer(self, l, index=None) -> dict:
        return {"qkv": self._wide(torch.cat([l["q"], l["k"], l["v"]])), "o": self._wide(l["o"]),
                "up": self._wide(_in_turns(l["gate"], l["up"])), "down": self._wide(l["down"]),
                "norm1": l["norm1"], "norm2": l["norm2"]}

    def _expert_model(self, checkpoint, grid) -> dict:
        ends, keep = checkpoint.expert_ends(), self._keep
        styles = _timesteps(ends, grid, self.device)
        decode, decode_bias = ends["action_out_proj"]
        end = [F.linear(t, *ends["style"]).chunk(3) for t in styles]
        out = {"layers": [], "steps": [
            {"layers": [], "dt": dt, "scale": keep(1 + scale), "bias": keep(_exact(decode, shift, decode_bias))}
            for (_, dt), (scale, shift, _) in zip(grid, end)]}
        for i in range(P.LAYERS):
            l = checkpoint.expert_layer(i)
            products = {"qkv": torch.cat([l["q"], l["k"], l["v"]]), "output": l["o"], "up": _in_turns(l["gate"], l["up"]),
                        "down": l["down"]}
            layer, unit = {}, {}
            for name, weight in products.items():
                codes, scales, unit[name] = expert_weight(weight)
                layer[name] = {"weight": keep(codes), "weight_scales": keep(scales)}
            out["layers"].append(layer)
            gain = EXPERT_GAIN if i == 0 else 1.0            # of the operand of Q, K and V: the first residual is small
            for t, step in zip(styles, out["steps"]):
                scale1, shift1, gate1 = F.linear(t, *l["style1"]).chunk(3)
                scale2, shift2, gate2 = F.linear(t, *l["style2"]).chunk(3)
                step["layers"].append({
                    "scale": keep(gain * (1 + scale1)),
                    "qkv": {"alpha": unit["qkv"] / gain, "norm_shift": keep(_exact(products["qkv"], shift1))},
                    "output": {"gain": keep(unit["output"] / EXPERT_GAIN * gate1), "output_scale": keep(1 + scale2)},
                    "up": {"alpha": unit["up"], "norm_shift": keep(_exact(products["up"], shift2))},
                    "down": {"gain": keep(unit["down"] / EXPERT_GAIN * gate2)}})
        encode, encode_bias = ends["action_in_proj"]
        out["encode"] = {"weight": keep(encode.view(P.A_WIDTH // 4, 4, P.ACTION_VALUES).transpose(1, 2)), "bias": keep(encode_bias)}
        out["decode"] = keep(decode.bfloat16().view(P.ACTION_VALUES // 8, 8, P.A_WIDTH // 16, 2, 4, 2).permute(0, 2, 1, 4, 3, 5))
        return out

    # ── With the gains ────────────────────────────────────────────────────

    def arguments(self, gains: dict) -> dict:
        """What :func:`pipeline_rtx_fused_nvfp4.policy` takes as ``w``. The
        addresses hold until the next call."""
        self._scaled = []
        vision, language, scale = gains["vision"], gains["language"], self._scale
        # A residual is kept in eighths
        operand = [scale(_by_columns(l["norm1"] * g["qkv"]) * 8) for l, g in zip(self._vision, vision)]
        operand.append(scale(_by_columns(self._end["norm"] * gains["vision_end"]) * 8))
        prefix = [scale(_by_columns(l["norm1"] * g["qkv"]) * 8) for l, g in zip(self._language, language)]
        out = {"patches": dict(self._patches, scale=operand[0]), "vision": [], "language": [], "expert": self._expert}
        for l, g, following in zip(self._vision, vision, operand[1:]):
            c, unit = l["constants"], l["qkv"][1] / g["qkv"]
            out["vision"].append({
                "qkv": {"weight": l["qkv"][0], "query_gain": unit * g["q"], "key_gain": unit * g["k"], "value_gain": unit,
                        "constants": scale(_by_columns(torch.cat([c["q"] * g["q"], c["k"] * g["k"], c["v"]])))},
                "attention": {"scale": P.LOG2E / math.sqrt(P.V_HEAD) / g["q"] / g["k"], "gain": g["o"]},
                "output": {"weight": l["o"][0], "gain": l["o"][1] / g["o"] / 8, "bias": l["o_bias"],
                           "scale": scale(_by_columns(l["norm2"] * g["up"]) * 8)},
                "up": {"weight": l["up"][0], "gain": l["up"][1] / g["up"] / 2, "constants": l["up_constants"],
                       "output_gain": g["down"]},
                "down": {"weight": l["down"][0], "gain": l["down"][1] / g["down"] / 8, "bias": l["down_bias"],
                         "scale": following}})
        weight, unit = self._end["weight"]
        out["vision_end"] = {"weight": weight, "gain": unit / gains["vision_end"] / 8, "constants": self._end["constants"],
                             "scale": prefix[0]}
        out["words"] = {"table": self._table, "factor": math.sqrt(P.L_WIDTH) / 8, "scale": prefix[0]}
        for i, (l, g) in enumerate(zip(self._language, language)):
            weight, unit = l["qkv"]
            layer = {"qkv": {"weight": weight, "alpha": unit / g["qkv"], "query_gain": g.get("q", 1.0), "key_gain": g["k"]}}
            if i < P.LAYERS - 1:
                layer.update({
                    "attention": {"scale": P.LOG2E / math.sqrt(P.HEAD) / g["q"] / g["k"], "gain": g["o"]},
                    "output": {"weight": l["o"][0], "gain": l["o"][1] / g["o"] / 8,
                               "scale": scale(_by_columns(l["norm2"] * g["up"]) * 8)},
                    "up": {"weight": l["up"][0], "alpha": l["up"][1] / g["up"], "alpha_up": l["up"][1] / g["up"] * g["down"]},
                    "down": {"weight": l["down"][0], "gain": l["down"][1] / g["down"] / 8, "scale": prefix[i + 1]}})
            out["language"].append(layer)
        out["key_gains"] = scale(torch.tensor([1 / g["k"] for g in language], dtype=torch.float32, device=self.device))
        return out


def _exact(weight, shift, bias=0.0):
    """``weight @ shift + bias``, in FP64 up to the last rounding of the product."""
    return (weight.double() @ shift.double()).float() + bias


def _timesteps(ends, grid, device) -> list:
    """What the timestep gives the norms' modulations, for every step."""
    period = 4e-3 * (4.0 / 4e-3) ** torch.linspace(0, 1, P.A_WIDTH // 2, dtype=torch.float64, device=device)
    out = []
    for t_eval, _ in grid:
        angle = t_eval / period * 2 * math.pi
        t = torch.cat([angle.sin(), angle.cos()]).float()
        out.append(F.silu(F.linear(F.silu(F.linear(t, *ends["time_mlp_in"])), *ends["time_mlp_out"])))
    return out


def prompt_tables(layout: "P.Layout", device) -> dict:
    """The tensors that depend on the number of rows alone."""
    turns = torch.stack(rope(layout.rows, 0, device), -1).flatten(-2)
    rows = P.HORIZON if layout.horizon == P.HORIZON else P.MAX_HORIZON         # the kernels take
    own = torch.zeros(rows + 1, P.HEAD // 2, 2, dtype=torch.float32, device=device)      # the last row turns nothing
    own[..., 0] = 1
    own[:rows] = torch.stack(rope(rows, layout.rows, device), -1)
    plan = torch.tensor(layout.up_plan(), dtype=torch.int64).to(torch.uint32)
    return {"turns": _by_rows(turns).half().contiguous(), "rope": own, "plan": plan.to(device)}
