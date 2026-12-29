"""Lite stores and calibration for the fused SM120 Pi0.5 frontend.

The original store selects and quantizes Gate and Up at load time. A
deployment store adds the same packed products in an optional field. The
gain calibration and full-width controls retain their original semantics.
Vision and the single-term expert use the base path. See tools/fit_pi05_lite.py
and tools/pack_pi05_lite.py.
"""

from __future__ import annotations

import hashlib
import math
import struct
from functools import partial
from pathlib import Path

import torch

from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as fused
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05 import pipeline_rtx_fused_lite as plan

# Keep the on-disk identifiers used by existing calibration artifacts.
FORMAT = "flashrt.pi05.plan_a.v1"
PACKED = "flashrt.pi05.plan_a.packed.v1"
SCORED_IN, QUOTAS, STAGES = plan.SCORE_LAYER, plan.KEEP, plan.STAGES


def lite_tokenizer():
    """Bind prompt encoding and identity to the same in-memory SentencePiece model."""
    from flash_rt.core.utils.pi05_prompt import PI05_STATE_PROMPT_MAX_LEN
    from flash_rt.frontends.torch.pi05_rtx import _get_tokenizer, _prompt_token_ids

    tokenizer = _get_tokenizer(PI05_STATE_PROMPT_MAX_LEN)
    kind, processor = tokenizer
    sp = processor._tokenizer if kind == "openpi" else processor
    digest = hashlib.sha256(sp.serialized_model_proto()).hexdigest()
    return partial(_prompt_token_ids, tokenizer=tokenizer), digest


def fingerprint(checkpoint) -> str:
    """Bind the fit to the model tensors, independent of path and wrapper prefix.

    Exclude unused language-model heads (some checkpoints omit them). Hash
    original, contiguous bytes on CPU without staging the whole model on GPU.
    """
    h = hashlib.sha256()
    prefix = checkpoint._prefix
    names = {k[len(prefix):] for k in checkpoint._names if k.startswith(prefix)}
    table = next(n for n in fused._TOKEN_TABLES if n in names)
    for name in sorted(names):
        if name.endswith("lm_head.weight") and name != table:
            continue
        tensor = checkpoint._reader.get_tensor(prefix + name).detach().cpu().contiguous()
        h.update(f"{name} {tensor.dtype} {tuple(tensor.shape)}\n".encode())
        h.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


def _finite(x, name):
    if not (isinstance(x, torch.Tensor) and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and x.layout == torch.strided and x.device.type == "cpu" and torch.isfinite(x).all()):
        raise ValueError(f"{name}: expected a finite floating-point CPU tensor")


def selector(rows) -> dict:
    """One shared or two per-camera directions on unit-RMS vision features."""
    if not isinstance(rows, dict) or "direction" not in rows:
        raise ValueError("a V24 selector requires direction and optional bias")
    directions = rows["direction"]
    _finite(directions, "direction")
    if directions.shape == (P.V_WIDTH,):
        directions = directions.unsqueeze(0).expand(P.VIEWS, -1)
    if directions.shape != (P.VIEWS, P.V_WIDTH) or not directions.any(dim=1).all():
        raise ValueError("expected nonzero V24 direction [1152] or [2, 1152]")
    directions = directions.float().contiguous()
    bias = float(rows.get("bias", 0.0))
    if not torch.isfinite(directions * 8).all() or not math.isfinite(bias) or abs(bias) >= torch.finfo(torch.float32).max:
        raise ValueError("V24 selector has out-of-range values")
    return {"direction": directions, "bias": bias}


def select_rows(scores, bias=0.0):
    """CUDA row_choice ordering, including tie-breaking on original indices."""
    per_view = P.IMAGE_TOKENS // P.VIEWS
    scores = scores.reshape(P.VIEWS, per_view).float()
    scores = torch.where(torch.isfinite(scores), scores, -torch.inf)
    selected = [torch.argsort(s, descending=True, stable=True)[:keep] + view * per_view
                for view, (s, keep) in enumerate(zip(scores, QUOTAS))]
    # First order by row number so that equal scores stay in that order.
    ids = torch.cat(selected).sort().values
    other = scores[1] + (bias if math.isfinite(bias) else 0.0)
    merged = torch.cat((scores[0], other.clamp_max(torch.finfo(scores.dtype).max)))
    return ids[torch.argsort(merged[ids], stable=True)]


def _attention(overrides):
    if not isinstance(overrides, dict):
        raise TypeError("attention must be a dictionary indexed by layer")
    for i, projections in overrides.items():
        allowed = {"k", "v"} if i == P.LAYERS - 1 else set("qkvo")
        if (type(i) is not int or not 0 <= i < P.LAYERS or not isinstance(projections, dict)
                or not set(projections) <= allowed):
            raise ValueError("invalid language attention layer or projection")
        for name, matrix in projections.items():
            _finite(matrix, f"L{i}.{name}")
            n = P.HEAD if name in ("k", "v") else P.L_WIDTH
            if matrix.shape != (n, P.L_WIDTH):
                raise ValueError(f"L{i}.{name} must have shape [{n}, {P.L_WIDTH}]")
    return overrides


def _valid_digest(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _uint8_vector(data):
    return (isinstance(data, torch.Tensor) and data.dtype == torch.uint8 and data.device.type == "cpu"
            and data.ndim == 1 and data.layout == torch.strided and data.is_contiguous())


def _validate_product(data, unit, n, k, name):
    # Each half-step contains 1024 bytes of code followed by 128 UE4M3
    # scales. 0x7f is NaN and no scale has its sign bit set.
    if (not _uint8_vector(data) or data.numel() != n * k // 16 * 9 or type(unit) not in (float, int)
            or not 2.0 ** -149 <= unit <= torch.finfo(torch.float32).max / (448 * 6)
            or int(data.view(-1, 1152)[:, 1024:].amax()) > 126):
        raise ValueError(f"invalid packed NVFP4 {name}")


def _validate_ffn(entry, width, i):
    """All CUDA reads below have a fixed size. Refuse incomplete products."""
    kept = entry.get("kept") if isinstance(entry, dict) else None
    if (not isinstance(kept, torch.Tensor) or kept.dtype not in (torch.int32, torch.int64)
            or kept.shape != (width,) or kept.device.type != "cpu" or kept.layout != torch.strided
            or int(kept.min()) < 0 or int(kept.max()) >= P.L_FFN or kept.unique().numel() != width):
        raise ValueError(f"L{i} needs {width} distinct FFN indices in [0, {P.L_FFN})")
    if "down" in entry or "unit" in entry:
        _validate_product(entry.get("down"), entry.get("unit"), P.L_WIDTH, width, f"Down at L{i}")


def packed_digest(store, source_sha256, products):
    """Bind deployment inputs and packed tensors in their effective order."""
    h = hashlib.sha256(f"{PACKED}\n{source_sha256}\n{store.checkpoint}\n".encode())

    def tensor(x):
        h.update(f"{x.dtype} {tuple(x.shape)}\n".encode())
        h.update(memoryview(x.contiguous().view(torch.uint8).numpy()))

    tensor(store.rows["direction"])
    h.update(struct.pack("<d", store.rows["bias"]))
    for i, layer in sorted(store.attention.items()):
        for name, value in sorted(layer.items()):
            h.update(f"L{i}.{name}\n".encode())
            tensor(value)
    for i, item in sorted(products.items()):
        entry = store.ffn[i]
        h.update(f"L{i}\n".encode())
        tensor(entry["kept"])
        h.update(bytes(["down" in entry]))  # gain calibration uses the source representation
        for data, unit in _compact_pair(entry, item):
            h.update(struct.pack("<d", unit))
            tensor(data)
    return h.hexdigest()


def _compact_pair(entry, item):
    down = ((entry["down"], entry["unit"]) if "down" in entry
            else (item["down"], item["down_unit"]))
    return (item["up"], item["up_unit"]), down


def _products(store, packed):
    """Reject mixed, incomplete or damaged packs before invoking kernels."""
    if (not isinstance(packed, dict) or packed.get("format") != PACKED
            or not _valid_digest(packed.get("source_sha256")) or not isinstance(packed.get("products"), dict)):
        raise ValueError("invalid Lite packed FFN metadata")
    products = packed["products"]
    if set(products) != set(store.ffn) or any(type(i) is not int for i in products):
        raise ValueError("Lite needs one packed product per compact FFN")
    for i, item in products.items():
        width = STAGES["a"][i]
        required = {"up", "up_unit"} if "down" in store.ffn[i] else {"up", "up_unit", "down", "down_unit"}
        if not isinstance(item, dict) or set(item) != required:
            raise ValueError(f"L{i}: missing or redundant compact FFN products")
        _validate_product(item["up"], item["up_unit"], 2 * width, P.L_WIDTH, f"Gate/Up at L{i}")
        if "down" in item:
            _validate_product(item["down"], item["down_unit"], P.L_WIDTH, width, f"Down at L{i}")
    if packed_digest(store, packed["source_sha256"], products) != packed.get("packed_sha256"):
        raise ValueError("Lite packed products digest mismatch")
    return products


class Store:
    """Load a Lite fit or, for stage='rows', a standalone V24 selector."""

    def __init__(self, path, device, stage="a", *, source_sha256=None):
        if stage not in STAGES:
            raise ValueError(f"unknown Lite stage {stage!r}")
        self.device, self.path = torch.device(device), Path(path)
        self.stage, self.channels = stage, STAGES[stage]
        data = torch.load(self.path, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(data, dict):
            raise TypeError("expected a Lite dictionary")
        if data.get("format") != FORMAT and (stage != "rows" or "direction" not in data or "format" in data):
            raise ValueError("expected a compatible Lite calibration file")
        self.checkpoint = data.get("checkpoint")
        if data.get("format") == FORMAT:
            if not _valid_digest(self.checkpoint):
                raise ValueError("Lite checkpoint digest missing")
            if data.get("scored_in") != SCORED_IN or tuple(data.get("quotas", ())) != QUOTAS:
                raise ValueError("Lite requires V24 and 96+160 rows")
        self.rows = selector(data.get("rows", data))
        self.attention = _attention(data.get("attention", {}))
        self.ffn, self.products, self.source_sha256 = {}, {}, None
        widths = STAGES["a"] if "packed_ffn" in data else self.channels
        for i, width in enumerate(widths):
            if width != P.L_FFN:
                entry = data.get("ffn", {}).get(i)
                _validate_ffn(entry, width, i)
                self.ffn[i] = entry
        if "packed_ffn" in data:
            if (data.get("format") != FORMAT or not isinstance(data.get("fit", {}), dict)
                    or data.get("fit", {}).get("checkpoint", self.checkpoint) != self.checkpoint):
                raise ValueError("Lite packed fit has inconsistent provenance")
            self.products = _products(self, data["packed_ffn"])
            self.source_sha256 = data["packed_ffn"]["source_sha256"]
            self.ffn = {i: item for i, item in self.ffn.items() if self.channels[i] != P.L_FFN}
        if source_sha256 is not None and source_sha256 != self.source_sha256:
            raise ValueError("Lite packed store does not match the requested source file")

    def verify(self, checkpoint):
        if self.checkpoint is not None and fingerprint(checkpoint) != self.checkpoint:
            raise ValueError(f"{self.path} was fitted for a different checkpoint")

    def attention_layer(self, layer, index):
        return {**layer, **{k: v.to(device=self.device, dtype=torch.float32)
                            for k, v in self.attention.get(index, {}).items()}}

    def compact(self, index):
        """Precomputed runtime products. Full-width controls ignore these."""
        if index not in self.ffn or index not in self.products:
            return None
        return _compact_pair(self.ffn[index], self.products[index])

    def language_layer(self, layer, index, *, packed=False):
        """Narrow matching channels, either for gains or for the runtime."""
        layer = self.attention_layer(layer, index)
        if index in self.ffn:
            entry = self.ffn[index]
            kept = entry["kept"].to(self.device, dtype=torch.long)
            layer.update(gate=layer["gate"].index_select(0, kept), up=layer["up"].index_select(0, kept))
            if "down" in entry:
                data, unit = entry["down"].to(self.device), float(entry["unit"])
                layer["down"] = (data, unit) if packed else unpack_wide(data, unit, P.L_WIDTH, len(kept))
            else:
                layer["down"] = layer["down"].index_select(1, kept)
        return layer


def _decode(pairs, scales):
    """Decode consecutive E2M1 pairs under the corresponding UE4M3 scales."""
    values = torch.tensor(fused._E2M1 + tuple(-x for x in fused._E2M1), device=pairs.device, dtype=torch.float32)
    nibbles = torch.stack((pairs & 15, pairs >> 4), -1)
    return (values[nibbles.long()].reshape(*scales.shape, 16)
            * fused._scale_values(scales).unsqueeze(-1)).flatten(-2)


def wide_components(data, n, k):
    """Undo the SM120 lane permutation while keeping all FP4 and scale bits."""
    blocks = data.reshape(k // 128, n // 32, 2, 1152)
    pairs = blocks[..., :1024].reshape(k // 128, n // 32, 2, 2, 8, 4, 2, 2, 4)
    pairs = pairs.permute(1, 3, 6, 4, 0, 2, 7, 5, 8).reshape(n, k // 2)
    scales = blocks[..., 1024:].reshape(k // 128, n // 32, 2, 8, 4, 4)
    scales = scales.permute(1, 4, 3, 0, 2, 5).reshape(n, k // 16)
    return pairs, scales


def unpack_wide(data, unit, n, k):
    """Inverse of fused.wide_weight for offline calibration and verification."""
    pairs, scales = wide_components(data, n, k)
    return _decode(pairs, scales) * unit


class Weights(fused.Weights):
    """Base weights with packed compact language FFNs and two V24 directions."""

    def __init__(self, checkpoint, grid, store: Store):
        store.verify(checkpoint)
        self._store = store
        super().__init__(checkpoint, grid)
        # RowSquares writes the sum on the true scale (26 vs 20 fractional
        # bits), but the residual the scoring kernel reads is stored in eighths.
        self._directions = tuple(self._keep(fused._by_columns(d.to(self.device) * 8)) for d in store.rows["direction"])

    def _language_layer(self, layer, index=None):
        compact = self._store.compact(index)
        if compact is not None:
            layer = self._store.attention_layer(layer, index)
            (up, up_unit), (down, down_unit) = compact
            return {"qkv": self._wide(torch.cat([layer[c] for c in "qkv"])), "o": self._wide(layer["o"]),
                    "up": (self._keep(up.to(self.device)), up_unit),
                    "down": (self._keep(down.to(self.device)), down_unit),
                    "norm1": layer["norm1"], "norm2": layer["norm2"]}
        layer = self._store.language_layer(layer, index, packed=True)
        if index == P.LAYERS - 1:
            # Retain the full QKV packing and unit. Only its K/V columns are read.
            return {"qkv": self._wide(torch.cat([layer[c] for c in "qkv"])), "norm1": layer["norm1"]}
        if not isinstance(layer["down"], tuple):
            return super()._language_layer(layer)
        data, unit = layer["down"]
        return {"qkv": self._wide(torch.cat([layer[c] for c in "qkv"])), "o": self._wide(layer["o"]),
                "up": self._wide(fused._in_turns(layer["gate"], layer["up"])), "down": (self._keep(data), unit),
                "norm1": layer["norm1"], "norm2": layer["norm2"]}

    def arguments(self, gains):
        result = super().arguments(gains)
        result["rows"] = {"directions": self._directions, "bias": self._store.rows["bias"]}
        return result


def vision(checkpoint, frames, store):
    """Measure the complete tower. Compact only after all 27 layers."""
    kept = []

    def score(i, residuals):
        if i == SCORED_IN:
            direction = store.rows["direction"].to(checkpoint.device)
            for x in residuals:
                normalized = (x * fused._rms_scale(x)).view(P.VIEWS, -1, P.V_WIDTH)
                scores = (normalized * direction[:, None, :]).sum(-1)
                kept.append(select_rows(scores, store.rows["bias"]))

    gains, full = fused._measure_vision(checkpoint, frames, score)
    positions = [torch.cat((ids, torch.arange(P.IMAGE_TOKENS, len(x), device=x.device))) for x, ids in zip(full, kept)]
    return gains, [x[pos] for x, pos in zip(full, positions)], positions


def measure(checkpoint, frames, store):
    """Calibrate the compact model on selected rows at original RoPE positions."""
    gains, xs, positions = vision(checkpoint, frames, store)
    turns = [tuple(t[pos] for t in fused.rope(P.IMAGE_TOKENS + len(ids), 0, x.device))
             for x, pos, (_, ids) in zip(xs, positions, frames)]
    for i in range(P.LAYERS):
        layer = store.language_layer(checkpoint.language_layer(i), i)
        largest = fused._Largest()
        xs = [fused._language_layer(layer, x, largest, i == P.LAYERS - 1, turns=tr) for x, tr in zip(xs, turns)]
        gains["language"].append(largest.gains())
    return gains


def prompt_tables(layout, device):
    """Keep original positions. Only the FFN plans depend on the compact layout."""
    tables = fused.prompt_tables(P.Layout(layout.full_rows - P.IMAGE_TOKENS), device)
    del tables["plan"]  # A full-width ablation still uses the compact row count.
    plans = {}

    def plan(key, make):
        if key not in plans:
            plans[key] = torch.tensor(make(), dtype=torch.int64).to(torch.uint32).to(device)
        return plans[key]

    for i, shape in enumerate(layout.ffn):
        if shape is None:
            tables["plan"] = plan(None, layout.up_plan)
        else:
            tables[f"plan_{i}"] = plan(shape, shape.plan)
    return tables
