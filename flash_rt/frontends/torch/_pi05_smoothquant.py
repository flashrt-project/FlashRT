"""Calibration input and channel scaling for the Pi0.5 INT8 encoder."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ENCODER_PROJECTIONS = {
    "qkv": ("attn_qkv",),
    "ffn": ("ffn_gate", "ffn_up"),
}


_METADATA_KEY = "__metadata__"


def calibration_identity(checkpoint, tokenizer, *, config, norm_stats, preprocessing_id):
    """Describe the inputs and target of the encoder activation archive."""
    if not isinstance(preprocessing_id, str) or not preprocessing_id.strip():
        raise ValueError("SmoothQuant requires a nonempty smoothquant_preprocessing_id")
    kind, processor = tokenizer
    sp = processor._tokenizer if kind == "openpi" else processor
    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    stats = json.dumps(norm_stats, sort_keys=True, default=lambda value: value.tolist())
    return {
        "schema": 1,
        "precision": "pi05-sm87-encoder-dynamic-w8a8",
        "checkpoint_sha256": digest.hexdigest(),
        "tokenizer_sha256": hashlib.sha256(sp.serialized_model_proto()).hexdigest(),
        "tokenizer_backend": kind,
        "norm_stats_sha256": hashlib.sha256(stats.encode()).hexdigest(),
        "preprocessing_id": preprocessing_id,
        "config": config,
    }


def save_activation_max(path, values, identity):
    """Write site vectors and their identity into one non-pickled archive."""
    np.savez(path, **values, **{_METADATA_KEY: np.array(json.dumps(identity, sort_keys=True))})


def load_activation_max(path, num_layers, width, alpha, *, identity):
    """Read one nonnegative input-channel amax vector per encoder site."""
    if not 0 <= alpha <= 1:
        raise ValueError("SmoothQuant alpha must be in [0, 1]")
    sites = {f"{i}_{site}": (i, site)
             for site, count in (("qkv", num_layers), ("ffn", num_layers - 1))
             for i in range(count)}
    values = {}
    with np.load(path, allow_pickle=False) as stats:
        if _METADATA_KEY not in stats.files:
            raise ValueError("SmoothQuant calibration metadata missing; recollect the archive")
        try:
            metadata = stats[_METADATA_KEY]
            if metadata.shape != () or metadata.dtype.kind != "U":
                raise ValueError("expected scalar JSON text")
            actual = json.loads(metadata.item())
        except ValueError as exc:
            raise ValueError("Invalid SmoothQuant calibration metadata") from exc
        if not isinstance(actual, dict) or actual.keys() != identity.keys():
            raise ValueError("SmoothQuant calibration identity fields do not match; recollect the archive")
        for field in identity:
            if actual[field] != identity[field]:
                raise ValueError(f"SmoothQuant calibration identity mismatch: {field}")
        if set(stats.files) - {_METADATA_KEY} != sites.keys():
            raise ValueError("SmoothQuant calibration keys must match encoder QKV and FFN sites")
        for key, site in sites.items():
            vector = stats[key]
            if vector.shape != (width,) or vector.dtype.kind != "f":
                raise ValueError(f"SmoothQuant {key} must be a floating-point vector of length {width}")
            vector = vector.astype(np.float32, copy=False)
            if not np.isfinite(vector).all() or (vector < 0).any():
                raise ValueError(f"SmoothQuant {key} must contain finite nonnegative maxima")
            values[site] = vector
    return values


def inverse_input_scale(activation_max, weights, alpha):
    """Return the BF16 scale applied by RMSNorm, shared by gate and up."""
    weight_max = torch.stack([w.float().abs().amax(dim=1) for w in weights]).amax(dim=0)
    scale = activation_max.clamp_min(1e-5).pow(alpha)
    scale = scale / weight_max.clamp_min(1e-5).pow(1 - alpha)
    return scale.clamp(1 / 32, 32).reciprocal().to(torch.bfloat16).contiguous()
