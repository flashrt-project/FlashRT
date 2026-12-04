"""Calibration input and channel scaling for the Pi0.5 INT8 encoder."""

import numpy as np
import torch


ENCODER_PROJECTIONS = {
    "qkv": ("attn_qkv",),
    "ffn": ("ffn_gate", "ffn_up"),
}


def load_activation_max(path, num_layers, width, alpha):
    """Read one nonnegative input-channel amax vector per encoder site."""
    if not 0 <= alpha <= 1:
        raise ValueError("SmoothQuant alpha must be in [0, 1]")
    sites = {f"{i}_{site}": (i, site)
             for site, count in (("qkv", num_layers), ("ffn", num_layers - 1))
             for i in range(count)}
    values = {}
    with np.load(path, allow_pickle=False) as stats:
        if set(stats.files) != sites.keys():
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
