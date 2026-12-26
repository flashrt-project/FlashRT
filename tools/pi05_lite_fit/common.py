"""Dense Pi0.5 teacher operations."""

import torch
import torch.nn.functional as F


def normalized(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def turns(x, cs):
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = cs
    return torch.stack([a * c - b * s, b * c + a * s], dim=-1).flatten(-2)


def tgf(a):
    h, u = a.chunk(2, dim=-1)
    return F.gelu(h, approximate="tanh") * u
