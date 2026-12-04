import numpy as np
import pytest
import torch

from flash_rt.frontends.torch._pi05_smoothquant import (
    load_activation_max,
    inverse_input_scale,
)


def test_shared_scale_preserves_both_projections():
    maxima = torch.tensor([0.0, 2.0, 64.0])
    gate = torch.tensor([[1.0, 2.0], [1.0, 0.0], [0.25, 0.5]])
    up = gate.flip(0)
    inv = inverse_input_scale(maxima, (gate, up), 0.25).float()
    x = torch.tensor([[0.5, -1.5, 3.0]])
    torch.testing.assert_close((x * inv) @ (gate / inv[:, None]), x @ gate)
    torch.testing.assert_close((x * inv) @ (up / inv[:, None]), x @ up)


def test_load_activation_max_validates_sites_and_values(tmp_path):
    stats = tmp_path / "stats.npz"
    np.savez(stats, **{"0_qkv": np.array([0.0, 1.0, 2.0])})
    assert set(load_activation_max(stats, 1, 3, 0.25)) == {(0, "qkv")}
    with pytest.raises(ValueError, match="alpha"):
        load_activation_max(stats, 1, 3, float("nan"))
    with pytest.raises(ValueError, match="keys"):
        load_activation_max(stats, 2, 3, 0.25)
    np.savez(stats, **{"0_qkv": np.array([0.0, 1.0, np.inf])})
    with pytest.raises(ValueError, match="finite"):
        load_activation_max(stats, 1, 3, 0.25)
