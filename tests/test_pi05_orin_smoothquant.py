import numpy as np
import pytest
import torch

from flash_rt.frontends.torch._pi05_smoothquant import (
    calibration_identity,
    load_activation_max,
    save_activation_max,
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


@pytest.fixture
def identity(tmp_path):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"header" + bytes(65536) + b"A")

    class Tokenizer:
        def serialized_model_proto(self):
            return b"test tokenizer"

    return calibration_identity(
        checkpoint, ("sp", Tokenizer()), config={"num_views": 2},
        norm_stats={}, preprocessing_id="camera-v1")


def test_load_activation_max_validates_sites_and_values(tmp_path, identity):
    stats = tmp_path / "stats.npz"
    save_activation_max(stats, {"0_qkv": np.array([0.0, 1.0, 2.0])}, identity)
    assert set(load_activation_max(stats, 1, 3, 0.25, identity=identity)) == {(0, "qkv")}
    with pytest.raises(ValueError, match="alpha"):
        load_activation_max(stats, 1, 3, float("nan"), identity=identity)
    with pytest.raises(ValueError, match="keys"):
        load_activation_max(stats, 2, 3, 0.25, identity=identity)
    save_activation_max(stats, {"0_qkv": np.array([0.0, 1.0, np.inf])}, identity)
    with pytest.raises(ValueError, match="finite"):
        load_activation_max(stats, 1, 3, 0.25, identity=identity)


@pytest.mark.parametrize("field", [
    "checkpoint_sha256", "tokenizer_sha256", "tokenizer_backend",
    "norm_stats_sha256", "precision", "config", "preprocessing_id", "schema",
])
def test_same_shape_archive_with_wrong_identity_is_rejected(tmp_path, identity, field):
    path = tmp_path / "stats.npz"
    save_activation_max(path, {"0_qkv": np.ones(3)}, {**identity, field: "different"})
    with pytest.raises(ValueError, match=f"mismatch: {field}"):
        load_activation_max(path, 1, 3, 0.25, identity=identity)


def test_checkpoint_identity_covers_bytes_after_header(tmp_path, identity):
    checkpoint = tmp_path / "model.safetensors"
    with checkpoint.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"B")
    from types import SimpleNamespace
    changed = calibration_identity(
        checkpoint, ("sp", SimpleNamespace(serialized_model_proto=lambda: b"test tokenizer")),
        config={"num_views": 2}, norm_stats={}, preprocessing_id="camera-v1")
    assert changed["checkpoint_sha256"] != identity["checkpoint_sha256"]
    assert {k: v for k, v in changed.items() if k != "checkpoint_sha256"} == {
        k: v for k, v in identity.items() if k != "checkpoint_sha256"}


def test_legacy_archive_requires_recollection(tmp_path, identity):
    path = tmp_path / "stats.npz"
    np.savez(path, **{"0_qkv": np.ones(3)})
    with pytest.raises(ValueError, match="metadata missing"):
        load_activation_max(path, 1, 3, 0.25, identity=identity)
