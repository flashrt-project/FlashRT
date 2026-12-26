"""Numerical checks for the two optional Pi0.5 fast-route projections."""

import ctypes as ct
import hashlib
import json

import numpy as np
import pytest

from flash_rt.models.pi05 import adaptive as A
from flash_rt.runtime.kernel_graph import KernelGraph

torch = pytest.importorskip("torch")


def test_mismatched_release(tmp_path):
    ck = tmp_path / "checkpoint"
    base = ck / "assets/physical-intelligence/libero"
    base.mkdir(parents=True)
    (ck / "model.safetensors").write_bytes(b"example")
    (base / "norm_stats.json").write_bytes(b"example")
    tiny = hashlib.sha256(b"example").hexdigest()
    x = np.zeros((6, 1072), np.float32)
    for bad in ["none", "shape", "missing", "nan"]:
        q = x.copy()
        if bad == "nan":
            q[1, 1] = np.nan
        data = {"0479": q[:, :22] if bad == "shape" else q}
        if bad != "missing":
            data["069"] = x
        np.savez(tmp_path / "readout.npz", **data)
        manifest = {
            "format": "pi05-fused-adaptive-v1",
            "precision": "nvfp4",
            "routes": ["0479", "069"],
            "features": 1070,
            "checkpoint_sha256": tiny,
            "normalization_sha256": tiny,
            "readout_sha256": A.digest(tmp_path / "readout.npz"),
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        if bad == "none":
            np.testing.assert_array_equal(A.readout(tmp_path, ck)["0479"], x)
        else:
            with pytest.raises(ValueError):
                A.readout(tmp_path, ck)
    (ck / "model.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checkpoint"):
        A.readout(tmp_path, ck)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0)
    or not A._LIBRARY.is_file(),
    reason="SM120 with the adaptive library required",
)
def test_native_readout_matches_reference():
    torch.manual_seed(802)
    router = A.Adaptive({"actions": {"q01": [-1] * 7, "q99": [1] * 7}})
    x = torch.randn(A.BUFFER_BYTES // 4, device="cuda")
    noise = torch.randn(10, 32, device="cuda")
    residual = torch.randn(10, 1024, device="cuda")
    stat = torch.zeros(10, 16, device="cuda", dtype=torch.int64)
    stat[:, 1] = torch.round(1048576 * residual.square().sum(-1)).long()
    weights = torch.randn(6, 1072, device="cuda") * 0.002
    saved = x[324:].view(10, 7)
    initial = x[:320].view(10, 32)
    expected = x.cpu().numpy().copy()
    inv = torch.rsqrt(stat[:, 1, None].float() / (1024 * 1048576) + 1.0e-6)
    features = torch.cat([saved, initial[:, :7] - saved, noise, residual * inv], dim=1)
    packed = weights.cpu().numpy()
    y = features.cpu().numpy().astype("d") @ packed[:, :1070].T + packed[:, 1070]
    expected[:320].reshape(10, 32)[:, :6] += y

    def build(body):
        node = ct.c_void_p()
        A._check(
            router.lib.pi05_add_readout(
                body,
                x.data_ptr(),
                noise.data_ptr(),
                residual.data_ptr(),
                stat.data_ptr(),
                weights.data_ptr(),
                ct.byref(node),
            )
        )
        return node

    g = KernelGraph()
    g.add_external(build)
    g.build().launch(torch.cuda.current_stream().cuda_stream)
    got = x.cpu().numpy()
    np.testing.assert_allclose(got, expected, atol=4e-7, rtol=1e-7)
    np.testing.assert_array_equal(got[320:], expected[320:])
    np.testing.assert_array_equal(got[:320].reshape(10, 32)[:, 6:], expected[:320].reshape(10, 32)[:, 6:])
