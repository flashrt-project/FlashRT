"""Numerical checks for the two optional Pi0.5 fast-route projections."""

import ctypes as ct
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from flash_rt.models.pi05 import adaptive as A
from flash_rt.runtime.kernel_graph import KernelGraph

torch = pytest.importorskip("torch")


def test_fit_uses_only_ridge_inputs():
    spec = importlib.util.spec_from_file_location(
        "local_fit", Path(__file__).resolve().parents[1] / "tools/_pi05_lite_regression.py"
    )
    fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit)
    rng = np.random.default_rng(17)
    x = rng.standard_normal((15, 1070), dtype=np.float32)
    x[:, 5] = 1
    y = rng.standard_normal((15, 6), dtype=np.float32)
    orig = x.copy()
    w = fit.ridge(x, y)
    np.testing.assert_array_equal(orig, x)
    assert w.shape == (6, 1072) and (w[:, -1] == 0).all()
    centered = x.astype("d") - x.mean(0, dtype="d")
    centered /= np.maximum(centered.std(0, ddof=1), 1.0e-4)
    out = y.astype("d")
    gram = centered @ centered.T
    pred = gram @ np.linalg.solve(gram + len(x) * np.eye(len(x)), out - out.mean(0)) + out.mean(0)
    np.testing.assert_allclose(x.astype(np.float64) @ w[:, :1070].T + w[:, 1070], pred, atol=2e-7)
    with pytest.raises(ValueError):
        fit.ridge(x[:, :-1], y)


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
    or torch.cuda.get_device_capability() not in ((11, 0), (12, 0))
    or not A._LIBRARY.is_file(),
    reason="SM110 or SM120 with the adaptive library required",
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


def test_lite_benchmark_is_adaptive_only(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "tools/bench_pi05_e2e.py"
    spec = importlib.util.spec_from_file_location("adaptive_bench", script)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    args = [
        "--observations",
        "frames",
        "--checkpoint",
        "weights",
        "--output",
        "report",
        "--kernel-mode",
        "lite",
        "--lite-dir",
        str(tmp_path),
    ]
    assert bench.frontend_options(bench.parse_args(args)) == {"num_views": 2, "pi05_lite": tmp_path}
    for flag, value in (
        ("--denoise-schedule", "0123456789"),
        ("--denoise-schedule", "uniform"),
        ("--num-steps", "10"),
        ("--adaptive-window", "10"),
        ("--adaptive-readout", "heads"),
        ("--plan-a", "a.pt"),
        ("--plan-a-stage", "rows"),
    ):
        with pytest.raises(SystemExit):
            bench.parse_args(args + [flag, value])

    (tmp_path / "heads").mkdir()
    monkeypatch.setattr(A, "_LIBRARY", tmp_path / "lib.so")
    files = {
        "lite": "lite.pt",
        "manifest": "heads/manifest.json",
        "readout": "heads/readout.npz",
        "adaptive": "lib.so",
    }
    for name, path in files.items():
        (tmp_path / path).write_bytes(name.encode())
    report = bench._lite_report(tmp_path, ["0479", "035789", "0479", "0123456789"], [2, 3, 4, 5])
    assert report["denoise_schedule"] == "adaptive" and report["adaptive_window"] == 5
    assert report["mean_steps"] == 6
    assert report["by_path"]["0479"] == {"count": 2, "p50_ms": 3, "p95_ms": 3.9}
    assert report["by_path"]["0123456789"]["count"] == 1
    for name in files:
        assert report[name + "_sha256"] == hashlib.sha256(name.encode()).hexdigest()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((11, 0), (12, 0))
    or not A._LIBRARY.is_file()
    or not os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT")
    or not os.environ.get("PI05_LITE_DIR"),
    reason="needs SM110 or SM120, the local FP32 checkpoint and fitted readouts",
)
@torch.no_grad()
def test_fitted_graph_against_independently_decoded_short_endpoints():
    """Check deployed graph inputs, hidden layout, choice of head and physical output."""
    from flash_rt.core.utils.actions import unnormalize_actions
    thor = torch.cuda.get_device_capability() == (11, 0)
    if thor:
        from flash_rt.frontends.torch.pi05_thor_lite import Pi05TorchFrontendThorLite as Frontend
    else:
        from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4 as Frontend

    model = Frontend(
        os.environ["PI05_LIBERO_PYTORCH_CHECKPOINT"],
        pi05_lite=os.environ["PI05_LITE_DIR"],
    )
    fixture = Path(__file__).resolve().parents[1] / "examples/thor/assets/pi05_libero.npz"
    with np.load(fixture, allow_pickle=False) as z:
        obs = [
            {"image": z[f"img_{i}"], "wrist_image": z[f"wrist_{i}"], "state": z[f"state_{i}"]}
            for i in range(int(z["n"]))
        ]
    prompt = "pick up the black bowl and place it on the plate"
    model.set_prompt(prompt)
    model.calibrate(obs)
    lo, hi = [np.asarray(model.norm_stats["state"][k][:8], np.float32) for k in ("q01", "q99")]
    steps = model._arguments.steps if thor else model._arguments["expert"]["steps"]
    full = {"steps": list(steps)}
    router = model._adaptive
    rng = np.random.default_rng(2026)
    for state in (False, True):
        code = A.schedules(state)[0]
        model._adaptive = router
        steps[:] = full["steps"]
        model._prompt_pipeline_cache.clear()
        for frame in obs:
            z = rng.standard_normal((10, 32), dtype=np.float32)
            raw = frame["state"].astype(np.float32)
            model.set_prompt(prompt, state=(raw - lo) / (hi - lo + 1.0e-6) * 2 - 1 if state else None)
            candidate = model.infer(frame, noise=z)
            if candidate["path"] == code:
                break
        else:
            pytest.fail(f"no low-risk case for {code}")
        model._adaptive = None

        def raw_endpoint(path, frame=frame, z=z):
            model._prompt_pipeline_cache.clear()
            steps[:] = A._steps(full, path)["steps"]
            model.infer(frame, noise=z)
            return model._buffers["a_x"].view(torch.float32)[:320].cpu().numpy().reshape(10, 32)

        first = raw_endpoint("0")[:, :7].copy()
        gripper = unnormalize_actions(first, model.norm_stats)[:, 6]
        assert (gripper >= .8).all() or (gripper <= -.8).all()
        y = raw_endpoint(code).copy()
        h = model._buffers["a_residual"].view(torch.float32).reshape(-1, 1024)[:10].cpu().numpy().astype("d")
        h /= np.sqrt((h * h).mean(-1, keepdims=True) + 1.0e-6)
        x = np.concatenate([first, y[:, :7] - first, z, h], 1)
        w = router.heads[code].cpu().numpy()
        y[:, :6] += x @ w[:, :1070].T + w[:, 1070]
        expected = unnormalize_actions(y, model.norm_stats)[:, :7]
        np.testing.assert_allclose(candidate["actions"], expected, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_array_equal(candidate["actions"][:, 6], expected[:, 6])
