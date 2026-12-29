"""Independent CPU checks for the Lite selector and action readout."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as fused
from flash_rt.models.pi05.adaptive import digest, readout


@pytest.fixture(scope="module")
def tools():
    location = str(Path(__file__).resolve().parents[1] / "tools")
    before = list(sys.path)
    sys.path.insert(0, location)
    try:
        yield tuple(importlib.import_module(name) for name in (
            "pi05_lite_teacher", "fit_pi05_selector", "fit_pi05_lite_heads"
        ))
    finally:
        sys.path[:] = before


def test_projected_loss_balances_groups_and_replan_window(tools):
    t = tools[0]
    std = np.linspace(.02, 1., 7)
    probes = t.signs(std, 3, 9)
    assert probes.shape == (3, 2, 10, 7)
    np.testing.assert_array_equal(probes, t.signs(std, 3, 9))
    assert not np.array_equal(probes, t.signs(std, 3, 99))
    sq = (probes * std) ** 2
    for group in (sq[..., :3], sq[..., 3:6], sq[..., 6:]):
        np.testing.assert_allclose(group[:, :, :5].sum(-1), 1., rtol=1.e-6)
        np.testing.assert_allclose(group[:, :, 5:].sum(-1), .35, rtol=1.e-6)


def test_v24_feature_layout(tools):
    x = torch.randn(512, 1152, generator=torch.Generator().manual_seed(91)).half().float()
    data = fused._by_rows(x / 8).half().contiguous().view(torch.uint8).flatten()
    squares = (x.square().sum(-1) * 2**20).round().long().view(torch.uint8)
    got = tools[1].residual(data, squares).flatten(0, 1)
    torch.testing.assert_close(got, x * fused._rms_scale(x), rtol=2.e-6, atol=1.e-6)


def test_ridge_recovers_visual_order_and_holds_out_samples(tools):
    x = torch.randn(20, 32, 8, generator=torch.Generator().manual_seed(123))
    mass = (x[..., 2] + x[..., 3]).exp()
    train = torch.arange(len(x)) < 16
    w, report = tools[1].train_view(x, mass, train, 12)
    assert report["retained"] > .97 * report["oracle"] > report["random"]
    assert w[2] > 0 and w[3] > 0
    offset = x.clone()
    offset[~train] += 17.
    w2, _ = tools[1].train_view(offset, mass, train, 12)
    torch.testing.assert_close(w2, w)
    with pytest.raises(ValueError):
        tools[1].train_view(x, mass, torch.ones_like(train), 12)


def test_calibration_frames_use_their_actual_prompt_and_saliency(tools):
    z = {"order": np.array([2, 0, 1]), "ids": [[1], [2], [3]], "state_ids": [[7, 4], [8, 9], [6, 5]],
         "images": np.zeros((3, 2, 224, 224, 3), np.uint8), "episode": np.array([19, 4, 35]),
         "demo_validation": np.array([True, False, False]), "demo_manifest_sha256": "demo"}
    mass = torch.ones(3, 2, 256)
    mass[1, 1, 0] = 1000
    frames = tools[1].frame_set(z, 3, mass)
    assert [f["index"] for f in frames] == [2, 0, 1]
    assert [f["demo_episode"] for f in frames] == [35, 19, 4]
    assert [f["demo_validation"] for f in frames] == [False, True, False]
    assert [f["ids"].tolist() for f in frames] == [[3], [7, 4], [2]]
    assert frames[1]["importance"][256] == 3.
    assert frames[0]["importance"].min() == 1.


def test_low_risk_uses_both_halves_of_the_chunk_and_excludes_nan(tools):
    p = np.ones((7, 10, 7), np.float32)
    p[1, 0, 6], p[2, 9, 6], p[3, 8, 6], p[4, 4, 6], p[5, 1, 6] = 0., -.97, np.nan, np.inf, .79
    p[6, :, 6] = -1.
    np.testing.assert_array_equal(tools[2].low_risk(p, -np.ones(7), 2 * np.ones(7)), [0, 6])


@pytest.mark.parametrize("backend", ["sp", "openpi"])
def test_lite_tokenizer_binds_the_loaded_model(monkeypatch, tmp_path, backend):
    from flash_rt.frontends.torch import pi05_rtx
    from flash_rt.frontends.torch._pi05_fused_lite_weights import lite_tokenizer

    # The configured path may differ from the cached processor or OpenPI's model.
    path = tmp_path / "tokenizer.model"
    path.write_bytes(b"other")
    monkeypatch.setenv("FLASH_RT_PALIGEMMA_TOKENIZER", str(path))
    sp = SimpleNamespace(serialized_model_proto=lambda: b"loaded", bos_id=lambda: 1, Encode=lambda text: [2])
    tok = sp if backend == "sp" else SimpleNamespace(
        _tokenizer=sp, tokenize=lambda text, state: (np.array([1, 2, 108]), np.ones(3, bool))
    )
    monkeypatch.setattr(pi05_rtx, "_get_tokenizer", lambda max_len: (backend, tok))
    encode, fingerprint = lite_tokenizer()
    assert fingerprint == hashlib.sha256(b"loaded").hexdigest()
    monkeypatch.setattr(pi05_rtx, "_get_tokenizer", lambda _: pytest.fail("replaced the verified tokenizer"))
    assert encode("pick up") == [1, 2, 108]
    if backend == "openpi":
        def fail(text, state):
            raise RuntimeError("tokenization failed")

        tok.tokenize = fail
        with pytest.raises(RuntimeError, match="tokenization failed"):
            encode("pick up")


def test_readout_is_tied_to_prefix_stage_and_store(tmp_path):
    ck = tmp_path / "ck"
    stats = ck / "assets/physical-intelligence/libero/norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.write_bytes(b"stats")
    matrix = ck / "model.safetensors"
    matrix.write_bytes(b"test-checkpoint")
    data = tmp_path / "plan.pt"
    data.write_bytes(b"compact weights")
    head = np.zeros((6, 1072), np.float32)
    np.savez(tmp_path / "readout.npz", **{"0479": head, "069": head})
    manifest = {"format": "pi05-plan-a-adaptive-v1", "precision": "nvfp4", "features": 1070, "routes": ["0479", "069"],
                    "checkpoint_sha256": digest(matrix), "normalization_sha256": digest(stats),
                    "readout_sha256": digest(tmp_path / "readout.npz"), "plan_a_sha256": digest(data), "plan_a_stage": "a"}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    tokenizer = hashlib.sha256(b"calibration").hexdigest()
    with pytest.raises(ValueError, match="missing tokenizer_sha256"):
        readout(tmp_path, ck, lite_store=data, tokenizer_sha256=tokenizer)
    manifest["tokenizer_sha256"] = tokenizer
    path.write_text(json.dumps(manifest))
    assert set(readout(tmp_path, ck, lite_store=data, tokenizer_sha256=tokenizer)) == {"0479", "069"}
    for actual in (None, hashlib.sha256(b"other").hexdigest()):
        with pytest.raises(ValueError, match="tokenizer digest mismatch"):
            readout(tmp_path, ck, lite_store=data, tokenizer_sha256=actual)
    with pytest.raises(ValueError, match="Lite"):
        readout(tmp_path, ck)
    with pytest.raises(ValueError, match="Lite"):
        readout(tmp_path, ck, lite_store=data, stage="body", tokenizer_sha256=tokenizer)
    data.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="Lite"):
        readout(tmp_path, ck, lite_store=data, tokenizer_sha256=tokenizer)
