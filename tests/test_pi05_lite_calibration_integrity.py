"""CPU regressions for Lite calibration inputs, including command-line preflight."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import fit_pi05_lite_heads as heads
    import pi05_lite_teacher as teacher

    from flash_rt.models.pi05.adaptive import digest

    stats = tmp_path / "assets/physical-intelligence/libero/norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.write_bytes(b"normalization")
    (tmp_path / "model.safetensors").write_bytes(b"checkpoint")
    obs = tmp_path / "observations.npz"
    obs.write_bytes(b"recording")
    z = {
        "ids": [[1, 2], [3]],
        "state_ids": [[1], [2, 3]],
        "images": np.zeros(2),
        "noise": np.zeros((2, 2, 10, 32), np.float32),
        "order": np.arange(2),
    }
    # pi05_lite_fit.data imports the production tokenizer and CUDA runtime at import time.
    data = SimpleNamespace(
        corpus=lambda *args: z,
        deterministic=lambda: pytest.fail("started CUDA before validating both caches"),
        digest=digest,
        save=lambda path, values: np.savez(path, **values),
    )
    monkeypatch.setitem(sys.modules, "pi05_lite_fit.data", data)
    common = teacher.provenance(tmp_path, obs, z)
    return SimpleNamespace(
        teacher=teacher,
        heads=heads,
        data=data,
        z=z,
        common=common,
        meta=teacher.target_metadata(common, z),
        actions=np.ones((2, 2, 10, 7), np.float32),
        argv=["plan_a", "--checkpoint", str(tmp_path), "--observations", str(obs)],
    )


def test_teacher_records_each_mode_and_frame_boundary(inputs, tmp_path, monkeypatch):
    t = inputs.teacher
    monkeypatch.setattr(inputs.data, "deterministic", lambda: None)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *_: None)
    monkeypatch.setattr(t, "Teacher", lambda *_: object())
    monkeypatch.setattr(t, "targets", lambda model, z, state, out: inputs.actions + state)
    monkeypatch.setattr(t, "saliency", lambda *_: np.ones((2, 512), np.float32))
    monkeypatch.setattr(sys, "argv", inputs.argv + ["--out", str(tmp_path), "--count", "2"])
    t.main()
    for i, (mode, packed) in enumerate([("plain", [2, 1, 2, 1, 3]), ("state", [1, 1, 2, 2, 3])]):
        path = tmp_path / (mode + ".npz")
        expected = hashlib.sha256(np.array(packed, dtype="<i8").tobytes()).hexdigest()
        with np.load(path, allow_pickle=False) as archive:
            assert archive["prompt_mode"] == mode
            assert archive["tokens_sha256"] == expected
        np.testing.assert_array_equal(t.load_targets(path, inputs.meta[mode], 2), inputs.actions + i)


@pytest.mark.parametrize("entry", ["teacher", "heads"])
@pytest.mark.parametrize(
    "error, field",
    [("legacy", "prompt_mode"), ("copied", "prompt_mode"), ("tokens", "tokens_sha256"), ("noise", "noise_sha256")],
)
def test_bad_second_target_rejected_before_gpu(inputs, tmp_path, monkeypatch, entry, error, field):
    state = dict(inputs.meta["state"])
    if error == "legacy":
        state = inputs.common
    elif error == "copied":
        state = inputs.meta["plain"]
    elif error == "tokens":
        # Same flattened token stream, different frame boundaries.
        state["tokens_sha256"] = inputs.meta["plain"]["tokens_sha256"]
    else:
        state["noise_sha256"] = "0" * 64
    np.savez(tmp_path / "state.npz", actions=inputs.actions, **state)
    if entry == "teacher":
        # Resume with only state present. Never compute plain when state is stale.
        argv = ["--out", str(tmp_path), "--count", "2"]
    else:
        np.savez(tmp_path / "plain.npz", actions=inputs.actions, **inputs.meta["plain"])
        argv = ["--teacher", str(tmp_path), "--store", "unused.pt", "--out", str(tmp_path / "heads")]
    monkeypatch.setattr(sys, "argv", inputs.argv + argv)
    with pytest.raises(ValueError, match=rf"state.npz.*{field}.*regenerate.*pi05_lite_teacher.py"):
        getattr(inputs, entry).main()
    assert not (tmp_path / "heads").exists()


def test_fit_binds_heads_to_corpus_tokenizer(inputs, tmp_path, monkeypatch):
    from flash_rt.models.pi05.adaptive import readout

    def save(path, data):
        if path.suffix == ".npz":
            np.savez(path, **data)
        else:
            path.write_text(json.dumps(data))

    for mode, meta in inputs.meta.items():
        np.savez(tmp_path / (mode + ".npz"), actions=inputs.actions, **meta)
    store, fixture, out = tmp_path / "lite.pt", tmp_path / "fixture.npz", tmp_path / "heads"
    store.write_bytes(b"store")
    np.savez(fixture, n=0)
    tokenizer = hashlib.sha256(b"corpus tokenizer").hexdigest()
    inputs.z["tokenizer_sha256"] = tokenizer
    model = SimpleNamespace(set_prompt=lambda _: None, calibrate=lambda _: None, _arguments={"expert": {"steps": []}})
    monkeypatch.setitem(sys.modules, "flash_rt.frontends.torch.pi05_rtx_fused_nvfp4",
                        SimpleNamespace(_FusedFrontend=lambda *a, **kw: model))
    monkeypatch.setattr(inputs.data, "deterministic", lambda: None)
    monkeypatch.setattr(inputs.data, "save", save)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *_: None)
    monkeypatch.setattr(inputs.heads, "fit_route", lambda *a: (np.zeros((6, 1072), np.float32), 1))
    monkeypatch.setattr(sys, "argv", inputs.argv + [
        "--teacher", str(tmp_path), "--store", str(store), "--out", str(out), "--fixture", str(fixture),
    ])
    inputs.heads.main()
    assert json.loads((out / "manifest.json").read_text())["tokenizer_sha256"] == tokenizer
    assert set(readout(out, tmp_path, lite_store=store, tokenizer_sha256=tokenizer)) == {"0479", "069"}


@pytest.mark.parametrize("bad", ["missing", "shape", "dtype", "nan"])
def test_invalid_teacher_actions(inputs, tmp_path, bad):
    path = tmp_path / "state.npz"
    actions = inputs.actions
    if bad == "shape":
        actions = actions[:1]
    elif bad == "dtype":
        actions = actions.astype(np.float64)
    elif bad == "nan":
        actions[-1, -1, -1, -1] = np.nan
    np.savez(path, **inputs.meta["state"], **({} if bad == "missing" else {"actions": actions}))
    with pytest.raises(ValueError, match="actions.*regenerate"):
        inputs.teacher.load_targets(path, inputs.meta["state"], 2)
