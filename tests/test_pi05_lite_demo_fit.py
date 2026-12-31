"""CPU checks for the training demonstrations used by the Pi0.5 Lite fit."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from pi05_lite_fit import inputs

    # Use the full observation schema with synthetic pixels and no checkpoint.
    turn = np.repeat(np.arange(20), 40)
    task = (np.arange(800) % 40) ^ (turn % 2)
    z = dict(images=np.zeros((800, 2, 224, 224, 3), np.uint8), states=np.zeros((800, 8), np.float32),
             task=task, episode=task * 5 + turn % 5, query=turn // 5, prompts=task.astype(str))
    meta = dict(source="physical-intelligence/libero", revision=inputs.TRAIN_REVISION,
                sampler=inputs.TRAIN_SAMPLER, split="train", frames=800, episodes=200,
                sha256="archive", seed=inputs.TRAIN_SEED, reserved_episodes=list(range(200, 240)),
                validation_episodes=list(range(1, 200, 5)),
                fields_sha256={k: hashlib.sha256(v).hexdigest() for k, v in z.items()})
    monkeypatch.setattr(inputs, "TRAIN_PLAN_SHA256", inputs.train_plan_digest(z, meta))
    return inputs, z, meta


def test_demo_validation_requires_the_training_plan(demo):
    inputs, z, meta = demo
    assert len(inputs.validate_train(z, meta, "archive")) == 800
    for field in ("source", "revision", "split", "sha256", "sampler", "seed", "frames", "episodes"):
        with pytest.raises(ValueError, match=field):
            inputs.validate_train(z, dict(meta, **{field: "changed"}), "archive")
    with pytest.raises(ValueError, match="validation episode"):
        inputs.validate_train(z, dict(meta, validation_episodes=list(reversed(meta["validation_episodes"]))), "archive")
    with pytest.raises(ValueError, match="reserved episodes"):
        inputs.validate_train(z, dict(meta, reserved_episodes=meta["validation_episodes"]), "archive")
    with pytest.raises(ValueError, match="sampling plan"):
        inputs.validate_train(dict(z, query=z["query"] + 1), meta, "archive")
    with pytest.raises(ValueError, match="field hashes"):
        inputs.validate_train(z, dict(meta, fields_sha256={}), "archive")
    with pytest.raises(ValueError, match="only raw"):
        inputs.validate_train(dict(z, actions=np.zeros(800)), meta, "archive")
    with pytest.raises(ValueError, match="repeated"):
        inputs.validate_train(dict(z, query=np.zeros(800, dtype=int)), meta, "archive")
    with pytest.raises(ValueError, match="prompt modes"):
        order = np.argsort(z["task"].reshape(20, 40), axis=1) + np.arange(20)[:, None] * 40
        inputs.validate_train({k: v[order.ravel()] if k != "images" else v for k, v in z.items()}, meta, "archive")


def test_demo_corpus_preserves_order_and_binds_teacher(demo, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import pi05_lite_teacher as teacher
    from pi05_lite_fit import data

    _, z, meta = demo
    obs = tmp_path / "observations.npz"
    stats = tmp_path / "assets/physical-intelligence/libero/norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.write_text(json.dumps({"norm_stats": {"state": {"q01": [-1] * 8, "q99": [1] * 8}}}))
    (tmp_path / "model.safetensors").touch()
    # Avoid writing and reloading 230 MiB in a CPU test.
    obs.write_bytes(b"example")
    meta["sha256"] = data.digest(obs)
    index = tmp_path / "sample-index.csv"
    index.write_bytes(b"index")
    meta["sample_index_sha256"] = data.digest(index)
    obs.with_suffix(".json").write_text(json.dumps(meta))

    class Archive(dict):
        files = z.keys()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(np, "load", lambda path, allow_pickle: Archive(z))

    def tokenize(text, max_len, state=None):
        return [1] if state is None else [1, 2]

    monkeypatch.setattr(data, "lite_tokenizer", lambda: (tokenize, "loaded"))
    actual = data.corpus(tmp_path, obs)
    np.testing.assert_array_equal(actual["order"], np.arange(800))
    np.testing.assert_array_equal(actual["demo_validation"], actual["episode"] % 5 == 1)
    shared = teacher.provenance(tmp_path, obs, actual)
    assert shared["demo_tokenizer_sha256"] == "loaded"
    assert shared["demo_manifest_sha256"] == data.digest(obs.with_suffix(".json"))
    assert shared["observations_sha256"] == data.digest(obs)
    index.write_bytes(b"other index")
    with pytest.raises(ValueError, match="sample index"):
        data.corpus(tmp_path, obs)
    index.write_bytes(b"index")
    obs.with_suffix(".json").write_text('{"split": "cal"}')
    with pytest.raises(ValueError, match="training demonstration manifest"):
        data.corpus(tmp_path, obs)
    with pytest.raises(ValueError, match="manifest changed"):
        teacher.provenance(tmp_path, obs, actual)


def test_ffn_honors_selector_episode_split(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import fit_pi05_lite as fit
    import fit_pi05_selector as selector

    z = dict(images=np.zeros((4, 2, 224, 224, 3), np.uint8), order=np.arange(4),
             episode=np.array([7, 42, 7, 42]), demo_validation=np.array([False, True, False, True]),
             demo_manifest_sha256="same", ids=[[1]] * 4, state_ids=[[1, 2]] * 4)
    z["images"][:, 0, 0, 0, 0] = np.arange(4)
    frames = selector.frame_set(z, 4, torch.ones((4, 2, 256)))
    assert fit.split(frames) == ([0, 2], [1, 3])
    assert [len(x["ids"]) for x in frames] == [1, 2, 1, 2]
    rows, exported = tmp_path / "rows.pt", tmp_path / "frames.pt"
    rows.write_bytes(b"selector")
    torch.save(frames, exported)
    metrics = dict(selector_sha256=fit.digest(rows), frames_sha256=fit.digest(exported), demo_manifest_sha256="same")
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(metrics))
    assert fit.selector_inputs(rows, exported, 4)[1:3] == ([0, 2], [1, 3])
    for key in metrics:
        path.write_text(json.dumps(dict(metrics, **{key: "stale"})))
        with pytest.raises(ValueError, match="selector"):
            fit.selector_inputs(rows, exported, 4)
    frames[-1]["demo_validation"] = False
    with pytest.raises(ValueError, match="both demonstration splits"):
        fit.split(frames)

    frames[-1]["demo_validation"] = True
    with pytest.raises(ValueError, match="mixed demonstration"):
        fit.split([*frames[:-1], dict(frames[-1], demo_manifest_sha256="other")])
    for name in ("demo_manifest_sha256", "demo_validation", "demo_episode"):
        stripped = [{k: v for k, v in frame.items() if k != name} for frame in frames]
        with pytest.raises(ValueError, match="demonstration"):
            fit.split(stripped)
