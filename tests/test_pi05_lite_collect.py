"""Deterministic frame sampling and recording checks without a simulator or GPU."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def collector(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from pi05_lite_fit import collect

    return collect


def test_collection_splits_are_disjoint_and_ordered(collector):
    cal = collector.plan("cal")
    assert list(cal) == [("libero_10", t, e) for e in (4, 6, 8, 10, 12, 16, 18, 20) for t in range(10)]
    replay = collector.plan("replay")
    assert not set(cal) & set(replay)
    assert list(replay)[:11] == [("libero_10", t, 11) for t in range(10)] + [("libero_10", 0, 13)]
    assert Counter(replay.values()) == {i: 100 for i in range(6)}
    assert Counter(collector.plan("replay", 1).values()) == {i: 10 for i in range(6)}
    for suite in ("spatial", "object", "goal"):
        assert {e for s, _, e in replay if s == suite} == set(range(2, 50, 5))


@pytest.mark.parametrize(
    "suite,extra", [("libero_10", [4, 17]), ("spatial", [11]), ("object", [1]), ("goal", [16])]
)
def test_eight_regular_queries_and_deterministic_transitions(collector, suite, extra):
    actions = np.ones((19, 10, 7), np.float32)
    actions[:, 5:, 6] = -1
    query, uniform = collector.select_queries(actions, suite, 3, 4)
    np.testing.assert_array_equal(query[uniform], [0, 3, 5, 8, 10, 13, 15, 18])
    np.testing.assert_array_equal(query[~uniform], extra)
    assert np.all(np.diff(query) > 0)
    # A sign change outside the gripper coordinate must not select extra frames.
    actions[:, 5:, :] = -1
    actions[:, :, 6] = 1
    query, uniform = collector.select_queries(actions, suite, 3, 4)
    assert len(query) == 8 and uniform.all()


def test_short_episodes_never_duplicate_a_query(collector):
    actions = np.zeros((3, 10, 7), np.float32)
    query, uniform = collector.select_queries(actions, "libero_10", 0, 4)
    np.testing.assert_array_equal(query, np.arange(3))
    assert uniform.all()
    actions[2, 0, 6] = np.nan
    with pytest.raises(ValueError, match="finite"):
        collector.select_queries(actions, "libero_10", 0, 4)


def _record(key):
    suite, task, episode = key
    images = np.full((3, 2, 224, 224, 3), task, dtype=np.uint8)
    return {
        "suite": suite,
        "task": task,
        "episode": episode,
        "prompt": f"task {task}",
        "signature": "fixed",
        "images": images,
        "frame_sha": [hashlib.sha256(pair).hexdigest() for pair in images],
        "states": np.full((3, 8), episode, dtype=np.float32),
        "noise": np.full((3, 10, 32), task, dtype=np.float32),
        "actions": np.ones((3, 10, 7), np.float32),
    }


def test_sample_rejects_wrong_frames(collector):
    result = _record(("libero_10", 0, 4))
    result["images"][1, 0, 0, 0, 0] = 120
    with pytest.raises(ValueError, match="digest"):
        collector.sample(result, -1)


@pytest.mark.parametrize("split", ["cal", "replay"])
def test_out_of_order_collection_and_resume(collector, tmp_path, monkeypatch, split):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    monkeypatch.delenv("PI05_LITE_POLICY_PYTHON", raising=False)
    keys = list(collector.plan(split))[: 80 if split == "cal" else 3]
    cohort = -1 if split == "cal" else 0
    monkeypatch.setattr(collector, "plan", lambda *_: dict.fromkeys(keys, cohort))
    args = SimpleNamespace(out=tmp_path, per_task=10, resume=False, policy_launcher=None)
    identity = "fixed"
    calls = []

    def run(args, starts, mode, lite_dir, capture, on_ready):
        assert mode == "plain" and capture and lite_dir is None
        on_ready({"signature": identity})
        for key in reversed(starts):
            calls.append(key)
            yield _record(key)
            if len(calls) == 1:
                raise InterruptedError("simulated interruption")

    path = tmp_path / ("observations.npz" if split == "cal" else "replay.npz")
    with pytest.raises(InterruptedError):
        collector.collect(args, split, run)
    assert not path.exists()
    with pytest.raises(FileExistsError):
        collector.collect(args, split, run)
    args.resume = True
    identity = "changed"
    with pytest.raises(ValueError, match="protocol"):
        collector.collect(args, split, run)
    identity = "fixed"
    collector.collect(args, split, run)
    assert calls == keys[::-1]
    with np.load(path, allow_pickle=False) as data:
        assert tuple(data) == (collector.FIELDS if split == "cal" else collector.REPLAY_FIELDS)
        np.testing.assert_array_equal(data["task"], np.repeat([t for _, t, _ in keys], 3))
        np.testing.assert_array_equal(data["query"], np.tile(np.arange(3), len(keys)))
        np.testing.assert_array_equal(data["images"][:, 0, 0, 0, 0], data["task"])
        if split == "replay":
            np.testing.assert_array_equal(data["rollout_noise"][:, 0, 0], data["task"])
        summary = json.loads(path.with_suffix(".json").read_text())
        assert summary["frames"] == 3 * len(keys)
        assert summary["fields_sha256"] == {k: hashlib.sha256(data[k]).hexdigest() for k in data}
    assert summary["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    if split == "cal":
        raw = tmp_path / "cal.npz"
        assert summary["raw_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
        with np.load(raw, allow_pickle=False) as logs:
            assert logs.files == [
                "images",
                "states",
                "prompts",
                "noise",
                "first",
                "episode",
                "task",
                "query",
                "steps",
                "uniform",
                "frame_sha",
            ]
            for k in collector.FIELDS:
                assert hashlib.sha256(logs[k]).hexdigest() == summary["fields_sha256"][k]
            assert logs["noise"].shape == (240, 4, 10, 32)
            np.testing.assert_array_equal(logs["noise"][:, 0, 0, 0], logs["task"])
            rng = np.random.default_rng([251225, 0, 4, 0])
            np.testing.assert_array_equal(logs["noise"][0, 1:], rng.standard_normal((3, 10, 32), dtype=np.float32))
            assert logs["uniform"].dtype == np.int64 and logs["uniform"].all()
            assert (logs["steps"] == 3).all() and (logs["first"] == 1).all()
    collector.collect(args, split, run)
    assert calls == keys[::-1]
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="corrupted"):
        collector.collect(args, split, run)


def test_resume_binds_sampler_start_and_all_observation_fields(collector, tmp_path, monkeypatch):
    key = ("libero_10", 0, 11)
    path = tmp_path / "episode.npz"
    original = collector.sample(_record(key), 0)
    original["signature"] = "fixed"
    original["checksum"] = collector._episode_digest(key, 0, original)
    np.savez(path, **original)
    collector._read_episode(path, key, 0, "fixed")
    for wrong_key, cohort in [(("spatial", 0, 11), 0), (key, 1)]:
        with pytest.raises(ValueError, match="checksum"):
            collector._read_episode(path, wrong_key, cohort, "fixed")
    with monkeypatch.context() as patch:
        patch.setattr(collector, "SAMPLER", "next")
        with pytest.raises(ValueError, match="checksum"):
            collector._read_episode(path, key, 0, "fixed")
    for field in collector.REPLAY_FIELDS:
        changed = original[field].copy()
        changed.flat[0] = "changed" if changed.dtype.kind == "U" else 1 - changed.flat[0]
        np.savez(path, **{**original, field: changed})
        with pytest.raises(ValueError, match="checksum"):
            collector._read_episode(path, key, 0, "fixed")
    # Identical bytes must not disguise a different shape.
    np.savez(path, **{**original, "states": original["states"].reshape(-1)})
    with pytest.raises(ValueError, match="checksum"):
        collector._read_episode(path, key, 0, "fixed")
    del original["checksum"]
    np.savez(path, **original)
    with pytest.raises(ValueError, match="protocol"):
        collector._read_episode(path, key, 0, "fixed")
