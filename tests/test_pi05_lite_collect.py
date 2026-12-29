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


def test_replay_plan_preserves_episode_order(collector):
    replay = collector.plan("replay")
    # Existing replay manifests bind all 600 starts, their order and cohort IDs.
    plan_hash = hashlib.sha256(json.dumps(list(replay.items())).encode()).hexdigest()
    assert plan_hash == "556073a78571575165523fa07230c7161a29d5489113130de18253f05064be7d"
    assert list(replay)[:11] == [("libero_10", t, 11) for t in range(10)] + [("libero_10", 0, 13)]
    assert Counter(replay.values()) == {i: 100 for i in range(6)}
    assert Counter(collector.plan("replay", 1).values()) == {i: 10 for i in range(6)}
    for suite in ("spatial", "object", "goal"):
        assert {e for s, _, e in replay if s == suite} == set(range(2, 50, 5))


def test_cli_collects_only_replay(collector, monkeypatch):
    calls = []
    monkeypatch.setattr(collector, "collect", lambda args, split, run: calls.append(split))
    argv = ["--checkpoint", "checkpoint", "--out", "recordings"]
    collector.main(argv)
    collector.main([*argv, "--split", "replay"])
    for split in ("cal", "all"):
        with pytest.raises(SystemExit):
            collector.main([*argv, "--split", split])
        with pytest.raises(ValueError, match="replay"):
            collector.plan(split)
    assert calls == ["replay", "replay"]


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
    result = _record(("libero_10", 0, 11))
    result["images"][1, 0, 0, 0, 0] = 120
    with pytest.raises(ValueError, match="digest"):
        collector.sample(result, 0)


@pytest.mark.parametrize(
    "suite,episode,cohort,seed,extra",
    [("libero_10", 11, 0, [251225, 3, 11, 2], 3), ("goal", 2, 5, [20261226, 3, 3, 2, 2, 1], 1)],
)
def test_replay_noise_keeps_original_draw_and_seed(collector, suite, episode, cohort, seed, extra):
    record = _record((suite, 3, episode))
    data = collector.sample(record, cohort)
    noise = collector.noise_draws(data, 2)
    np.testing.assert_array_equal(noise[0], record["noise"][2])
    rng = np.random.default_rng(seed)
    np.testing.assert_array_equal(noise[1:], rng.standard_normal((extra, 10, 32), dtype=np.float32))


def test_out_of_order_collection_and_resume(collector, tmp_path, monkeypatch):
    keys = list(collector.plan("replay"))[:3]
    monkeypatch.setattr(collector, "plan", lambda *_: dict.fromkeys(keys, 0))
    args = SimpleNamespace(out=tmp_path, per_task=10, resume=False)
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

    path = tmp_path / "replay.npz"
    with pytest.raises(InterruptedError):
        collector.collect(args, "replay", run)
    assert not path.exists()
    with pytest.raises(FileExistsError):
        collector.collect(args, "replay", run)
    args.resume = True
    identity = "changed"
    with pytest.raises(ValueError, match="protocol"):
        collector.collect(args, "replay", run)
    identity = "fixed"
    collector.collect(args, "replay", run)
    assert calls == keys[::-1]
    with np.load(path, allow_pickle=False) as data:
        assert tuple(data) == collector.REPLAY_FIELDS
        np.testing.assert_array_equal(data["task"], np.repeat([t for _, t, _ in keys], 3))
        np.testing.assert_array_equal(data["query"], np.tile(np.arange(3), len(keys)))
        np.testing.assert_array_equal(data["images"][:, 0, 0, 0, 0], data["task"])
        np.testing.assert_array_equal(data["rollout_noise"][:, 0, 0], data["task"])
        summary = json.loads(path.with_suffix(".json").read_text())
        assert summary["frames"] == 3 * len(keys)
        assert summary["fields_sha256"] == {k: hashlib.sha256(data[k]).hexdigest() for k in data}
    assert summary["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert summary["uniform"] == summary["frames"]
    assert {p.name for p in tmp_path.iterdir()} == {"replay.npz", "replay.json", "replay_episodes"}
    collector.collect(args, "replay", run)
    assert calls == keys[::-1]
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="corrupted"):
        collector.collect(args, "replay", run)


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
