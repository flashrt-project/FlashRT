"""Replay identities, sampled noise and measurement checks without a GPU."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from pi05_lite_fit import evaluate

    return evaluate


@pytest.fixture
def recording(api, tmp_path):
    norm = tmp_path / api.reference.NORM_FILE
    norm.parent.mkdir(parents=True)
    norm.write_text(json.dumps({"norm_stats": {"state": {"q01": [-1] * 8, "q99": [1] * 8}}}))
    (tmp_path / "model.safetensors").write_bytes(b"checkpoint")
    # LIBERO-10 with one extra transition, then a three-query Spatial episode.
    images = np.full((12, 2, 224, 224, 3), 18, np.uint8)
    path = tmp_path / "replay.npz"
    np.savez(
        path,
        images=images,
        states=np.zeros((12, 8), np.float32),
        prompts=np.repeat("pick", 12),
        frame_sha=[hashlib.sha256(pair).hexdigest() for pair in images],
        cohort=[0] * 9 + [3] * 3,
        episode=[11] * 9 + [2] * 3,
        task=[2] * 12,
        query=[*range(9), *range(3)],
        uniform=np.arange(12) != 1,
        rollout_noise=np.arange(12 * 320, dtype=np.float32).reshape(12, 10, 32),
    )
    return path


def encode(text, state):
    return [2, 3] if state is None else [2, 3, 4]


def test_thor_fixture_uses_paired_views_and_fp16_noise(api, recording):
    def prompt(text, state):
        assert text == "pick up the black bowl and place it on the plate" and state is None
        return [2, 3]

    z, rows, _, identity = api.reference.prepare_thor_fixture(recording.parent, api.FIXTURE, prompt)
    assert len(rows) == 8
    assert identity["observations_sha256"] == api.reference.digest(api.FIXTURE)
    with np.load(api.FIXTURE, allow_pickle=False) as fixture:
        for i, row in enumerate(rows):
            assert row.frame == i and not row.state and row.tokens == [2, 3]
            np.testing.assert_array_equal(z["images"][i, 0], fixture[f"img_{i}"])
            np.testing.assert_array_equal(z["images"][i, 1], fixture[f"wrist_{i}"])
            noise = np.random.RandomState(20261007 + i).randn(10, 32).astype(np.float16)
            assert row.noise.shape == (1, 10, 32) and row.noise.dtype == np.float32
            np.testing.assert_array_equal(row.noise[0], noise.astype(np.float32))
    with pytest.raises(ValueError, match="token count"):
        api.reference.prepare_thor_fixture(recording.parent, api.FIXTURE, lambda *_: [])


def test_replay_uses_episode_offsets_and_paired_draws(api, recording):
    z, rows, _, identity = api.reference.prepare(recording.parent, recording, encode, None)
    assert [r.frame for r in rows if r.state] == [0, 5, 9]
    assert [len(r.noise) for r in rows] == [4] * 9 + [2] * 3 + [4, 4, 2]
    for row in rows:
        np.testing.assert_array_equal(row.noise[0], z["rollout_noise"][row.frame])
        np.testing.assert_array_equal(row.noise, rows[row.frame].noise)
    expected = np.random.default_rng([251225, 2, 11, 5]).standard_normal((3, 10, 32), dtype=np.float32)
    np.testing.assert_array_equal(rows[5].noise[1:], expected)
    expected = np.random.default_rng([20261226, 1, 2, 2, 0, 1]).standard_normal((10, 32), dtype=np.float32)
    np.testing.assert_array_equal(rows[9].noise[1], expected)
    _, limited, _, short = api.reference.prepare(recording.parent, recording, encode, 2)
    assert len(limited) == 4 and short["requests_sha256"] != identity["requests_sha256"]


def test_regular_sample_sizes_for_full_protocol(api):
    starts = api.reference.plan("replay")
    z = {
        "cohort": np.repeat(list(starts.values()), 8),
        "task": np.repeat([k[1] for k in starts], 8),
        "episode": np.repeat([k[2] for k in starts], 8),
        "query": np.tile(np.arange(8), len(starts)),
        "uniform": np.ones(8 * len(starts), bool),
    }
    plain, state = api.reference.selection(z)
    assert (len(plain), len(state)) == (4800, 1200)
    for indices, chunks in ((plain, 14400), (state, 3600)):
        assert np.where(z["cohort"][indices] < 3, 4, 2).sum() == chunks


@pytest.mark.parametrize("key", ["episode", "query", "images", "rollout_noise"])
def test_rejects_overlapping_or_damaged_inputs(api, recording, key):
    with np.load(recording, allow_pickle=False) as archive:
        data = dict(archive)
    if key == "episode":
        data[key][0] = 4  # calibration start
    elif key == "query":
        data[key][1] = data[key][0]
    elif key == "images":
        data[key][1, 0, 0, 0, 0] = 7
    else:
        data[key][0] = np.nan
    np.savez(recording, **data)
    with pytest.raises(ValueError):
        api.reference.prepare(recording.parent, recording, encode, None)


def test_reference_requires_matching_inputs_and_all_actions(api, recording):
    _, rows, _, ident = api.reference.prepare(recording.parent, recording, encode, None)
    actions = np.ones((sum(len(row.noise) for row in rows), 10, 7), dtype=np.float32)
    path = recording.parent / "openpi.npz"
    meta = dict(ident, reference=api.reference.OPENPI)
    np.savez(path, actions=actions, metadata=json.dumps(meta), completed=len(rows))
    got, saved = api.target_actions(path, ident, rows)
    np.testing.assert_array_equal(got, actions)
    assert saved == meta
    for key in ident:
        with pytest.raises(ValueError, match=key):
            api.target_actions(path, {**ident, key: "wrong"}, rows)
    with pytest.raises(ValueError, match="complete"):
        api.target_actions(path, ident, rows[:-1])
    for broken in (actions[:-1], actions.astype("d"), actions * np.nan):
        np.savez(path, actions=broken, metadata=json.dumps(meta), completed=len(rows))
        with pytest.raises(ValueError, match="actions"):
            api.target_actions(path, ident, rows)


def test_physical_action_metrics(api):
    target = np.ones((2, 10, 7), np.float32)
    y = target.copy()
    y[0, [0, 8], 6] = [-1, 0]
    got = api.errors(y, target)
    assert got["relative_l2_p90"] == pytest.approx(0.9 * np.sqrt(5 / 70))
    assert got["gripper_sign_disagreements"] == 2
    assert got["gripper_sign_disagreements_first5"] == 1
    assert got["xyz_mae_first5"] == got["rotation_mae_first5"] == 0
    with pytest.raises(ValueError, match="nonfinite"):
        api.errors(target * np.nan, target)


def test_timing_uses_median_of_rounds_and_stable_outputs(api, recording, monkeypatch):
    z, rows, _, _ = api.reference.prepare(recording.parent, recording, encode, None)
    calls = []

    def measured(model, name, z, regular, warmup):
        state = regular[0].state
        i = calls.count((name, state))
        calls.append((name, state))
        assert all(z["uniform"][r.frame] and r.state == state for r in regular)
        n = len(regular)
        path = ("069" if state else "0479") if name == "lite" else api.TEN
        times = np.arange(n) + (1, 1000, 2)[i]
        return times, np.array([path] * n), np.full((n, 10, 7), model(i)), np.arange(n)

    monkeypatch.setattr(api, "timed_pass", measured)
    args = SimpleNamespace(rounds=3, warmup=30)
    reports, raw = api.measure({"fused": lambda _: 0, "lite": lambda _: 1}, z, rows, args)
    assert calls[:4] == [("fused", False), ("lite", False), ("lite", False), ("fused", False)]
    assert reports["plain"]["lite"]["p50_ms"] == 7 and reports["state"]["lite"]["p50_ms"] == 3
    assert reports["plain"]["lite"]["by_path"] == {"0479": 11}
    assert reports["state"]["lite"]["mean_steps"] == 3
    assert raw["plain_fused_ms"].shape == (3, 11)
    calls.clear()
    with pytest.raises(RuntimeError, match="between rounds"):
        api.measure({"fused": lambda _: 0, "lite": lambda i: i}, z, rows, args)


def test_replay_routes_cannot_silently_drop_lite(api):
    result = {"actions": np.ones((10, 7), np.float32)}
    assert api.routes(result, "fused", False) == api.TEN
    for wrong in (result, dict(result, steps=10), dict(result, steps=4, path="0479")):
        with pytest.raises(RuntimeError):
            api.routes(wrong, "lite", True)
    assert api.routes(dict(result, steps=10, path=api.TEN), "lite", True) == api.TEN
