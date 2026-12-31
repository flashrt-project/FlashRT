"""Portable checks for LIBERO pairing, CPU/policy IPC and resume integrity."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def closed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from pi05_lite_fit import closed_loop

    return closed_loop


@pytest.fixture
def roll(closed):
    from pi05_lite_fit import rollout

    return rollout


def test_transfer_plan_and_noise(closed, roll):
    plan = closed.starts(closed.SUITES, range(10), 40)
    assert len(plan) == len(set(plan)) == 1200
    assert plan[:30] == closed.starts(closed.SUITES, range(10), 1)
    assert plan[0] == ("spatial", 0, 3)
    assert not {row[2] for row in plan}.intersection(range(2, 50, 5))
    for suite, initial, stream in [
        ("libero_10", 4006, [20261225, 4, 6, 1]),
        ("spatial", 104006, [20261226, 1, 4, 6, 1, 0]),
        ("object", 204006, [20261226, 2, 4, 6, 1, 0]),
        ("goal", 304006, [20261226, 3, 4, 6, 1, 0]),
    ]:
        assert roll.seeds(suite, 4, 6) == (initial, stream[0])
        z = roll.draw(suite, 4, 6, 1)
        np.testing.assert_array_equal(z, np.random.default_rng(stream).standard_normal((10, 32), dtype=np.float32))
        assert not np.array_equal(z, roll.draw(suite, 4, 6, 0))


def test_libero_10_is_a_separate_full_benchmark(closed):
    opts = ["--checkpoint", "ck", "--lite-dir", "lite", "--out", "results"]
    ten = [*opts, "--suite", "libero_10"]
    assert closed.parse_args(opts).per_task == 40
    args = closed.parse_args(ten)
    assert args.per_task == 50
    plan = closed.starts((args.suite,), args.tasks, args.per_task)
    assert plan == [("libero_10", t, e) for e in range(50) for t in range(10)]
    assert plan[:20] == closed.starts((args.suite,), args.tasks, 2)
    with pytest.raises(ValueError, match="separately"):
        closed.starts((args.suite, "goal"), args.tasks, 10)
    for argv, count in [(ten, 51), (ten, 0), (opts, 51)]:
        with pytest.raises(SystemExit):
            closed.parse_args([*argv, "--per-task", str(count)])


def test_full_suite_appends_only_the_replay_starts(closed):
    from pi05_lite_fit import collect

    flags = ["--checkpoint", "ck", "--lite-dir", "lite", "--out", "results", "--per-task", "50"]
    assert closed.parse_args(flags).per_task == 50
    original = closed.starts(closed.SUITES, range(10), 40)
    full = closed.starts(closed.SUITES, range(10), 50)
    assert full[:1200] == original
    assert len(full) == len(set(full)) == 1500
    assert set(full[1200:]) == {row for row in collect.plan("replay") if row[0] in closed.SUITES}
    ten = closed.starts(("libero_10",), range(10), 50)
    assert set(full + ten) == {(s, t, e) for s in closed.LIMITS for t in range(10) for e in range(50)}


def test_paired_stratified_bootstrap(closed):
    rows = [{"suite": "goal", "task": i // 2, "fused": int(i < 2), "lite": int(i >= 2)} for i in range(4)]
    result = closed.comparison(rows)
    # Within each task every pair has the same difference, so resampling cannot change the sum.
    assert result["strata"] == result["wins"] == result["losses"] == 2
    assert result["ci_lo_pp"] == result["ci_hi_pp"] == result["delta_pp"] == 0
    rows[0]["lite"] = 1
    result = closed.comparison(rows)
    assert result["ci_lo_pp"] == 0 and result["ci_hi_pp"] == 50 and result["delta_pp"] == 25


def test_policy_wire_rejects_bad_inputs(roll):
    images = np.zeros((2, 224, 224, 3), np.uint8)
    noise = np.zeros((10, 32), np.float32)
    state = np.arange(8, dtype=np.float32)
    packet = roll._request(images, noise, state, "pick up")
    x, z, s, text = roll._decode(packet)
    np.testing.assert_array_equal(x, images)
    np.testing.assert_array_equal(z, noise)
    np.testing.assert_array_equal(s, state)
    assert text == "pick up"
    with pytest.raises(ValueError):
        roll._decode(packet[:-1])
    noise[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        roll._decode(roll._request(images, noise, None, "pick up"))


def test_full_and_replan_rendering_match(roll, tmp_path, monkeypatch):
    """Two rollouts over a real socket. Only discarded camera reads may be omitted."""
    monkeypatch.chdir(tmp_path)
    bench = SimpleNamespace(
        get_task=lambda t: SimpleNamespace(language="pick up"),
        get_task_init_states=lambda t: np.arange(50),
        get_task_bddl_file_path=lambda t: "",
    )
    monkeypatch.setattr(roll, "_suites", {"libero_10": bench}, raising=False)
    monkeypatch.setattr(roll, "_views", lambda obs: obs["images"])
    renders = []

    class Env:
        def __init__(self, **kwargs):
            self.sim = self
            self.tick = 0

        def seed(self, seed):
            assert seed == 4

        def reset(self):
            pass

        def set_init_state(self, start):
            assert start == 4

        def render(self, width, height, **kwargs):
            renders.append(self.tick)
            return np.full((height, width, 3), self.tick, np.uint8)

        def step(self, action):
            self.tick += 1
            if self.tick > 10:
                assert action[0] == ((self.tick - 11) % 5)
            pixels = self.render(256, 256, camera_name="agentview")
            obs = {
                "images": np.stack([pixels[:224, :224]] * 2),
                "robot0_eef_pos": np.zeros(3),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.ones(2),
            }
            return obs, 0.0, self.tick == 17, {}

        def close(self):
            pass

    monkeypatch.setattr(roll, "_env", Env, raising=False)

    def predict(images, z, state, prompt):
        assert state is None and prompt == "pick up" and images[0, 0, 0, 0] in (10, 15)
        return np.broadcast_to(np.arange(10, dtype=np.float32)[:, None], (10, 7)), roll.FULL

    with ThreadPoolExecutor(max_workers=1) as pool:
        server = pool.submit(roll._serve, Path("policy"), predict, {})
        try:
            deadline = time.monotonic() + 5
            while not Path("policy.json").exists() and not server.done() and time.monotonic() < deadline:
                time.sleep(0.01)
            runs = []
            for render in (False, True):
                renders.clear()
                result = roll._episode(("libero_10", 0, 4), "policy", "plain", True, render)
                assert result["success"] and result["steps"] == 7
                assert result["states"].shape == (2, 8)
                assert result["images"].shape == (2, 2, 224, 224, 3)
                assert renders == (list(range(1, 18)) if render else [10, 15])
                runs.append(result)
            for field in ("images", "actions", "noise", "states", "frame_sha", "input_sha"):
                np.testing.assert_array_equal(runs[0][field], runs[1][field])
        finally:
            Path("policy.stop").touch()
            server.result(timeout=5)


def test_closed_loop_resume_report_and_tamper(closed, roll, tmp_path, monkeypatch):
    called = []

    def episodes(args, starts, mode, lite_dir, on_ready):
        policy = dict.fromkeys(
            ("checkpoint", "calibration", "normalization", "tokenizer", "kernels", "frontend"), "id"
        )
        if lite_dir:
            policy["manifest"] = str(lite_dir)
        info = {
            "mode": mode,
            "policy": policy,
            "simulator": {},
            "script": "v1",
            "capture": False,
            "render_all": False,
        }
        signature = roll.digest(roll.encoded(info))
        on_ready(dict(info, signature=signature))
        for row in reversed(starts):
            called.append(row)
            sha = roll.digest(roll.encoded(row))
            seed, noise_seed = roll.seeds(*row)
            path = ("069" if mode == "state" else "0479") if lite_dir else roll.FULL
            yield {
                "suite": row[0],
                "task": row[1],
                "episode": row[2],
                "prompt": "pick up",
                "mode": mode,
                "signature": signature,
                "steps": 5,
                "success": True,
                "paths": [path],
                "seed": seed,
                "noise_seed": noise_seed,
                "frame_sha": [sha],
                "input_sha": [sha],
                "initial_sha": sha,
                "action_sha": sha,
            }

    monkeypatch.setattr(closed, "run_episodes", episodes)
    args = ["--out", str(tmp_path), "--checkpoint", "ck", "--lite-dir", "lite", "--suite", "goal", "--tasks", "1"]
    pilot = args + ["--per-task", "1"]
    closed.main(pilot)
    assert len(called) == 4
    with pytest.raises(ValueError, match="separate output"):
        closed.main([*pilot, "--suite", "libero_10", "--resume"])
    assert len(called) == 4
    with pytest.raises(FileExistsError, match="resume"):
        closed.main(pilot)
    with pytest.raises(ValueError, match="changed model"):
        closed.main(pilot + ["--resume", "--lite-dir", "another"])
    expand = args + ["--per-task", "2"]
    closed.main(expand + ["--resume"])
    assert len(called) == 8
    with pytest.raises(ValueError, match="missing"):
        closed.main(args + ["--report-only"])
    monkeypatch.setattr(closed, "run_episodes", lambda *a, **k: pytest.fail("report requested a GPU"))
    closed.main(expand + ["--report-only"])
    for mode in ("plain", "state"):
        report = json.loads((tmp_path / mode / "summary.json").read_text())
        assert not report["full_transfer"] and report["comparisons"][0]["n"] == 2
    file = next((tmp_path / "state/lite").glob("goal*.json"))
    data = json.loads(file.read_text())
    data.update(input_sha=["f" * 64])
    file.write_bytes(roll.encoded(data))
    with pytest.raises(ValueError, match="checksum"):
        closed.main(expand + ["--report-only"])
    del data["checksum"]
    file.write_bytes(roll.encoded(dict(data, checksum=roll.digest(roll.encoded(data)))))
    with pytest.raises(ValueError, match="different initial observations"):
        closed.main(expand + ["--report-only"])


def test_openpi_batched_replies_match_each_input(roll):
    """Independent simulator requests must receive their own digest and action chunk."""
    from hashlib import sha256

    class Sink:
        def __init__(self):
            self.data = None

        def send_bytes(self, payload):
            self.data = payload

    batch = []
    for i in range(3):
        images = np.full((2, 224, 224, 3), i, np.uint8)
        msg = roll._request(images, np.full((10, 32), i, np.float32), None, f"task {i}")
        batch.append((Sink(), msg))

    def predict(requests):
        return [(noise[:, :7].copy(), roll.FULL) for _, noise, _, _ in requests]

    roll._reply(predict, batch, True)
    for i, (sink, msg) in enumerate(batch):
        assert sink.data[:32] == sha256(msg).digest()
        assert sink.data[-10:] == roll.FULL.encode()
        assert np.all(np.frombuffer(sink.data[32:-10], dtype="<f4") == i)
    with pytest.raises(ValueError):
        roll._reply(lambda requests: predict(requests)[:-1], batch, True)
