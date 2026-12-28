"""Exercise the cross-stage Lite report without a checkpoint, robot or GPU."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


def write(path, **data):
    path.write_text(json.dumps(data))


@pytest.fixture
def run(tmp_path, monkeypatch, request):
    per_task = getattr(request, "param", 40)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from pi05_lite_fit import report as r

    root = tmp_path
    for folder in ("recordings", "fit/teacher", "fit/select", "lite/heads", "eval", "closed/plain", "closed/state"):
        (root / folder).mkdir(parents=True)
    for name in ("lite/lite.pt", "lite/heads/readout.npz", "fit/select/rows.pt", "fit/select/frames.pt"):
        (root / name).write_bytes(name.encode())
    policy = {
        "checkpoint": "ck",
        "calibration": "fixture",
        "normalization": "norm",
        "tokenizer": "tok",
        "kernels": "so",
    }
    runtime = {"mode": "plain", "capture": True, "policy": policy}
    signature = r.rollout.digest(r.rollout.encoded(runtime))
    # Shrink only the pixel arrays and pin a synthetic plan. The shared loader
    # still verifies the archive, field digests, task balance and sample index.
    recordings = root / "recordings"
    index = recordings / "sample-index.csv"
    index.write_text("sample\n" + "".join(f"{i}\n" for i in range(800)))
    observations = recordings / "observations.npz"
    turn = np.repeat(np.arange(20), 40)
    tasks = (np.arange(800) % 40) ^ (turn % 2)
    demos = dict(
        images=np.zeros((800, 2, 1, 1, 3), np.uint8),
        states=np.zeros((800, 8), np.float32),
        prompts=tasks.astype(str),
        task=tasks,
        episode=tasks * 5 + turn % 5,
        query=turn // 5,
    )
    np.savez(observations, **demos)
    cal = r.digest(observations)
    training = dict(
        source=r.inputs.TRAIN_SOURCE,
        revision=r.inputs.TRAIN_REVISION,
        split="train",
        sampler=r.inputs.TRAIN_SAMPLER,
        seed=r.inputs.TRAIN_SEED,
        frames=800,
        episodes=200,
        sha256=cal,
        sample_index_sha256=r.digest(index),
        validation_episodes=list(range(1, 200, 5)),
        reserved_episodes=list(range(200, 240)),
        fields_sha256={k: hashlib.sha256(v).hexdigest() for k, v in demos.items()},
    )
    write(observations.with_suffix(".json"), **training)
    demo_manifest = r.digest(observations.with_suffix(".json"))
    monkeypatch.setattr(r.inputs, "TRAIN_PLAN_SHA256", r.inputs.train_plan_digest(demos, training))
    monkeypatch.setattr(r.inputs, "_validate_fields", lambda d: list(zip(d["task"], d["episode"], d["query"])))

    # Keep one replay episode from each domain.
    plan = {("libero_10", 0, 11): 0, ("spatial", 0, 2): 3}

    def replay_plan(split):
        assert split == "replay"
        return plan

    monkeypatch.setattr(r.collect, "plan", replay_plan)
    n = len(plan) * 8
    z = {
        "task": np.repeat([t for _, t, _ in plan], 8),
        "episode": np.repeat([e for _, _, e in plan], 8),
        "query": np.tile(np.arange(8), len(plan)),
        "images": [],
        "states": [],
        "prompts": ["do not disclose"],
        "cohort": np.repeat(list(plan.values()), 8),
        "uniform": np.ones(n, bool),
        "frame_sha": [],
        "rollout_noise": [],
    }
    path = recordings / "replay.npz"
    np.savez(path, **z)
    write(
        path.with_suffix(".json"),
        split="replay",
        frames=n,
        episodes=len(plan),
        sha256=r.digest(path),
        uniform=n,
        signature=signature,
        runtime=dict(runtime, signature=signature),
    )

    common = {
        "observations_sha256": cal,
        "checkpoint_sha256": "ck",
        "normalization_sha256": "norm",
        "noise_sha256": "noise",
        "demo_manifest_sha256": demo_manifest,
        "demo_tokenizer_sha256": "tok",
    }
    teacher, sel, lite = root / "fit/teacher", root / "fit/select", root / "lite"
    targets = {}
    for mode in r.MODES:
        path = teacher / (mode + ".npz")
        np.savez(path, **common, prompt_mode=mode, tokens_sha256=mode, actions=np.zeros((800, 2, 10, 7), np.float32))
        targets[mode] = r.digest(path)
    np.savez(teacher / "sensitivity.npz", **common, probes=3, scores=np.zeros((640, 512), np.float32))
    write(
        sel / "metrics.json",
        frames_sha256=r.digest(sel / "frames.pt"),
        selector_sha256=r.digest(sel / "rows.pt"),
        demo_manifest_sha256=demo_manifest,
        calibration_sha256=cal,
        fixture_sha256="fixture",
        sensitivity_sha256=r.digest(teacher / "sensitivity.npz"),
    )
    write(
        lite / "lite.json",
        demo_manifest_sha256=demo_manifest,
        frames_sha256=r.digest(sel / "frames.pt"),
        selector_sha256=r.digest(sel / "rows.pt"),
        layers=[{"width": w} for w in [16128] * 16 + [3072]],
    )
    manifest = lite / "heads/manifest.json"
    weights, heads = r.digest(lite / "lite.pt"), r.digest(lite / "heads/readout.npz")
    write(
        manifest,
        **common,
        tokenizer_sha256="tok",
        observations=800,
        fixture_sha256="fixture",
        targets_sha256=targets,
        tokens_sha256={m: m for m in r.MODES},
        plan_a_sha256=weights,
        readout_sha256=heads,
    )

    indices = r.reference.selection(z)
    frames = np.concatenate(indices)
    draws = np.where(z["cohort"][frames] == 0, 4, 2)
    state = np.repeat(np.repeat([False, True], list(map(len, indices))), draws)
    target = np.ones((len(state), 10, 7), np.float32)
    pred = {
        "frame": np.repeat(frames, draws),
        "draw": np.concatenate([np.arange(n) for n in draws]),
        "uniform": np.ones(len(state), bool),
        "target": target,
        "state": state,
        "fused": target,
        "lite": target * 2,
    }
    np.savez(root / "eval/predictions.npz", **pred)
    identity = {
        "observations_sha256": r.digest(root / "recordings/replay.npz"),
        "checkpoint_sha256": "ck",
        "norm_sha256": "norm",
        "requests_sha256": "requests",
    }
    ref = dict(**identity, reference=r.reference.OPENPI, tokenizer_sha256="tok")
    np.savez(root / "openpi.npz", completed=len(frames), metadata=json.dumps(ref), actions=target)
    meta = dict(
        **identity,
        fp32=ref,
        fixture_sha256="fixture",
        lite_sha256=weights,
        heads_sha256=heads,
        kernels_sha256="so",
        adaptive_sha256="switch",
        limit=None,
        rounds=3,
    )
    latency, accuracy, samples = {}, {}, {}
    for i, mode in enumerate(r.MODES):
        latency[mode], accuracy[mode + "_regular"] = {}, {}
        samples[mode + "_frames"] = indices[i]
        for arm in r.ARMS:
            times = np.ones((3, len(indices[i]))) * (3 if arm == "fused" else 2)
            paths = np.repeat("0123456789", len(indices[i]))
            samples[f"{mode}_{arm}_ms"], samples[f"{mode}_{arm}_paths"] = times, paths
            latency[mode][arm] = r.evaluate.latency_stats(times, paths)
            mask = state == i
            accuracy[mode + "_regular"][arm] = r.evaluate.errors(pred[arm][mask], target[mask])
    np.savez(root / "eval/latency.npz", **samples)
    write(root / "eval/summary.json", metadata=meta, latency=latency, accuracy=accuracy)

    # Raw episode verification is covered by test_pi05_lite_closed_loop. Keep the real pair and CI checks.
    loop = r.closed_loop
    monkeypatch.setattr(loop, "REPS", 20)
    records = {
        row: {
            "success": True,
            "steps": 5,
            "prompt": "private task",
            "initial_sha": str(row),
            "frame_sha": ["image"],
            "input_sha": ["noise"],
            "paths": ["0479"],
        }
        for row in loop.starts(loop.SUITES, range(10), per_task)
    }

    def arm(args, path, starts, mode, name):
        assert args.report_only and len(starts) == 30 * per_task
        inputs = dict(policy)
        if name == "lite":
            inputs.update(manifest=r.digest(manifest), switch="switch")
        return {"policy": inputs, "signature": name, "capture": False}, records

    monkeypatch.setattr(loop, "_arm", arm)
    totals = loop.comparison(loop._pairs(list(records), records, records))
    for mode in r.MODES:
        write(
            root / "closed" / mode / "summary.json",
            full_transfer=True,
            mode=mode,
            per_task=per_task,
            seed=loop.SEED,
            bootstrap=loop.REPS,
            comparisons=[totals],
            fused_signature="fused",
            lite_signature="lite",
        )
    return r, root


def test_report_verifies_references_and_omits_inputs(run):
    r, root = run
    text = r.report(root)
    assert "OpenPI in FP32" in text and "1,200 / 1,200" in text and "100.00%" in text
    assert "private task" not in text and "do not disclose" not in text and str(root) not in text
    file = root / "eval/summary.json"
    data = r.read(file)
    data["metadata"]["fp32"] = {"reference": "FlashRT Pi0.5 Lite dense FP32 teacher"}
    write(file, **data)
    (root / "openpi.npz").unlink()
    assert "in-tree FP32 teacher" in r.report(root)


@pytest.mark.parametrize(
    "file",
    [
        "recordings/sample-index.csv",
        "recordings/observations.npz",
        "recordings/replay.npz",
        "fit/select/rows.pt",
        "lite/lite.pt",
        "lite/heads/readout.npz",
        "fit/teacher/state.npz",
    ],
)
def test_report_refuses_mixed_artifacts(run, file):
    r, root = run
    (root / file).write_bytes(b"wrong run")
    with pytest.raises(ValueError):
        r.report(root)


def test_report_refuses_partial_results(run):
    r, root = run
    for file, key, value in (
        ("recordings/observations.json", "frames", 796),
        ("recordings/observations.json", "episodes", 80),
        ("recordings/replay.json", "episodes", 60),
        ("lite/heads/manifest.json", "tokenizer_sha256", "different"),
        ("closed/state/summary.json", "full_transfer", False),
    ):
        path = root / file
        original = r.read(path)
        write(path, **{**original, key: value})
        with pytest.raises(ValueError, match=key):
            r.report(root)
        write(path, **original)
    ref = root / "openpi.npz"
    with np.load(ref) as data:
        arrays = dict(data)
    np.savez(ref, **{**arrays, "completed": 1})
    with pytest.raises(ValueError, match="completed"):
        r.report(root)


def test_report_rejects_simulator_calibration(run):
    r, root = run
    write(root / "recordings/observations.json", split="cal", frames=796, episodes=80)
    with pytest.raises(ValueError, match="training demonstration manifest"):
        r.report(root)


def test_demo_report_requires_verified_calibration_and_separate_replay(run):
    r, root = run
    text = r.report(root)
    assert "800 observations from 200 demonstrations" in text
    assert "physical-intelligence/libero train" in text
    assert "| No | LIBERO-10 | 32 | 0.000% | 100.000% |" in text
    assert "| Yes | Spatial | 4 | 0.000% | 100.000% |" in text
    original = root / "recordings/observations.npz"
    original.write_bytes(original.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="sha256"):
        r.report(root)
    original.write_bytes(original.read_bytes()[:-7])
    path = root / "recordings/replay.json"
    info = r.read(path)
    info["runtime"]["policy"]["kernels"] = "different"
    write(path, **info)
    with pytest.raises(ValueError, match="recording protocol"):
        r.report(root)


@pytest.mark.parametrize("location,key", [
    ("recordings/observations.json", "note"),
    ("lite/heads/manifest.json", "demo_tokenizer_sha256"),
    ("fit/select/metrics.json", "demo_manifest_sha256"),
    ("lite/lite.json", "demo_manifest_sha256"),
])
def test_demo_report_rejects_stale_fit_metadata(run, location, key):
    r, root = run
    path = root / location
    write(path, **{**r.read(path), key: "changed"})
    with pytest.raises(ValueError, match="demo_"):
        r.report(root)


@pytest.mark.parametrize("run", [50], indirect=True)
def test_expanded_transfer_report(run):
    r, root = run
    text = r.report(root)
    assert "1,500 / 1,500" in text and "ten replay starts per task" in text


def test_four_suite_report_checks_policies_and_pools_episodes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from pi05_lite_fit import report as r

    monkeypatch.setattr(r.closed_loop, "REPS", 20)
    policies = {name: name for name in ("fused", "lite", "openpi")}
    for mode in r.MODES:
        for label, n in (("all", 1500), ("libero_10", 500)):
            folder = tmp_path / ("openpi-" + label) / mode
            folder.mkdir(parents=True)
            write(folder / "summary.json", mode=mode, suite=label, n=n, policies=policies,
                  successes=dict(openpi=n, fused=n, lite=n - n // 50))

    def arm(args, path, starts, mode, name):
        assert args.report_only and path.name == name
        policy = dict(reference=r.reference.OPENPI, checkpoint="ck", normalization="norm", tokenizer="tok")
        info = dict(signature=name, simulator={}, policy=policy, capture=False)
        episodes = {
            k: dict(initial_sha=str(k), frame_sha=["frame"], input_sha=["input"], prompt="test",
                    success=name != "lite" or k[2] != 0, steps=1, paths=["0479"])
            for k in starts
        }
        return info, episodes

    monkeypatch.setattr(r.closed_loop, "_arm", arm)
    report = r.full_closed(tmp_path)
    assert report.count("2,000 (100.00%)") == 4
    assert report.count("1,960 (98.00%)") == 2
    path = tmp_path / "openpi-libero_10/plain/summary.json"
    data = r.read(path)
    data["policies"]["lite"] = "changed"
    write(path, **data)
    with pytest.raises(ValueError, match="different policies"):
        r.full_closed(tmp_path)
