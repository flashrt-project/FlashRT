"""Exercise the cross-stage Lite report without a checkpoint, robot or GPU."""

import json
from pathlib import Path

import numpy as np
import pytest


def write(path, **data):
    path.write_text(json.dumps(data))


@pytest.fixture
def run(tmp_path, monkeypatch):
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
    # Keep the full calibration plan. Shrink the test replay to one episode in each domain.
    original = r.collect.plan
    small = {("libero_10", 0, 11): 0, ("spatial", 0, 2): 3}
    monkeypatch.setattr(r.collect, "plan", lambda split: original(split) if split == "cal" else small)
    for split in ("cal", "replay"):
        plan = r.collect.plan(split)
        n = len(plan) * 8
        z = {
            "task": np.repeat([t for _, t, _ in plan], 8),
            "episode": np.repeat([e for _, _, e in plan], 8),
            "query": np.tile(np.arange(8), len(plan)),
            "images": [],
            "states": [],
            "prompts": ["do not disclose"],
        }
        if split == "replay":
            z.update(
                cohort=np.repeat(list(plan.values()), 8), uniform=np.ones(n, bool), frame_sha=[], rollout_noise=[]
            )
        path = root / "recordings" / ("observations.npz" if split == "cal" else "replay.npz")
        extra = {}
        if split == "cal":
            raw = root / "recordings/cal.npz"
            raw.write_bytes(b"raw")
            extra["raw_sha256"] = r.digest(raw)
        np.savez(path, **z)
        write(
            path.with_suffix(".json"),
            **extra,
            split=split,
            frames=n,
            episodes=len(plan),
            sha256=r.digest(path),
            uniform=n,
            signature=signature,
            runtime=dict(runtime, signature=signature),
        )

    cal = r.digest(root / "recordings/observations.npz")
    common = {
        "observations_sha256": cal,
        "checkpoint_sha256": "ck",
        "normalization_sha256": "norm",
        "noise_sha256": "noise",
    }
    teacher, sel, lite = root / "fit/teacher", root / "fit/select", root / "lite"
    targets = {}
    for mode in r.MODES:
        path = teacher / (mode + ".npz")
        np.savez(path, **common, prompt_mode=mode, tokens_sha256=mode, actions=np.zeros((640, 2, 10, 7)))
        targets[mode] = r.digest(path)
    np.savez(teacher / "sensitivity.npz", **common, probes=3, scores=np.zeros((640, 512), np.float32))
    write(
        sel / "metrics.json",
        calibration_sha256=cal,
        fixture_sha256="fixture",
        sensitivity_sha256=r.digest(teacher / "sensitivity.npz"),
    )
    write(
        lite / "lite.json",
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
        observations=640,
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
        for row in loop.starts(loop.SUITES, range(10), 40)
    }

    def arm(args, path, starts, mode, name):
        assert args.report_only and len(starts) == 1200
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
            per_task=40,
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
        "recordings/cal.npz",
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
