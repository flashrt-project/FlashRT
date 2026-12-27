"""Verify a complete Lite run and write an aggregate report. Requires only NumPy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi05_lite_fit import closed_loop, collect, evaluate, reference, rollout
from pi05_lite_fit.reference import digest

MODES = ("plain", "state")
ARMS = ("fused", "lite")


def check(condition, label):
    if not condition:
        raise ValueError(f"incomplete or inconsistent Lite run: {label}")


def match(record, **expected):
    for key, value in expected.items():
        check(key in record, key)
        actual = record[key]
        check(
            np.isclose(actual, value, rtol=1e-10, atol=1e-12)
            if isinstance(value, float)
            else np.array_equal(actual, value),
            key,
        )


def read(path):
    return json.loads(path.read_bytes())


def recording(root, split):
    base = root / "recordings" / ("observations" if split == "cal" else split)
    info = read(base.with_suffix(".json"))
    path = base.with_suffix(".npz")
    starts = collect.plan(split)
    match(info, split=split, episodes=len(starts), sha256=digest(path))
    runtime = dict(info["runtime"])
    match(runtime, mode="plain", capture=True, signature=info["signature"])
    check(runtime.pop("signature") == rollout.digest(rollout.encoded(runtime)), "recording protocol")
    check("manifest" not in runtime["policy"], "collection must use Fused")
    with np.load(path, allow_pickle=False) as data:
        fields = collect.FIELDS if split == "cal" else collect.REPLAY_FIELDS
        check(set(data.files) == set(fields), split)
        z = {name: data[name] for name in fields if name not in ("images", "states", "prompts", "rollout_noise")}
    n = len(z["query"])
    match(info, frames=n)
    cohort = z.get("cohort", np.full(n, -1))
    keys = list(zip(cohort, z["task"], z["episode"], strict=True))
    check(list(dict.fromkeys(keys)) == [(c, t, e) for (_, t, e), c in starts.items()], f"{split} starts")
    check(len(set(zip(keys, z["query"]))) == n, f"{split} query count")
    if split == "cal":
        match(info, raw_sha256=digest(root / "recordings/cal.npz"))
        check(n >= 640, "calibration observations")
    else:
        match(info, uniform=int(z["uniform"].sum()))
        check(info["uniform"] == 8 * len(starts), "full replay requires eight regular queries per start")
    return info, z


def verify_fit(root, cal, meta):
    teacher, selector, lite = root / "fit/teacher", root / "fit/select", root / "lite"
    manifest = read(lite / "heads/manifest.json")
    common = {
        "observations_sha256": cal["sha256"],
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "normalization_sha256": meta["norm_sha256"],
        "noise_sha256": manifest["noise_sha256"],
    }
    match(
        manifest,
        **common,
        tokenizer_sha256=cal["runtime"]["policy"]["tokenizer"],
        observations=cal["frames"],
        fixture_sha256=meta["fixture_sha256"],
        plan_a_sha256=digest(lite / "lite.pt"),
        readout_sha256=digest(lite / "heads/readout.npz"),
    )
    match(meta, lite_sha256=manifest["plan_a_sha256"], heads_sha256=manifest["readout_sha256"])
    for mode in MODES:
        source = teacher / (mode + ".npz")
        check(digest(source) == manifest["targets_sha256"][mode], f"{mode} teacher")
        with np.load(source, allow_pickle=False) as data:
            match(data, **common, prompt_mode=mode, tokens_sha256=manifest["tokens_sha256"][mode])
            check(data["actions"].shape == (cal["frames"], 2, 10, 7), "teacher actions")
    sensitivity = teacher / "sensitivity.npz"
    with np.load(sensitivity, allow_pickle=False) as data:
        match(data, **common, probes=3)
        check(data["scores"].shape == (640, 512), "sensitivity")
    match(
        read(selector / "metrics.json"),
        calibration_sha256=cal["sha256"],
        fixture_sha256=meta["fixture_sha256"],
        sensitivity_sha256=digest(sensitivity),
    )
    fit = read(lite / "lite.json")
    match(fit, frames_sha256=digest(selector / "frames.pt"), selector_sha256=digest(selector / "rows.pt"))
    check([layer["width"] for layer in fit["layers"]] == [16128] * 16 + [3072], "compact FFNs")


def closed(root, mode, policy, meta):
    folder = root / "closed" / mode
    saved = read(folder / "summary.json")
    match(saved, full_transfer=True, mode=mode, per_task=40, seed=closed_loop.SEED, bootstrap=closed_loop.REPS)
    starts = closed_loop.starts(closed_loop.SUITES, range(10), 40)
    results = []
    for arm in ARMS:
        protocol, episodes = closed_loop._arm(
            SimpleNamespace(report_only=True, resume=True), folder / arm, starts, mode, arm
        )
        match(protocol, signature=saved[arm + "_signature"], capture=False)
        match(protocol["policy"], **policy)
        if arm == "lite":
            match(
                protocol["policy"],
                manifest=digest(root / "lite/heads/manifest.json"),
                switch=meta["adaptive_sha256"],
            )
        results.append(episodes)
    counts = closed_loop.comparison(closed_loop._pairs(starts, *results))
    check(counts == saved["comparisons"][0], f"{mode} paired results")
    return counts


def report(root):
    cal, _ = recording(root, "cal")
    replay, z = recording(root, "replay")
    data = read(root / "eval/summary.json")
    meta = data["metadata"]
    match(meta, limit=None, observations_sha256=replay["sha256"], rounds=3)
    base = replay["runtime"]["policy"]
    policy = {
        "checkpoint": meta["checkpoint_sha256"],
        "normalization": meta["norm_sha256"],
        "calibration": meta["fixture_sha256"],
        "tokenizer": base["tokenizer"],
        "kernels": meta["kernels_sha256"],
    }
    for rec in (cal, replay):
        match(rec["runtime"]["policy"], **policy)
    verify_fit(root, cal, meta)
    indices = reference.selection(z)
    frames = np.concatenate(indices)
    draws = np.where(z["cohort"][frames] < 3, 4, 2)
    with np.load(root / "eval/predictions.npz", allow_pickle=False) as raw:
        pred = dict(raw)
    state = np.repeat(np.repeat([False, True], list(map(len, indices))), draws)
    uniform = z["uniform"][np.repeat(frames, draws)]
    match(
        pred,
        state=state,
        uniform=uniform,
        frame=np.repeat(frames, draws),
        draw=np.concatenate([np.arange(n) for n in draws]),
    )
    target, ref = pred["target"], meta["fp32"]
    if ref["reference"] == reference.OPENPI:
        fields = ("observations_sha256", "checkpoint_sha256", "norm_sha256", "requests_sha256")
        match(ref, tokenizer_sha256=policy["tokenizer"], **{k: meta[k] for k in fields})
        with np.load(root / "openpi.npz", allow_pickle=False) as saved:
            match(saved, actions=target, completed=len(frames))
            check(json.loads(str(saved["metadata"])) == ref, "OpenPI metadata")
        label = "OpenPI in FP32"
    else:
        match(ref, reference="FlashRT Pi0.5 Lite dense FP32 teacher")
        label = "the in-tree FP32 teacher"
    lines = [
        "# Pi0.5 Lite results",
        "",
        f"{cal['frames']:,} calibration frames. Each latency percentile is the median of three rounds.",
        f"Relative L2 error compares each 10 × 7 action chunk with {label}.",
        "Closed-loop trials cover LIBERO-Spatial, LIBERO-Object and LIBERO-Goal.",
        "",
        "| State in prompt | Pipeline | Calls per round | p50 / p95 / p99 (ms) | Regular chunks | Error p90 | Successes |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    notes = []
    with np.load(root / "eval/latency.npz", allow_pickle=False) as times:
        for i, mode in enumerate(MODES):
            totals = closed(root, mode, policy, meta)
            rows = indices[i][z["uniform"][indices[i]]]
            match(times, **{mode + "_frames": rows})
            for arm in ARMS:
                key = f"{mode}_{arm}"
                ms, paths = times[key + "_ms"], times[key + "_paths"]
                check(ms.shape == (meta["rounds"], len(rows)), key)
                lat = evaluate.latency_stats(ms, paths)
                mask = (state == i) & uniform
                err = evaluate.errors(pred[arm][mask], target[mask])
                match(data["latency"][mode][arm], **{k: lat[k] for k in ("calls", "p50_ms", "p95_ms", "p99_ms")})
                match(
                    data["accuracy"][mode + "_regular"][arm],
                    chunks=err["chunks"],
                    relative_l2_p90=err["relative_l2_p90"],
                )
                lines.append(
                    f"| {'Yes' if i else 'No'} | `{arm}` | {len(rows):,} | {lat['p50_ms']:.3f} / "
                    f"{lat['p95_ms']:.3f} / {lat['p99_ms']:.3f} | {err['chunks']:,} | "
                    f"{err['relative_l2_p90']:.2%} | {totals[arm + '_success']:,} / {totals['n']:,} |"
                )
            notes.append(
                f"{'With' if i else 'Without'} state, the success rate difference (Lite − Fused) was {totals['delta_pp']:+.2f} "
                f"percentage points (paired 95% interval [{totals['ci_lo_pp']:+.2f}, {totals['ci_hi_pp']:+.2f}])."
            )
    transition = ~uniform & ~state
    if transition.any():
        stats = [evaluate.errors(pred[arm][transition], target[transition]) for arm in ARMS]
        for arm, err in zip(ARMS, stats):
            match(
                data["accuracy"]["plain_transition"][arm],
                chunks=err["chunks"],
                relative_l2_p90=err["relative_l2_p90"],
            )
        notes.append(
            f"\nOn {transition.sum():,} extra gripper-transition chunks without state, the 90th percentile "
            f"of relative error was {stats[0]['relative_l2_p90']:.2%} for Fused and "
            f"{stats[1]['relative_l2_p90']:.2%} for Lite."
        )
    return "\n".join([*lines, "", *notes, ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    text = report(args.out)
    closed_loop._write(args.out / "RESULTS.md", text.encode())
    print(text, end="")
