"""Verify a complete Lite run and write an aggregate report. Requires only NumPy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi05_lite_fit import closed_loop, collect, evaluate, inputs, reference, rollout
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
    """Validate either the training demonstrations or the separate Fused replay."""
    if split == "cal":
        _, info, _, manifest_sha = inputs.load_train(root / "recordings/observations.npz")
        return info, manifest_sha
    check(split == "replay", "expected calibration or replay")
    path = root / "recordings/replay.npz"
    info = read(path.with_suffix(".json"))
    starts = collect.plan("replay")
    match(info, split="replay", episodes=len(starts), sha256=digest(path))
    runtime = dict(info["runtime"])
    match(runtime, mode="plain", capture=True, signature=info["signature"])
    check(runtime.pop("signature") == rollout.digest(rollout.encoded(runtime)), "recording protocol")
    check("manifest" not in runtime["policy"], "collection must use Fused")
    with np.load(path, allow_pickle=False) as data:
        check(set(data.files) == set(collect.REPLAY_FIELDS), "replay fields")
        z = {name: data[name] for name in ("cohort", "task", "episode", "query", "uniform")}
    n = len(z["query"])
    match(info, frames=n, uniform=int(z["uniform"].sum()))
    keys = list(zip(z["cohort"], z["task"], z["episode"], strict=True))
    check(list(dict.fromkeys(keys)) == [(c, t, e) for (_, t, e), c in starts.items()], "replay starts")
    check(len(set(zip(keys, z["query"]))) == n, "replay query count")
    check(info["uniform"] == 8 * len(starts), "full replay requires eight regular queries per start")
    return info, z


def verify_fit(root, cal, demo_manifest, meta, tokenizer):
    teacher, selector, lite = root / "fit/teacher", root / "fit/select", root / "lite"
    manifest = read(lite / "heads/manifest.json")
    common = {
        "observations_sha256": cal["sha256"],
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "normalization_sha256": meta["norm_sha256"],
        "noise_sha256": manifest["noise_sha256"],
        "demo_manifest_sha256": demo_manifest,
        "demo_tokenizer_sha256": tokenizer,
    }
    match(
        manifest,
        **common,
        tokenizer_sha256=tokenizer,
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
    exports = {"frames_sha256": digest(selector / "frames.pt"), "selector_sha256": digest(selector / "rows.pt")}
    match(
        read(selector / "metrics.json"),
        **exports,
        demo_manifest_sha256=demo_manifest,
        calibration_sha256=cal["sha256"],
        fixture_sha256=meta["fixture_sha256"],
        sensitivity_sha256=digest(sensitivity),
    )
    fit = read(lite / "lite.json")
    match(fit, **exports, demo_manifest_sha256=demo_manifest)
    check([layer["width"] for layer in fit["layers"]] == [16128] * 16 + [3072], "compact FFNs")


def closed(root, mode, policy, meta):
    folder = root / "closed" / mode
    saved = read(folder / "summary.json")
    match(saved, full_transfer=True, mode=mode, seed=closed_loop.SEED, bootstrap=closed_loop.REPS)
    check(saved["per_task"] in (40, 50), "expected 40 or 50 transfer starts per task")
    starts = closed_loop.starts(closed_loop.SUITES, range(10), saved["per_task"])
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
    cal, demo_manifest = recording(root, "cal")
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
    match(base, **policy)
    verify_fit(root, cal, demo_manifest, meta, policy["tokenizer"])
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
        f"The fit used {cal['frames']:,} observations from {cal['episodes']:,} demonstrations in the "
        "physical-intelligence/libero train split across all 40 tasks.",
        "The simulator evaluations cover tasks represented in the fitting data.",
        "Each latency percentile is the median of three rounds.",
        f"Relative L2 error compares each 10 × 7 action chunk with {label}.",
        "Closed-loop trials cover LIBERO-Spatial, LIBERO-Object and LIBERO-Goal.",
        "",
        "| State in prompt | Pipeline | Calls per round | p50 / p95 / p99 (ms) | Regular chunks | Error p90 | Successes |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    notes = []
    expected_count = None
    with np.load(root / "eval/latency.npz", allow_pickle=False) as times:
        for i, mode in enumerate(MODES):
            totals = closed(root, mode, policy, meta)
            if expected_count is None:
                expected_count = totals["n"]
                if expected_count == 1500:
                    notes.append("The 50-start comparison includes the ten replay starts per task.")
            check(totals["n"] == expected_count, "prompt modes use different starts")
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
    # The pooled replay weights LIBERO-10 more heavily than the training sampler.
    notes.extend([
        "",
        "## Regular replay by suite",
        "",
        "| State in prompt | Suite | Action chunks | Fused error p90 | Lite error p90 |",
        "|---|---|---:|---:|---:|",
    ])
    names = ["LIBERO-10"] * len(collect.TEN_STARTS) + [s.title() for s in collect.TRANSFER]
    suites = np.asarray(names)[z["cohort"][np.repeat(frames, draws)]]
    for has_state in (False, True):
        for suite in dict.fromkeys(names):
            mask = uniform & (state == has_state) & (suites == suite)
            if not mask.any():
                continue
            fused, lite = (evaluate.errors(pred[arm][mask], target[mask])["relative_l2_p90"] for arm in ARMS)
            notes.append(
                f"| {'Yes' if has_state else 'No'} | {suite} | {mask.sum():,} | {fused:.3%} | {lite:.3%} |"
            )
    return "\n".join([*lines, "", *notes, ""])


def full_closed(root):
    """Rebuild all four suites from signed episode files, including the replay starts."""
    lines = [
        "# Pi0.5 LIBERO closed loop",
        "",
        "Each mode uses 50 official starts for each of 40 tasks, including 600 replay starts.",
        "Lite differences are in percentage points with paired 95% intervals stratified by suite and task.",
        "",
        "| State in prompt | Suite | Starts | OpenPI FP32 | Fused | Lite | Lite − OpenPI | Lite − Fused |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    cached = SimpleNamespace(report_only=True, resume=True)
    policies = ("openpi", "fused", "lite")
    for mode in MODES:
        records = {arm: {} for arm in policies}
        signatures = None
        for label, suites in (("all", closed_loop.SUITES), ("libero_10", ("libero_10",))):
            paired = root / ("closed-ten" if label == "libero_10" else "closed-all") / mode
            control = root / ("openpi-" + label) / mode
            summary = read(control / "summary.json")
            starts = closed_loop.starts(suites, range(10), 50)
            match(summary, mode=mode, suite=label, n=len(starts))
            if signatures is None:
                signatures = summary["policies"]
            check(summary["policies"] == signatures, "different policies across suites")
            for arm in policies:
                path = (control if arm == "openpi" else paired) / arm
                protocol, episodes = closed_loop._arm(cached, path, starts, mode, arm)
                match(protocol, signature=signatures[arm], capture=False)
                if arm == "openpi":
                    match(protocol["policy"], reference=reference.OPENPI)
                    common = protocol
                else:
                    check(protocol["simulator"] == common["simulator"], "simulator mismatch")
                    for key in ("checkpoint", "normalization", "tokenizer"):
                        match(protocol["policy"], **{key: common["policy"][key]})
                match(summary["successes"], **{arm: sum(x["success"] for x in episodes.values())})
                records[arm].update(episodes)

        # Sort before resampling so the result is independent of completion and resume order.
        keys = sorted(records["lite"])
        for arm in ("openpi", "fused"):
            closed_loop._pairs(keys, records[arm], records["lite"])
        for suite in (*rollout.LIMITS, "Overall"):
            selected = [k for k in keys if suite == "Overall" or k[0] == suite]
            n = len(selected)
            check(n == (2000 if suite == "Overall" else 500), "unexpected suite size")
            cells = ["Yes" if mode == "state" else "No", suite.replace("libero_10", "LIBERO-10"), f"{n:,}"]
            for arm in policies:
                count = sum(records[arm][k]["success"] for k in selected)
                cells.append(f"{count:,} ({count / n:.2%})")
            for arm in ("openpi", "fused"):
                result = closed_loop.comparison(closed_loop._pairs(selected, records[arm], records["lite"]))
                cells.append(f"{result['delta_pp']:+.2f} [{result['ci_lo_pp']:+.2f}, {result['ci_hi_pp']:+.2f}]")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--full-closed", action="store_true", help="Check 2,000 starts per mode for all three policies")
    args = parser.parse_args()
    text = full_closed(args.out) if args.full_closed else report(args.out)
    name = "FULL_CLOSED.md" if args.full_closed else "RESULTS.md"
    closed_loop._write(args.out / name, text.encode())
    print(text, end="")
