"""Compare Pi0.5 Fused and Lite from paired LIBERO transfer starts.

The simulator controls both policies from the same initial state with
identical per-query noise. Later observations may diverge. New episodes are
saved independently. Use --resume to extend a pilot and --report-only to
recompute the comparison from completed episodes without GPU or simulator.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi05_lite_fit.rollout import (
    FULL,
    LIMITS,
    add_runtime_args,
    digest,
    encoded,
    run_episodes,
    seeds,
)

SUITES = tuple(LIMITS)[1:]
SEED, REPS = 20261226, 30000
PRIOR = range(2, 50, 5)


def starts(suites, tasks, per_task):
    """Order fixed starts by rank so larger balanced runs include all pilot starts."""
    selections = []
    for suite in suites:
        for task in tasks:
            fresh = [i for i in range(50) if i not in PRIOR]
            fresh.sort(key=lambda e: digest(encoded(["transfer-fresh-v1", SEED, suite, task, e])))
            for rank, e in enumerate(fresh[:per_task]):
                selections.append((rank, task, SUITES.index(suite), (suite, task, e)))
    return [row for _, _, _, row in sorted(selections)]


def comparison(rows, scope="all"):
    """Resample paired outcomes within each suite and task, preserving its weight."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["suite"], r["task"]].append(int(r["lite"]) - int(r["fused"]))
    n = len(rows)
    if not n:
        raise ValueError("no paired episodes")
    rng = np.random.default_rng(SEED)
    draws = np.zeros(REPS, np.int32)
    for key in sorted(groups):
        diff = np.array(groups[key], np.int8)
        take = rng.integers(0, len(diff), size=(REPS, len(diff)))
        draws += diff[take].sum(axis=1, dtype=np.int32)
    lo, hi = np.percentile(draws * 100.0 / n, [2.5, 97.5])
    wins = sum(r["lite"] > r["fused"] for r in rows)
    losses = sum(r["lite"] < r["fused"] for r in rows)
    return {
        "scope": scope,
        "n": n,
        "fused_success": sum(r["fused"] for r in rows),
        "lite_success": sum(r["lite"] for r in rows),
        "wins": wins,
        "losses": losses,
        "delta_pp": 100 * (wins - losses) / n,
        "ci_lo_pp": float(lo),
        "ci_hi_pp": float(hi),
        "degenerate": bool(lo == hi),
        "strata": len(groups),
    }


def _write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def _table(path, rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _write(path, out.getvalue().encode())


def _episode_path(folder, row):
    s, t, e = row
    return folder / f"{s}-t{t:02d}-e{e:02d}.json"


def _read_signed(path, key):
    document = json.loads(path.read_bytes())
    expected = document.pop(key)
    if digest(encoded(document)) != expected:
        raise ValueError(f"checksum mismatch for {path}")
    document[key] = expected
    return document


def _validate(item, row, mode, arm, signature):
    if (item["suite"], item["task"], item["episode"]) != row or item["mode"] != mode:
        raise ValueError(f"wrong episode or prompt mode for {row}")
    if item["signature"] != signature or (item["seed"], item["noise_seed"]) != seeds(*row):
        raise ValueError(f"changed protocol for {row}")
    steps, paths = item["steps"], item["paths"]
    limit = LIMITS[row[0]]
    if (
        type(item["success"]) is not bool
        or type(steps) is not int
        or not 1 <= steps <= limit
        or not item["success"]
        and steps != limit
        or (steps + 4) // 5 != len(paths)
    ):
        raise ValueError(f"invalid stopping time for {row}")
    allowed = {FULL} if arm == "fused" else {FULL, "035789", "069" if mode == "state" else "0479"}
    if not set(paths) <= allowed:
        raise ValueError(f"unexpected denoising route for {row}")
    for name in ("frame_sha", "input_sha"):
        if len(item[name]) != len(paths) or any(len(x) != 64 for x in item[name]):
            raise ValueError(f"missing input digests for {row}")
    if len(item["initial_sha"]) != 64 or len(item["action_sha"]) != 64 or not item["prompt"]:
        raise ValueError(f"incomplete episode for {row}")


def _arm(args, folder, rows, mode, arm):
    folder.mkdir(exist_ok=True)
    manifest = folder / "protocol.json"
    protocol = _read_signed(manifest, "signature") if manifest.exists() else None
    completed, missing = {}, []
    for row in rows:
        path = _episode_path(folder, row)
        if not path.exists():
            missing.append(row)
            continue
        if not args.resume and not args.report_only:
            raise FileExistsError(f"{path} exists, use --resume or a fresh --out")
        if protocol is None:
            raise ValueError(f"missing {manifest}")
        item = _read_signed(path, "checksum")
        _validate(item, row, mode, arm, protocol["signature"])
        completed[row] = item

    def ready(info):
        nonlocal protocol
        if protocol is not None and info != protocol:
            raise ValueError(f"changed model, simulator or settings for {folder}, use a fresh --out")
        if protocol is None:
            _write(manifest, encoded(info))
            protocol = info

    if args.report_only:
        if missing:
            raise ValueError(f"{len(missing)} missing {mode} {arm} episodes")
    else:
        print(f"{mode} {arm}: {len(completed)} cached, {len(missing)} pending", flush=True)
        lite = args.lite_dir if arm == "lite" else None
        for item in run_episodes(args, missing, mode=mode, lite_dir=lite, on_ready=ready):
            row = item["suite"], item["task"], item["episode"]
            if row not in missing or row in completed:
                raise ValueError(f"unexpected or repeated episode {row}")
            _validate(item, row, mode, arm, protocol["signature"])
            _write(_episode_path(folder, row), encoded(dict(item, checksum=digest(encoded(item)))))
            completed[row] = item
            if len(completed) % 20 == 0 or len(completed) == len(rows):
                print(f"{mode} {arm}: {len(completed)}/{len(rows)}", flush=True)
    if set(completed) != set(rows) or protocol is None or protocol["mode"] != mode:
        raise ValueError(f"incomplete {mode} {arm} results")
    if ("manifest" in protocol["policy"]) != (arm == "lite"):
        raise ValueError(f"incorrect policy for {folder}")
    return protocol, completed


def _pairs(rows, fused, lite):
    seen, results = set(), []
    for row in rows:
        a, b = fused[row], lite[row]
        if (
            a["initial_sha"] != b["initial_sha"]
            or a["prompt"] != b["prompt"]
            or a["frame_sha"][0] != b["frame_sha"][0]
            or a["input_sha"][0] != b["input_sha"][0]
        ):
            raise ValueError(f"policies received different initial observations for {row}")
        key = (*row[:2], a["initial_sha"])
        if key in seen:
            raise ValueError(f"duplicate initial state for {row}")
        seen.add(key)
        results.append(
            {
                "suite": row[0],
                "task": row[1],
                "episode": row[2],
                "fused": int(a["success"]),
                "lite": int(b["success"]),
                "fused_steps": a["steps"],
                "lite_steps": b["steps"],
                "fused_calls": len(a["paths"]),
                "lite_calls": len(b["paths"]),
            }
        )
    return results


def evaluate(args):
    suites = SUITES if args.suite == "all" else (args.suite,)
    selected = starts(suites, args.tasks, args.per_task)
    for mode in ("plain", "state") if args.mode == "both" else (args.mode,):
        dest = args.out / mode
        dest.mkdir(exist_ok=True)
        base, fused = _arm(args, dest / "fused", selected, mode, "fused")
        trial, lite = _arm(args, dest / "lite", selected, mode, "lite")
        for key in ("simulator", "render_all", "script", "capture"):
            if base[key] != trial[key]:
                raise ValueError(f"inconsistent simulator configuration: {key}")
        for key in ("checkpoint", "calibration", "normalization", "tokenizer", "kernels", "frontend"):
            if base["policy"][key] != trial["policy"][key]:
                raise ValueError(f"inconsistent policy inputs: {key}")
        rows = _pairs(selected, fused, lite)
        comparisons = [comparison(rows)]
        for s in suites:
            group = [r for r in rows if r["suite"] == s]
            comparisons.append(comparison(group, s))
            for task in sorted(args.tasks):
                comparisons.append(comparison([r for r in group if r["task"] == task], f"{s}_t{task:02d}"))
        result = {
            "mode": mode,
            "per_task": args.per_task,
            "seed": SEED,
            "bootstrap": REPS,
            "full_transfer": len(rows) == 1200,
            "comparisons": comparisons,
            "fused_signature": base["signature"],
            "lite_signature": trial["signature"],
            "note": "Paired within suite and task. Intervals for pilot runs are descriptive only.",
        }
        _table(dest / "pairs.csv", rows)
        _table(dest / "comparisons.csv", comparisons)
        _write(dest / "summary.json", json.dumps(result, indent=2, allow_nan=False).encode() + b"\n")
        print(mode, comparisons[0], flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(p)
    p.add_argument("--lite-dir", type=Path, required=True, help="Fitted bundle in the policy environment")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-task", type=int, choices=range(1, 41), metavar="N", default=40)
    p.add_argument("--tasks", type=int, nargs="+", choices=range(10), default=list(range(10)))
    p.add_argument("--suite", choices=("all", *SUITES), default="all")
    p.add_argument("--mode", choices=("plain", "state", "both"), default="both")
    p.add_argument("--resume", action="store_true", help="Validate existing episodes and run missing starts")
    p.add_argument("--report-only", action="store_true", help="Recompute the tables without starting any workers")
    args = p.parse_args(argv)
    if args.jobs < 1 or len(set(args.tasks)) != len(args.tasks):
        p.error("use a positive worker count and unique tasks")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args)


if __name__ == "__main__":
    main()
