"""Add an official OpenPI FP32 control to completed Fused and Lite runs.

Run from the FlashRT root with the simulator interpreter. The optional policy
launcher or PI05_LITE_POLICY_PYTHON must point to the OpenPI environment.
The FlashRT rollouts are only read. OpenPI replans from its own observations.
"""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi05_lite_fit import closed_loop as loop, rollout


def evaluate(args, mode):
    suites = loop.SUITES if args.suite == "all" else ("libero_10",)
    rows = loop.starts(suites, range(10), args.per_task)
    source = args.paired / mode
    dest = args.out / mode
    cached = argparse.Namespace(resume=True, report_only=True)
    for arm in ("fused", "lite"):
        if not (source / arm / "protocol.json").is_file():
            raise ValueError(f"missing completed {mode} {arm} run in {source}")
    base, fused = loop._arm(cached, source / "fused", rows, mode, "fused")
    trial, lite = loop._arm(cached, source / "lite", rows, mode, "lite")
    pairs = loop._pairs(rows, fused, lite)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "run.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = (dest / "openpi").glob("*-t*-e*.json")
        if any(p.name.startswith("libero_10-") != (args.suite == "libero_10") for p in files):
            raise ValueError("use separate output directories for LIBERO-10 and transfer results")
        policy, records = loop._arm(args, dest / "openpi", rows, mode, "openpi")
        for other in (base, trial):
            for key in ("simulator", "render_all", "capture"):
                if policy[key] != other[key]:
                    raise ValueError(f"OpenPI simulator mismatch: {key}")
            for key in ("checkpoint", "normalization", "tokenizer", "gpu", "torch", "cuda"):
                if policy["policy"][key] != other["policy"][key]:
                    raise ValueError(f"OpenPI policy input mismatch: {key}")
        loop._pairs(rows, records, lite)
        for r, start in zip(pairs, rows, strict=True):
            item = records[start]
            r.update(openpi=int(item["success"]), openpi_steps=item["steps"], openpi_calls=len(item["paths"]))
        result = dict(mode=mode, suite=args.suite, n=len(rows), policies={
            "fused": base["signature"], "lite": trial["signature"], "openpi": policy["signature"],
        })
        result["successes"] = {name: sum(r[name] for r in pairs) for name in result["policies"]}
        loop._table(dest / "pairs.csv", pairs)
        loop._write(dest / "summary.json", json.dumps(result, indent=2).encode() + b"\n")
        print(mode, result["successes"], flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    rollout.add_runtime_args(p)
    p.add_argument("--paired", type=Path, required=True, help="Completed paired Fused/Lite output")
    p.add_argument("--out", type=Path, required=True, help="Separate output for this suite")
    p.add_argument("--suite", choices=("all", "libero_10"), default="all",
                   help="'all' covers Spatial, Object and Goal. Run libero_10 separately.")
    p.add_argument("--per-task", type=int, choices=range(1, 51), metavar="N",
                   help="Match the paired run. Defaults to 50 for LIBERO-10 and 40 for transfer.")
    p.add_argument("--openpi-batch", type=int, choices=range(1, 33), metavar="N", default=1,
                   help="Maximum independent simulation requests per FP32 forward pass")
    p.add_argument("--mode", choices=("plain", "state", "both"), default="both")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args(argv)
    if args.per_task is None:
        args.per_task = 50 if args.suite == "libero_10" else 40
    if args.out.resolve() == args.paired.resolve() or args.jobs < 1:
        p.error("use a separate output directory and positive worker count")
    for mode in ("plain", "state") if args.mode == "both" else (args.mode,):
        evaluate(args, mode)


if __name__ == "__main__":
    main()
