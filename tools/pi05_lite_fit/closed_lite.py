"""Run the Pi0.5 Lite policy alone on LIBERO closed-loop starts and report success counts.

Same starts, episode files and validation as closed_loop._arm, without the
Fused or OpenPI arms. Works on SM120 and Jetson Thor (pass --use-fa4 on Thor).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi05_lite_fit import closed_loop  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    closed_loop.add_runtime_args(p)
    p.add_argument("--lite-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-task", type=int, default=40)
    p.add_argument("--tasks", type=int, nargs="+", choices=range(10), default=list(range(10)))
    p.add_argument("--suite", choices=("all", *closed_loop.SUITES, "libero_10"), default="all")
    p.add_argument("--mode", choices=("plain", "state", "both"), default="both")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args(argv)
    if not 1 <= args.per_task <= 50:
        p.error("--per-task must be between 1 and 50")
    if args.jobs < 1 or len(set(args.tasks)) != len(args.tasks):
        p.error("use a positive worker count and unique tasks")
    return args


def summarize(episodes):
    by_suite = defaultdict(lambda: [0, 0])
    by_task = defaultdict(lambda: [0, 0])
    for (suite, task, _), item in episodes.items():
        by_suite[suite][1] += 1
        by_task[f"{suite}_t{task:02d}"][1] += 1
        if item["success"]:
            by_suite[suite][0] += 1
            by_task[f"{suite}_t{task:02d}"][0] += 1
    overall = [sum(x["success"] for x in episodes.values()), len(episodes)]
    return {
        "overall": {"success": overall[0], "n": overall[1]},
        "by_suite": {k: {"success": v[0], "n": v[1]} for k, v in sorted(by_suite.items())},
        "by_task": {k: {"success": v[0], "n": v[1]} for k, v in sorted(by_task.items())},
    }


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    suites = closed_loop.SUITES if args.suite == "all" else (args.suite,)
    selected = closed_loop.starts(suites, args.tasks, args.per_task)
    combined = {}
    for mode in ("plain", "state") if args.mode == "both" else (args.mode,):
        dest = args.out / mode
        dest.mkdir(exist_ok=True)
        protocol, episodes = closed_loop._arm(args, dest / "lite", selected, mode, "lite")
        summary = {
            "mode": mode,
            "suite": args.suite,
            "per_task": args.per_task,
            "starts": len(selected),
            "signature": protocol["signature"],
            "policy": protocol["policy"],
            **summarize(episodes),
        }
        text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        (dest / "lite_summary.json").write_text(text)
        combined[mode] = summary
        print(mode, summary["overall"], summary["by_suite"], flush=True)
    (args.out / "lite_summary.json").write_text(json.dumps(combined, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
