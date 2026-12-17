"""Validate the ten LIBERO-10 rounds and report sample SD in percentage points."""
import argparse
import json
from pathlib import Path
import statistics

SEEDS = {"pi05": range(21, 31), "groot": [20261026, 20261027, 20261028, 20261029, 20261030,
                                        20261102, 20261103, 20261104, 20261105, 20261106]}


def count_task(path, seed, backend, task):
    data = json.loads(path.read_text())
    if (data["seed"], data["backend"], data["task_id"]) != (seed, backend, task):
        raise ValueError(f"Incorrect run identity in {path}")
    rows = data["episodes"]
    if not data["completed"] or sorted(row["state_index"] for row in rows) != list(range(50)):
        raise ValueError(f"Incomplete or duplicate episodes in {path}")
    if any(row["success"] not in (0, 1) for row in rows):
        raise ValueError(f"Invalid success flag in {path}")
    count = sum(row["success"] for row in rows)
    if count != data["successes"]:
        raise ValueError(f"Incorrect total in {path}")
    return count


def summarize(model, root):
    reference = "openpi" if model == "pi05" else "torch"
    for backend in (reference, "flashrt"):
        totals = []
        for seed in SEEDS[model]:
            folder = root / f"seed-{seed}" / backend
            total = sum(count_task(folder / f"task{i}" / "results.json", seed, backend, i)
                        for i in range(10))
            totals.append(total)
        rates = [n / 5 for n in totals]
        print(f"{backend}: {sum(totals)}/5000, {statistics.mean(rates):.2f}% ± "
              f"{statistics.stdev(rates):.2f} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SEEDS)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summarize(args.model, args.root)
