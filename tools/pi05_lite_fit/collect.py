"""Record held-out LIBERO replay observations from the stock Fused policy.

Run from the repository root. The simulator controls the robot with the first
five actions of each text-only prediction. Frame selection happens after
each episode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pi05_lite_fit.inputs import FIELDS
else:
    from .inputs import FIELDS


COHORTS = ("test", "replay", "reserve", "new_spatial", "new_object", "new_goal")
TRANSFER = ("spatial", "object", "goal")
TEN = "libero_10"
TEN_STARTS = (
    (11, 13, 17, 19, 23, 25, 29, 31, 35, 39),
    (22, 24, 26, 28, 30, 32, 34, 36, 38, 40),
    (33, 37, 41, 42, 44, 45, 46, 47, 48, 49),
)
TRANSFER_STARTS = tuple(range(2, 50, 5))
REPLAY_FIELDS = (*FIELDS, "cohort", "uniform", "frame_sha", "rollout_noise")
# Bump when the query selection or recording schema changes.
SAMPLER = "pi05-lite-collection-v1"


def plan(split, per_task=10):
    """Keep the recorded cohort, episode and task order for replay."""
    if split != "replay" or not 1 <= per_task <= 10:
        raise ValueError("expected replay with 1 to 10 starts per task per cohort")
    starts = {}
    for cohort, episodes in enumerate((*TEN_STARTS, *(TRANSFER_STARTS for _ in TRANSFER))):
        suite = TEN if cohort < 3 else TRANSFER[cohort - 3]
        for episode in episodes[:per_task]:
            for task in range(10):
                starts[suite, task, episode] = cohort
    return starts


def select_queries(actions, suite, task, episode):
    """Sample eight evenly spaced queries and a separate gripper-transition group."""
    n = len(actions)
    if not n or actions.shape != (n, 10, 7) or not np.isfinite(actions).all():
        raise ValueError("expected finite physical actions of shape [N, 10, 7]")
    uniform = np.rint(np.linspace(0, n - 1, min(n, 8))).astype(np.int64)
    changes = np.flatnonzero((np.diff(np.sign(actions[:, :, 6]), axis=1) != 0).any(axis=1))
    # Use the original deterministic tie break, independent of simulator worker order.
    number = 0 if suite == TEN else TRANSFER.index(suite) + 1
    offset = 13 * episode + 17 * task + 37 * number
    candidates = set(changes.tolist()) - set(uniform.tolist())
    extra = sorted(candidates, key=lambda j: ((23 * j + offset) % 97, j))[: 2 if suite == TEN else 1]
    query = np.sort(np.concatenate((uniform, np.asarray(extra, dtype=np.int64))))
    return query, np.isin(query, uniform)


def noise_draws(z, i):
    """Retain the behavior policy's draw, then add draws keyed by the original query."""
    cohort, task, episode, query = (int(z[name][i]) for name in ("cohort", "task", "episode", "query"))
    if not 0 <= cohort < len(COHORTS):
        raise ValueError("invalid replay cohort")
    if cohort < 3:
        rng = np.random.default_rng([251225, task, episode, query])
        extra = rng.standard_normal((3, 10, 32), dtype=np.float32)
    else:
        rng = np.random.default_rng([20261226, cohort - 2, task, episode, query, 1])
        extra = rng.standard_normal((1, 10, 32), dtype=np.float32)
    return np.concatenate([z["rollout_noise"][i, None], extra])


def sample(result, cohort):
    if not 0 <= cohort < len(COHORTS):
        raise ValueError("invalid replay cohort")
    suite, task, episode = (result[k] for k in ("suite", "task", "episode"))
    query, uniform = select_queries(np.asarray(result["actions"]), suite, task, episode)
    n = len(result["actions"])
    rows = {}
    for key, dtype, shape in (
        ("images", np.uint8, (n, 2, 224, 224, 3)),
        ("states", np.float32, (n, 8)),
        ("noise", np.float32, (n, 10, 32)),
    ):
        array = np.asarray(result[key])
        if array.shape != shape or array.dtype != dtype or (dtype == np.float32 and not np.isfinite(array).all()):
            raise ValueError(f"invalid rollout {key}, expected {dtype} {shape}")
        rows[key] = array[query]
    hashes = np.asarray([hashlib.sha256(im).hexdigest() for im in rows["images"]])
    if not np.array_equal(hashes, np.asarray(result["frame_sha"])[query]):
        raise ValueError("rollout image digest mismatch")
    return {
        "images": rows["images"],
        "states": rows["states"],
        "prompts": np.repeat(str(result["prompt"]), len(query)),
        "task": np.full(len(query), task, dtype=np.int64),
        "episode": np.full(len(query), episode, dtype=np.int64),
        "query": query,
        "cohort": np.full(len(query), cohort, dtype=np.int64),
        "uniform": uniform,
        "frame_sha": hashes,
        "rollout_noise": rows["noise"],
    }


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            if path.suffix == ".json":
                f.write((json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
            else:
                np.savez(f, **data)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, path)
        finally:
            os.unlink(f.name)


def _episode_digest(key, cohort, rows):
    """Bind the expected start and cohort to the protocol and every recorded array."""
    h = hashlib.sha256(json.dumps([SAMPLER, key, cohort]).encode())
    for name in (*REPLAY_FIELDS, "signature"):
        value = np.asarray(rows[name])
        h.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        h.update(value.tobytes(order="C"))
    return h.hexdigest()


def _read_episode(path, key, cohort, signature):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {*REPLAY_FIELDS, "signature", "checksum"} or str(data["signature"]) != signature:
            raise ValueError(f"cached episode {key} is from another collection protocol")
        rows = dict(data)
    if str(rows.pop("checksum")) != _episode_digest(key, cohort, rows):
        raise ValueError(f"sampler, start or cached episode checksum mismatch at {key}")
    return rows


def _merge(path, starts, files, signature):
    """Assemble in plan order. Keep at most one full array of camera pairs in RAM."""
    other = {k: [] for k in REPLAY_FIELDS if k != "images"}
    images = np.empty((10 * len(starts), 2, 224, 224, 3), dtype=np.uint8)
    count = 0
    for key, cohort in starts.items():
        data = _read_episode(files[key], key, cohort, signature)
        pairs = data["images"]
        images[count : count + len(pairs)] = pairs
        count += len(pairs)
        for name, parts in other.items():
            parts.append(data[name])
    out = {"images": images[:count], **{name: np.concatenate(parts) for name, parts in other.items()}}
    _save(path, out)
    return {
        "frames": count,
        "uniform": int(out["uniform"].sum()),
        "sha256": _digest(path),
        "fields_sha256": {name: hashlib.sha256(array).hexdigest() for name, array in out.items()},
    }


def collect(args, split, run_episodes):
    starts = plan(split, args.per_task)
    path = args.out / "replay.npz"
    meta = path.with_suffix(".json")
    cache = args.out / (split + "_episodes")
    cache.mkdir(parents=True, exist_ok=True)
    files = {(s, t, e): cache / f"{s}_t{t:02}_e{e:02}.npz" for s, t, e in starts}
    pending = {k for k, f in files.items() if not f.exists()}
    if not args.resume and (len(pending) != len(files) or path.exists() or meta.exists()):
        raise FileExistsError(f"{split} collection already exists, use --resume or choose a fresh output directory")
    if path.exists() != meta.exists():
        raise ValueError(f"incomplete output at {path}, move it aside before resuming")
    info = {}
    protocol = {
        "split": split,
        "episodes": len(starts),
        "sampler": SAMPLER,
        "plan_sha256": hashlib.sha256(json.dumps(list(starts.items())).encode()).hexdigest(),
    }
    saved = json.loads(meta.read_text()) if meta.exists() else None
    if saved is not None and (
        any(saved.get(k) != v for k, v in protocol.items())
        or saved.get("sha256") != _digest(path)
    ):
        raise ValueError(f"wrong or corrupted recording at {path}")

    def ready(runtime):
        info.update(runtime)
        if saved is not None and saved.get("signature") != info["signature"]:
            raise ValueError(f"changed collection protocol at {path}")
        for key in set(starts) - pending:
            _read_episode(files[key], key, starts[key], info["signature"])

    todo = [key for key in starts if key in pending]
    for result in run_episodes(args, todo, mode="plain", lite_dir=None, capture=True, on_ready=ready):
        key = tuple(result[k] for k in ("suite", "task", "episode"))
        if key not in pending or result["signature"] != info["signature"]:
            raise ValueError(f"unexpected rollout {key}")
        rows = sample(result, starts[key])
        rows["signature"] = info["signature"]
        rows["checksum"] = _episode_digest(key, starts[key], rows)
        _save(files[key], rows)
        pending.remove(key)
        done = len(starts) - len(pending)
        if done == 1 or done % 10 == 0 or not pending:
            print("COLLECT", split, done, "of", len(starts), flush=True)
    if pending:
        raise RuntimeError(f"{len(pending)} episodes missing from {split}")
    if saved is None:
        saved = {
            **protocol,
            "signature": info["signature"],
            "runtime": info,
            **_merge(path, starts, files, info["signature"]),
        }
        _save(meta, saved)
    print("RECORDED", path, saved["frames"], saved["sha256"], flush=True)


def main(argv=None):
    if __package__:
        from .rollout import add_runtime_args, run_episodes
    else:
        from pi05_lite_fit.rollout import add_runtime_args, run_episodes

    p = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("replay",), default="replay")
    p.add_argument(
        "--per-task",
        type=int,
        default=10,
        choices=range(1, 11),
        help="Initial states per task per cohort (10 for the full evaluation)",
    )
    p.add_argument("--resume", action="store_true", help="Reuse completed episodes from the same runtime")
    args = p.parse_args(argv)
    collect(args, args.split, run_episodes)


if __name__ == "__main__":
    main()
