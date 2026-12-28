"""Build the 800-observation Pi0.5 Lite calibration split from LIBERO train demonstrations.

Exclude the eight source episodes of the activation fixture before sampling.
Read only the 200 selected demonstrations. No policy rollout is required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from pi05_lite_fit.inputs import TRAIN_REVISION, TRAIN_SAMPLER, TRAIN_SEED, TRAIN_SOURCE, digest, validate_train

SUITES = ("LIBERO-10", "Goal", "Object", "Spatial")
# The eight frames bundled with FlashRT correspond to these episodes in this revision.
# Leave the whole episodes out of the offline fit.
FIXTURE_EPISODES = {1261, 1262, 1264, 1267, 1272, 1278, 1280, 1281}
META = {
    "info.json": "77c0da93c67960bac803a8ea25dabf380d752c26c1d91c54151121dd10e7d82f",
    "tasks.jsonl": "e72ef3cf7ca7a3abe70b3e142a0d1acf2719d2a3f27598869092cc4f1762bb99",
    "episodes.jsonl": "0479a2ced6117700e4638a1da54dccd9f60ae5f47485ea6d91390c869befcf08",
}


def rank(*keys):
    return hashlib.sha256("/".join(map(str, (TRAIN_SEED, *keys))).encode()).digest()


def plan(episodes, task_ids):
    """Sample one demonstration per length quintile and one view pair per trajectory quarter."""
    pools = [[] for _ in range(40)]
    starts = [0]
    for i, ep in enumerate(episodes):
        if ep["episode_index"] != i or len(ep["tasks"]) != 1 or ep["length"] < 20:
            raise ValueError(f"unexpected episode metadata at {i}")
        starts.append(starts[-1] + ep["length"])
        if i not in FIXTURE_EPISODES:
            pools[task_ids[ep["tasks"][0]]].append(i)
    chosen, reserve, tune = [], [], []
    for task, pool in enumerate(pools):
        if len(pool) < 6:
            raise ValueError(f"too few demonstrations for task {task}")
        spare = min(pool, key=lambda i: rank("reserve", task, i))
        reserve.append(spare)
        pool.remove(spare)
        pool.sort(key=lambda i: (episodes[i]["length"], i))
        selected = []
        for j in range(5):
            group = pool[len(pool) * j // 5:len(pool) * (j + 1) // 5]
            selected.append(min(group, key=lambda i: rank("sample", task, i)))
        selected.sort(key=lambda i: rank("order", task, i))
        chosen.append(selected)
        # Every task has this tuning episode in both the 640- and 192-frame prefixes.
        tune.append(selected[1 + task % 3])

    # Interleave the four suites. Rotate even/odd positions for the two prompt modes.
    order = [sorted(range(10 * g, 10 * g + 10), key=lambda t: rank("task", t)) for g in range(4)]
    rows = []
    for turn in range(20):
        for j in range(40):
            pos = 4 * (j // 4) + (j + turn + turn // 4) % 4
            task = order[pos % 4][pos // 4]
            slot = turn % 5
            i = chosen[task][slot]
            # Over 20 rounds each task visits the midpoint of every 5% interval once.
            quarter = (turn + pos // 4) % 4
            bin_id = 5 * quarter + (slot + task + 2 * quarter) % 5
            ep = episodes[i]
            frame = (2 * bin_id + 1) * ep["length"] // 40
            rows.append(dict(sample=len(rows), suite=SUITES[task // 10], task=task, episode=i,
                             frame=frame, index=starts[i] + frame, frames=ep["length"], bin=bin_id,
                             fold="tune" if i == tune[task] else "fit", prompt=ep["tasks"][0]))
    return rows, reserve, tune


def metadata(fetch):
    files = {name: fetch("meta/" + name) for name in META}
    for name, path in files.items():
        if digest(path) != META[name]:
            raise ValueError(f"use {TRAIN_SOURCE} at {TRAIN_REVISION}, unexpected {name}")
    info = json.loads(files["info.json"].read_bytes())
    tasks = [json.loads(line) for line in files["tasks.jsonl"].read_bytes().splitlines()]
    episodes = [json.loads(line) for line in files["episodes.jsonl"].read_bytes().splitlines()]
    return info, episodes, {t["task"]: t["task_index"] for t in tasks}


def read_frames(fetch, info, rows):
    import pyarrow.parquet as pq
    from PIL import Image

    groups = {}
    images = np.empty((len(rows), 2, 224, 224, 3), dtype=np.uint8)
    states = np.empty((len(rows), 8), dtype=np.float32)
    for row in rows:
        groups.setdefault(row["episode"], []).append(row)
    cameras = ("image", "wrist_image")
    columns = ["index", "episode_index", "frame_index", "task_index", "state", *cameras]
    for count, (ep, group) in enumerate(groups.items(), 1):
        name = info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep)
        table = pq.read_table(fetch(name), columns=columns)
        if len(table) != group[0]["frames"]:
            raise ValueError(f"unexpected episode length in {name}")
        for row in group:
            i = row["sample"]
            x = table.slice(row["frame"], 1).to_pylist()[0]
            if [x[k] for k in columns[:4]] != [row["index"], ep, row["frame"], row["task"]]:
                raise ValueError(f"wrong observation at {name} frame {row['frame']}")
            states[i] = x["state"]
            for view, key in enumerate(cameras):
                with Image.open(io.BytesIO(x[key]["bytes"])) as im:
                    if im.size != (256, 256):
                        raise ValueError(f"unexpected view size in {name}")
                    images[i, view] = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        if count % 20 == 0:
            print(f"Read {count} of {len(groups)} demonstrations", flush=True)
    return dict(images=images, states=states, prompts=np.asarray([r["prompt"] for r in rows]),
                task=np.asarray([r["task"] for r in rows], dtype=np.int64),
                episode=np.asarray([r["episode"] for r in rows], dtype=np.int64),
                query=np.asarray([r["frame"] for r in rows], dtype=np.int64))


def build(fetch, out):
    names = ("observations.npz", "observations.json", "sample-index.csv")
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in names):
        raise FileExistsError("choose a new output directory")
    info, episodes, tasks = metadata(fetch)
    rows, reserve, tune = plan(episodes, tasks)
    data = read_frames(fetch, info, rows)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        with (stage / names[2]).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(stage / names[0], **data)
        checksum = digest(stage / names[0])
        manifest = dict(source=TRAIN_SOURCE, revision=TRAIN_REVISION, sampler=TRAIN_SAMPLER, seed=TRAIN_SEED,
                        split="train", frames=len(rows), episodes=len(set(data["episode"])),
                        sha256=checksum, sample_index_sha256=digest(stage / names[2]),
                        fields_sha256={k: hashlib.sha256(np.ascontiguousarray(v)).hexdigest() for k, v in data.items()},
                        reserved_episodes=reserve, validation_episodes=tune)
        validate_train(data, manifest, checksum)
        (stage / names[1]).write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        for name in names:
            os.link(stage / name, out / name)
    print("Prepared", out, checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="Local root of the pinned physical-intelligence/libero revision")
    source.add_argument("--download", action="store_true", help="Fetch the selected episodes from Hugging Face")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    def fetch(filename):
        if args.dataset is not None:
            return args.dataset / filename
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(TRAIN_SOURCE, filename, repo_type="dataset", revision=TRAIN_REVISION))

    build(fetch, args.out)


if __name__ == "__main__":
    main()
