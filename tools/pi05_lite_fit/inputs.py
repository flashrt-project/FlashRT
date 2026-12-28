"""NumPy-only validation of the LIBERO training split and held-out replay."""

import hashlib
import json
from pathlib import Path

import numpy as np

FIELDS = ("images", "states", "prompts", "task", "episode", "query")
STARTS = frozenset((t, e) for t in range(10) for e in (4, 6, 8, 10, 12, 16, 18, 20))


TRAIN_SOURCE = "physical-intelligence/libero"
TRAIN_SEED = 20261226
TRAIN_PLAN_SHA256 = "1e2a8e8cef381f17cf52323710e467019250690fbb417e9915ff8181526df948"
TRAIN_SAMPLER = "pi05-lite-train-uniform-v1"
TRAIN_REVISION = "a4336d589d589045d1c56423ffdf3b88a0e19b1f"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def _validate_fields(data):
    if set(data) != set(FIELDS):
        raise ValueError("only raw image, state, prompt and index fields are permitted")
    images = data["images"]
    if images.dtype != np.uint8 or images.ndim != 5 or images.shape[1:] != (2, 224, 224, 3):
        raise ValueError("expected pairs of uint8 camera images")
    n = len(images)
    if n != 800:
        raise ValueError("expected 800 observations from LIBERO training demonstrations")
    state = data["states"]
    if state.shape != (n, 8) or state.dtype != np.float32 or not np.isfinite(state).all():
        raise ValueError("expected finite float32 8-D robot states")
    if data["prompts"].dtype.kind != "U" or any(data[f].shape != (n,) for f in FIELDS[2:]):
        raise ValueError("expected one prompt and one set of indices per frame")
    if any(data[f].dtype != np.int64 for f in FIELDS[3:]) or np.any(data["query"] < 0):
        raise ValueError("expected int64 frame indices and nonnegative query numbers")
    keys = list(zip(data["task"], data["episode"], data["query"]))
    if len(set(keys)) != n:
        raise ValueError("repeated training frame")
    return keys


def train_plan_digest(data, info):
    """Pin the ordered observation keys, language and episode split independently of NPZ encoding."""
    plan = [data[k].tolist() for k in ("task", "episode", "query", "prompts")]
    plan.extend((info.get("validation_episodes"), info.get("reserved_episodes")))
    return hashlib.sha256(json.dumps(plan, separators=(",", ":")).encode()).hexdigest()


def validate_train(data, info, archive_hash):
    """Verify 40 tasks × 5 demonstrations × 4 frames, with one tuning episode per task."""
    expected = {
        "source": TRAIN_SOURCE, "revision": TRAIN_REVISION, "split": "train",
        "sampler": TRAIN_SAMPLER, "seed": TRAIN_SEED, "sha256": archive_hash, "frames": 800, "episodes": 200,
    }
    for field, value in expected.items():
        if info.get(field) != value:
            raise ValueError(f"incorrect demonstration {field}")
    keys = _validate_fields(data)
    tasks, episodes = data["task"], data["episode"]
    if not (np.sort(tasks.reshape(20, 40), axis=1) == np.arange(40)).all():
        raise ValueError("each round must contain one observation per training task")
    if np.any(episodes < 0) or np.any(episodes >= 1693) or len(np.unique(episodes)) != 200:
        raise ValueError("expected 200 distinct training demonstration IDs")
    held = info.get("validation_episodes")
    if not isinstance(held, list) or len(held) != 40 or any(type(e) is not int for e in held):
        raise ValueError("expected one validation episode per task")
    for task in range(40):
        rows = tasks == task
        ids, counts = np.unique(episodes[rows], return_counts=True)
        if len(ids) != 5 or np.any(counts != 4) or held[task] not in ids:
            raise ValueError(f"incorrect demonstration or validation episodes for task {task}")
        prompts = np.unique(data["prompts"][rows])
        if len(prompts) != 1 or not prompts[0].strip():
            raise ValueError(f"inconsistent demonstration prompts for task {task}")
        # Teacher and FFN prompts alternate by row. Avoid a task seeing only one mode.
        if np.count_nonzero(rows[:640:2]) != 8 or not rows[:192:2].any() or not rows[1:192:2].any():
            raise ValueError(f"unbalanced prompt modes for task {task}")
        if not np.any(episodes[:192] == held[task]):
            raise ValueError(f"FFN prefix misses the validation episode for task {task}")
    if train_plan_digest(data, info) != TRAIN_PLAN_SHA256:
        raise ValueError("incorrect demonstration sampling plan or reserved episodes")
    hashes = {k: hashlib.sha256(np.ascontiguousarray(data[k])).hexdigest() for k in FIELDS}
    if info.get("fields_sha256") != hashes:
        raise ValueError("incorrect demonstration field hashes")
    return keys


def load_train(path):
    """Validate the observation archive, its manifest and the ordered sample index together."""
    path = Path(path)
    raw = path.with_suffix(".json").read_bytes()
    info = json.loads(raw)
    if not isinstance(info, dict) or info.get("split") != "train" or info.get("sampler") != TRAIN_SAMPLER:
        raise ValueError("expected the LIBERO training demonstration manifest")
    if digest(path.with_name("sample-index.csv")) != info.get("sample_index_sha256"):
        raise ValueError("sample index does not match the training manifest")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    keys = validate_train(data, info, digest(path))
    return data, info, keys, hashlib.sha256(raw).hexdigest()


def validate(data):
    if set(data) != set(FIELDS):
        raise ValueError("only raw image, state, prompt and index fields are permitted")
    images = data["images"]
    if images.dtype != np.uint8 or images.ndim != 5 or images.shape[1:] != (2, 224, 224, 3):
        raise ValueError("expected pairs of uint8 camera images")
    n = len(images)
    if n < 192:
        raise ValueError("expected at least 192 observations")
    state = data["states"]
    if state.shape != (n, 8) or state.dtype.kind not in "fiu" or not np.isfinite(state).all():
        raise ValueError("expected finite raw 8-D robot states")
    if data["prompts"].dtype.kind != "U" or any(data[f].shape != (n,) for f in FIELDS[2:]):
        raise ValueError("expected one prompt and one set of indices per frame")
    if any(data[f].dtype.kind not in "iu" for f in FIELDS[3:]) or np.any(data["query"] < 0):
        raise ValueError("calibration frame indices must be nonnegative integers")
    if set(zip(data["task"], data["episode"])) != STARTS:
        raise ValueError("expected the 80 fixed LIBERO-10 calibration starts")
    keys = list(zip(data["task"], data["episode"], data["query"]))
    if len(set(keys)) != n:
        raise ValueError("repeated calibration frame")
    return keys


def check_recording(path, split, *, archive_hash, checkpoint_hash, norm_hash):
    """Check collector provenance, while allowing user-supplied legacy NPZ files."""
    meta = path.with_suffix(".json")
    if not meta.is_file():
        return
    data = json.loads(meta.read_text())
    if data.get("split") != split or data.get("sha256") != archive_hash:
        raise ValueError(f"{path}: incorrect recording or checksum")
    runtime = dict(data["runtime"])
    signature = runtime.pop("signature")
    actual = hashlib.sha256(
        json.dumps(runtime, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()
    if signature != actual or data.get("signature") != signature:
        raise ValueError(f"{path}: collection metadata is inconsistent")
    policy = runtime["policy"]
    if (policy["checkpoint"], policy["normalization"]) != (checkpoint_hash, norm_hash):
        raise ValueError(f"{path}: checkpoint or normalization does not match the recording")
