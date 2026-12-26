"""Shared NumPy-only checks for exported observations and every calibration stage."""

import hashlib
import json

import numpy as np

FIELDS = ("images", "states", "prompts", "task", "episode", "query")
STARTS = frozenset((t, e) for t in range(10) for e in (4, 6, 8, 10, 12, 16, 18, 20))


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
