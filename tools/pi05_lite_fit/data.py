"""Strictly input-only corpus, deterministic local noise and staged calibration."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from flash_rt.frontends.torch._pi05_fused_lite_weights import lite_tokenizer

from .inputs import FIELDS, validate


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def deterministic():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting calibration")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    torch.manual_seed(381136)
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("calibration currently supports SM120")
    torch.cuda.set_per_process_memory_fraction(0.45)


def check_stop(folder):
    if any((p / "STOP").exists() or (p / "HALT").exists() for p in (folder, *folder.parents)):
        raise InterruptedError("stop requested")


def save(path, obj):
    """Publish only complete stages. Use a file object to avoid path-dependent ZIP members."""
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            if path.suffix == ".pt":
                torch.save(obj, f)
            elif path.suffix == ".npz":
                np.savez(f, **obj)
            else:
                f.write((json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, path)
        finally:
            os.unlink(f.name)
    print("SAVED", path.name, digest(path), flush=True)


def batches(ids, indices, size=4, *, state_rows=frozenset()):
    groups = {}
    for i in indices:
        groups.setdefault((len(ids[i]), i in state_rows), []).append(int(i))
    for group in groups.values():
        for start in range(0, len(group), size):
            batch = group[start : start + size]
            yield batch, torch.tensor(np.stack([ids[i] for i in batch]), device="cuda", dtype=torch.long)


def corpus(ck, path):
    with np.load(path, allow_pickle=False) as a:
        if set(a.files) != set(FIELDS):
            raise ValueError("only raw image, state, prompt and index fields are permitted")
        z = dict(a)
    keys = validate(z)
    n = len(keys)
    stats = json.loads((ck / "assets/physical-intelligence/libero/norm_stats.json").read_text())["norm_stats"][
        "state"
    ]
    lo, hi = [np.asarray(stats[k], np.float32)[:8] for k in ("q01", "q99")]
    normalized = (z["states"].astype(np.float32) - lo) / (hi - lo + 1.0e-6) * 2 - 1
    tokenize, z["tokenizer_sha256"] = lite_tokenizer()
    z["ids"] = [tokenize(str(t), max_len=200) for t in z["prompts"]]
    z["state_ids"] = [tokenize(str(t), state=s, max_len=200) for t, s in zip(z["prompts"], normalized)]
    z["noise"] = np.stack(
        [
            np.random.default_rng([815208, int(t), int(e), int(j)]).standard_normal(
                (2, 10, 32), dtype=np.float32
            )
            for t, e, j in keys
        ]
    )
    z["order"] = np.random.default_rng(71811).permutation(n)
    return z
