"""Load the verified demonstration corpus and reconstruct its teacher inputs."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from flash_rt.frontends.torch._pi05_fused_lite_weights import lite_tokenizer

from .inputs import digest as digest, load_train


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
    if torch.cuda.get_device_capability() not in ((11, 0), (12, 0)):
        raise RuntimeError("calibration requires SM110 or SM120")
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
    z, info, keys, manifest_hash = load_train(path)
    z["demo_validation"] = np.isin(z["episode"], info["validation_episodes"])
    z["demo_manifest_sha256"] = manifest_hash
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
    # The demonstration archive already balances the 640/256/192-row prefixes.
    z["order"] = np.arange(len(keys))
    return z
