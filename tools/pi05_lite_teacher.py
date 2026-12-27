"""Compute dense FP32 actions and visual-gate sensitivities on calibration inputs.

Offline only. Both prompt modes share each picture pair and both noise draws.
The sensitivity is an estimate of the diagonal of the output Jacobian Gram
matrix. A single logit gate affects all language and expert uses of one row.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi05_lite_fit.teacher import Teacher

PROMPTS = {"plain": "ids", "state": "state_ids"}


def provenance(checkpoint, observations, z):
    from pi05_lite_fit.data import digest
    from pi05_lite_fit.inputs import check_recording

    common = {
        "observations_sha256": digest(observations),
        "checkpoint_sha256": digest(checkpoint / "model.safetensors"),
        "normalization_sha256": digest(checkpoint / "assets/physical-intelligence/libero/norm_stats.json"),
        "noise_sha256": hashlib.sha256(z["noise"].tobytes()).hexdigest(),
    }
    check_recording(
        observations,
        "cal",
        archive_hash=common["observations_sha256"],
        checkpoint_hash=common["checkpoint_sha256"],
        norm_hash=common["normalization_sha256"],
    )
    return common


def target_metadata(common, z):
    """Bind each mode to its actual token sequences, including frame boundaries."""
    metadata = {}
    for mode, key in PROMPTS.items():
        h = hashlib.sha256()
        for ids in z[key]:
            h.update(np.asarray([len(ids), *ids], dtype="<i8").tobytes())
        metadata[mode] = {**common, "prompt_mode": mode, "tokens_sha256": h.hexdigest()}
    return metadata


def load_targets(path, metadata, count):
    """Reject legacy, swapped or stale teacher targets before any GPU replay."""
    hint = "regenerate with tools/pi05_lite_teacher.py in a fresh output directory"
    with np.load(path, allow_pickle=False) as archive:
        for key, value in metadata.items():
            if key not in archive.files or not np.array_equal(archive[key], value):
                raise ValueError(f"{path}: missing or mismatched {key}, {hint}")
        if "actions" not in archive.files:
            raise ValueError(f"{path}: missing actions, {hint}")
        actions = archive["actions"]
    if actions.shape != (count, 2, 10, 7) or actions.dtype != np.float32 or not np.isfinite(actions).all():
        raise ValueError(f"{path}: malformed teacher actions, {hint}")
    return actions


@torch.no_grad()
def targets(model, z, state, out):
    from pi05_lite_fit.data import batches, check_stop

    ids = z["state_ids" if state else "ids"]
    pred = np.empty((len(ids), 2, 10, 7), np.float32)
    for count, (idx, tokens) in enumerate(batches(ids, range(len(ids)), 4)):
        check_stop(out)
        image = model.vision(z["images"][idx])
        kv = model.prefix(image, tokens)
        pred[idx] = model.phys(model.solve(kv, z["noise"][idx])).cpu().numpy()
        if count % 50 == 0:
            print("DENSE", state, count, torch.cuda.max_memory_allocated() >> 20, flush=True)
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite teacher targets")
    return pred


def signs(sigma, count, seed):
    # XYZ and rotation each have three axes, gripper has one. Score the
    # replan window most strongly while still covering all ten actions.
    assert sigma.shape == (7,)
    scale = np.maximum(sigma, 1e-5) * np.sqrt([3.0] * 6 + [1.0])
    d = np.random.default_rng(seed).choice([-1.0, 1.0], (count, 2, 10, 7)) / scale
    d[:, :, 5:] *= math.sqrt(0.35)
    return d.astype(np.float32)


def saliency(model, z, refs, selected, probes, out):
    from pi05_lite_fit.data import check_stop

    # Use common random numbers. Two probes of the same image need not
    # duplicate the whole language graph, even with ten denoising steps.
    results = np.empty((len(selected), 512), np.float32)
    weights = [np.std(r.astype("d"), (0, 1, 2)) for r in refs]
    for j, i in enumerate(selected):
        check_stop(out)
        state = j % 2
        ids = z["state_ids" if state else "ids"][i]
        tokens = torch.as_tensor(np.asarray(ids)[None], device="cuda", dtype=torch.long)
        with torch.no_grad():
            image = model.vision(z["images"][i : i + 1])
        gate = torch.zeros((1, 512 + len(ids)), device="cuda", requires_grad=True)
        kv = model.prefix(image, tokens, gate=lambda layer, pos, g=gate: g)
        actions = model.phys(model.solve(kv, z["noise"][i : i + 1]))
        vecs = signs(weights[state], probes, 35191 + int(i))
        energy = torch.zeros(512, device="cuda")
        for k, vec in enumerate(vecs):
            loss = (actions[0] * torch.from_numpy(vec).to("cuda")).sum()
            grad = torch.autograd.grad(loss, gate, retain_graph=k + 1 < probes)[0]
            energy.add_(grad[0, :512].square())
        results[j] = (energy / probes).sqrt().cpu().numpy()
        del kv, actions, loss, grad, gate
        if j % 25 == 0:
            print("SENSITIVITY", j, torch.cuda.max_memory_allocated() >> 20, flush=True)
    if not np.isfinite(results).all() or np.any(results.max(axis=1) <= 0):
        raise ValueError("invalid saliency")
    return results


def main():
    from pi05_lite_fit.data import corpus, deterministic, save

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--observations", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--probes", type=int, default=2)
    args = p.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    z = corpus(args.checkpoint, args.observations)
    if not 1 <= args.count <= len(z["images"]) or args.probes < 1:
        p.error("invalid sample or probe count")
    args.out.mkdir(parents=True, exist_ok=True)
    common = provenance(args.checkpoint, args.observations, z)
    metadata = target_metadata(common, z)
    paths = {mode: args.out / (mode + ".npz") for mode in PROMPTS}
    cached = {
        mode: load_targets(path, metadata[mode], len(z["images"])) for mode, path in paths.items() if path.exists()
    }
    if (args.out / "sensitivity.npz").exists():
        p.error("sensitivity.npz already exists, supply a fresh output directory")
    deterministic()
    torch.cuda.set_per_process_memory_fraction(0.85)
    model = Teacher(args.checkpoint, z["ids"] + z["state_ids"])
    refs = []
    for state, mode in enumerate(PROMPTS):
        if mode in cached:
            refs.append(cached[mode])
        else:
            refs.append(targets(model, z, state, args.out))
            save(paths[mode], {**metadata[mode], "actions": refs[-1]})
    selected = z["order"][: args.count]
    scores = saliency(model, z, refs, selected, args.probes, args.out)
    save(
        args.out / "sensitivity.npz",
        dict(**common, scores=scores, indices=selected, probes=args.probes, modes=np.arange(len(selected)) % 2),
    )


if __name__ == "__main__":
    main()
