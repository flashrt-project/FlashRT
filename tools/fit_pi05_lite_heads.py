"""Fit two Lite readouts from the matching low-risk examples and tokenizations."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _pi05_lite_regression import PROMPT, replay, ridge, step_table
from pi05_lite_teacher import PROMPTS, load_targets, provenance, target_metadata


def low_risk(first, lo, span):
    """Use only examples routed to the shortest path, for either risk window."""
    g = (first[..., 6] + 1) * 0.5 * span[6] + lo[6]
    risk = ((g.min(1) < 0) & (g.max(1) > 0)) | (np.abs(g).min(1) < 0.8) | ~np.isfinite(g).all(1)
    return np.flatnonzero(~risk)


def fit_route(model, z, full, code, target, out):
    lo, hi = [np.asarray(model.norm_stats["actions"][k], np.float32)[:7] for k in ("q01", "q99")]
    span = hi - lo + 1.0e-6
    if not np.isfinite(span).all() or not (span > 0).all():
        raise ValueError("invalid action quantiles")
    target = (target.reshape(-1, 10, 7) - lo) * 2 / span - 1
    first, _ = replay(model, z, "0", np.arange(len(target)), out, full)
    ix = low_risk(first, lo, span)
    if not len(ix):
        raise ValueError("no low-risk chunks")
    print("LOW_RISK", code, len(ix), "of", len(target), flush=True)
    y, h = replay(model, z, code, ix, out, full)
    h /= np.sqrt((h * h).mean(-1, keepdims=True) + 1.0e-6)
    noise = z["noise"].reshape(-1, 10, 32)[ix]
    x = np.concatenate((first[ix], y - first[ix], noise, h), axis=-1)
    residual = target[ix, :, :6] - y[:, :, :6]
    matrix = ridge(x.reshape(-1, 1070), residual.reshape(-1, 6))
    return matrix, len(ix)


def main():
    from pi05_lite_fit.data import corpus, deterministic, digest, save

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--use-fa4", action="store_true", help="Run the Thor prefix with FA4")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--fixture",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "examples/thor/assets/pi05_libero.npz",
    )
    args = p.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if args.out.exists() and any(args.out.iterdir()):
        p.error("supply a fresh output directory")
    z = corpus(args.checkpoint, args.observations)
    common = provenance(args.checkpoint, args.observations, z)
    metadata = target_metadata(common, z)
    references, targets = {}, {}
    for mode in PROMPTS:
        path = args.teacher / (mode + ".npz")
        references[mode] = load_targets(path, metadata[mode], len(z["images"]))
        targets[mode] = digest(path)
    # A store from a different calibration run can use the same FP32 checkpoint.
    store = torch.load(args.store, map_location="cpu", weights_only=True, mmap=True)
    if store.get("fit", {}).get("demo_manifest_sha256") != common["demo_manifest_sha256"]:
        raise ValueError("Lite weights and teacher targets use different demonstration manifests")
    del store
    deterministic()
    torch.cuda.set_per_process_memory_fraction(0.85)
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import (
        _FusedFrontend,
    )
    from flash_rt.models.pi05.adaptive import readout

    args.out.mkdir(parents=True, exist_ok=True)
    from pi05_lite_fit.runtime import backend_info, is_thor

    if is_thor(args.use_fa4):
        from pi05_lite_fit.thor import FitFrontend
        model = FitFrontend(args.checkpoint, args.store, args.use_fa4)
    else:
        model = _FusedFrontend(args.checkpoint, lite_store=args.store)
    model.set_prompt(PROMPT)
    with np.load(args.fixture, allow_pickle=False) as f:
        model.calibrate([{"image": f[f"img_{i}"], "wrist_image": f[f"wrist_{i}"]} for i in range(int(f["n"]))])
    full = {"steps": list(step_table(model))}
    heads, counts = {}, {}
    for mode, code in [("plain", "0479"), ("state", "069")]:
        # replay uses a fixed-grid graph. For the state branch, the ids must
        # contain the actual normalized robot state, including during routing.
        heads[code], counts[code] = fit_route(
            model, dict(z, ids=z[PROMPTS[mode]]), full, code, references[mode], args.out
        )
    save(args.out / "readout.npz", heads)
    manifest = dict(
        **common,
        **backend_info(model),
        format="pi05-plan-a-adaptive-v1",
        features=1070,
        routes=list(heads),
        precision="nvfp4",
        ridge=1.0,
        observations=len(z["images"]),
        low_risk=counts,
        fixture_sha256=digest(args.fixture),
        targets_sha256=targets,
        tokens_sha256={mode: info["tokens_sha256"] for mode, info in metadata.items()},
        tokenizer_sha256=z["tokenizer_sha256"],
        plan_a_stage="a",
        plan_a_sha256=digest(args.store),
        readout_sha256=digest(args.out / "readout.npz"),
        source_sha256=digest(__file__),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    save(args.out / "manifest.json", manifest)
    verified = readout(args.out, args.checkpoint, lite_store=args.store, tokenizer_sha256=z["tokenizer_sha256"])
    for code, matrix in heads.items():
        np.testing.assert_array_equal(verified[code], matrix)


if __name__ == "__main__":
    main()
