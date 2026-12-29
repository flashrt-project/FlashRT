"""Fit a linear selector on the actual V24 residual and prepare offline FFN frames.

Run pi05_lite_teacher.py first. All images, model parameters and per-example
gradients stay local. Fitting and hyperparameter selection use disjoint
demonstration episodes. Neither touches the evaluation set.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

QUOTAS = (96, 160)
PROMPT = "pick up the black bowl and place it on the plate"


def residual(x, squares):
    """Unswizzle FP16 tiles and normalize with the accumulated row norms."""
    rows = x.view(torch.float16).view(72, 32, 8, 4, 2, 2, 2).permute(1, 4, 2, 0, 5, 3, 6)
    rows = rows.reshape(512, 1152).float() * 8
    inv = torch.rsqrt(squares.view(torch.int64).float() / (1152 * 2**20) + 1.0e-6)
    return (rows * inv[:, None]).reshape(2, 256, 1152)


@torch.no_grad()
def features(ck, fixture, images, indices):
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import (
        Pi05TorchFrontendRtxFusedNvfp4,
    )
    from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as p
    from flash_rt.runtime.kernel_graph import KernelGraph, early

    m = Pi05TorchFrontendRtxFusedNvfp4(ck)
    m.set_prompt(PROMPT)
    with np.load(fixture, allow_pickle=False) as f:
        m.calibrate([{"image": f[f"img_{i}"], "wrist_image": f[f"wrist_{i}"]} for i in range(int(f["n"]))])
    b = {k: t.data_ptr() for k, t in m._buffers.items()}
    w = m._arguments
    g = KernelGraph()

    def add(name, after, **kw):
        return g.add(m._kernels[name], after=[] if after is None else [early(after)], **kw)

    front = add(
        "vision_pictures",
        None,
        pictures=b["inputs"],
        output=b["v_patches"],
        tiles=p.V_TILES,
        clear_sums_of=b["v_attention_squares"],
        clear_prefix_sums=b["l_attention_squares"],
        prefix_tiles=p.Layout(m.current_prompt_len).tiles,
    )
    at = add(
        "vision_patches",
        front,
        **w["patches"],
        input=b["v_patches"],
        residual=b["v_residual"],
        output=b["v_operand"],
        squares=b["v_attention_squares"],
        all_tiles=p.V_TILES,
    )
    for view in range(p.VIEWS):
        p._tower(add, b, w["vision"][:24], view, at)
    g.build()
    x = torch.empty(len(indices), 2, 256, 1152, dtype=torch.float32, device="cuda")
    for j, i in enumerate(indices):
        for view in range(2):
            offset = view * ((p.PICTURE_BYTES + 255) // 256 * 256)
            m._buffers["inputs"][offset : offset + p.PICTURE_BYTES].copy_(
                torch.from_numpy(images[i, view].reshape(-1))
            )
        g.launch(torch.cuda.current_stream().cuda_stream)
        x[j] = residual(m._buffers["v_residual"], m._buffers["v_attention_squares"])
    if not torch.isfinite(x).all() or (x.square().mean(-1) - 1).abs().max().item() > 0.005:
        raise ValueError("unexpected RMS or nonfinite V24 activations")
    return x


def train_view(features, mass, train, quota, *, penalties=(0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)):
    """Predict transformed gate energy. Tune by the retained gradient mass."""
    if (
        not train.any()
        or train.all()
        or mass.shape != features.shape[:2]
        or not torch.isfinite(mass).all()
        or (mass < 0).any()
    ):
        raise ValueError("invalid training/validation split or sensitivity")
    train_mass = mass / mass.mean(dim=1, keepdim=True).clamp_min(1.0e-10)
    train_mass = train_mass.clamp(1.0e-5, 256)
    y = torch.stack([train_mass.log(), train_mass.sqrt(), train_mass.pow(0.25)], -1)
    y = (y - y.mean(dim=1, keepdim=True)) / y.std(dim=1, keepdim=True).clamp_min(1.0e-6)
    x = features - features.mean(dim=1, keepdim=True)
    # Accumulate in FP32 with TF32 disabled, solve in FP64. No intercept is
    # needed because each camera contributes a fixed number of rows.
    u = x[train].flatten(0, 1)
    gram = (u.T @ u).double()
    cross = (u.T @ y[train].flatten(0, 1)).double()
    reg = gram.diagonal().clamp_min(1.0e-8)
    truth = mass[~train]
    total = truth.sum(dim=1).clamp_min(1.0e-9)
    oracle = (truth.topk(quota, 1).values.sum(1) / total).mean().item()
    val = x[~train]
    best = None
    for penalty in penalties:
        w = torch.linalg.solve(gram + torch.diag(reg * penalty), cross).float()
        scores = val @ w
        for j, target in enumerate(("log", "sqrt", "fourth_root")):
            rank = torch.argsort(scores[..., j], descending=True, stable=True)[:, :quota]
            hit = (truth.gather(1, rank).sum(1) / total).mean().item()
            if best is None or hit > best[0]:
                best = (
                    hit,
                    w[:, j].clone(),
                    {
                        "target": target,
                        "penalty": penalty,
                        "retained": hit,
                        "oracle": oracle,
                        "random": quota / truth.shape[1],
                    },
                )
    return best[1], best[2]


def frame_set(z, count, mass):
    # Use the same alternating prompt modes and demonstration order as the teacher.
    frames = []
    for j, i in enumerate(z["order"][:count]):
        ids = z["state_ids" if j % 2 else "ids"][i]
        weight = mass[j].flatten().cpu()
        # Bound outlier influence and keep a floor for low-saliency rows.
        weight = (weight / weight.mean().clamp_min(1.0e-9)).sqrt().clamp(0.35, 3.0)
        frames.append(
            {
                "importance": weight,
                "pictures": torch.from_numpy(z["images"][i].copy()),
                "ids": torch.as_tensor(ids, dtype=torch.long),
                "index": int(i),
                "demo_episode": int(z["episode"][i]),
                "demo_validation": bool(z["demo_validation"][i]),
                "demo_manifest_sha256": z["demo_manifest_sha256"],
            }
        )
    return frames


def main():
    from pi05_lite_fit.data import check_stop, corpus, deterministic, digest, save
    from pi05_lite_teacher import provenance

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--sensitivity", type=Path, required=True)
    p.add_argument(
        "--fixture",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "examples/thor/assets/pi05_libero.npz",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--use-fa4", action="store_true", help="Run the Thor vision tower with FA4")
    p.add_argument("--frames", type=int, default=256)
    args = p.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    check_stop(args.out)
    z = corpus(args.checkpoint, args.observations)
    if not 1 <= args.frames <= len(z["images"]):
        p.error("invalid frame count")
    expected = provenance(args.checkpoint, args.observations, z)
    with np.load(args.sensitivity, allow_pickle=False) as a:
        idx = a["indices"]
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or not np.array_equal(idx, z["order"][:len(idx)]):
            raise ValueError("sensitivity indices do not match the demonstration order")
        if args.frames > len(idx):
            p.error("requested more FFN frames than scored examples")
        expected["modes"] = np.arange(len(idx)) % 2
        for name, value in expected.items():
            if name not in a or not np.array_equal(a[name], value):
                raise ValueError(f"sensitivity {name} mismatch")
        scores = a["scores"]
        if scores.shape != (len(idx), 512) or scores.dtype != np.float32 or not np.isfinite(scores).all():
            raise ValueError("invalid teacher sensitivity scores")
    deterministic()
    torch.cuda.set_per_process_memory_fraction(0.82)
    args.out.mkdir(parents=True, exist_ok=True)
    mass = torch.as_tensor(scores, device="cuda").view(len(idx), 2, 256)
    from pi05_lite_fit.runtime import is_thor

    thor = is_thor(args.use_fa4)
    if thor:
        from pi05_lite_fit.thor import features as thor_features
        x = thor_features(args.checkpoint, args.fixture, z["images"], idx, PROMPT, args.use_fa4)
    else:
        x = features(args.checkpoint, args.fixture, z["images"], idx)
    train = torch.as_tensor(~z["demo_validation"][idx], device=x.device)
    metrics = {
        "fit": int(train.sum()),
        "validation": int((~train).sum()),
        "calibration_sha256": digest(args.observations),
        "fixture_sha256": digest(args.fixture),
        "sensitivity_sha256": digest(args.sensitivity),
        "cameras": [],
        "demo_manifest_sha256": z["demo_manifest_sha256"],
    }
    if thor:
        metrics.update(backend="thor", use_fa4=args.use_fa4)
    direction = []
    for v, quota in enumerate(QUOTAS):
        d, report = train_view(x[:, v], mass[:, v], train, quota)
        metrics["cameras"].append(report)
        direction.append(d.cpu())
    print("SELECTOR", metrics, flush=True)
    save(args.out / "rows.pt", {"direction": torch.stack(direction), "bias": 0.0})
    save(args.out / "frames.pt", frame_set(z, args.frames, mass))
    metrics["selector_sha256"] = digest(args.out / "rows.pt")
    metrics["frames_sha256"] = digest(args.out / "frames.pt")
    save(args.out / "metrics.json", metrics)


if __name__ == "__main__":
    main()
