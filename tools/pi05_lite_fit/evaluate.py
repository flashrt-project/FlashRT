"""Paired Pi0.5 Fused/Lite host latency and open-loop error on collected replay.

Run from the repository root with the same build as tools/bench_pi05_e2e.py.
The default FP32 comparator is the repository's dense calibration teacher.
For the independent OpenPI measurements, run reference.py first and use
--reference-file. Both cases use the exact same draws for the two policies.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
    from pi05_lite_fit import reference
else:
    from . import reference

TEN = "0123456789"
PROMPT = "pick up the black bowl and place it on the plate"
FIXTURE = ROOT / "examples/thor/assets/pi05_libero.npz"
SEED = 2027


def target_actions(path, identity, rows):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        if meta.get("reference") != reference.OPENPI or int(z["completed"]) != len(rows):
            raise ValueError("expected a complete OpenPI reference")
        for key, expected in identity.items():
            if meta.get(key) != expected:
                raise ValueError(f"OpenPI reference mismatch: {key}")
        y = z["actions"]
    if y.shape != (sum(len(r.noise) for r in rows), 10, 7) or y.dtype != np.float32 or not np.isfinite(y).all():
        raise ValueError("invalid OpenPI reference actions")
    return y, meta


def teacher_actions(checkpoint, z, rows):
    import torch

    if not __package__:
        from pi05_lite_fit.teacher import Teacher
    else:
        from .teacher import Teacher

    # A batch shares prompt length and draw count. Restore frame-major order
    # before comparing with the batch-size-one Fused and Lite predictions.
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault((len(row.tokens), len(row.noise)), []).append(i)
    model = Teacher(checkpoint, [r.tokens for r in rows])
    outputs = [None] * len(rows)
    done = 0
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for indices in groups.values():
            for start in range(0, len(indices), 4):
                batch = indices[start : start + 4]
                images = z["images"][[rows[i].frame for i in batch]]
                ids = torch.tensor([rows[i].tokens for i in batch], device="cuda", dtype=torch.long)
                noise = np.stack([rows[i].noise for i in batch])
                prefix = model.prefix(model.vision(images), ids)
                y = model.phys(model.solve(prefix, noise)).cpu().numpy()
                for i, actions in zip(batch, y, strict=True):
                    outputs[i] = actions
                done += len(batch)
                if done % 200 < len(batch) or done == len(rows):
                    print("FP32 teacher", done, "of", len(rows), "observations", flush=True)
    return np.concatenate(outputs)


def make_policies(args):
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import (
        Pi05TorchFrontendRtxFusedNvfp4,
    )

    with np.load(FIXTURE, allow_pickle=False) as f:
        samples = [{"image": f[f"img_{i}"], "wrist_image": f[f"wrist_{i}"]} for i in range(int(f["n"]))]
    models = {}
    for name, directory in (("fused", None), ("lite", args.lite_dir)):
        model = Pi05TorchFrontendRtxFusedNvfp4(args.checkpoint, pi05_lite=directory)
        model.set_prompt(PROMPT)
        model.calibrate(samples)
        models[name] = model
    return models


def set_prompt(model, z, row):
    i = row.frame
    state = reference.normalize(model.norm_stats, z["states"][i]) if row.state else None
    model.set_prompt(str(z["prompts"][i]), state=state)


def observation(z, row):
    return {"image": z["images"][row.frame, 0], "wrist_image": z["images"][row.frame, 1]}


def routes(result, name, state):
    path = result.get("path", TEN if name == "fused" else None)
    allowed = (TEN,) if name == "fused" else ("069" if state else "0479", "035789", TEN)
    if (
        path not in allowed
        or (name == "lite" and result.get("steps") != len(path))
        or result["actions"].shape != (10, 7)
        or result["actions"].dtype != np.float32
    ):
        raise RuntimeError(f"invalid {name} result for state={state}")
    return path


def replay(model, name, z, rows):
    actions, paths = [], []
    for i, row in enumerate(rows):
        set_prompt(model, z, row)
        if list(model._tokens[: model.current_prompt_len]) != list(row.tokens):
            raise ValueError(f"{name} prompt tokens differ from reference at row {i}")
        obs = observation(z, row)
        for noise in row.noise:
            result = model.infer(obs, noise=noise)
            paths.append(routes(result, name, row.state))
            actions.append(result["actions"])
        if (i + 1) % 500 == 0:
            print("Replay", name, i + 1, "of", len(rows), flush=True)
    return np.stack(actions), np.asarray(paths)


def errors(actions, target):
    """Relative L2 over a whole physical 10 x 7 chunk. Zero is a distinct gripper sign."""
    if actions.shape != target.shape or actions.shape[1:] != (10, 7) or not len(actions):
        raise ValueError("expected paired nonempty [N, 10, 7] arrays")
    if not np.isfinite(actions).all() or not np.isfinite(target).all():
        raise ValueError("nonfinite actions")
    diff = actions.astype(np.float64) - target
    rel = np.linalg.norm(diff, axis=(1, 2)) / np.maximum(
        np.linalg.norm(target.astype(np.float64), axis=(1, 2)), 1e-8
    )
    flips = np.sign(actions[..., 6]) != np.sign(target[..., 6])
    return {
        "chunks": len(actions),
        "relative_l2_p50": float(np.median(rel)),
        "relative_l2_p90": float(np.percentile(rel, 90)),
        "relative_l2_p99": float(np.percentile(rel, 99)),
        "xyz_mae_first5": float(abs(diff[:, :5, :3]).mean()),
        "rotation_mae_first5": float(abs(diff[:, :5, 3:6]).mean()),
        "gripper_sign_disagreements_first5": int(flips[:, :5].sum()),
        "gripper_sign_disagreements": int(flips.sum()),
    }


def timed_pass(model, name, z, rows, warmup):
    import torch

    # Materialize all prompt-length graphs before measuring the synchronized
    # host interface. Keep noise generation and per-call state updates inside.
    seen = set()
    for row in rows:
        if len(row.tokens) not in seen:
            set_prompt(model, z, row)
            seen.add(len(row.tokens))
    model._prime()
    for i in range(warmup):
        row = rows[i % len(rows)]
        set_prompt(model, z, row)
        model.infer(observation(z, row))
    torch.cuda.synchronize()
    torch.manual_seed(SEED)
    previous = None
    ms, actions, paths = [], [], []
    for row in rows:
        obs = observation(z, row)
        prompt = str(z["prompts"][row.frame])
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        if row.state or prompt != previous:
            set_prompt(model, z, row)
        result = model.infer(obs)
        torch.cuda.synchronize()
        ms.append((time.perf_counter_ns() - start) * 1e-6)
        previous = prompt
        paths.append(routes(result, name, row.state))
        actions.append(result["actions"])
    return np.asarray(ms), np.asarray(paths), np.stack(actions), torch.random.get_rng_state().numpy()


def latency_stats(times, paths):
    """Median of per-round percentiles, keeping all samples in each round."""
    if times.ndim != 2 or times.shape[1] != len(paths) or not np.isfinite(times).all() or np.any(times <= 0):
        raise ValueError("expected positive latency samples for each request and round")
    percentiles = np.percentile(times, [50, 95, 99], axis=1)
    p50, p95, p99 = np.median(percentiles, axis=1)
    return {
        "calls": len(paths),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "mean_steps": float(np.mean([len(code) for code in paths])),
        "by_path": dict(Counter(paths.tolist())),
        "rounds_p50_p95_p99_ms": percentiles.T.tolist(),
    }


def measure(models, z, rows, args):
    samples, reports = {}, {}
    for mode, state in (("plain", False), ("state", True)):
        regular = [r for r in rows if r.state == state and z["uniform"][r.frame]]
        if not regular:
            raise ValueError(f"no {mode} observations to time")
        samples[mode + "_frames"] = np.asarray([r.frame for r in regular])
        times = {name: [] for name in models}
        baseline, generator = {}, None
        for k in range(args.rounds):
            order = list(models) if (k + state) % 2 == 0 else list(reversed(models))
            for name in order:
                ms, paths, actions, rng = timed_pass(models[name], name, z, regular, args.warmup)
                if generator is None:
                    generator = rng
                if not np.array_equal(generator, rng) or not np.isfinite(actions).all():
                    raise RuntimeError("mismatched noise stream or nonfinite timed result")
                if k == 0:
                    baseline[name] = actions
                    samples[f"{mode}_{name}_paths"] = paths
                elif not (
                    np.array_equal(baseline[name], actions)
                    and np.array_equal(samples[f"{mode}_{name}_paths"], paths)
                ):
                    raise RuntimeError(f"{mode} {name} actions or paths changed between rounds")
                times[name].append(ms)
                print("Latency", mode, name, k + 1, "p50", np.median(ms), flush=True)
        results = {}
        for name in models:
            samples[f"{mode}_{name}_ms"] = np.stack(times[name])
            results[name] = latency_stats(samples[f"{mode}_{name}_ms"], samples[f"{mode}_{name}_paths"])
        results["p50_reduction_pct"] = 100 * (1 - results["lite"]["p50_ms"] / results["fused"]["p50_ms"])
        reports[mode] = results
    return reports, samples


def run(args):
    import torch

    from flash_rt import flash_rt_kernels
    from flash_rt.frontends.torch.pi05_rtx import _prompt_token_ids
    from flash_rt.models.pi05.adaptive import _LIBRARY

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2026)
    z, rows, _, identity = reference.prepare(
        args.checkpoint,
        args.observations,
        lambda text, state: _prompt_token_ids(text, max_len=200, state=state),
        args.limit,
    )
    if args.reference_file:
        targets, ref = target_actions(args.reference_file, identity, rows)
    else:
        ref = {"reference": "FlashRT Pi0.5 Lite dense FP32 teacher"}
        targets = teacher_actions(args.checkpoint, z, rows)
        gc.collect()
        torch.cuda.empty_cache()
    args.out.mkdir(parents=True, exist_ok=True)
    models = make_policies(args)
    latency, samples = measure(models, z, rows, args)
    state = np.repeat([r.state for r in rows], [len(r.noise) for r in rows])
    frames = np.repeat([r.frame for r in rows], [len(r.noise) for r in rows])
    uniform = z["uniform"][frames]
    predictions = {
        "frame": frames,
        "state": state,
        "uniform": uniform,
        "target": targets,
        "draw": np.concatenate([np.arange(len(r.noise)) for r in rows]),
    }
    accuracy = {}
    for name, model in models.items():
        actions, paths = replay(model, name, z, rows)
        predictions[name] = actions
        predictions[name + "_paths"] = paths
        for group, mask in (
            ("plain_regular", ~state & uniform),
            ("plain_transition", ~state & ~uniform),
            ("state_regular", state & uniform),
        ):
            if mask.any():
                accuracy.setdefault(group, {})[name] = errors(actions[mask], targets[mask])
    metadata = dict(
        **identity,
        fp32=ref,
        rounds=args.rounds,
        warmup=args.warmup,
        seed=SEED,
        limit=args.limit,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        fixture_sha256=reference.digest(FIXTURE),
        kernels_sha256=reference.digest(Path(flash_rt_kernels.__file__)),
        adaptive_sha256=reference.digest(_LIBRARY),
        lite_sha256=reference.digest(args.lite_dir / "lite.pt"),
        heads_sha256=reference.digest(args.lite_dir / "heads/readout.npz"),
    )
    report = {"metadata": metadata, "latency": latency, "accuracy": accuracy}
    for filename, fields in (("latency.npz", samples), ("predictions.npz", predictions)):
        with (args.out / filename).open("xb") as out:
            np.savez(out, **fields)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with (args.out / "summary.json").open("x") as out:
        out.write(text)
    print(text, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lite-dir", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True, help="Replay NPZ from collect.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-file", type=Path, help="Optional independent OpenPI NPZ from reference.py")
    parser.add_argument("--limit", type=int, help="First N observations per prompt mode for a smoke test")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=30)
    args = parser.parse_args(argv)
    if args.rounds < 1 or args.warmup < 0 or (args.limit is not None and args.limit < 1):
        parser.error("rounds and limit must be positive, warmup nonnegative")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("choose a fresh output directory")
    run(args)


if __name__ == "__main__":
    main()
