"""Batch-one OpenPI FP32 host latency on regular LIBERO replay requests.

Run each prompt mode separately with the same --out directory. A restart
validates and reuses complete rounds, then repeats any interrupted round.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

if not __package__:
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "tools")]

from pi05_lite_fit import evaluate, openpi_policy, reference


def save(path, **arrays):
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **arrays)
    temp.replace(path)


def verify(model, z, rows, indices, target, path):
    """Check eight evenly spaced regular requests before any timed calls."""
    offsets = np.cumsum([0] + [len(row.noise) for row in rows])
    ids = indices[np.linspace(0, len(indices) - 1, min(8, len(indices)), dtype=int)]
    draws = np.asarray([j % len(rows[i].noise) for j, i in enumerate(ids)])
    noise = np.stack([rows[i].noise[d] for i, d in zip(ids, draws, strict=True)])
    expected = target[offsets[ids] + draws]
    outputs = []
    for i, draw in zip(ids, noise, strict=True):
        row = rows[i]
        evaluate.set_prompt(model, z, row)
        if list(model.tokens) != list(row.tokens):
            raise ValueError(f"prompt mismatch at frame {row.frame}")
        outputs.append(model.infer(evaluate.observation(z, row), noise=draw)["actions"])
    actual = np.stack(outputs)
    frames = np.asarray([rows[i].frame for i in ids])
    diff = np.max(np.abs(actual.astype(np.float64) - expected), axis=(1, 2))
    exact = (actual.view(np.uint32) == expected.view(np.uint32)).all(axis=(1, 2))
    save(path, frame=frames, draw=draws, noise=noise, actual=actual, target=expected, max_abs=diff, bitwise=exact)
    if not np.allclose(actual, expected, rtol=1e-5, atol=1e-5):
        raise ValueError("OpenPI actions do not match the replay reference")
    return dict(
        frames=frames.tolist(), draws=draws.tolist(), max_abs=float(diff.max()), bitwise=bool(exact.all()),
        per_chunk_max_abs=diff.tolist(), per_chunk_bitwise=exact.tolist(),
    )


def timed_pass(model, z, rows, warmup):
    """Match evaluate.timed_pass with OpenPI's own CUDA FP32 noise generator."""
    import torch

    for i in range(warmup):
        row = rows[i % len(rows)]
        evaluate.set_prompt(model, z, row)
        model.infer(evaluate.observation(z, row))
    torch.cuda.synchronize()
    torch.manual_seed(evaluate.SEED)
    previous = None
    ms, outputs = [], []
    for i, row in enumerate(rows, 1):
        obs = evaluate.observation(z, row)
        prompt = str(z["prompts"][row.frame])
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        if row.state or prompt != previous:
            evaluate.set_prompt(model, z, row)
        result = model.infer(obs)
        torch.cuda.synchronize()
        ms.append((time.perf_counter_ns() - start) * 1e-6)
        previous = prompt
        outputs.append(result["actions"])
        if i % 500 == 0:
            print("Timed", i, "of", len(rows), flush=True)
    return np.asarray(ms), np.stack(outputs), torch.cuda.get_rng_state().numpy()


def run(args):
    model = openpi_policy.OpenPIPolicy(args.checkpoint, args.tokenizer)
    import torch
    import transformers

    z, rows, _, identity = reference.prepare(args.checkpoint, args.observations, model.encode, None)
    target, ref = evaluate.target_actions(args.reference_file, identity, rows)
    if reference.digest(args.tokenizer) != ref["tokenizer_sha256"]:
        raise ValueError("OpenPI reference tokenizer mismatch")
    mode = args.mode
    regular = np.asarray([i for i, r in enumerate(rows) if r.state == (mode == "state") and z["uniform"][r.frame]])
    if not len(regular):
        raise ValueError(f"no regular {mode} requests")
    selected = [rows[i] for i in regular[::args.stride]]
    frames = np.asarray([r.frame for r in selected])
    directory = args.out / mode
    directory.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        **identity, reference=reference.OPENPI, reference_sha256=reference.digest(args.reference_file),
        tokenizer_sha256=ref["tokenizer_sha256"], torch=str(torch.__version__), cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), transformers=transformers.__version__,
        frontend_sha256=reference.digest(Path(sys.modules[type(model.model).__module__].__file__)),
        adapter_sha256=reference.digest(Path(openpi_policy.__file__)), timing_sha256=reference.digest(Path(__file__)),
        mode=mode, batch_size=1, steps=10, precision="FP32", tf32=False, seed=evaluate.SEED,
        warmup=args.warmup, rounds=args.rounds, stride=args.stride, regular_requests=len(regular),
        noise="OpenPI native CUDA FP32, reseeded after each warmup",
    )
    signature = json.dumps(metadata, sort_keys=True)
    manifest = directory / "metadata.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("incompatible existing run, choose a fresh output directory")
    if not manifest.exists():
        temp = directory / "metadata.tmp.json"
        temp.write_text(signature + "\n")
        temp.replace(manifest)
    check = verify(model, z, rows, regular, target, directory / "verification.npz")
    print("OpenPI archive check", mode, json.dumps(check), flush=True)
    times = []
    paths = np.full(len(selected), evaluate.TEN)
    for k in range(1, args.rounds + 1):
        path = directory / f"round-{k:02}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                if str(old["metadata"]) != signature or int(old["round"]) != k or not np.array_equal(old["frame"], frames):
                    raise ValueError(f"incompatible saved round {k}")
                ms, actions, rng = old["ms"], old["actions"], old["rng"]
        else:
            print("Timing", mode, "round", k, "requests", len(selected), flush=True)
            ms, actions, rng = timed_pass(model, z, selected, args.warmup)
        if actions.shape != (len(selected), 10, 7) or actions.dtype != np.float32 or not np.isfinite(actions).all():
            raise ValueError(f"invalid OpenPI actions in round {k}")
        if k == 1:
            first, generator = actions, rng
        elif not np.array_equal(generator, rng) or not np.array_equal(first, actions):
            raise RuntimeError(f"OpenPI timed noise stream or actions changed in round {k}")
        times.append(ms)
        latency = evaluate.latency_stats(np.stack(times), paths)
        if not path.exists():
            save(path, metadata=signature, round=k, frame=frames, ms=ms, actions=actions, rng=rng)
        elif k < args.rounds and (directory / f"round-{k+1:02}.npz").exists():
            continue
        samples = {f"{mode}_frames": frames, f"{mode}_openpi_ms": np.stack(times), f"{mode}_openpi_paths": paths}
        save(directory / "latency.npz", **samples)
        report = dict(metadata=metadata, verification=check, completed_rounds=k, latency={mode: {"openpi": latency}})
        temp = directory / "summary.tmp.json"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(directory / "summary.json")
        print("OpenPI", mode, "completed rounds", k, json.dumps(latency), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "tokenizer", "observations", "reference-file", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--mode", choices=("plain", "state"), required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--stride", type=int, default=1, help="Time every Nth regular request, starting at the first")
    args = parser.parse_args(argv)
    if min(args.rounds, args.stride) < 1 or args.warmup < 0:
        parser.error("rounds and stride must be positive, warmup nonnegative")
    run(args)


if __name__ == "__main__":
    main()
