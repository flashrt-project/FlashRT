"""Reproduce the Pi0.5 readings of the fused BF16 bindings, SM90 (H100) and
SM80 (A100 / A800): latency, repeatability, reference.

One process builds the card's frontend through the routing table, captures
its graph and reports:

  latency        the whole ``infer`` call (host uint8 frames and pinned noise
                 in, host action array out) and, separately, the replay of
                 the captured graph alone with its inputs already on device;
  repeatability  the same observation and noise run repeatedly; with
                 ``--save-actions`` / ``--compare-actions`` the same check
                 across two processes;
  reference      with ``--reference``, the actions against independent
                 OpenPI fixtures (benchmarks/pi05_openpi_reference.py) on
                 the robot's action dimensions, with the same initial noise;
  sampler        with ``--sampler-check`` (``--arithmetic train_isomorphic``),
                 the mode's stochastic sampler and trace (``sde=True``,
                 ``denoise_trace=True``) in a second frontend: on the
                 deterministic schedule with zero noise it gives the
                 deterministic sampler's actions (a zero's sign aside), and
                 on a stochastic schedule its trace recomposes every step and
                 the actions on the host, bit for bit, and repeats.

    python benchmarks/pi05_sm90_validate.py \
        --checkpoint <checkpoint-dir> --observations <observations.npz> \
        --reference <fixtures-dir>

``--observations`` is an NPZ with ``n`` and per-index ``img_i``, ``wrist_i``
(and ``wrist_right_i`` for three views) uint8 224x224x3 frames; without it
the frames are seeded random pixels, which is enough for latency and
repeatability and is not a correctness input. This generates offline actions
only and never drives a robot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import statistics
import time

import numpy as np

FIXTURE_KEYS = ("img", "wrist", "wrist_right")
ARCHES = ("rtx_sm90", "rtx_sm80")   # the targets of the fused BF16 bindings


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_observations(path, num_views: int) -> list[dict]:
    if path is None:
        rng = np.random.default_rng(73)
        return [{"images": [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
                            for _ in range(num_views)]} for _ in range(8)]
    out = []
    with np.load(path, allow_pickle=False) as data:
        for i in range(int(data["n"])):
            frames = []
            for key in FIXTURE_KEYS[:num_views]:
                name = f"{key}_{i}"
                if name not in data:
                    raise KeyError(f"{path.name} has no {name!r} (num_views={num_views})")
                frames.append(np.asarray(data[name], dtype=np.uint8))
            out.append({"images": frames})
    if not out:
        raise ValueError(f"{path} holds no observations")
    return out


def pinned_noise(seed: int, horizon: int, action_dim: int = 32) -> np.ndarray:
    """Standard normal noise rounded to BF16, so both producers start equal."""
    import torch

    noise = np.random.default_rng(seed).standard_normal(
        (horizon, action_dim)).astype(np.float32)
    return torch.from_numpy(noise).to(torch.bfloat16).float().numpy()


def agreement(actual: np.ndarray, expected: np.ndarray) -> dict:
    a = np.asarray(actual, dtype=np.float64).ravel()
    b = np.asarray(expected, dtype=np.float64).ravel()
    return {
        "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
        "relative_rms": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
        "max_abs": float(np.abs(a - b).max()),
    }


def summary(samples: list[float]) -> dict:
    return {
        "min_ms": min(samples), "p50_ms": statistics.median(samples),
        "p95_ms": float(np.percentile(samples, 95)), "max_ms": max(samples),
        "mean_ms": statistics.mean(samples),
    }


def reference_fixtures(path) -> list[pathlib.Path]:
    if path is None:
        return []
    if not path.is_dir():
        return [path]
    fixtures = sorted(path.glob("*.npz"))
    if not fixtures:
        raise ValueError(f"no reference NPZ fixtures in {path}")
    return fixtures


def sampler_check(frontend_cls, args, prompt, observations, noise, deterministic) -> dict:
    """The mode's stochastic sampler and trace in a second frontend (see the
    module's docstring); ``deterministic`` are the first frontend's actions of
    ``observations``."""
    steps, horizon = args.steps, args.horizon
    sampler = frontend_cls(args.checkpoint, num_views=args.num_views, chunk_size=horizon, num_steps=steps,
                           decoder_kernel=args.decoder_kernel, arithmetic="train_isomorphic",
                           sde=True, denoise_trace=True)
    sampler.set_prompt(prompt)
    sampler.calibrate([observations[0]])
    times = np.empty(steps, dtype=np.float32)
    dt, t = np.float32(-1.0) / np.float32(steps), np.float32(1.0)
    for step in range(steps):
        times[step], t = t, np.float32(t + dt)
    ones, dts, zeros = np.ones(steps, np.float32), np.full(steps, dt, np.float32), np.zeros(steps, np.float32)
    # the deterministic schedule with zero noise: x <- (1 x + dt v) + 0 * 0
    sampler.set_sampler_schedule(times, ones, dts, zeros)
    eps0 = np.zeros((steps, horizon, 32), dtype=np.float32)
    same_values, signed_zeros = True, 0
    for observation, expected in zip(observations, deterministic):
        sampler.infer(observation, noise=noise, step_noise=eps0)
        raw = sampler.raw_actions()
        same_values = same_values and bool(np.array_equal(raw, expected))
        differ = raw.view(np.uint32) != expected.view(np.uint32)
        signed_zeros += int(differ.sum())
        same_values = same_values and bool((raw[differ] == 0).all())
    # a stochastic schedule: the trace recomposes every step on the host in FP32
    rng = np.random.default_rng(args.noise_seed + 1)
    a = (1.0 - 0.02 * rng.random(steps)).astype(np.float32)
    b = (dt * (1.0 + 0.1 * rng.random(steps))).astype(np.float32)
    sigma = (0.1 * rng.random(steps)).astype(np.float32)
    eps = rng.standard_normal((steps, horizon, 32)).astype(np.float32)
    sampler.set_sampler_schedule(times, a, b, sigma)
    first = sampler.infer(observations[0], noise=noise, step_noise=eps)
    x, v = first["denoise_trace"]["x"], first["denoise_trace"]["v"]
    raw = sampler.raw_actions()
    recomposed = np.empty_like(x)
    recomposed[0] = noise
    for step in range(steps - 1):
        recomposed[step + 1] = (a[step] * x[step] + b[step] * v[step]) + sigma[step] * eps[step]
    final = (a[-1] * x[-1] + b[-1] * v[-1]) + sigma[-1] * eps[-1]
    again = sampler.infer(observations[0], noise=noise, step_noise=eps)
    return {
        "deterministic_schedule_values_equal": same_values,
        "deterministic_schedule_bit_differences": signed_zeros,
        "trace_recomposes": bool(recomposed.tobytes() == x.tobytes()),
        "actions_recompose": bool(final.tobytes() == raw.tobytes() == first["raw_actions"].tobytes()),
        "repeat_bit_equal": bool(np.array_equal(again["denoise_trace"]["x"], x) and np.array_equal(sampler.raw_actions(), raw)),
        "timesteps": first["denoise_trace"]["timesteps"] == [float(t) for t in times],
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--observations", type=pathlib.Path)
    ap.add_argument("--prompt", default="pick up the black bowl and place it on the plate")
    ap.add_argument("--num-views", type=int, choices=(1, 2, 3), default=3)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--noise-seed", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=8,
                    help="in-process repeats of one observation and noise")
    ap.add_argument("--reference", type=pathlib.Path,
                    help="one OpenPI fixture NPZ or a directory of them")
    ap.add_argument("--save-actions", type=pathlib.Path)
    ap.add_argument("--compare-actions", type=pathlib.Path,
                    help="actions saved by another process, compared bit for bit")
    ap.add_argument("--gemm-timing", action="store_true",
                    help="time the library's candidate GEMM algorithms per "
                         "process (FLASHRT_PI05_SM90_GEMM_TIMING=1) instead "
                         "of keeping its defaults")
    ap.add_argument("--decoder-kernel", choices=("auto", "cublaslt"), default="auto",
                    help="auto: the fused action-expert passes when built; "
                         "cublaslt: the shared BF16 kernels")
    ap.add_argument("--arithmetic", choices=("deploy", "train_isomorphic"), default="deploy",
                    help="deploy: the binding's default arithmetic; "
                         "train_isomorphic: the definitions a trainer can "
                         "compute (docs/pi05_sm90.md)")
    ap.add_argument("--sampler-check", action="store_true",
                    help="train_isomorphic: check the mode's stochastic sampler and trace "
                         "against the deterministic sampler and the host")
    ap.add_argument("--torch-threads", type=int, default=4,
                    help="PyTorch CPU threads for the host-side staging; the "
                         "default thread count is the machine's core count, "
                         "which a container with a smaller CPU quota "
                         "oversubscribes")
    ap.add_argument("--json-out", type=pathlib.Path)
    args = ap.parse_args()
    if min(args.warmup, args.iterations, args.repeats) < 1:
        ap.error("warmup, iterations and repeats must be positive")
    if args.sampler_check and args.arithmetic != "train_isomorphic":
        ap.error("--sampler-check is the train_isomorphic sampler's")

    import torch

    from flash_rt.hardware import detect_arch, resolve_pipeline_class

    torch.set_num_threads(args.torch_threads)
    arch = detect_arch()
    if arch not in ARCHES:
        raise RuntimeError(f"This reproduction targets the fused BF16 bindings ({', '.join(ARCHES)}); this card is {arch}")
    os.environ["FLASHRT_PI05_SM90_GEMM_TIMING"] = "1" if args.gemm_timing else "0"

    fixtures = reference_fixtures(args.reference)
    prompt = args.prompt
    if fixtures:
        with np.load(fixtures[0], allow_pickle=False) as first:
            prompt = str(first["prompt"].item())
    observations = load_observations(args.observations, args.num_views)
    noise = pinned_noise(args.noise_seed, args.horizon)

    frontend_cls = resolve_pipeline_class("pi05", "torch", arch)
    frontend = frontend_cls(args.checkpoint, num_views=args.num_views,
                            chunk_size=args.horizon, num_steps=args.steps,
                            decoder_kernel=args.decoder_kernel,
                            arithmetic=args.arithmetic)
    frontend.set_prompt(prompt)
    frontend.calibrate([observations[0]])

    def infer(observation: dict, sample_noise: np.ndarray):
        out = frontend.infer(observation, noise=sample_noise)
        raw = frontend.raw_actions().copy()
        if not np.isfinite(raw).all():
            raise RuntimeError("non-finite actions")
        return raw, np.asarray(out["actions"]).copy()

    report = {
        "frontend": frontend_cls.__name__,
        "arch": arch, "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "precision": "FP8" if frontend.pipeline.use_fp8 else "BF16",
        "shape": {"batch": 1, "views": args.num_views, "image": [224, 224, 3],
                  "horizon": args.horizon, "steps": args.steps,
                  "prompt_tokens": frontend.current_prompt_len},
        "observations": "real frames" if args.observations else "seeded random frames",
        "gemm_timing": args.gemm_timing,
        "arithmetic": args.arithmetic,
        "action_expert": ("fused passes" if getattr(frontend.pipeline, "_dec_fused", False)
                          else "shared kernels"),
        "torch_threads": args.torch_threads,
    }

    # ── Reference ──
    if fixtures:
        checkpoint_sha256 = sha256_file(pathlib.Path(frontend._checkpoint_path))
        rows, producers = [], set()
        for path in fixtures:
            with np.load(path, allow_pickle=False) as fixture:
                metadata = json.loads(str(fixture["metadata"].item()))
                if metadata["producer"] != "openpi":
                    raise ValueError(f"{path.name}: fixture must come from independent OpenPI")
                revision = metadata["producer_revision"]
                if len(revision) != 40 or set(revision) - set("0123456789abcdef"):
                    raise ValueError(f"{path.name}: producer_revision is not a commit id")
                expected = {"checkpoint_sha256": checkpoint_sha256,
                            "num_steps": args.steps, "action_horizon": args.horizon}
                for key, value in expected.items():
                    if metadata[key] != value:
                        raise ValueError(
                            f"{path.name}: {key}={metadata[key]!r}, this run has {value!r}")
                if "state" in fixture or metadata.get("discrete_state_input", False):
                    raise ValueError(f"{path.name}: state-in-prompt fixtures are not read here")
                if fixture["images"].shape[0] != args.num_views:
                    raise ValueError(
                        f"{path.name}: {fixture['images'].shape[0]} views, "
                        f"this run has {args.num_views}")
                if str(fixture["prompt"].item()) != prompt:
                    raise ValueError(f"{path.name}: fixtures must share one prompt")
                dims = int(metadata["action_dim"])
                raw, actions = infer({"images": list(fixture["images"])}, fixture["noise"])
                if dims != actions.shape[1]:
                    raise ValueError(
                        f"{path.name}: action_dim={dims}, the frontend returns "
                        f"{actions.shape[1]} robot dimensions")
                producers.add((revision, metadata.get("dtype"),
                               metadata.get("matmul_precision"), metadata.get("compile_mode")))
                rows.append({
                    "fixture": path.name,
                    "normalized": agreement(raw[:, :dims], fixture["raw_actions"][:, :dims]),
                    "robot": agreement(actions, fixture["actions"]),
                })
        if len(producers) != 1:
            raise ValueError("fixtures come from different reference configurations")
        revision, dtype, matmul_precision, compile_mode = producers.pop()
        report["reference"] = {
            "producer_revision": revision, "producer_dtype": dtype,
            "producer_matmul_precision": matmul_precision,
            "producer_compile_mode": compile_mode,
            "action_dims": dims, "fixtures": rows,
            "summary": {
                space: {
                    "min_cosine": min(r[space]["cosine"] for r in rows),
                    "max_relative_rms": max(r[space]["relative_rms"] for r in rows),
                    "max_abs": max(r[space]["max_abs"] for r in rows),
                } for space in ("normalized", "robot")},
        }

    # ── Repeatability ──
    outputs = [infer(observation, noise)[0] for observation in observations]
    repeats = [infer(observations[0], noise)[0] for _ in range(args.repeats)]
    report["repeatability"] = {
        "in_process_repeats": args.repeats,
        "in_process_bit_equal": all(np.array_equal(r, outputs[0]) for r in repeats),
    }
    stacked = np.stack(outputs)
    if args.compare_actions:
        with np.load(args.compare_actions, allow_pickle=False) as other:
            previous = other["raw_actions"]
        if previous.shape != stacked.shape:
            raise ValueError("--compare-actions was saved with another shape")
        report["repeatability"]["cross_process_bit_equal"] = bool(
            np.array_equal(previous, stacked))
        report["repeatability"]["cross_process"] = agreement(stacked, previous)
    if args.save_actions:
        args.save_actions.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_actions, raw_actions=stacked)

    # ── Latency ──
    for i in range(args.warmup):
        frontend.infer(observations[i % len(observations)], noise=noise)
    torch.cuda.synchronize()
    call = []
    for i in range(args.iterations):
        observation = observations[i % len(observations)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        frontend.infer(observation, noise=noise)
        torch.cuda.synchronize()
        call.append((time.perf_counter() - start) * 1e3)
    # The graph denoises its noise buffer in place, so the state is staged
    # again before every replay, outside the timed region.
    pipeline, stream = frontend.pipeline, frontend._graph_torch_stream
    replay = []
    for _ in range(args.iterations):
        with torch.cuda.stream(stream):
            frontend._copy_tensor_to_pipeline_buf_stream(
                frontend._noise_buf, pipeline.input_noise_buf, stream.cuda_stream)
        stream.synchronize()
        start = time.perf_counter()
        pipeline.forward()
        replay.append((time.perf_counter() - start) * 1e3)
    report["latency"] = {
        "warmup": args.warmup, "iterations": args.iterations,
        "loadavg": list(os.getloadavg()),
        "call": dict(summary(call), boundary=(
            "host uint8 frames + pinned noise -> image normalization and "
            "upload -> graph replay -> action download and unnormalization "
            "-> host action array; prompt setup and graph capture excluded")),
        "replay_only": dict(summary(replay), boundary=(
            "replay of the captured graph with images and noise already in "
            "its device buffers, one stream synchronize")),
    }

    if args.sampler_check:
        report["sampler"] = sampler_check(frontend_cls, args, prompt, observations, noise, outputs)

    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n")


if __name__ == "__main__":
    main()
