"""Independent OpenPI reference for Pi0.5: fixtures, noise floor and latency.

Runs the upstream OpenPI PyTorch model (``openpi.models_pytorch``) and
nothing of FlashRT, so it belongs in an OpenPI environment, not in the
FlashRT one. Three uses:

  fixtures   one NPZ per observation in the layout the reference tests read
             (docs/deployment_amd_pi05.md, "Independent reference fixtures"):
             the inputs, the pinned initial noise, and the reference's
             normalized and robot-space actions;
  --compare  a second fixture directory to read against the one just
             written: the reference against itself (another process, the
             full-FP32 parameter policy, TF32 off), which is the noise floor
             an optimized pipeline is judged against;
  --latency  the reference's own per-call time on this GPU.

    python benchmarks/pi05_openpi_reference.py \
        --checkpoint <checkpoint-dir> --observations <observations.npz> \
        --output-dir <fixtures-dir> --num-views 3 --horizon 50

``--observations`` is an NPZ with ``n`` and per-index ``img_i``, ``wrist_i``
(and ``wrist_right_i`` for three views) uint8 224x224x3 frames. With two
views the third camera is a masked zero image, as in OpenPI's LIBERO policy;
with three views all three cameras are real and unmasked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import time

import numpy as np

IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
FIXTURE_KEYS = ("img", "wrist", "wrist_right")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_observations(path: pathlib.Path, num_views: int) -> list[np.ndarray]:
    """Return one uint8 (num_views, 224, 224, 3) array per observation."""
    out = []
    with np.load(path, allow_pickle=False) as data:
        for i in range(int(data["n"])):
            frames = []
            for key in FIXTURE_KEYS[:num_views]:
                name = f"{key}_{i}"
                if name not in data:
                    raise KeyError(f"{path.name} has no {name!r} (num_views={num_views})")
                frames.append(np.asarray(data[name], dtype=np.uint8))
            out.append(np.stack(frames))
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


def openpi_revision() -> str:
    import openpi

    root = pathlib.Path(openpi.__file__).resolve().parents[2]
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--observations", type=pathlib.Path, required=True)
    ap.add_argument("--output-dir", type=pathlib.Path, required=True)
    ap.add_argument("--prompt", default="pick up the black bowl and place it on the plate")
    ap.add_argument("--num-views", type=int, choices=(2, 3), default=3)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--action-dim", type=int, default=7,
                    help="robot action dimensions kept after unnormalization")
    ap.add_argument("--noise-seed", type=int, default=1)
    ap.add_argument("--asset-id", default="physical-intelligence/libero",
                    help="norm-stats directory under <checkpoint>/assets")
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16",
                    help="bfloat16 is OpenPI's serving policy (selected "
                         "parameters stay FP32); float32 keeps every parameter FP32")
    ap.add_argument("--matmul-precision", choices=("high", "highest"), default="high",
                    help="high is what OpenPI sets (TF32 for FP32 matmuls)")
    ap.add_argument("--compile-mode", default="none",
                    help="none (eager) or a torch.compile mode; OpenPI's "
                         "default is max-autotune")
    ap.add_argument("--compare", type=pathlib.Path,
                    help="fixture directory to read against the one written here")
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--torch-threads", type=int, default=4,
                    help="PyTorch CPU threads; the default thread count is "
                         "the machine's core count, which a container with a "
                         "smaller CPU quota oversubscribes")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=100)
    args = ap.parse_args()

    import safetensors.torch
    import torch

    torch.set_num_threads(args.torch_threads)
    from openpi.models import model as _model
    from openpi.models import pi0_config
    from openpi.models import tokenizer as _tokenizer
    from openpi.models_pytorch import pi0_pytorch
    from openpi.shared import normalize as _normalize
    import openpi.transforms as _transforms

    weights = args.checkpoint / "model.safetensors"
    config = pi0_config.Pi0Config(
        pi05=True, action_horizon=args.horizon, discrete_state_input=False,
        pytorch_compile_mode=None if args.compile_mode == "none" else args.compile_mode)
    model = pi0_pytorch.PI0Pytorch(config=config)
    safetensors.torch.load_model(model, str(weights))
    model.paligemma_with_expert.to_bfloat16_for_selected_params(args.dtype)
    torch.set_float32_matmul_precision(args.matmul_precision)
    model = model.to("cuda").eval()

    tokens, token_mask = _tokenizer.PaligemmaTokenizer(config.max_token_len).tokenize(
        args.prompt, state=None)
    norm_stats = _normalize.load(args.checkpoint / "assets" / args.asset_id)
    unnormalize = _transforms.Unnormalize(
        {"actions": norm_stats["actions"]}, use_quantiles=True)

    def observation(frames: np.ndarray):
        images, masks = {}, {}
        for v, key in enumerate(IMAGE_KEYS):
            real = v < args.num_views
            frame = frames[v] if real else np.zeros_like(frames[0])
            images[key] = torch.from_numpy(frame)[None].to("cuda")
            masks[key] = torch.tensor([real], device="cuda")
        return _model.Observation.from_dict({
            "image": images, "image_mask": masks,
            "state": torch.zeros(1, config.action_dim, device="cuda"),
            "tokenized_prompt": torch.from_numpy(tokens)[None].to("cuda"),
            "tokenized_prompt_mask": torch.from_numpy(token_mask)[None].to("cuda"),
        })

    noise = pinned_noise(args.noise_seed, args.horizon, config.action_dim)
    noise_dev = torch.from_numpy(noise)[None].to("cuda")

    def run(frames: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = model.sample_actions(
                "cuda", observation(frames), noise=noise_dev, num_steps=args.steps)
        return out[0].float().cpu().numpy()

    observations = load_observations(args.observations, args.num_views)
    metadata = {
        "producer": "openpi",
        "producer_revision": openpi_revision(),
        "checkpoint_sha256": sha256_file(weights),
        "num_steps": args.steps,
        "action_dim": args.action_dim,
        "action_horizon": args.horizon,
        "num_views": args.num_views,
        "discrete_state_input": False,
        "noise_seed": args.noise_seed,
        "dtype": args.dtype,
        "matmul_precision": args.matmul_precision,
        "compile_mode": args.compile_mode,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"metadata": metadata, "prompt_tokens": int(token_mask.sum()),
              "fixtures": len(observations)}
    rows = []
    for i, frames in enumerate(observations):
        raw = run(frames)
        if not np.isfinite(raw).all():
            raise RuntimeError(f"non-finite reference actions for observation {i}")
        actions = np.asarray(
            unnormalize({"actions": raw})["actions"])[:, :args.action_dim]
        path = args.output_dir / f"reference_{i:02d}.npz"
        np.savez(path, metadata=np.array(json.dumps(metadata)), images=frames,
                 prompt=np.array(args.prompt), noise=noise,
                 raw_actions=raw.astype(np.float32),
                 actions=actions.astype(np.float32))
        if args.compare:
            with np.load(args.compare / path.name, allow_pickle=False) as other:
                if not (np.array_equal(other["images"], frames)
                        and np.array_equal(other["noise"], noise)
                        and str(other["prompt"].item()) == args.prompt):
                    raise ValueError(f"{path.name}: the two fixtures have different inputs")
                dims = args.action_dim
                rows.append({
                    "fixture": path.name,
                    "normalized": agreement(raw[:, :dims], other["raw_actions"][:, :dims]),
                    "robot": agreement(actions, other["actions"]),
                    "bit_equal": bool(np.array_equal(raw, other["raw_actions"])),
                })
    if rows:
        with np.load(args.compare / rows[0]["fixture"], allow_pickle=False) as other:
            report["against"] = json.loads(str(other["metadata"].item()))
        report["agreement"] = rows
        report["agreement_summary"] = {
            space: {
                "min_cosine": min(r[space]["cosine"] for r in rows),
                "max_relative_rms": max(r[space]["relative_rms"] for r in rows),
                "max_abs": max(r[space]["max_abs"] for r in rows),
            } for space in ("normalized", "robot")}
        report["agreement_summary"]["bit_equal"] = all(r["bit_equal"] for r in rows)

    if args.latency:
        staged = [observation(frames) for frames in observations]
        samples = []
        with torch.no_grad():
            for i in range(args.warmup + args.iterations):
                torch.cuda.synchronize()
                start = time.perf_counter()
                model.sample_actions("cuda", staged[i % len(staged)],
                                     noise=noise_dev, num_steps=args.steps)
                torch.cuda.synchronize()
                if i >= args.warmup:
                    samples.append((time.perf_counter() - start) * 1e3)
        report["latency"] = {
            "boundary": "model.sample_actions (OpenPI's image preprocessing "
                        "included) with the uint8 observation and the noise "
                        "already on the device; no upload, no action "
                        "unnormalization; one synchronize",
            "warmup": args.warmup, "iterations": args.iterations,
            "torch_threads": args.torch_threads, "loadavg": list(os.getloadavg()),
            "min_ms": min(samples), "p50_ms": statistics.median(samples),
            "p95_ms": float(np.percentile(samples, 95)), "max_ms": max(samples),
            "mean_ms": statistics.mean(samples),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
