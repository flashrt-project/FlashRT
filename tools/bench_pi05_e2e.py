"""Synchronized Pi0.5 observation-to-action benchmark (no partial graph timing)."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--observations", required=True,
                        help="NPZ with n, img_i, wrist_i and state_i arrays")
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", choices=("default", "skinny", "nvfp4", "nvfp4-full"), default="default",
                        help="nvfp4: NVFP4 prefix tier; nvfp4-full: NVFP4 prefix + decoder (use_fp4=True)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--kernel-mode", choices=("skinny", "mega", "fused", "lite"),
                      help="Select the Pi0.5 kernel mode. Mega, fused and lite select the nvfp4-full profile.")
    mode.add_argument("--decoder-kernel", dest="kernel_mode", choices=("skinny", "mega"),
                      help="Legacy alias for --kernel-mode.")
    parser.add_argument("--lite-dir", type=Path, metavar="DIR",
                        help="Calibrated Lite bundle (lite.pt and heads/), required with --kernel-mode lite")
    parser.add_argument("--prompt", default="pick up the black bowl and place it on the plate")
    parser.add_argument("--chunk-size", type=int, default=10, metavar="N", help="actions of a call")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--state-in-prompt", dest="no_state_prompt", action="store_false",
                        help="Normalize and tokenize the robot state on each call (default)")
    prompt.add_argument("--no-state-prompt", action="store_true",
                        help="Use a fixed text prompt without the robot state")
    parser.set_defaults(no_state_prompt=False)
    parser.add_argument("--every", type=float, default=0, metavar="MS",
                        help="Start a call every so many milliseconds and sleep in between; 0: one after the other")
    parser.add_argument("--use-fa4", action="store_true", help="Use Thor FA4 for fused or lite prefix attention")
    parser.add_argument("--stay-awake", action="store_true",
                        help="Keep the CPU core awake with --kernel-mode fused or lite")
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.warmup < 0:
        parser.error("iterations must be positive and warmup non-negative")
    if args.kernel_mode is not None and args.profile not in ("default", "nvfp4-full"):
        parser.error("--kernel-mode requires the default or nvfp4-full profile")
    if (args.kernel_mode == "lite") != (args.lite_dir is not None):
        parser.error("--kernel-mode lite and --lite-dir must be supplied together")
    if args.use_fa4 and args.kernel_mode not in ("fused", "lite"):
        parser.error("--use-fa4 requires --kernel-mode fused or lite")
    if args.stay_awake and args.kernel_mode not in ("fused", "lite"):
        parser.error("--stay-awake requires --kernel-mode fused or lite")
    return args


def frontend_options(args):
    options = {"num_views": 2}
    if args.chunk_size != 10:
        options["chunk_size"] = args.chunk_size
    if args.kernel_mode in ("fused", "lite"):
        if args.use_fa4:
            options["use_fa4"] = True
        if args.kernel_mode == "lite":
            options["pi05_lite"] = args.lite_dir
        return options
    if args.kernel_mode is not None:
        options["kernel_mode"] = args.kernel_mode
    elif args.profile in ("skinny", "nvfp4"):
        options["kernel_mode"] = "skinny"
    if args.profile in ("nvfp4", "nvfp4-full"):
        options["prefix_precision"] = "nvfp4"
    if args.profile == "nvfp4-full":
        options["decoder_precision"] = "nvfp4"
    return options


def _lite_report(directory, paths, samples):
    from flash_rt.models.pi05.adaptive import _LIBRARY, digest

    by_path = {}
    for code in sorted(set(paths)):
        ms = np.asarray(samples)[np.asarray(paths) == code]
        by_path[code] = {"count": len(ms), "p50_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95))}
    return {
        "denoise_schedule": "adaptive", "adaptive_window": 5,
        "mean_steps": float(np.mean([len(code) for code in paths])), "by_path": by_path,
        "lite_sha256": digest(directory / "lite.pt"),
        "readout_sha256": digest(directory / "heads" / "readout.npz"),
        "manifest_sha256": digest(directory / "heads" / "manifest.json"),
        "adaptive_sha256": digest(_LIBRARY),
    }


def main():
    args = parse_args()
    import torch
    from flash_rt import flash_rt_kernels
    if args.kernel_mode in ("fused", "lite"):
        from pi05_lite_fit.runtime import backend_info, frontend
        Frontend = frontend(args.use_fa4)
    else:
        from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx as Frontend

    with np.load(args.observations, allow_pickle=False) as data:
        observations = [{"image": data[f"img_{i}"].copy(),
                         "wrist_image": data[f"wrist_{i}"].copy(),
                         "state": data[f"state_{i}"].copy()}
                        for i in range(int(data["n"]))]
    if not observations:
        raise ValueError("observation fixture is empty")
    options = frontend_options(args)
    torch.manual_seed(args.seed)
    model = Frontend(args.checkpoint, **options)
    if args.kernel_mode in ("fused", "lite"):
        kernel_mode, prefix_precision, decoder_precision = args.kernel_mode, "nvfp4", "nvfp4"
    else:
        kernel_mode, prefix_precision, decoder_precision = \
            model._kernel_mode, model._prefix_precision, model._decoder_precision

    def set_observation_prompt(observation):
        if args.no_state_prompt:
            return
        state = np.asarray(observation["state"], dtype=np.float32)
        stats = model.norm_stats["state"]
        q01 = np.asarray(stats["q01"], dtype=np.float32)[:state.size]
        q99 = np.asarray(stats["q99"], dtype=np.float32)[:state.size]
        normalized = (state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        model.set_prompt(args.prompt, state=normalized)

    if args.no_state_prompt:
        model.set_prompt(args.prompt)
        model.calibrate(observations)
    else:
        # Pre-capture every fixture length before steady-state timing.
        for observation in observations:
            set_observation_prompt(observation)
            if not model.calibrated:
                model.calibrate(observations)
    if args.stay_awake:
        model.stay_awake()
    for i in range(args.warmup):
        observation = observations[i % len(observations)]
        set_observation_prompt(observation)
        model.infer(observation)
    torch.cuda.synchronize()

    # Seeding is outside timing. Default inference still generates its own
    # noise; no debug export or injected input changes the measured path.
    torch.manual_seed(args.seed + 1)
    samples, outputs, paths, began = [], [], [], time.perf_counter()
    for i in range(args.iterations):
        observation = observations[i % len(observations)]
        if args.every:
            time.sleep(max(0.0, began + i * args.every / 1000 - time.perf_counter()))
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        set_observation_prompt(observation)
        result = model.infer(observation)
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        outputs.append(result["actions"].copy())
        if kernel_mode == "lite":
            paths.append(result["path"])
    if args.stay_awake:
        model.sleep()
    actions = np.stack(outputs)
    if not np.isfinite(actions).all():
        raise RuntimeError("non-finite final actions")
    report = {
        "metric": "synchronized observation-to-final-action wall-clock E2E",
        "profile": "nvfp4-full" if kernel_mode in ("mega", "fused", "lite") else args.profile,
        "kernel_mode": kernel_mode, "torch": torch.__version__, "cuda": torch.version.cuda,
        "prefix_precision": prefix_precision, "decoder_precision": decoder_precision,
        "gpu": torch.cuda.get_device_name(), "views": 2, "batch": 1,
        "denoise_steps": None if kernel_mode == "lite" else model._num_steps, "chunk_size": model.chunk_size,
        "state_in_prompt": not args.no_state_prompt,
        "warmup": args.warmup, "iterations": args.iterations, "seed": args.seed,
        "every_ms": args.every, "stay_awake": args.stay_awake,
        "fixture_sha256": hashlib.sha256(Path(args.observations).read_bytes()).hexdigest(),
        "kernel_sha256": hashlib.sha256(Path(flash_rt_kernels.__file__).read_bytes()).hexdigest(),
        "p50_ms": float(np.percentile(samples, 50)), "p95_ms": float(np.percentile(samples, 95)),
        "mean_ms": float(np.mean(samples)), "min_ms": float(np.min(samples)),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "finite": True,
        "boundary": "CPU observation -> per-frame state normalization/tokenization/embedding (unless explicitly disabled) -> image normalization/H2D -> vision -> prefix -> all denoise steps -> action unnormalization/D2H; one-time capture/calibration excluded",
    }
    if kernel_mode in ("fused", "lite"):
        report.update(backend_info(model))
    if kernel_mode == "lite":
        report.update(_lite_report(args.lite_dir, paths, samples))
    if kernel_mode == "mega":
        # Check every warmed length after timing. A requested decoder can
        # fall back on a GPU that cannot keep the cooperative grid resident.
        captures = {}
        prefixes = {}
        for pipe in model._live_pipelines():
            mega = getattr(pipe, "_mega", None)
            if mega is None or pipe._graph is None:
                raise RuntimeError(f"No captured mega decoder for encoder length {pipe.encoder_seq_len}")
            if mega.check():
                raise RuntimeError("Mega decoder timed out during benchmark")
            captures[pipe.encoder_seq_len] = mega.info
            if pipe._mega_prefix is None:
                raise RuntimeError(f"No specialized prefix for encoder length {pipe.encoder_seq_len}")
            info = pipe._mega_prefix.info()
            kernels = {call["kernel"] for call in info["calls"]}
            for stage in ("siglip", "gemma"):
                if not any(name.startswith(f"pi05_mega_{stage}_") for name in kernels):
                    raise RuntimeError(f"Missing {stage} kernels for encoder length {pipe.encoder_seq_len}")
            prefixes[pipe.encoder_seq_len] = info
        if not captures:
            raise RuntimeError("No captured mega decoder")
        report["captured_decoders"] = captures
        report["prefix_dispatch"] = prefixes
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output.with_suffix(".npz"), actions=actions, e2e_ms=samples, **({"paths": paths} if paths else {}))
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
