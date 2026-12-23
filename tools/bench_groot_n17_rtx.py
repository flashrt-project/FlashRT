"""Observation-to-action latency of GR00T N1.7 on NVFP4 on an RTX SM120 card: the fused pipeline and the NVFP4 frontend.

The frames file is a ``torch.save``d list of dicts as ``set_prompt(aux=...)`` takes them, with ``pixel_values``,
``state`` and ``noise`` too and, for the fused pipeline's picture entry, ``raw_images``: the two uint8 [256, 256, 3]
camera pictures. Frames of one prompt length are used (graphs are made per length; ``--tokens``, default the first
frame's).

Each frontend is measured alone in the process that asks for it; run the tool once per ``--pipeline``.

* ``pictures``: ``infer_pictures``, camera pictures, state and noise in host memory to actions in host memory.
* ``pixel values``: ``infer(aux=...)`` with everything already on the device, synchronized before and after.

A control loop sleeps between two calls, and the first microseconds behind a sleep are slow. ``--every 33`` starts a call
every 33 ms, sleeping in between; ``--stay-awake`` measures ``infer_pictures`` under ``stay_awake()``.
"""
import argparse
import json
import time


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--embodiment-tag", default="libero_sim")
    parser.add_argument("--pipeline", choices=("fused", "nvfp4"), default="fused",
                        help="fused: GrootN17TorchFrontendRtxFused; nvfp4: GrootN17TorchFrontendRtxFP4")
    parser.add_argument("--tokens", type=int, help="prompt length to use")
    parser.add_argument("--steps", type=int, default=4, help="denoising steps")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--every", type=float, default=0, metavar="MS",
                        help="start a call every so many milliseconds; 0: one after the other")
    parser.add_argument("--stay-awake", action="store_true",
                        help="the fused pipeline's pictures entry with a thread that does not sleep")
    parser.add_argument("--output", help="write the summary as JSON")
    args = parser.parse_args(argv)
    if args.stay_awake and args.pipeline != "fused":
        parser.error("--stay-awake is an option of the fused pipeline")
    if args.iterations < 1 or args.warmup < 0:
        parser.error("iterations must be positive and warmup non-negative")
    return args


def main():
    args = parse_args()
    import numpy as np
    import torch

    frames = torch.load(args.frames, weights_only=False)
    tokens = args.tokens or int(frames[0]["input_ids"].shape[-1])
    frames = [f for f in frames if int(f["input_ids"].shape[-1]) == tokens]
    if not frames:
        raise SystemExit(f"no frame has {tokens} prompt tokens")
    options = {"num_views": 2, "embodiment_tag": args.embodiment_tag}
    if args.pipeline == "fused":
        from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused
        frontend = GrootN17TorchFrontendRtxFused(args.checkpoint, **options)
        frontend.set_prompt(aux=frames[0], num_inference_timesteps=args.steps)
    else:
        from flash_rt.frontends.torch.groot_n17_rtx_fp4 import GrootN17TorchFrontendRtxFP4
        frontend = GrootN17TorchFrontendRtxFP4(args.checkpoint, image_embeds_from_pixels=True, **options)
        frontend.set_prompt(aux=frames[0])

    on_device = [{k: v.cuda() if k in ("state", "noise", "pixel_values", "input_ids") else v for k, v in f.items()}
                 for f in frames]
    on_host = [(f["raw_images"], f["state"].float().cpu().numpy(), f["noise"].float().cpu().numpy())
               for f in frames if "raw_images" in f]

    def from_pixel_values(i):
        frame = on_device[i % len(on_device)]
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        frontend.infer(frame["state"], aux=frame, initial_noise=frame["noise"], num_inference_timesteps=args.steps)
        torch.cuda.synchronize()
        return time.perf_counter_ns() - start

    def from_pictures(i):
        pictures, state, noise = on_host[i % len(on_host)]
        start = time.perf_counter_ns()
        frontend.infer_pictures(pictures, state, initial_noise=noise)
        return time.perf_counter_ns() - start

    def paced(call):
        """Samples in ms, behind the warm-up."""
        samples, start = [], time.perf_counter()
        for i in range(args.warmup + args.iterations):
            time.sleep(max(0.0, start + i * args.every / 1000 - time.perf_counter()))
            samples.append(call(i) / 1e6)
        return samples[args.warmup:]

    entries = {"pixel values": from_pixel_values}
    if args.pipeline == "fused" and on_host:
        entries = {"pictures": from_pictures, **({} if args.stay_awake else entries)}
    if args.stay_awake:
        if not on_host:
            raise SystemExit("--stay-awake needs frames with raw_images")
        frontend.stay_awake()
    summary = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "pipeline": args.pipeline,
               "prompt_tokens": tokens, "frames": len(frames), "steps": args.steps, "every_ms": args.every,
               "stay_awake": args.stay_awake, "ms": {}}
    with torch.no_grad():
        for name, call in entries.items():
            samples = paced(call)
            summary["ms"][name] = {f"p{q}": round(float(np.percentile(samples, q)), 3) for q in (50, 95)}
    summary["gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    print(json.dumps(summary, indent=1))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
