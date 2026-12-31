"""Latency of the fused GR00T N1.7 and Pi0.5 pipelines on an RTX 4090: camera pictures in host memory to actions in
host memory.

    python tools/bench_fused_sm89.py pi05 --checkpoint <pi05_libero>
    python tools/bench_fused_sm89.py groot_n17 --checkpoint <libero_10> --frames <frames.pt>

* ``pi05``: ``infer`` with two pictures and the noise to actions in the robot's units. The pictures are random, as the
  time does not depend on them. ``--pipeline default`` measures the library's default tier the same way.
* ``groot_n17``: ``infer_pictures`` with two pictures, the normalized state and the noise to normalized actions, and
  ``infer(aux=...)`` with everything already on the device, synchronized before and after. The frames file is the one
  ``tools/bench_groot_n17_rtx.py`` takes; frames of one prompt length are used (``--tokens``, default the first
  frame's).

``--every`` leaves that many milliseconds of sleep before each call, as a control loop does: the device lowers its
clocks and the CPU goes to sleep in between, and both show in the numbers.
"""
import argparse
import json
import os
import time


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=("groot_n17", "pi05"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pipeline", choices=("fused", "default"), default="fused", help="default: Pi0.5 only")
    parser.add_argument("--prompt", default="pick up the black bowl and place it on the plate", help="Pi0.5's prompt")
    parser.add_argument("--frames", help="GR00T's observations")
    parser.add_argument("--tokens", type=int, help="GR00T's prompt length")
    parser.add_argument("--embodiment-tag", default="libero_sim")
    parser.add_argument("--every", type=float, nargs="+", default=[0, 33, 100], metavar="MS")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--output", help="write the summary as JSON")
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.warmup < 0 or min(args.every) < 0:
        parser.error("iterations must be positive, warmup and every non-negative")
    if args.model == "groot_n17" and (not args.frames or args.pipeline != "fused"):
        parser.error("groot_n17 needs --frames and has only the fused pipeline here")
    return args


def pi05(args):
    import numpy as np

    import flash_rt
    random = np.random.default_rng(0)
    pictures = [random.integers(0, 256, (224, 224, 3), dtype=np.uint8) for _ in range(2)]
    model = flash_rt.load_model(args.checkpoint, config="pi05", hardware="rtx_sm89", num_views=2, num_steps=10)
    model.predict(pictures, prompt=args.prompt)          # sets the prompt; the default tier also calibrates here
    policy = model.pipeline
    observation = {"images": pictures, "image": pictures[0], "wrist_image": pictures[1]}
    options = {"noise": random.standard_normal((10, 32), dtype=np.float32)} if args.pipeline == "fused" else {}
    return policy.current_prompt_len, {"pictures to actions": lambda i: policy.infer(observation, **options)}


def groot_n17(args):
    import torch

    import flash_rt
    frames = torch.load(args.frames, map_location="cpu", weights_only=False)
    tokens = args.tokens or int(frames[0]["input_ids"].shape[-1])
    frames = [frame for frame in frames if int(frame["input_ids"].shape[-1]) == tokens]
    if not frames:
        raise SystemExit(f"no frame has {tokens} prompt tokens")
    policy = flash_rt.load_model(args.checkpoint, config="groot_n17", hardware="rtx_sm89", num_views=2,
                                 embodiment_tag=args.embodiment_tag).pipeline
    policy.set_prompt(aux=frames[0])
    on_host = [(f["raw_images"], f["state"].float().numpy(), f["noise"].float().numpy()) for f in frames]
    on_device = [{k: v.cuda() if k in ("state", "noise", "pixel_values", "input_ids") else v for k, v in f.items()}
                 for f in frames]

    def from_pictures(i):
        pictures, state, noise = on_host[i % len(on_host)]
        policy.infer_pictures(pictures, state, initial_noise=noise)

    def on_the_device(i):
        frame = on_device[i % len(on_device)]
        policy.infer(frame["state"], aux=frame, initial_noise=frame["noise"])
        torch.cuda.synchronize()

    return tokens, {"pictures to actions": from_pictures, "infer(aux), on the device": on_the_device}


def main():
    args = parse_args()
    import numpy as np
    import torch

    variable = {"groot_n17": "FLASHRT_GROOT_N17_KERNEL_MODE", "pi05": "FLASHRT_PI05_KERNEL_MODE"}[args.model]
    os.environ.pop(variable, None)
    if args.pipeline == "fused":
        os.environ[variable] = "fused"
    summary = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "model": args.model,
               "pipeline": args.pipeline, "ms": {}}
    with torch.no_grad():
        summary["prompt_tokens"], entries = {"groot_n17": groot_n17, "pi05": pi05}[args.model](args)
        for name, call in entries.items():
            for i in range(args.warmup):
                call(i)
            for pause in args.every:
                samples = []
                for i in range(args.iterations):
                    time.sleep(pause / 1e3)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    call(i)
                    samples.append((time.perf_counter() - start) * 1e3)
                summary["ms"][f"{name}, " + (f"every {pause:g} ms" if pause else "back to back")] = {
                    f"p{q}": round(float(np.percentile(samples, q)), 3) for q in (50, 95)}
    summary["gpu_memory_gb"] = {"held": round(torch.cuda.memory_allocated() / 1e9, 2),
                                "peak, while loading": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    print(json.dumps(summary, indent=1))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
