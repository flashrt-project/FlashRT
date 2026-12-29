"""Compare the opt-in Pi0.5 Thor schedule with a clean FlashRT build."""
import argparse
import json
from pathlib import Path
import time

import numpy as np


def inputs(path, views):
    with np.load(path, allow_pickle=False) as data:
        if int(data["n"]) != 8:
            raise ValueError("Provide eight observations")
        obs = [dict(image=data[f"img_{i}"], wrist_image=data[f"wrist_{i}"],
                    state=data[f"state_{i}"]) for i in range(8)]
        if views == 3:
            for i, item in enumerate(obs):
                item["wrist_image_right"] = data[f"wrist_right_{i}"]
    return obs


def evaluate(args, pause=time.sleep):
    import flash_rt
    import torch

    torch.manual_seed(1213)
    np.random.seed(1213)
    obs = inputs(args.fixture, args.views)
    options = dict(encoder_p1_combiner="epilogue_hw_nod", encoder_down_variant=8)
    if args.schedule:
        options = dict(encoder_p1_combiner="epilogue_hw_nod_2sm", encoder_down_variant=47)
    elif args.views == 3:
        options = {}
    model = flash_rt.load_model(
        args.checkpoint, config="pi05", hardware="thor", framework="torch",
        num_views=args.views, use_fa4=True, use_fp4=True, use_fp4_decoder=True,
        autotune=args.autotune, awq_alpha=args.alpha, action_horizon=args.horizon, **options)
    if args.views == 2:
        prompt = "pick up the black bowl and place it on the plate"
        policy = model
        seed = 20261007
    else:
        # Match the three-camera decoder benchmark's tokenized prompt.
        prompt = [2, 18075, 908, 573, 3118, 3963, 578, 2040, 665, 575, 573, 24655, 108]
        policy = model.pipeline
        seed = 20260725
    policy.set_prompt(prompt)
    policy.calibrate(obs, percentile=99.9, verbose=False)

    def run(i, observation):
        pause(args.interval)
        np.random.seed(seed + i)
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        action = policy.infer(observation)["actions"]
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
        return np.asarray(action).copy(), start, end

    for i in range(args.warmup):
        run(i % 8, obs[i % 8])
    if args.schedule and getattr(model.pipeline, "_thor_schedule", None) is None:
        raise RuntimeError("The requested schedule did not run")
    actions = np.stack([run(i, item)[0] for i, item in enumerate(obs)])
    if actions.shape != (8, args.horizon, 7) or not np.isfinite(actions).all():
        raise ValueError("Invalid actions")
    extra = {}
    if args.views == 3:
        # A sensitivity check, not an independent third-camera validation set.
        extra["shifted"] = np.stack([
            run(i, dict(obs[i], wrist_image_right=obs[(i+1) % 8]["wrist_image"]))[0]
            for i in range(2)])
    windows = []
    for i in range(args.iters):
        j = (3 * (i + 1)) % 8
        out, start, end = run(j, obs[j])
        if out.tobytes() != actions[j].tobytes():
            raise ValueError(f"Output changed on replay at frame {j}")
        windows.append((start, end))
    windows = np.asarray(windows, dtype=np.int64)
    ms = (windows[:, 1] - windows[:, 0]) / 1e6
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.output, actions=actions, windows=windows, samples_ms=ms, **extra)
    report = dict(views=args.views, horizon=args.horizon, autotune=args.autotune, schedule=args.schedule, alpha=args.alpha,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  iters=len(ms), p50=float(np.median(ms)), p95=float(np.percentile(ms, 95)))
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as ref:
            expected = ref["actions"]
            if expected.shape != actions.shape or not np.isfinite(expected).all():
                raise ValueError("Invalid reference")
            a = actions.reshape(8, -1).astype(np.float64)
            b = expected.reshape(8, -1).astype(np.float64)
            cosine = (a*b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            report.update(mean_cosine=float(cosine.mean()), worst_cosine=float(cosine.min()),
                          gripper_mismatch=int((np.sign(actions[..., 6]) != np.sign(expected[..., 6])).sum()),
                          exact=actions.tobytes() == expected.tobytes(), max_abs=float(np.max(abs(a-b))))
    print(json.dumps(report, allow_nan=False))
    if args.reference and (report["mean_cosine"] < .999 or report["worst_cosine"] < .995
                           or report["gripper_mismatch"]):
        raise RuntimeError("Numerical gate failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--views", type=int, required=True, choices=(2, 3))
    parser.add_argument("--autotune", type=int, choices=(0, 3), default=3)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--schedule", action="store_true")
    parser.add_argument("--horizon", type=int, choices=(10, 50), default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--interval", type=float, default=0.24)
    args = parser.parse_args()
    if args.warmup < 0 or args.iters < 1 or args.interval < 0:
        parser.error("Invalid timing parameters")
    evaluate(args)


if __name__ == "__main__":
    main()
