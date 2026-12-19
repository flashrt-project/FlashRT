"""Prepare shared GR00T inputs, time one backend per process, and compare results."""
import argparse
import json
import os
import time
from pathlib import Path


BACKENDS = ("torch", "flashrt-fp8", "flashrt")
ACTION_SHAPE = (16, 7)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def prepare_checkpoint():
    models = Path("artifacts/models")
    source = models / "GR00T-N1.7-LIBERO/libero_10"
    overlay = models / "groot-libero-twocam"
    overlay.mkdir(exist_ok=True)
    for path in source.iterdir():
        if path.name not in {"config.json", "processor_config.json", ".cache"}:
            link = overlay / path.name
            if link.is_symlink() and link.resolve() == path.resolve():
                continue
            link.symlink_to(os.path.relpath(path, overlay))

    backbone = "/comparison/artifacts/models/nvidia/Cosmos-Reason2-2B"
    config = json.loads((source / "config.json").read_text())
    processor = json.loads((source / "processor_config.json").read_text())
    assert config["num_inference_timesteps"] == 4
    kwargs = processor["processor_kwargs"]
    video = kwargs["modality_configs"]["libero_sim"]["video"]
    assert video["modality_keys"] == ["image", "wrist_image"] and video["delta_indices"] == [0]
    config["model_name"] = kwargs["model_name"] = backbone
    for name, data in [("config.json", config), ("processor_config.json", processor)]:
        (overlay / name).write_text(json.dumps(data, indent=2))
    print("Cameras:", video["modality_keys"], "history indices:", video["delta_indices"])


def prepare(args):
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"

    import numpy as np
    import torch
    from gr00t.eval.sim.LIBERO.libero_env import LiberoEnv
    from libero.libero import benchmark
    from libero.libero.utils import get_libero_path
    from groot_compare.backends.flashrt import capture_calibration
    from groot_compare.closed_loop import case_seed, noise_record_id, task_camera_keys
    from groot_compare.common import shared_noise

    seed = 20261026
    task_camera_keys(args.checkpoint)
    torch.set_num_threads(2)
    suite = benchmark.get_benchmark_dict()["libero_10"](task_order_index=0)
    args.output.mkdir(parents=True)
    tasks = []
    for task_id in ([4] if args.smoke else [4, 6, 9]):
        task = suite.get_task(task_id)
        path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        states = torch.load(path, map_location="cpu", weights_only=False)
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = LiberoEnv(task_bddl_file=str(bddl), task_description=task.language)
        try:
            frames = []
            for state_id in [0, 1]:
                env._env.seed(case_seed(seed, "libero_10", task.name, state_id))
                env._env.reset()
                raw = env._env.set_init_state(np.asarray(states[state_id]).copy())
                for _ in range(5):
                    raw, _, _, _ = env._env.step(np.zeros(7))
                flat = env._process_observation(raw)
                frames.append({
                    "video": {key: np.array(flat["video." + key][None, None], copy=True)
                              for key in ("image", "wrist_image")},
                    "state": {key: np.asarray(flat["state." + key], dtype=np.float32)[None, None]
                              for key in ("x", "y", "z", "roll", "pitch", "yaw", "gripper")},
                    "language": {"annotation.human.action.task_description": [[task.language]]},
                })
        finally:
            env.close()
        capture = str(args.output / f"calibration-task{task_id}.pt")
        capture_calibration(args.checkpoint, frames[1], capture, cpu_threads=2)
        noise = shared_noise(noise_record_id("libero_10", task.name, 0, 0), seed)
        observation = frames[0]
        np.savez(args.output / f"task-{task_id}.npz", noise=noise,
                 **{f"{group}.{key}": value for group in ("video", "state")
                    for key, value in observation[group].items()})
        tasks.append({"id": task_id, "language": observation["language"]})
    write_json(args.output / "cases.json", {"seed": seed, "smoke": args.smoke, "tasks": tasks})



def load_observation(directory, task):
    import numpy as np

    with np.load(directory / f"task-{task['id']}.npz") as saved:
        observation = {"video": {}, "state": {}, "language": task["language"]}
        for name in saved.files:
            if name != "noise":
                group, key = name.split(".", 1)
                observation[group][key] = saved[name]
        return observation, saved["noise"]


def measure(args):
    import numpy as np
    import torch
    from groot_compare.metrics import action_array

    torch.set_num_threads(2)
    cases = json.loads((args.output / "cases.json").read_text())
    warmups, iterations = (2, 3) if cases["smoke"] else (20, 300)
    rows = {}
    runtime = {"torch": str(torch.__version__)}
    for task in cases["tasks"]:
        task_id = task["id"]
        observation, noise = load_observation(args.output, task)
        if args.backend in ("flashrt-fp8", "flashrt"):
            from groot_compare.backends.flashrt import FlashRTBackend

            capture = args.output / f"calibration-task{task_id}.pt"
            backend = FlashRTBackend(args.checkpoint, str(capture), cpu_threads=2,
                                     use_fp4=args.backend == "flashrt")
        else:
            from groot_compare.backends.jal import TorchBackend

            backend = TorchBackend(checkpoint=args.checkpoint, source_dir=args.source, cpu_threads=2)

        try:
            fingerprint = backend.input_fingerprints(observation)
            reference = action_array(backend.get_action(observation, noise))
            if reference.shape != ACTION_SHAPE:
                raise ValueError(f"Unexpected action shape: {reference.shape}")
            for _ in range(warmups):
                backend.get_action(observation, noise)
            samples = []
            for _ in range(iterations):
                backend.synchronize()
                start = time.perf_counter()
                actions = backend.get_action(observation, noise)
                backend.synchronize()
                samples.append((time.perf_counter() - start) * 1000)
                if action_array(actions).shape != ACTION_SHAPE:
                    raise ValueError("Unexpected action shape")
            rows[str(task_id)] = {"fingerprint": fingerprint, "samples_ms": samples,
                                  "actions": reference.tolist()}
            print(f"{args.backend} task {task_id}: {np.median(samples):.2f} ms", flush=True)
        finally:
            backend.close()
            del backend
            torch.cuda.empty_cache()
    write_json(args.output / f"{args.backend}.json", {"tasks": rows, "runtime": runtime,
                                                      "warmups": warmups})


def summarize(args):
    import numpy as np
    from groot_compare.metrics import error_metrics

    cases = json.loads((args.output / "cases.json").read_text())
    runs = {name: json.loads((args.output / f"{name}.json").read_text()) for name in BACKENDS}
    tasks = [str(task["id"]) for task in cases["tasks"]]
    expected_calls = 3 if cases["smoke"] else 300
    references = runs["torch"]["tasks"]
    samples, comparisons = {}, {}
    for name, run in runs.items():
        if set(run["tasks"]) != set(tasks):
            raise ValueError(f"Unexpected tasks for {name}")
        samples[name] = []
        for task in tasks:
            row = run["tasks"][task]
            if row["fingerprint"] != references[task]["fingerprint"]:
                raise ValueError(f"Preprocessed inputs differ for {name}, task {task}")
            timings = np.asarray(row["samples_ms"])
            if len(timings) != expected_calls or not np.isfinite(timings).all() or (timings <= 0).any():
                raise ValueError(f"Invalid latency samples for {name}, task {task}")
            samples[name].extend(row["samples_ms"])
            if name != "torch":
                comparisons[f"{name}/task{task}"] = error_metrics(row["actions"], references[task]["actions"])

    results = {name: {"calls": len(values), "median_ms": float(np.median(values)),
                      "p95_ms": float(np.percentile(values, 95))}
               for name, values in samples.items()}
    report = {"action_shape": [1, *ACTION_SHAPE], "matched_processed_inputs": True,
              "seed": cases["seed"], "tasks": [int(task) for task in tasks],
              "torch": runs["torch"]["runtime"]["torch"],
              "warmups": runs["torch"]["warmups"], "results": results,
              "action_agreement": comparisons, "samples_ms": samples}
    write_json(args.output / "latency.json", report)
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("checkpoint")
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--checkpoint", required=True)
    preparation.add_argument("--smoke", action="store_true")
    timing = commands.add_parser("measure")
    timing.add_argument("backend", choices=BACKENDS)
    timing.add_argument("--checkpoint", required=True)
    timing.add_argument("--source")
    summary = commands.add_parser("summarize")
    for command in (preparation, timing, summary):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "checkpoint":
        prepare_checkpoint()
    elif args.command == "prepare":
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        prepare(args)
    elif args.command == "measure":
        if args.backend == "torch" and not args.source:
            parser.error(f"measure {args.backend} requires --source")
        measure(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
