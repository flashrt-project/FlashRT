"""LIBERO CPU rollouts with a single Pi0.5 policy in a separate process.

Run collect.py or closed_loop.py from the checkout root. A policy launcher
receives the complete Python command as argv and must use the same checkout
as its working directory. The two interpreters communicate over a private
Unix socket. Only NumPy arrays and JSON cross the process boundary.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import multiprocessing as mp
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from multiprocessing.connection import Client, Connection, wait
from pathlib import Path

import numpy as np

LIMITS = {"libero_10": 520, "spatial": 220, "object": 280, "goal": 300}
FULL = "0123456789"
SCRIPT = Path("tools/pi05_lite_fit/rollout.py")
IMAGE_BYTES = 2 * 224 * 224 * 3
NOISE_BYTES = 10 * 32 * 4
ACTION_BYTES = 10 * 7 * 4
MAX_PACKET = IMAGE_BYTES + NOISE_BYTES + 32 + 4096


def add_runtime_args(parser):
    parser.add_argument("--checkpoint", required=True, help="FP32 pi05_libero directory in the policy environment")
    parser.add_argument("--jobs", type=int, default=1, help="Number of CPU simulator processes")
    parser.add_argument(
        "--policy-launcher",
        default=os.getenv("PI05_LITE_LAUNCHER"),
        help="Executable wrapper for the Python policy command, e.g. a container launcher",
    )
    parser.add_argument("--use-fa4", action="store_true", help="Use FA4 for Thor prefix attention")
    parser.add_argument("--render-all", action="store_true", help="Also render intermediate physics steps")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def seeds(suite, task, episode):
    return list(LIMITS).index(
        suite
    ) * 100000 + task * 1000 + episode, 20261225 if suite == "libero_10" else 20261226


def draw(suite, task, episode, query):
    # Keep the LIBERO-10 and transfer streams independent of launch order or policy.
    if suite == "libero_10":
        key = [20261225, task, episode, query]
    else:
        key = [20261226, list(LIMITS).index(suite), task, episode, query, 0]
    return np.random.default_rng(key).standard_normal((10, 32), dtype=np.float32)


def _views(obs):
    from PIL import Image

    images = []
    for key in ("agentview_image", "robot0_eye_in_hand_image"):
        x = obs[key]
        if x.shape != (256, 256, 3) or x.dtype != np.uint8:
            raise ValueError(f"expected 256 x 256 RGB for {key}")
        x = Image.fromarray(np.ascontiguousarray(x[::-1, ::-1]))
        images.append(np.asarray(x.resize((224, 224), resample=Image.Resampling.BILINEAR)))
    return np.stack(images)


def _state(obs, capture):
    q = obs["robot0_eef_quat"].copy()
    if capture:
        # Preserve the recorded observation convention used by the offline teacher.
        q[3] = np.clip(q[3], -1.0, 1.0)
        den = np.sqrt(1.0 - q[3] * q[3])
        axis = np.zeros(3) if math.isclose(den, 0.0) else q[:3] * (2.0 * math.acos(q[3])) / den
    else:
        from robosuite.utils.transform_utils import quat2axisangle

        axis = quat2axisangle(q)
    raw = np.concatenate((obs["robot0_eef_pos"], axis, obs["robot0_gripper_qpos"])).astype("<f4")
    if raw.shape != (8,) or not np.isfinite(raw).all():
        raise ValueError("invalid LIBERO state")
    return raw


def _sim_config(folder):
    """Supply a private LIBERO config on fresh installs, avoiding its interactive prompt."""
    existing = Path(os.getenv("LIBERO_CONFIG_PATH", "~/.libero")).expanduser()
    if (existing / "config.yaml").is_file():
        return str(existing.resolve())
    spec = importlib.util.find_spec("libero.libero")
    if spec is None or not spec.origin:
        raise RuntimeError("install LIBERO and make libero.libero importable in the simulator environment")
    root = Path(spec.origin).resolve().parent
    paths = {
        "benchmark_root": root,
        "assets": root / "assets",
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "datasets": folder,
    }
    for path in paths.values():
        if not path.is_dir():
            raise FileNotFoundError(f"missing LIBERO asset directory {path}, check LIBERO_CONFIG_PATH")
    (folder / "config.yaml").write_bytes(encoded({k: str(v) for k, v in paths.items()}))
    return str(folder)


def simulator_digest(config):
    """Bind resumed episodes to the benchmark sources, assets, initial states and tasks."""
    import yaml

    paths = yaml.safe_load((Path(config) / "config.yaml").read_text())
    h = hashlib.sha256()
    for name in ("benchmark_root", "assets", "init_states", "bddl_files"):
        root = Path(paths[name])
        files = sorted(
            p
            for p in root.rglob("*.py" if name == "benchmark_root" else "*")
            if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")
        )
        if not files:
            raise ValueError(f"empty LIBERO directory: {root}")
        for path in files:
            h.update(encoded([name, str(path.relative_to(root)), path.stat().st_size]))
            h.update(path.read_bytes())
    return h.hexdigest()


def _init_sim(config):
    # Do not import MuJoCo in the parent or in the CUDA policy.
    global _registry, _suites, _env
    os.environ["LIBERO_CONFIG_PATH"] = config
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    os.environ.setdefault("LP_NUM_THREADS", "1")
    import torch
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _registry, _suites, _env = benchmark.get_benchmark_dict(), {}, OffScreenRenderEnv


def _step(env, action, render):
    if render:
        return env.step(action)
    # All physics steps run. Only observations discarded before a replan may
    # substitute blank images. Never put a blank image into a policy request.
    sim = env.sim
    original = vars(sim).get("render")

    def skip(width=None, height=None, **kw):
        if (
            kw.get("camera_name") not in ("agentview", "robot0_eye_in_hand")
            or (width, height) != (256, 256)
            or kw.get("depth")
            or kw.get("segmentation")
        ):
            raise ValueError("unexpected LIBERO renderer, use --render-all")
        return np.zeros((height, width, 3), dtype=np.uint8)

    sim.render = skip
    try:
        return env.step(action)
    finally:
        if original is None:
            del sim.render
        else:
            sim.render = original


def _request(images, noise, raw, prompt):
    msg = images.tobytes() + noise.astype("<f4", copy=False).tobytes()
    if raw is not None:
        msg += raw.tobytes()
    return msg + encoded([raw is not None, prompt]) + bytes([raw is not None])


def _decode(msg):
    if not msg or msg[-1] not in (0, 1):
        raise ValueError("invalid policy request")
    offset = IMAGE_BYTES + NOISE_BYTES
    state = bool(msg[-1])
    flag, prompt = json.loads(msg[offset + 32 * state : -1])
    if flag is not state or not isinstance(prompt, str) or not prompt:
        raise ValueError("missing prompt or state")
    images = np.frombuffer(msg, np.uint8, IMAGE_BYTES).copy().reshape(2, 224, 224, 3)
    noise = np.frombuffer(msg, "<f4", 320, IMAGE_BYTES).copy().reshape(10, 32)
    raw = np.frombuffer(msg, "<f4", 8, offset).copy() if state else None
    if not np.isfinite(noise).all() or (state and not np.isfinite(raw).all()):
        raise ValueError("nonfinite observation or noise")
    return images, noise, raw, prompt


def _episode(row, endpoint, mode, capture, render_all):
    suite, task, episode = row
    if suite not in _suites:
        _suites[suite] = _registry["libero_10" if suite == "libero_10" else "libero_" + suite]()
    bench = _suites[suite]
    seed, noise_seed = seeds(*row)
    np.random.seed(seed)
    random.seed(seed)
    prompt = str(bench.get_task(task).language)
    initial = bench.get_task_init_states(task)[episode]
    initial_sha = digest(np.ascontiguousarray(initial).tobytes())
    env = _env(bddl_file_name=str(bench.get_task_bddl_file_path(task)), camera_heights=256, camera_widths=256)
    done, steps = False, 0
    frames, states, noises, actions, paths, inputs, hashes = [], [], [], [], [], [], []
    try:
        env.seed(seed)
        env.reset()
        env.set_init_state(initial)
        for j in range(10):
            obs, _, done, _ = _step(env, [0.0] * 6 + [-1.0], render_all or j == 9)
            if done:
                raise RuntimeError(f"premature success while settling {row}")
        with Client(endpoint, family="AF_UNIX") as conn:
            for j in range(LIMITS[suite] // 5):
                images = _views(obs)
                noise = draw(*row, j)
                raw = _state(obs, capture) if capture or mode == "state" else None
                if capture:
                    frames.append(images)
                    states.append(raw)
                    noises.append(noise)
                msg = _request(images, noise, raw if mode == "state" else None, prompt)
                hashes.append(digest(images.tobytes()))
                inputs.append(digest(msg))
                conn.send_bytes(msg)
                if not conn.poll(600):
                    raise TimeoutError(f"no reply for {row}, query {j}")
                reply = conn.recv_bytes(1024)
                if reply[:32] != bytes.fromhex(inputs[-1]):
                    raise ValueError("mismatched policy response")
                y = np.frombuffer(reply, "<f4", 70, 32).copy().reshape(10, 7)
                paths.append(reply[32 + ACTION_BYTES :].decode())
                actions.append(y)
                for action in y[:5]:
                    steps += 1
                    obs, _, done, _ = _step(env, action.tolist(), render_all or steps % 5 == 0)
                    if done:
                        break
                if done:
                    break
    finally:
        env.close()
    y = np.stack(actions)
    result = {
        "suite": suite,
        "task": task,
        "episode": episode,
        "prompt": prompt,
        "seed": seed,
        "noise_seed": noise_seed,
        "initial_sha": initial_sha,
        "frame_sha": hashes,
        "input_sha": inputs,
        "action_sha": digest(y.tobytes()),
        "steps": steps,
        "success": bool(done),
        "paths": paths,
        "mode": mode,
    }
    if capture:
        result.update(images=np.stack(frames), states=np.stack(states), noise=np.stack(noises), actions=y)
    return result


def _load_policy(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import torch

    from flash_rt import flash_rt_kernels
    if __package__:
        from .runtime import backend_info, frontend
    else:
        from runtime import backend_info, frontend
    from flash_rt.models.pi05.adaptive import _LIBRARY
    from flash_rt.models.pi05.adaptive import digest as file_hash

    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(2026)
    ck = Path(args.checkpoint)
    if not os.getenv("FLASH_RT_PALIGEMMA_TOKENIZER"):
        raise ValueError("set FLASH_RT_PALIGEMMA_TOKENIZER in the policy environment")
    options = {"use_fa4": True} if args.use_fa4 else {}
    model = frontend(args.use_fa4)(ck, pi05_lite=args.lite_dir, **options)
    fixture = Path("examples/thor/assets/pi05_libero.npz")
    with np.load(fixture, allow_pickle=False) as f:
        frames = [{"image": f[f"img_{i}"], "wrist_image": f[f"wrist_{i}"]} for i in range(int(f["n"]))]
    model.set_prompt("pick up the black bowl and place it on the plate")
    model.calibrate(frames)
    lo, hi = [np.asarray(model.norm_stats["state"][k][:8], np.float32) for k in ("q01", "q99")]
    info = {
        "checkpoint": file_hash(ck / "model.safetensors"),
        "calibration": file_hash(fixture),
        "normalization": file_hash(ck / "assets/physical-intelligence/libero/norm_stats.json"),
        "tokenizer": file_hash(os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"]),
        "frontend": file_hash(sys.modules[type(model).__module__].__file__),
        "kernels": file_hash(flash_rt_kernels.__file__),
        "gains": digest(encoded(model.gains)),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        **backend_info(model),
    }
    if args.lite_dir:
        info.update(manifest=file_hash(args.lite_dir / "heads/manifest.json"), switch=file_hash(_LIBRARY))

    previous = None

    def predict(images, noise, raw, prompt):
        nonlocal previous
        state = None if raw is None else (raw - lo) / (hi - lo + 1.0e-6) * 2.0 - 1.0
        if state is not None or previous != prompt:
            model.set_prompt(prompt, state=state)
            previous = None if state is not None else prompt
        output = model.infer({"images": images}, noise=noise)
        y = output["actions"]
        path = output["path"] if args.lite_dir else FULL
        if y.shape != (10, 7) or y.dtype != np.float32 or not np.isfinite(y).all():
            raise ValueError("invalid policy output")
        return y, path

    return predict, info


def _reply(predict, pending, batched):
    """Preserve each request's input digest even when packing independent OpenPI calls."""
    items = [_decode(msg) for _, msg in pending]
    results = predict(items) if batched else [predict(*items[0])]
    for (conn, msg), (y, path) in zip(pending, results, strict=True):
        conn.send_bytes(hashlib.sha256(msg).digest() + y.astype("<f4", copy=False).tobytes() + path.encode())


def _serve(endpoint, predict, info):
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(endpoint))
        listener.listen(64)
        tmp = endpoint.with_suffix(".tmp")
        tmp.write_bytes(encoded(info))
        tmp.replace(endpoint.with_suffix(".json"))
        clients = set()
        batch = info.get("openpi_batch", 1)
        batched = "openpi_batch" in info
        try:
            while not endpoint.with_suffix(".stop").exists():
                pending = []
                for conn in wait([listener, *clients], timeout=1):
                    if conn is listener:
                        client, _ = listener.accept()
                        clients.add(Connection(client.detach()))
                        continue
                    try:
                        msg = conn.recv_bytes(MAX_PACKET)
                    except (EOFError, ConnectionResetError):
                        conn.close()
                        clients.remove(conn)
                        continue
                    pending.append((conn, msg))
                    if len(pending) == batch:
                        _reply(predict, pending, batched)
                        pending.clear()
                if pending:
                    _reply(predict, pending, batched)
        finally:
            for conn in clients:
                conn.close()


def policy_python(args):
    if args.policy_launcher:
        return [args.policy_launcher, "python"]
    return [os.environ.get("PI05_LITE_POLICY_PYTHON", sys.executable)]


@contextmanager
def _policy(args, lite_dir):
    if not SCRIPT.is_file():
        raise RuntimeError("run from the FlashRT checkout root shared with the policy")
    with tempfile.TemporaryDirectory(prefix=".lite-", dir=".") as tmp:
        # Keep paths short and relative, including when the policy runs inside a container.
        endpoint = Path(tmp).name + "/policy"
        cmd = policy_python(args)
        cmd += ["-u", str(SCRIPT), "--serve", "--socket", endpoint, "--checkpoint", str(args.checkpoint)]
        if lite_dir is not None:
            cmd += ["--lite-dir", str(lite_dir)]
        if getattr(args, "use_fa4", False):
            cmd.append("--use-fa4")
        if getattr(args, "openpi_batch", None):
            cmd += ["--openpi-batch", str(args.openpi_batch)]
        process = subprocess.Popen(cmd)
        try:
            ready = Path(endpoint + ".json")
            deadline = time.monotonic() + 900
            while not ready.exists():
                if process.poll() is not None:
                    raise RuntimeError(f"policy exited with status {process.returncode}")
                if time.monotonic() > deadline:
                    raise TimeoutError("policy did not initialize")
                time.sleep(0.2)
            yield endpoint, json.loads(ready.read_bytes())
        finally:
            Path(endpoint + ".stop").touch()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=30)
        if process.returncode:
            raise RuntimeError(f"policy exited with status {process.returncode}")


def run_episodes(args, starts, mode="plain", lite_dir=None, capture=False, *, on_ready=None):
    """Yield one result per start, in completion order. Captures include all replan frames."""
    if args.jobs < 1 or mode not in ("plain", "state"):
        raise ValueError("positive --jobs and plain/state mode required")
    starts = list(starts)
    if not starts and on_ready is None:
        return
    with _policy(args, lite_dir) as (endpoint, gpu_info):
        config = _sim_config(Path(endpoint).resolve().parent)
        versions = {
            "numpy": np.__version__,
            "renderer": os.getenv("MUJOCO_GL", "osmesa"),
            "libero_sha256": simulator_digest(config),
        }
        for package in ("mujoco", "robosuite", "Pillow", "torch", "libero"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        info = {
            "policy": gpu_info,
            "mode": mode,
            "capture": capture,
            "render_all": args.render_all,
            "script": digest(SCRIPT.read_bytes()),
            "simulator": versions,
        }
        signature = digest(encoded(info))
        if on_ready is not None:
            on_ready(dict(info, signature=signature))
        # Bound graphics contexts, worker memory and the number of captures in flight.
        width = args.jobs * (5 if capture else 20)
        for i in range(0, len(starts), width):
            wave = starts[i : i + width]
            with cf.ProcessPoolExecutor(
                max_workers=min(args.jobs, len(wave)),
                mp_context=mp.get_context("spawn"),
                initializer=_init_sim,
                initargs=(config,),
            ) as pool:
                futures = {pool.submit(_episode, row, endpoint, mode, capture, args.render_all) for row in wave}
                try:
                    while futures:
                        done, futures = cf.wait(futures, timeout=2, return_when=cf.FIRST_COMPLETED)
                        for job in done:
                            yield dict(job.result(), signature=signature)
                finally:
                    for pending in futures:
                        pending.cancel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-fa4", action="store_true")
    parser.add_argument("--serve", action="store_true", required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--lite-dir", type=Path)
    backend.add_argument("--openpi-batch", type=int, choices=range(1, 33), metavar="N")
    args = parser.parse_args()
    if args.socket.parent.stat().st_mode & 0o077 or args.socket.parent.stat().st_uid != os.getuid():
        parser.error("policy socket requires an owner-only directory")
    if args.openpi_batch:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pi05_lite_fit.openpi_policy import control

        _serve(args.socket, *control(Path(args.checkpoint), args.openpi_batch))
    else:
        _serve(args.socket, *_load_policy(args))
