"""Run one LIBERO-10 seed with a policy in a separate Docker process."""
import argparse
import base64
import ctypes
import json
from pathlib import Path
import subprocess
import sys

import cv2
import mujoco
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.errors import RandomizationError


def episode(env, initial, prompt, salt, worker):
    for _ in range(100):
        try:
            env.reset()
            break
        except RandomizationError:
            continue
    else:
        raise RuntimeError("LIBERO object placement failed")
    env.set_init_state(initial)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    for decision in range(104):
        views = np.stack([cv2.resize(obs[key][::-1, ::-1], (224, 224), interpolation=cv2.INTER_LINEAR)
                          for key in ("agentview_image", "robot0_eye_in_hand_image")])
        seed = (salt * 100003 + decision) % (2**31 - 1)
        np.random.seed(seed)
        payload = base64.b64encode(views.tobytes()).decode()
        print(json.dumps([seed, prompt, payload]), file=worker.stdin, flush=True)
        for line in worker.stdout:
            if line.startswith("PI05_ACTION "):
                actions = json.loads(line.split(" ", 1)[1])
                break
            print(line, end="", file=sys.stderr)
        else:
            raise RuntimeError("Policy exited before returning actions")
        for action in actions[:5]:
            obs, _, done, _ = env.step(action)
            if done:
                return True
    return False


def evaluate(args, worker):
    # Bound the MuJoCo asset cache over a full round on shared-memory Jetson.
    lib = ctypes.CDLL(str(Path(mujoco.__file__).parent / "libmujoco.so.3.1.6"))
    lib.mj_globalCache.restype = ctypes.c_void_p
    lib.mj_setCacheSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.mj_setCacheSize(lib.mj_globalCache(), 0)
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    for task_id in range(1 if args.smoke else 10):
        task = suite.get_task(task_id)
        states = suite.get_task_init_states(task_id)
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        env.seed(args.seed)
        rows = []
        try:
            for trial in range(1 if args.smoke else 50):
                salt = (args.seed * 1000003 + task_id * 10000 + trial) & 0x7fffffff
                success = episode(env, states[trial], task.language, salt, worker)
                rows.append(dict(state_index=trial, success=success))
                print(args.backend, args.seed, task_id, trial, success, flush=True)
        finally:
            env.close()
        if args.smoke:
            return
        report = dict(seed=args.seed, task_id=task_id, backend=args.backend, completed=True,
                      episodes=rows, successes=sum(row["success"] for row in rows))
        directory = Path("rollouts") / f"seed-{args.seed}" / args.backend / f"task{task_id}"
        directory.mkdir(parents=True, exist_ok=True)
        pending = directory / "results.tmp"
        pending.write_text(json.dumps(report))
        pending.replace(directory / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["openpi", "flashrt"])
    parser.add_argument("seed", type=int, choices=range(21, 31))
    parser.add_argument("--smoke", action="store_true", help="Run one episode without saving scores")
    args = parser.parse_args()
    with subprocess.Popen(["bash", str(Path(__file__).with_name("policy.sh")), args.backend], text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        evaluate(args, worker)
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError("Policy container failed")
