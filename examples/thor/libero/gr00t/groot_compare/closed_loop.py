"""Pair two-camera LIBERO episodes using the official GR00T wrappers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .common import shared_noise
from .metrics import ACTION_KEYS, action_array

ISAAC_REVISION = "9c7e746b2cd37a810070a98ef41d290a07e806c2"
LIBERO_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
EXECUTION_HORIZON = 8
SETTLING_STEPS = 5


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluation_identity(checkpoint, capture, test_states):
    """Bind a run to file contents, including same-size weight replacements."""
    from .backends.flashrt import _checkpoint_identity

    identity = _checkpoint_identity(checkpoint)
    return {
        "checkpoint_identity": identity,
        "weight_sha256": {
            name: _file_sha256(Path(checkpoint) / name) for name in identity["weight_file_sizes"]
        },
        "calibration_sha256": _file_sha256(capture),
        "test_state_file_sha256": _file_sha256(test_states),
    }


def load_partial_report(out: Path, current: dict) -> dict:
    """Validate before updating history or writing to the existing output directory."""
    previous = json.loads((out / "results.json").read_text())
    if previous.get("completed") is not False:
        raise ValueError("Cannot resume a completed or invalid report")
    for key in (
        "backend", "task_id", "target", "seed", "cameras", "denoise_steps",
        "execute_actions", "settling_steps", "max_steps", "render_backend", "prompt",
        "checkpoint_identity", "weight_sha256", "calibration_sha256", "test_state_file_sha256",
    ):
        if key not in previous or previous[key] != current[key]:
            raise ValueError(f"Cannot resume: missing or mismatched {key}")
    indices = [e["state_index"] for e in previous["episodes"]]
    if len(indices) != len(set(indices)) or any(not 0 <= i < current["target"] for i in indices):
        raise ValueError("Cannot resume: duplicate or invalid state index")
    if any(not (out / f"actions-state{i}.npz").is_file() for i in indices):
        raise ValueError("Cannot resume: missing episode actions")
    return previous


def _observation_arrays(observation: dict) -> dict[str, np.ndarray]:
    if set(observation) != {"video", "state", "language"}:
        raise ValueError("Observation must contain video, state and language groups")
    arrays = {}
    for group, values in observation.items():
        if not isinstance(values, dict) or not values:
            raise ValueError(f"Empty or invalid observation group: {group}")
        for key, value in values.items():
            if not isinstance(key, str) or not key or "/" in key:
                raise ValueError(f"Invalid observation key: {key!r}")
            arr = np.asarray(value)
            if group == "language":
                if arr.dtype.kind not in "US" or arr.shape != (1, 1):
                    raise ValueError("Language must be a single batched string [[prompt]]")
                arr = arr.astype(np.str_)
            elif group == "video":
                if arr.ndim != 5 or arr.shape[:2] != (1, 1) or arr.shape[-1] != 3:
                    raise ValueError("LIBERO video must have shape [1,1,H,W,3]")
            elif arr.ndim != 3 or arr.shape[:2] != (1, 1):
                raise ValueError("LIBERO state must have shape [1,1,D]")
            if arr.dtype.hasobject:
                raise ValueError("Object arrays are forbidden")
            if group != "language" and not np.isfinite(arr).all():
                raise ValueError("Observation contains nonfinite values")
            arrays[f"{group}/{key}"] = arr
    return arrays


def _content_digest(observation: dict) -> str:
    """Hash pixels and state, ignoring prompts so relabeling cannot hide reuse."""
    digest = hashlib.sha256()
    for key, array in sorted(_observation_arrays(observation).items()):
        if key.startswith("language/"):
            continue
        digest.update(key.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _read_modality_configs(checkpoint_path: str | Path, embodiment: str) -> dict:
    path = Path(checkpoint_path)
    if path.is_dir():
        candidates = (path / "processor_config.json", path / "processor" / "processor_config.json")
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    config = json.loads(path.read_text())
    configs = config.get("processor_kwargs", config).get("modality_configs")
    if configs is None or embodiment not in configs:
        raise ValueError(f"No {embodiment} modality configuration in {path}")
    return configs[embodiment]


def task_camera_keys(checkpoint, allow_camera_ablation=False):
    """Task validation preserves the checkpoint's two-camera observation by default."""
    video = _read_modality_configs(checkpoint, "libero_sim")["video"]
    keys = tuple(video["modality_keys"])
    if keys not in (("image",), ("image", "wrist_image")) or video["delta_indices"] != [0]:
        raise ValueError("Expected LIBERO image or image/wrist_image cameras, frame [0]")
    if keys == ("image",) and not allow_camera_ablation:
        raise ValueError("Task validation requires image and wrist_image. Use the two-camera "
                         "checkpoint, or explicitly select --allow-camera-ablation for a "
                         "one-camera diagnostic.")
    return keys


def array_fingerprint(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.ascontiguousarray(value)
    if array.dtype.hasobject or not np.isfinite(array).all():
        raise ValueError("Initial simulator state must be a finite numeric array")
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def case_seed(seed, suite_name, task_name, state_index):
    key = f"{seed}:{suite_name}:{task_name}:initial-state-{state_index}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def noise_record_id(suite_name, task_name, state_index, decision_index):
    return f"closed-loop:{suite_name}:{task_name}:state-{state_index}:decision-{decision_index}"


def _batch_sim_observation(observation):
    """Add only the vector-env batch axis; physical transforms stay upstream."""
    result = {}
    for key, value in observation.items():
        if key.startswith("video."):
            array = np.asarray(value)
            if array.dtype != np.uint8 or array.ndim != 4:
                raise ValueError(f"Unexpected official video observation: {key}")
            result[key] = np.ascontiguousarray(array[None])
        elif key.startswith("state."):
            # SyncVectorEnv's float32 Box buffer performs this same dtype cast.
            array = np.asarray(value, dtype=np.float32)
            if array.ndim != 2:
                raise ValueError(f"Unexpected official state observation: {key}")
            result[key] = np.ascontiguousarray(array[None])
        elif isinstance(value, str):
            result[key] = [value]
        else:
            raise ValueError(f"Unsupported official simulation observation: {key}")
    return result


def _unbatch_sim_actions(actions):
    expected = {f"action.{key}" for key in ACTION_KEYS}
    if set(actions) != expected:
        raise ValueError("Simulator actions must have all seven official physical-action keys")
    result = {}
    for key, value in actions.items():
        array = np.asarray(value)
        if array.shape != (1, 16, 1) or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"Expected float32 actions [1,16,1]: {key}")
        result[key] = array[0]
    return result


def make_sim_policy(backend, suite_name, task_name, prompt, seed):
    """Adapt our backend to the official BasePolicy and sim wrapper interfaces."""
    from gr00t.policy.policy import BasePolicy
    from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper

    reference = getattr(backend, "policy", None) or getattr(backend, "_prep", None)
    if reference is None:
        raise TypeError("Backend does not expose its official processor modality configuration")

    class BackendPolicy(BasePolicy):
        check_observation = Gr00tPolicy.check_observation
        check_action = Gr00tPolicy.check_action

        def __init__(self):
            super().__init__(strict=True)
            self.modality_configs = reference.modality_configs
            self.state_index = None
            self.trace, self.chunks = [], []
            self.initial_processed_inputs = None

        def get_modality_config(self):
            return self.modality_configs

        def reset(self, options=None):
            if not options or "state_index" not in options:
                raise ValueError("Reset requires an explicit fixed initial-state index")
            self.state_index = int(options["state_index"])
            self.trace, self.chunks = [], []
            self.initial_processed_inputs = None
            return {}

        def _get_action(self, observation, options=None):
            if self.state_index is None:
                raise RuntimeError("Policy must be reset before each episode")
            actual_prompt = next(iter(observation["language"].values()))[0][0]
            if actual_prompt != prompt:
                raise ValueError("Simulator instruction differs from task calibration prompt")
            decision = len(self.trace)
            key = noise_record_id(suite_name, task_name, self.state_index, decision)
            noise = shared_noise(key, seed, shape=backend.noise_shape)
            if not self.trace:
                self.initial_processed_inputs = backend.input_fingerprints(observation)
            result = backend.get_action(observation, noise)
            backend.synchronize()
            self.chunks.append(action_array(result).copy())
            self.trace.append({"decision_index": decision, "noise_record_id": key,
                               "noise_sha256": hashlib.sha256(noise.tobytes()).hexdigest(),
                               "observation_sha256": _content_digest(observation)})
            return result, {}

    inner = BackendPolicy()
    return Gr00tSimPolicyWrapper(inner, strict=True), inner


def make_fixed_state_env(task, initial_state, contract, bddl_path, max_steps):
    """Install the fixed state before MultiStepWrapper fills observation history."""
    from gr00t.eval.sim.LIBERO.libero_env import LiberoEnv
    from gr00t.eval.sim.wrapper.multistep_wrapper import MultiStepWrapper

    state = np.asarray(initial_state).copy()

    class FixedStateLiberoEnv(LiberoEnv):
        def reset(self, seed=None, options=None):
            if seed is not None:
                self._env.seed(int(seed))
            self._env.reset()
            observation = self._env.set_init_state(state.copy())
            # Exact settling sequence from pinned LIBERO lifelong/metric.py.
            for _ in range(SETTLING_STEPS):
                observation, _, _, _ = self._env.step(np.zeros(7))
            self.settled_state_fingerprint = array_fingerprint(self._env.get_sim_state())
            return self._process_observation(observation), {"success": self._env.check_success()}

    base = FixedStateLiberoEnv(task_bddl_file=str(bddl_path), task_description=task.language)
    try:
        wrapped = MultiStepWrapper(base, contract=contract, max_episode_steps=max_steps,
                                   terminate_on_success=True)
    except Exception:
        base.close()
        raise
    return wrapped, base


def run_episode(env, policy, state_index, reset_seed, max_steps):
    observation, reset_info = env.reset(seed=reset_seed)
    if bool(np.any(reset_info.get("success", False))):
        raise RuntimeError("Task is already successful after initialization; refusing trivial episode")
    policy.reset({"state_index": state_index})
    steps, decisions, success = 0, 0, False
    macro_steps = []
    while steps < max_steps:
        actions, _ = policy.get_action(_batch_sim_observation(observation))
        observation, reward, terminated, truncated, info = env.step(_unbatch_sim_actions(actions))
        advanced = int(info.get("n_env_steps", 0))
        if not 1 <= advanced <= EXECUTION_HORIZON or steps + advanced > max_steps:
            raise RuntimeError("Official wrapper returned an invalid environment-step count")
        steps += advanced
        decisions += 1
        success = success or bool(np.any(info.get("success", False)))
        macro_steps.append({"decision_index": decisions - 1, "n_env_steps": advanced,
                            "success": success, "reward": float(reward)})
        if success or terminated or truncated:
            return {"success": success, "environment_steps": steps, "policy_calls": decisions,
                    "terminated": bool(terminated), "truncated": bool(truncated),
                    "reached_step_budget": steps == max_steps, "macro_steps": macro_steps}
    raise RuntimeError("Episode reached the budget without official wrapper termination")


def _verify_sources(source_dir, libero_dir):
    for directory, expected in ((source_dir, ISAAC_REVISION), (libero_dir, LIBERO_REVISION)):
        actual = subprocess.check_output(["git", "-c", f"safe.directory={directory}", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
        if actual != expected:
            raise ValueError(f"Source revision differs at {directory}: {actual} != {expected}")
    sys.path.insert(0, str(libero_dir))
    sys.path.insert(0, str(source_dir))
