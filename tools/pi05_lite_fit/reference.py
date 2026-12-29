"""Replay held-out Pi0.5 inputs in a separate OpenPI PyTorch environment.

Use OpenPI with its patched Transformers 4.53.2. This command needs the
converted FP32 checkpoint, local PaliGemma tokenizer and either the
collector NPZ or the eight-frame Thor example.
It does not load FlashRT, the Lite bundle or any historical predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__:
    from .collect import REPLAY_FIELDS, noise_draws, plan
    from .inputs import check_recording
else:
    from collect import REPLAY_FIELDS, noise_draws, plan

    from pi05_lite_fit.inputs import check_recording

OPENPI = "openpi.models_pytorch.pi0_pytorch.PI0Pytorch.sample_actions"
NORM_FILE = "assets/physical-intelligence/libero/norm_stats.json"
THOR_PROMPT = "pick up the black bowl and place it on the plate"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_recording(path):
    with np.load(path, allow_pickle=False) as archive:
        if not set(REPLAY_FIELDS).issubset(archive.files):
            raise ValueError("expected a held-out replay NPZ from collect.py")
        z = {k: archive[k] for k in REPLAY_FIELDS}
    n = len(z["images"])
    if not n or z["images"].shape != (n, 2, 224, 224, 3) or z["images"].dtype != np.uint8:
        raise ValueError("expected nonempty pairs of 224 x 224 RGB images")
    for field, shape in (("states", (n, 8)), ("rollout_noise", (n, 10, 32))):
        a = z[field]
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"invalid {field}")
    for field in ("cohort", "task", "episode", "query"):
        a = z[field]
        if a.shape != (n,) or a.dtype.kind not in "iu" or np.any(a < 0):
            raise ValueError(f"invalid {field}")
    if np.any(z["cohort"] > 5) or np.any(z["task"] > 9) or np.any(z["episode"] > 49):
        raise ValueError("invalid held-out cohort, task or episode")
    for field, kind in (("prompts", "U"), ("frame_sha", "U"), ("uniform", "b")):
        if z[field].shape != (n,) or z[field].dtype.kind != kind:
            raise ValueError(f"invalid {field}")
    if not all(x.strip() for x in z["prompts"]) or not z["uniform"].any():
        raise ValueError("empty prompt or no regular requests")
    for pair, expected in zip(z["images"], z["frame_sha"]):
        if hashlib.sha256(np.ascontiguousarray(pair)).hexdigest() != expected:
            raise ValueError("camera frame digest mismatch")
    return z


def selection(z):
    """Text only uses all rows. State uses regular offsets 0 and 4 *within each episode*."""
    state = []
    expected = {(c, t, e) for (_, t, e), c in plan("replay").items()}
    last, count = {}, {}
    for i, (c, task, episode, query, regular) in enumerate(
        zip(*(z[key] for key in ("cohort", "task", "episode", "query", "uniform")))
    ):
        key = (int(c), int(task), int(episode))
        if key not in expected:
            raise ValueError("initial state outside the held-out replay plan")
        if int(query) <= last.get(key, -1):
            raise ValueError("duplicate or unordered replay query")
        last[key] = int(query)
        if regular:
            j = count.get(key, 0)
            if j in (0, 4):
                state.append(i)
            if j >= 8:
                raise ValueError("more than eight regular rows for one initial state")
            count[key] = j + 1
    if not count or count.keys() != last.keys():
        raise ValueError("an episode has no regular observations")
    return np.arange(len(z["uniform"])), np.asarray(state, dtype=np.int64)


def normalize(stats, state):
    lo, hi = (np.asarray(stats["state"][k], dtype=np.float32)[:8] for k in ("q01", "q99"))
    return (state - lo) / (hi - lo + 1e-6) * 2 - 1


@dataclass
class Request:
    frame: int
    state: bool
    tokens: list
    noise: np.ndarray


def _identity(checkpoint, observations, rows):
    """Bind each reference to the ordered observations, prompt IDs and noise."""
    h = hashlib.sha256()
    for row in rows:
        if not 1 <= len(row.tokens) <= 200:
            raise ValueError(f"invalid token count at frame {row.frame}")
        fields = [row.frame, int(row.state), len(row.tokens), *row.tokens, len(row.noise)]
        h.update(np.asarray(fields, dtype="<i8").tobytes())
        h.update(row.noise.tobytes())
    return {
        "observations_sha256": digest(observations),
        "checkpoint_sha256": digest(checkpoint / "model.safetensors"),
        "norm_sha256": digest(checkpoint / NORM_FILE),
        "requests_sha256": h.hexdigest(),
    }


def prepare_thor_fixture(checkpoint, path, encode):
    """Match examples/thor/pi05.py, including noise rounding before denoising."""
    with np.load(path, allow_pickle=False) as f:
        if int(f["n"]) != 8:
            raise ValueError("expected the eight-frame Thor example")
        images = np.stack([[f[f"img_{i}"], f[f"wrist_{i}"]] for i in range(8)])
    if images.shape != (8, 2, 224, 224, 3) or images.dtype != np.uint8:
        raise ValueError("expected two uint8 RGB views per frame")
    stats = json.loads((checkpoint / NORM_FILE).read_text())["norm_stats"]
    tokens = encode(THOR_PROMPT, None)
    rows = []
    for i in range(8):
        noise = np.random.RandomState(20261007 + i).randn(1, 10, 32).astype(np.float16).astype(np.float32)
        rows.append(Request(i, False, tokens, noise))
    return {"images": images}, rows, stats, _identity(checkpoint, path, rows)


def prepare(checkpoint, observations, encode, limit):
    z = load_recording(observations)
    norm = checkpoint / NORM_FILE
    stats = json.loads(norm.read_text())["norm_stats"]
    rows = []
    for state, indices in enumerate(selection(z)):
        for index in indices[:limit]:
            i = int(index)
            s = normalize(stats, z["states"][i]) if state else None
            tokens = encode(str(z["prompts"][i]), s)
            rows.append(Request(i, bool(state), tokens, noise_draws(z, i)))
    identity = _identity(checkpoint, observations, rows)
    check_recording(
        observations,
        "replay",
        archive_hash=identity["observations_sha256"],
        checkpoint_hash=identity["checkpoint_sha256"],
        norm_hash=identity["norm_sha256"],
    )
    return z, rows, stats, identity


def openpi_reference(args):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import safetensors.torch
    import sentencepiece
    import torch
    import transformers
    from openpi.models.model import Observation
    from openpi.models.pi0_config import Pi0Config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    if transformers.__version__ != "4.53.2":
        raise RuntimeError("expected OpenPI with patched Transformers 4.53.2")
    sp = sentencepiece.SentencePieceProcessor(model_proto=args.tokenizer.read_bytes())

    def encode(prompt, state):
        clean = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is None:
            return sp.encode(clean, add_bos=True) + sp.encode("\n")
        bins = np.digitize(np.pad(state, (0, 32 - len(state))), np.linspace(-1, 1, 257)[:-1]) - 1
        return sp.encode(f"Task: {clean}, State: {' '.join(map(str, bins))};\nAction: ", add_bos=True)

    if args.thor_fixture is not None:
        z, rows, stats, identity = prepare_thor_fixture(args.checkpoint, args.thor_fixture, encode)
    else:
        z, rows, stats, identity = prepare(args.checkpoint, args.observations, encode, args.limit)
    meta = dict(
        **identity,
        reference=OPENPI,
        tokenizer_sha256=digest(args.tokenizer),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
    )
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".resume.npz")
    predictions = np.empty((sum(len(r.noise) for r in rows), 10, 7), dtype=np.float32)
    start, pos = 0, 0
    if partial.exists():
        with np.load(partial, allow_pickle=False) as old:
            start = int(old["completed"])
            pos = sum(len(r.noise) for r in rows[:start])
            if (
                json.loads(str(old["metadata"])) != meta
                or not 0 <= start <= len(rows)
                or old["actions"].shape != predictions[:pos].shape
                or not np.isfinite(old["actions"]).all()
            ):
                raise ValueError("incompatible partial OpenPI reference")
            predictions[:pos] = old["actions"]

    config = Pi0Config(
        pi05=True, action_horizon=10, discrete_state_input=False, dtype="float32", pytorch_compile_mode=None
    )
    model = PI0Pytorch(config)
    torch.set_float32_matmul_precision("highest")  # PI0Pytorch changes this at construction
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    weights = str(args.checkpoint / "model.safetensors")
    with safetensors.safe_open(weights, framework="pt", device="cpu") as tensors:
        names = tensors.keys()
        if any(tensors.get_slice(k).get_dtype() != "F32" for k in names):
            raise ValueError("OpenPI reference requires the FP32 checkpoint")
    safetensors.torch.load_model(model, weights, strict=True, device="cpu")
    model.eval().to("cuda")
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("expected FP32 OpenPI parameters")
    lo, hi = (np.asarray(stats["actions"][k], np.float32)[:7] for k in ("q01", "q99"))
    cameras = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        for done, row in enumerate(rows[start:], start + 1):
            ids = torch.zeros((1, 200), dtype=torch.long, device="cuda")
            ids[0, : len(row.tokens)] = torch.as_tensor(row.tokens, device="cuda")
            images = torch.from_numpy(z["images"][row.frame]).cuda()
            obs = Observation.from_dict(
                {
                    "image": dict(zip(cameras, (images[:1], images[1:], torch.zeros_like(images[:1])))),
                    "image_mask": {k: torch.tensor([i < 2], device="cuda") for i, k in enumerate(cameras)},
                    "state": torch.zeros((1, 32), device="cuda"),  # state, when present, is encoded in the prompt
                    "tokenized_prompt": ids,
                    "tokenized_prompt_mask": torch.arange(200, device="cuda")[None] < len(row.tokens),
                }
            )
            for noise in row.noise:
                y = model.sample_actions(
                    torch.device("cuda"), obs, noise=torch.from_numpy(noise[None]).cuda(), num_steps=10
                )
                if y.shape != (1, 10, 32) or y.dtype != torch.float32:
                    raise ValueError("unexpected OpenPI output")
                predictions[pos] = (y[0, :, :7].cpu().numpy() + 1) * 0.5 * (hi - lo + 1e-6) + lo
                pos += 1
            if done % 50 == 0 or done == len(rows):
                if not np.isfinite(predictions[:pos]).all():
                    raise FloatingPointError("nonfinite OpenPI target")
                temp = output.with_suffix(".tmp.npz")
                np.savez(temp, actions=predictions[:pos], metadata=json.dumps(meta), completed=done)
                temp.replace(partial)
                print("OpenPI", done, "of", len(rows), "observations", pos, "chunks", flush=True)
    partial.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--observations", type=Path, help="Replay NPZ from collect.py")
    source.add_argument("--thor-fixture", type=Path, help="Eight-frame NPZ for examples/thor/pi05.py")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="First N observations per prompt mode for a smoke test")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".npz":
        parser.error("choose an unused .npz output")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.thor_fixture is not None and args.limit is not None:
        parser.error("--limit applies only to replay observations")
    openpi_reference(args)
