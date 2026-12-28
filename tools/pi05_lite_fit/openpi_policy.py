"""Official OpenPI PyTorch Pi0.5 FP32 inference for LIBERO replay and rollouts.

The single-request interface retains a prompt. A batch is independent of that
prompt and can contain any number of requests from different rollouts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from pi05_lite_fit import reference

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _images(obs):
    if "images" in obs:
        return obs["images"]
    return np.stack((obs["image"], obs["wrist_image"]))


class OpenPIPolicy:
    """Load one FP32 model. States passed to prompt methods are already normalized."""

    def __init__(self, checkpoint: Path, tokenizer: Path):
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
        self.sp = sentencepiece.SentencePieceProcessor(model_proto=Path(tokenizer).read_bytes())
        self.norm_stats = json.loads((Path(checkpoint) / reference.NORM_FILE).read_text())["norm_stats"]
        self.lo, self.hi = (np.asarray(self.norm_stats["actions"][k], np.float32)[:7] for k in ("q01", "q99"))
        self.tokens = None
        self.observation = Observation.from_dict
        config = Pi0Config(
            pi05=True, action_horizon=10, discrete_state_input=False, dtype="float32", pytorch_compile_mode=None
        )
        self.model = PI0Pytorch(config)
        torch.set_float32_matmul_precision("highest")  # PI0Pytorch changes this at construction
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        weights = str(Path(checkpoint) / "model.safetensors")
        with safetensors.safe_open(weights, framework="pt", device="cpu") as tensors:
            if any(tensors.get_slice(k).get_dtype() != "F32" for k in tensors.keys()):
                raise ValueError("OpenPI reference requires the FP32 checkpoint")
        safetensors.torch.load_model(self.model, weights, strict=True, device="cpu")
        self.model.eval().to("cuda")
        if any(p.dtype != torch.float32 for p in self.model.parameters()):
            raise ValueError("expected FP32 OpenPI parameters")

    def encode(self, text, state=None):
        clean = text.strip().replace("_", " ").replace("\n", " ")
        if state is None:
            return self.sp.encode(clean, add_bos=True) + self.sp.encode("\n")
        bins = np.digitize(np.pad(state, (0, 32 - len(state))), np.linspace(-1, 1, 257)[:-1]) - 1
        return self.sp.encode(f"Task: {clean}, State: {' '.join(map(str, bins))};\nAction: ", add_bos=True)

    def set_prompt(self, text, state=None):
        self.tokens = self.encode(text, state)

    @property
    def current_prompt_len(self):
        return len(self.tokens) if self.tokens is not None else 0

    def infer(self, obs, noise=None):
        """Return a physical [10, 7] action chunk, with optional FP32 [10, 32] noise."""
        if self.tokens is None:
            raise RuntimeError("call set_prompt before infer")
        draws = None if noise is None else noise[None]
        return {"actions": self.sample(_images(obs)[None], [self.tokens], draws)[0]}

    def infer_batch(self, observations, prompts, states=None, noise=None):
        """Accept camera pairs or observation dicts, preserving the input request order."""
        images = observations if isinstance(observations, np.ndarray) else np.stack([_images(o) for o in observations])
        if states is None:
            states = [None] * len(images)
        tokens = [self.encode(text, state) for text, state in zip(prompts, states, strict=True)]
        return self.sample(images, tokens, noise)

    def sample(self, images, tokens, noise=None):
        """One official sample_actions call. Omit noise for OpenPI's native draw."""
        import torch

        n = len(images)
        if not n or images.dtype != np.uint8 or images.shape != (n, 2, 224, 224, 3):
            raise ValueError("expected uint8 camera pairs [B, 2, 224, 224, 3]")
        if len(tokens) != n or any(not 1 <= len(row) <= 200 for row in tokens):
            raise ValueError("expected one prompt of 1 to 200 tokens per request")
        if noise is not None and (noise.shape != (n, 10, 32) or noise.dtype != np.float32 or not np.isfinite(noise).all()):
            raise ValueError("expected finite FP32 noise [B, 10, 32]")
        ids = np.zeros((n, 200), dtype=np.int64)
        for i, row in enumerate(tokens):
            ids[i, :len(row)] = row
        mask = np.arange(200)[None] < np.asarray([len(row) for row in tokens])[:, None]
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            x = torch.from_numpy(images).cuda()
            views = (x[:, 0], x[:, 1], torch.zeros_like(x[:, 0]))
            obs = self.observation({
                "image": dict(zip(CAMERAS, views, strict=True)),
                "image_mask": {k: torch.full((n,), i < 2, device="cuda") for i, k in enumerate(CAMERAS)},
                "state": torch.zeros((n, 32), dtype=torch.float32, device="cuda"),
                "tokenized_prompt": torch.from_numpy(ids).cuda(),
                "tokenized_prompt_mask": torch.from_numpy(mask).cuda(),
            })
            draws = None if noise is None else torch.from_numpy(noise).cuda()
            y = self.model.sample_actions(torch.device("cuda"), obs, noise=draws, num_steps=10)
            if y.shape != (n, 10, 32) or y.dtype != torch.float32:
                raise ValueError("unexpected OpenPI output")
            actions = (y[:, :, :7].cpu().numpy() + 1) * 0.5 * (self.hi - self.lo + 1e-6) + self.lo
        if not np.isfinite(actions).all():
            raise FloatingPointError("nonfinite OpenPI actions")
        return actions


def control(checkpoint, batch):
    """Serve the official FP32 policy on the same observations and noise as FlashRT."""
    import torch
    import transformers
    from openpi.models_pytorch import pi0_pytorch

    tokenizer = Path(os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"])
    model = OpenPIPolicy(checkpoint, tokenizer)
    info = dict(
        reference=reference.OPENPI,
        openpi_batch=batch,
        checkpoint=reference.digest(checkpoint / "model.safetensors"),
        normalization=reference.digest(checkpoint / reference.NORM_FILE),
        tokenizer=reference.digest(tokenizer),
        frontend=reference.digest(Path(pi0_pytorch.__file__)),
        adapter=reference.digest(Path(__file__)),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
    )

    def predict(requests):
        images, noise, raw, prompts = zip(*requests, strict=True)
        states = [None if x is None else reference.normalize(model.norm_stats, x) for x in raw]
        actions = model.infer_batch(np.stack(images), prompts, states, np.stack(noise))
        return [(a, "0123456789") for a in actions]

    return predict, info
