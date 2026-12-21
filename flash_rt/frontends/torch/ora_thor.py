"""FlashRT -- Ora (9B hybrid VLA, Amazon FAR) torch frontend for Jetson AGX Thor (SM110).

``flash_rt.load_model(checkpoint, config="ora", framework="torch", hardware="thor", num_views=3,
draft_checkpoint=...)`` builds this frontend; ``VLAModel.predict(images, prompt, state)`` runs one control step with
the official streaming semantics:

* the observation turn (3 cameras + 20-d state; the task prompt on the episode's first turn) and the route token;
* a text route (the opening turn is always one): the reasoning turn (DFlash 2 speculative decoding when a drafter is
  given, else greedy), then the same frame again, as the official client resends it; at most ``max_text_turns``;
* the action route: 5 FSQ tokens (slot 0 the route, slots 1..4 sampled with the official top-k / adaptive
  temperature / repeat guard) decoded to a 5 x 20 action chunk; the turn is evicted from attention;
* ``<|robot_task_done|>``: no chunk (``infer`` reports ``route == "done"``, ``predict`` returns None).

The compute is the native program of :mod:`flash_rt.models.ora.pipeline_thor` (``OraThor``): FlashRT kernels
(hybrid library for sm_110a, FA4 attention backend, cuBLASLt block-scaled GEMMs), fixed buffers, CUDA graphs for the
vision tower, the action turn and the verification round. ``model`` exposes it for schedulers (Nexus) that drive
the stages themselves (``observe`` / ``act`` / ``think_spec`` / ``capsule`` / ``restore``).
"""
from __future__ import annotations

import numpy as np
import torch

CAMERA_KEYS = ("image", "wrist_image", "wrist_image_right")   # top, left wrist, right wrist


class OraTorchFrontendThor:
    def __init__(self, checkpoint, num_views: int = 3, draft_checkpoint=None, camera_shapes=((450, 600),) * 3,
                 max_seq: int = 16384, action_temperature: float = 0.05, action_top_k: int = 25,
                 max_text_tokens: int = 2048, max_text_turns: int = 4, capture: bool = True, device="cuda"):
        from flash_rt.models.ora.pipeline_thor import OraThor
        if num_views != 3:
            raise ValueError("Ora takes 3 cameras (top, left wrist, right wrist): num_views=3")
        if len(camera_shapes) != num_views:
            raise ValueError(f"camera_shapes: {num_views} (height, width) pairs expected")
        self.model = OraThor(checkpoint, draft_checkpoint, max_seq=max_seq, camera_shapes=camera_shapes,
                             action_temperature=action_temperature, action_top_k=action_top_k,
                             max_text_tokens=max_text_tokens, device=device)
        self.max_text_turns = max_text_turns
        self._prompt = None
        self._pending_prompt = None
        self.latencies = []
        if capture:
            self.model.capture_all()
            self.model.reset()

    # ------------------------------------------------------------------------------------------ VLAModel surface
    def set_prompt(self, prompt: str):
        """A new task instruction starts a new episode (the official runtime opens a session per task)."""
        self.model.reset()
        self._prompt = prompt
        self._pending_prompt = prompt

    def reset(self):
        """Restart the episode with the current prompt."""
        self.set_prompt(self._prompt)

    @staticmethod
    def _frames(obs) -> list:
        """obs["images"] (one frame per camera, in order) or the three camera keys, array-likes as contiguous arrays;
        the program checks them against its cameras (CameraPrep.check)."""
        if "images" in obs:
            ims = list(obs["images"])
        else:
            missing = [k for k in CAMERA_KEYS if k not in obs]
            if missing:
                raise ValueError(f"Ora frames: {', '.join(missing)} missing (or obs['images'], one frame per camera)")
            ims = [obs[k] for k in CAMERA_KEYS]
        return [im if torch.is_tensor(im) else np.ascontiguousarray(np.asarray(im)) for im in ims]

    @torch.no_grad()
    def infer(self, obs) -> dict:
        """One control step on obs {"images": [3 x HWC uint8], "state": 20 floats}: text turns as the model routes,
        then the action chunk (or task done). Returns {"actions": [5, 20] float32 | None, "route", "tokens", "text",
        "timing"}."""
        m, L = self.model, self.model.L
        if self._prompt is None:
            raise ValueError("set_prompt() first")
        frames = self._frames(obs)
        state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
        timing, texts = {}, []
        route = m.observe(frames, state, prompt=self._pending_prompt, timing=timing)
        self._pending_prompt = None
        turns = 0
        while not L.is_action(route) and route != L.done:
            if turns == self.max_text_turns:
                raise RuntimeError(f"no action after {turns} text turns")
            tm = {}
            r = m.think_spec(timing=tm) if m.drafter is not None else m.think(timing=tm)
            texts.append(L.tok.decode(r.tokens))
            timing.setdefault("text_ms", 0.0)
            timing["text_ms"] += tm.get("text_ms", 0.0)
            turns += 1
            if r.route == "done":
                route = L.done
                break
            route = m.observe(frames, state, timing=timing)   # the same frame again
        if route == L.done:
            return {"actions": None, "route": "done", "tokens": [], "text": texts, "timing": timing}
        r = m.act(timing=timing)
        self.latencies.append(sum(v for k, v in timing.items() if k.endswith("_ms")))
        return {"actions": np.asarray(r.actions, dtype=np.float32), "route": "action", "tokens": r.tokens,
                "text": texts, "timing": timing, "repeat_triggered": r.repeat_triggered}

    def get_latency_stats(self) -> dict:
        if not self.latencies:
            return {}
        a = np.asarray(self.latencies)
        return {"p50_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)), "n": int(a.size)}
