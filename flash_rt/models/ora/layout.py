"""Ora token layout: the observation turn, the state text, M-RoPE positions, action-token arithmetic.

An Ora robot turn (official streaming protocol, ``ora/inference/streaming/trt_backend.py``) is one user message
``"{cam}: " <image>`` per camera, then ``"State: b0 .. b19;"`` (and the task prompt on the episode's opening turn),
rendered by the checkpoint's chat template with a bare ``<|im_start|>assistant\\n`` generation prompt (no ``<think>``).
Each ``<|image_pad|>`` expands to one pad per merged vision token. The steady-state turn is 917 tokens.

Positions are M-RoPE (T, H, W): text rows carry the same value on all three axes; the pads of an image with merged
grid h x w starting at position S get (S, S + i, S + j) for pad i * w + j, and the cursor then jumps to S + max(h, w).
Positions are relative to the turn and the caller adds the preserved prefix end.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IM_START, IM_END, NEWLINE = "<|im_start|>", "<|im_end|>", "\n"


@dataclass(frozen=True)
class TurnTemplate:
    """Token ids and relative positions of one observation turn (the state digits are filled per step)."""
    ids: np.ndarray          # int64 [R]
    pos3: np.ndarray         # int64 [R, 3] relative M-RoPE positions
    span: int                # positions used by the turn (cursor after it)
    image_rows: list         # per camera: (first pad row, pad count)
    state_digit_rows: np.ndarray   # int64 [20, 3]: rows of the state digits (hundreds, tens, ones)


class OraLayout:
    """Token-level facts of an Ora policy checkpoint (tokenizer.json + configs)."""

    CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")

    def __init__(self, ckpt_dir, embodiment: str | None = None):
        from tokenizers import Tokenizer
        d = Path(ckpt_dir)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        cfg = json.loads((d / "config.json").read_text())
        act = json.loads((d / "action_config.json").read_text())
        tl = act["token_layout"]
        tid = self.tok.token_to_id
        self.im_start, self.im_end = tid(IM_START), tid(IM_END)
        self.think = tid("<think>")
        self.vision_start, self.vision_end = cfg["vision_start_token_id"], cfg["vision_end_token_id"]
        self.image_pad = cfg["image_token_id"]
        self.newline = self._one(NEWLINE)
        self.action0 = int(tl["action_token_offset"])
        self.n_action = int(tl["action_token_count"])
        self.done = tid("<|robot_task_done|>")
        self.text_vocab = int(tl["base_token_count"])       # text sampling masks ids >= this, except done
        self.vocab = cfg["text_config"]["vocab_size"]
        assert self.done == int(tl["control_token_offset"]) == self.action0 + self.n_action
        self.route_ids = np.array([self.think] + list(range(self.action0, self.action0 + self.n_action)) + [self.done],
                                  dtype=np.int64)
        self.horizon = int(act["action_horizon"])
        vc = cfg["vision_config"]
        self.merge = int(vc["spatial_merge_size"])
        self.patch = int(vc["patch_size"])
        self.tpatch = int(vc["temporal_patch_size"])
        self.digit0 = self._one("0")
        assert all(self._one(str(k)) == self.digit0 + k for k in range(10)), "digits must be consecutive single tokens"
        self.space, self.semicolon = self._one(" "), self._one(";")
        ns = json.loads((d / "norm_stats.json").read_text())
        emb = embodiment or next(iter(ns))
        self.state_q01 = np.asarray(ns[emb]["state"]["q01"], dtype=np.float32)
        self.state_q99 = np.asarray(ns[emb]["state"]["q99"], dtype=np.float32)
        self.action_q01 = np.asarray(ns[emb]["action"]["q01"], dtype=np.float32)
        self.action_q99 = np.asarray(ns[emb]["action"]["q99"], dtype=np.float32)
        self.embodiment = emb
        self._templates: dict = {}

    def _one(self, text: str) -> int:
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if len(ids) != 1:
            raise ValueError(f"{text!r} is not a single token: {ids}")
        return ids[0]

    # ------------------------------------------------------------------------------------------ state
    def state_bins(self, state: np.ndarray) -> np.ndarray:
        """float32 [20] measured state -> 256-way bins (quantile normalisation, numpy as the official tokenizer)."""
        x = np.asarray(state, dtype=np.float32)
        n = (x - self.state_q01) / (self.state_q99 - self.state_q01 + 1e-6) * 2.0 - 1.0
        bins = np.linspace(-1, 1, 257)[:-1]
        return np.clip(np.digitize(n, bins) - 1, 0, 255).astype(np.int64)

    def state_digit_ids(self, bins: np.ndarray) -> np.ndarray:
        """[20] bins -> [20, 3] digit token ids (zero padded to 3 digits)."""
        b = np.asarray(bins, dtype=np.int64)
        return self.digit0 + np.stack([b // 100, b // 10 % 10, b % 10], -1)

    # ------------------------------------------------------------------------------------------ turn
    def merged_grid(self, height: int, width: int) -> tuple:
        """Merged vision grid (h, w) of an image already resized to a multiple of patch * merge."""
        f = self.patch * self.merge
        if height % f or width % f:
            raise ValueError(f"image {height}x{width} is not a multiple of {f}")
        return height // f, width // f

    def turn(self, grids: tuple, prompt: str | None = None) -> TurnTemplate:
        """Template of an observation turn for merged grids ((h, w) per camera) and an optional prompt."""
        key = (tuple(grids), prompt)
        t = self._templates.get(key)
        if t is None:
            t = self._templates[key] = self._render(tuple(grids), prompt)
        return t

    def _render(self, grids: tuple, prompt: str | None) -> TurnTemplate:
        if len(grids) != len(self.CAMERAS):
            raise ValueError(f"expected {len(self.CAMERAS)} cameras, got {len(grids)}")
        # one string as the chat template renders it (content concatenated, trimmed), tokenized as a whole
        img = "<|vision_start|><|image_pad|><|vision_end|>"
        state = "State: " + " ".join(["000"] * 20) + ";"
        content = "".join(f"{c}: {img}" for c in self.CAMERAS) + state + (prompt or "")
        text = IM_START + "user\n" + content.strip() + IM_END + "\n" + IM_START + "assistant\n"
        ids = self.tok.encode(text, add_special_tokens=False).ids
        out, pos, image_rows = [], [], []
        cur = 0
        cam = 0
        for t in ids:
            if t == self.image_pad:
                h, w = grids[cam]
                image_rows.append((len(out), h * w))
                for i in range(h):
                    for j in range(w):
                        out.append(t)
                        pos.append((cur, cur + i, cur + j))
                cur += max(h, w)
                cam += 1
            else:
                out.append(t)
                pos.append((cur, cur, cur))
                cur += 1
        out = np.asarray(out, dtype=np.int64)
        # state digits: the 60 digit tokens after "State" ":" (each bin is " " d d d)
        s0 = int(np.flatnonzero(out == self._one("State"))[-1])
        rows = s0 + 2 + np.arange(20)[:, None] * 4 + 1 + np.arange(3)[None, :]
        if not (np.all(out[rows] == self.digit0) and np.all(out[s0 + 2 + np.arange(20) * 4] == self.space)
                and out[s0 + 1] == self._one(":") and out[s0 + 2 + 80] == self.semicolon):
            raise ValueError("unexpected tokenization of the state text")
        return TurnTemplate(ids=out, pos3=np.asarray(pos, dtype=np.int64), span=cur, image_rows=image_rows,
                            state_digit_rows=rows)

    def turn_ids(self, tpl: TurnTemplate, state: np.ndarray) -> np.ndarray:
        """Token ids of a turn with the measured state filled in."""
        ids = tpl.ids.copy()
        ids[tpl.state_digit_rows] = self.state_digit_ids(self.state_bins(state))
        return ids

    # ------------------------------------------------------------------------------------------ actions
    def is_action(self, t: int) -> bool:
        return self.action0 <= t < self.action0 + self.n_action

    def action_unnormalize(self, n: np.ndarray) -> np.ndarray:
        """Normalized [H, 20] chunk -> physical deltas (quantile_regularize: n * scale + offset, float32)."""
        offset = np.asarray([0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2, dtype=np.float32)
        grip = np.asarray(([0.0] * 9 + [1.0]) * 2, dtype=np.float32)
        scale = np.maximum(np.abs(self.action_q01 - offset), np.abs(self.action_q99 - offset))
        scale[np.flatnonzero(grip)] = 1.0
        return (np.asarray(n, dtype=np.float32) * scale + offset).astype(np.float32)
