"""Pi0.5 torch frontend on fused kernels: camera pictures to actions in one graph (SM89).

``Pi05TorchFrontendRtxFusedSm89`` (``config="pi05"`` on ``rtx_sm89`` with
``FLASHRT_PI05_KERNEL_MODE=fused``) runs the whole policy on the kernels of
:mod:`flash_rt.models.pi05.pipeline_rtx_fused_sm89`: vision tower and language
model on INT8, the action expert on INT4 weights. Everything is made from the
checkpoint's tensors in FP32 when the frontend is constructed; nothing is
calibrated.

:meth:`infer` takes two 224 x 224 uint8 pictures in host memory and returns the
actions in host memory; the graph reads and writes page-locked memory itself.
One sample, two views, prompts of 1 to 64 tokens, 10 actions; any number of
denoising steps, fixed by the constructor. A robot's state in the prompt, padded
to 32 values, takes more than 64 tokens and is refused. Every prompt length has its graph, made on first use. One call at a
time: calls share the buffers, so threads have to take turns. Linux only.
"""

from __future__ import annotations

import ctypes
import math
import pathlib
import time

import numpy as np
import torch

from flash_rt.core.utils.actions import LIBERO_ACTION_DIM, unnormalize_actions
from flash_rt.frontends.torch._fused_sm89_device import check_device
from flash_rt.models.pi05 import pipeline_rtx_fused_sm89 as P

_NOT_READY = 600                             # CUDA_ERROR_NOT_READY
_PALIGEMMA = "paligemma_with_expert.paligemma."
# The token embedding: checkpoints saved from a fine-tuned model may keep the
# output head's copy as it was before the training.
_EMBEDDINGS = (_PALIGEMMA + "model.language_model.embed_tokens.weight", _PALIGEMMA + "lm_head.weight")


def _line(size: int) -> int:
    return -(-size // 256) * 256


class _HostMemory:
    """Page-locked memory a call goes through: what comes in, what goes out."""

    def __init__(self):
        noise, done = _line(P.PICTURE_BYTES), _line(P.ACTION_BYTES)
        self._into = torch.zeros(noise + _line(P.ACTION_BYTES), dtype=torch.uint8).pin_memory()
        self._out = torch.zeros(done + 256, dtype=torch.uint8).pin_memory()
        self.pictures = self._into[:P.PICTURE_BYTES].numpy().reshape(P.VIEWS, P.SIDE, P.SIDE, 3)
        self.noise = self._into[noise:noise + P.ACTION_BYTES].view(torch.float32).view(P.HORIZON, P.ACTION_VALUES)
        self.actions = self._out[:P.ACTION_BYTES].view(torch.float32).view(P.HORIZON, P.ACTION_VALUES).numpy()
        self.done = self._out[done:].view(torch.int32).numpy()
        base, back = self._into.data_ptr(), self._out.data_ptr()
        self.pointers = {"pictures": base, "noise": base + noise, "actions": back, "done": back + done}


class Pi05TorchFrontendRtxFusedSm89:
    """See the module's text.

    Args:
        checkpoint_dir: directory with ``model.safetensors`` (openpi's layout or
            LeRobot's) and the normalization statistics.
        num_views: 2.
        chunk_size: 10 actions.
        num_steps: denoising steps.
        weights: a mapping of the checkpoint's tensor names to tensors, read
            instead of ``model.safetensors``.
        max_prompt_len: tokens a prompt may have, at most 64.
    """

    calibrated = True                        # nothing to calibrate

    def __init__(self, checkpoint_dir, num_views: int = P.VIEWS, chunk_size: int = P.HORIZON, *, num_steps: int = 10,
                 max_prompt_len: int = P.MAX_TEXT, weights=None):
        from flash_rt.core.utils.norm_stats import load_norm_stats, pi05_candidates
        P.check_shapes(views=int(num_views), horizon=int(chunk_size), text_tokens=int(max_prompt_len))
        if int(num_steps) < 1:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        check_device("Pi0.5", torch.cuda.current_device())
        self.checkpoint_dir = pathlib.Path(checkpoint_dir)
        self._checkpoint_path = str(checkpoint_dir)
        self.num_views, self.chunk_size, self.num_steps = P.VIEWS, P.HORIZON, int(num_steps)
        self.max_prompt_len = int(max_prompt_len)
        self.norm_stats = load_norm_stats(pi05_candidates(self.checkpoint_dir), checkpoint_dir=self.checkpoint_dir)
        self.latency_records: list[float] = []
        self.current_prompt_len = 0
        torch.cuda.init()
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.zeros(1, device=self.device)                       # the context the kernels are loaded into
        with torch.inference_mode(False), torch.no_grad():
            self._kernels = P.load_kernels()
            self._make_weights(self.checkpoint_dir / "model.safetensors" if weights is None else weights)
            from flash_rt.frontends.torch._pi05_fused_weights_sm89 import FusedBuffers
            self._buffers, self._host = FusedBuffers(self.device), _HostMemory()
        self._stream = torch.cuda.Stream(self.device)
        self._graphs: dict = {}

    def _make_weights(self, source) -> None:
        """Every weight the kernels read, once per frontend."""
        from flash_rt.executors.torch_weights import _autodetect_strip_prefix
        from flash_rt.frontends.torch import _pi05_fused_weights_sm89 as W
        if isinstance(source, pathlib.Path):
            from safetensors import safe_open
            file = safe_open(str(source), framework="pt", device=str(self.device))
            names, read = set(file.keys()), file.get_tensor
            read_on_host = safe_open(str(source), framework="pt", device="cpu").get_tensor
        else:
            names, read = set(source.keys()), source.__getitem__
            read_on_host = read
        prefix = _autodetect_strip_prefix(names)

        def get(name):
            return read(prefix + name).to(device=self.device, dtype=torch.float32)

        self._held = held = W.Held()
        # In host memory: a prompt takes a few rows of a table of gigabytes
        self._embedding = read_on_host(prefix + next((n for n in _EMBEDDINGS if prefix + n in names),
                                                     _EMBEDDINGS[-1])).cpu()
        self._weights = {
            "vision": W.vision_weights(get, held), "language": W.language_weights(get, held),
            "action": W.action_weights(get, held, steps=self.num_steps),
            "rope": held(W.rope_table(P.PATCHES + P.MAX_TEXT + 64, self.device))}
        torch.cuda.empty_cache()             # what the weights were made from

    # ── Prompt ────────────────────────────────────────────────────────────

    def set_prompt(self, prompt_text: str, state=None) -> None:
        """The prompt of the calls that follow. ``state``: the robot's, written
        into the text as for the other Pi0.5 frontends; a ValueError if that
        makes more than ``max_prompt_len`` tokens. The first prompt of a length
        makes its graph."""
        from flash_rt.frontends.torch.pi05_rtx import _prompt_token_ids
        # The tokenizer cuts a text at the length it is given: ask for one more
        # than fits, to refuse what is too long instead of answering a part.
        self.set_prompt_tokens(_prompt_token_ids(prompt_text, max_len=self.max_prompt_len + 1, state=state))

    def set_prompt_tokens(self, token_ids) -> None:
        """The same with the prompt's token ids."""
        ids = torch.as_tensor(token_ids, dtype=torch.int64).reshape(-1).cpu()
        count, vocabulary = ids.numel(), self._embedding.shape[0]
        if not 0 < count <= self.max_prompt_len:
            raise ValueError(f"the fused Pi0.5 pipeline takes prompts of 1 to {self.max_prompt_len} tokens; this one "
                             + (f"has {count}" if count <= self.max_prompt_len else "is longer"))
        if int(ids.min()) < 0 or int(ids.max()) >= vocabulary:
            raise ValueError(f"token ids must be within the vocabulary of {vocabulary}")
        with torch.inference_mode(False), torch.no_grad():
            self._stream.synchronize()
            self._graph(count)
            rows = self._buffers.of(count)["prefix_rows"][P.PATCHES:]
            self.current_prompt_len = 0      # until the rows are those of the new prompt
            rows[count:] = 0
            rows[:count] = (self._embedding[ids].float().to(self.device) * math.sqrt(P.L_WIDTH)).half()
            torch.cuda.current_stream(self.device).synchronize()
        self.current_prompt_len = count

    def _graph(self, text_tokens: int):
        if text_tokens not in self._graphs:
            from flash_rt.runtime.kernel_graph import KernelGraph
            graph = KernelGraph()
            P.policy(graph, self._kernels, self._buffers.of(text_tokens), self._weights, text_tokens=text_tokens,
                     steps=self.num_steps, host=self._host.pointers)
            self._graphs[text_tokens] = graph.build()
        return self._graphs[text_tokens]

    def warm_state_prompt_buckets(self, prompt_text: str, states, sample_observation=None) -> list:
        """Makes the graphs of the prompt lengths that these states lead to, so
        that no later call has to; returns the lengths."""
        states = [states] if isinstance(states, np.ndarray) and states.ndim == 1 else list(states)
        if not states:
            raise ValueError("states must contain at least one representative state")
        lengths = set()
        for state in states:
            self.set_prompt(prompt_text, state=state)
            lengths.add(self.current_prompt_len)
        return sorted(lengths)

    # ── Calls ─────────────────────────────────────────────────────────────

    @staticmethod
    def _pictures(observation: dict) -> list:
        pictures = observation.get("images")
        if pictures is None:
            pictures = [observation[name] for name in ("image", "wrist_image") if name in observation]
        P.check_shapes(views=len(pictures))
        pictures = [np.asarray(picture) for picture in pictures]
        for picture in pictures:
            if picture.shape != (P.SIDE, P.SIDE, 3) or picture.dtype != np.uint8:
                raise ValueError(f"expected uint8 pictures of [{P.SIDE}, {P.SIDE}, 3], got {picture.dtype} "
                                 f"{list(picture.shape)}")
        return pictures

    def infer(self, observation: dict, *, noise=None, generator=None, return_noise: bool = False) -> dict:
        """Camera pictures to actions, host memory to host memory.

        Args:
            observation: ``images``: two uint8 [224, 224, 3] RGB arrays; or
                ``image`` and ``wrist_image``.
            noise: [10, 32] values the denoising starts from (array or CPU
                tensor); None: standard normal, from ``generator`` (a CPU
                ``torch.Generator``) if there is one.
            return_noise: also return the noise that was used.

        Returns:
            ``{"actions": [10, 7]}`` in the robot's units.
        """
        if not self.current_prompt_len:
            raise RuntimeError("set_prompt must be called before infer")
        pictures = self._pictures(observation)
        start, host = time.perf_counter(), self._host
        for view, picture in enumerate(pictures):
            host.pictures[view] = picture
        if noise is None:
            host.noise.normal_(generator=generator)
        else:
            host.noise.copy_(torch.as_tensor(noise).reshape(P.HORIZON, P.ACTION_VALUES))
        host.done[0] = 0
        try:
            self._graph(self.current_prompt_len).launch(self._stream.cuda_stream)
            self._await_done()
        except BaseException:                # an interrupt too: the graph may still use the host memory
            self._stream.synchronize()
            raise
        actions = unnormalize_actions(host.actions, self.norm_stats)[:, :LIBERO_ACTION_DIM]
        self.latency_records.append((time.perf_counter() - start) * 1000)
        result = {"actions": actions}
        if return_noise:
            result["noise"] = host.noise.numpy().copy()
        return result

    def _await_done(self) -> None:
        """Until the graph has set its word in host memory; looks at the
        stream now and then, so that a failed launch raises."""
        from flash_rt.runtime.kernel_launch import check, driver
        done, stream = self._host.done, ctypes.c_void_p(self._stream.cuda_stream)
        while True:
            for _ in range(20000):
                if done[0]:
                    return
            status = driver().cuStreamQuery(stream)
            if status != _NOT_READY:
                check(status, "the fused Pi0.5 graph")
                if done[0]:
                    return
                raise RuntimeError("the fused Pi0.5 graph ended without actions")

    def calibrate(self, *args, **kwargs):
        raise NotImplementedError("the fused Pi0.5 pipeline measures its scales as it runs; there is nothing to "
                                  "calibrate")

    def get_latency_stats(self) -> dict:
        if not self.latency_records:
            return {}
        lat = np.array(self.latency_records)
        return {"count": len(lat), "mean_ms": float(np.mean(lat)), "std_ms": float(np.std(lat)),
                "min_ms": float(np.min(lat)), "max_ms": float(np.max(lat)), "p50_ms": float(np.percentile(lat, 50)),
                "p95_ms": float(np.percentile(lat, 95)), "hz": float(1000 / np.mean(lat))}

    def __del__(self):
        stream = getattr(self, "_stream", None)
        if stream is not None:               # an interrupted call may still be using the buffers
            try:
                stream.synchronize()
            except Exception:                # the interpreter is shutting down, or the device failed
                pass


__all__ = ["Pi05TorchFrontendRtxFusedSm89"]
