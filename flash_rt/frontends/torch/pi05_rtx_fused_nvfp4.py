"""Pi0.5 RTX frontend on fused NVFP4 kernels: camera pictures to actions in one graph (SM120).

``Pi05TorchFrontendRtxFusedNvfp4`` (``use_fp4=True`` on ``rtx_sm120`` with
``FLASHRT_PI05_KERNEL_MODE=fused``) runs the whole policy on the kernels of
``flash_rt.models.pi05.pipeline_rtx_fused_nvfp4``. It has the calls of
``Pi05TorchFrontendRtx`` that a policy needs::

    rt = Pi05TorchFrontendRtxFusedNvfp4("/path/to/pi05_libero_pytorch")
    rt.set_prompt("pick up the red block")               # state=...: state in the prompt
    rt.calibrate([{"image": image, "wrist_image": wrist}])   # once, one real frame is enough
    actions = rt.infer({"image": image, "wrist_image": wrist})["actions"]    # (10, 7)

A call goes from host memory to host memory: the graph reads the pictures, the
token ids and the noise from page-locked memory and writes the actions there.

Calibration sets a power of two for every operand and holds for every prompt.
Each prompt length has a graph of its own. It takes some 20 ms to make, on
first use; :meth:`~Pi05TorchFrontendRtxFusedNvfp4.warm_state_prompt_buckets`
makes them beforehand.

One sample of two 224 x 224 uint8 pictures, a prompt of up to 200 tokens, 1 to
64 actions (``chunk_size``; ten have kernels of their own, and Lite has only
those). Fused uses a uniform grid. Lite chooses its denoising path on the GPU.
Batches, guidance, the stochastic sampler, traces and frames that reuse a
prefix are ``Pi05TorchFrontendRtx``'s.
Linux only.
"""

from __future__ import annotations

import logging
import os
import pathlib
import threading
import time
import weakref

import numpy as np
import torch

from flash_rt.core.utils.actions import LIBERO_ACTION_DIM, unnormalize_actions
from flash_rt.core.utils.pi05_prompt import PI05_STATE_PROMPT_MAX_LEN
from flash_rt.frontends.torch._pi05_fused_nvfp4_weights import Checkpoint, Weights, measure, prompt_tables
from flash_rt.frontends.torch.pi05_rtx import _prompt_token_ids
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05._lifecycle import serialized

logger = logging.getLogger(__name__)


def _pictures(observation: dict) -> list:
    """The two camera pictures of an observation, as contiguous arrays."""
    if "images" in observation:
        pictures = list(observation["images"])
    else:
        pictures = [observation["image"], observation["wrist_image"]]
    if len(pictures) != P.VIEWS:
        raise ValueError(f"expected {P.VIEWS} pictures, got {len(pictures)}")
    for i, picture in enumerate(pictures):
        if type(picture) is not np.ndarray:
            picture = np.asarray(picture)
        if picture.shape != (P.SIDE, P.SIDE, 3) or picture.dtype != np.uint8:
            raise ValueError(f"expected uint8 pictures of [{P.SIDE}, {P.SIDE}, 3], got {picture.dtype} "
                             f"{list(picture.shape)}")
        pictures[i] = picture if picture.flags.c_contiguous else np.ascontiguousarray(picture)
    return pictures


class _FusedFrontend:
    """Shared implementation. Offline fitting and reference tests need individual graph paths."""

    def __init__(self, checkpoint_dir, num_views: int = P.VIEWS, chunk_size: int = P.HORIZON, num_steps: int | None = None,
                 vision_pool_factor: int = 1, vision_num_layers: "int | None" = None, cache_frames: int = 1,
                 state_prompt_mode: str = "exact", weights=None, *, denoise_schedule: str = "uniform",
                 adaptive_readout=None, adaptive_window: int | None = None, lite_store=None):
        state_prompt_mode = os.environ.get("FLASHRT_PI05_STATE_PROMPT_MODE", state_prompt_mode)
        for name, value, only in (
                ("num_views", num_views, P.VIEWS),
                ("vision_pool_factor", vision_pool_factor, 1),
                ("vision_num_layers", P.V_LAYERS if vision_num_layers is None else vision_num_layers, P.V_LAYERS),
                ("cache_frames", cache_frames, 1), ("state_prompt_mode", state_prompt_mode, "exact")):
            if value != only:
                raise ValueError(f"the fused NVFP4 Pi0.5 pipeline is made for {name}={only!r}, got {value!r}")
        if chunk_size != P.HORIZON and (denoise_schedule == "adaptive" or lite_store is not None):
            raise ValueError(f"the adaptive schedule and Pi0.5 Lite are made for chunk_size={P.HORIZON}, got {chunk_size}")
        if not 1 <= chunk_size <= P.MAX_HORIZON:
            raise ValueError(f"the fused NVFP4 Pi0.5 pipeline is made for a chunk_size of 1 to {P.MAX_HORIZON}, got {chunk_size}")
        if adaptive_readout is not None and (weights is not None or denoise_schedule != "adaptive"):
            raise ValueError("adaptive_readout requires an on-disk checkpoint and the adaptive schedule")
        if adaptive_window is not None and denoise_schedule != "adaptive":
            raise ValueError("adaptive_window requires the adaptive schedule")
        self._lite_store = None
        if lite_store is not None and weights is not None:
            raise ValueError("lite_store requires an on-disk checkpoint")
        grid = P.denoise_grid(num_steps, denoise_schedule)
        self._pipeline, self._tables = self._backend(lite_store is not None)
        self._lifecycle_lock, self._reload_failed = threading.RLock(), False      # of `serialized`
        self.num_views, self.chunk_size, self._num_steps = P.VIEWS, int(chunk_size), len(grid)
        self.latency_records: list = []
        self.calibrated, self.current_prompt_len = False, 0
        other = () if self.chunk_size == P.HORIZON else (self.chunk_size,)
        self._kernels = self._pipeline.load_kernels(*other)
        self.device = torch.device("cuda", torch.cuda.current_device())

        from flash_rt.core.utils.norm_stats import load_norm_stats, pi05_candidates
        checkpoint_dir = pathlib.Path(checkpoint_dir)
        self.norm_stats = load_norm_stats(pi05_candidates(checkpoint_dir), checkpoint_dir=checkpoint_dir)
        self._adaptive = None
        self._state_prompt = False
        self._outputs = self.chunk_size * P.ACTION_VALUES
        sizes = dict(self._pipeline.BUFFERS) if self.chunk_size == P.HORIZON else P.buffers(self.chunk_size)
        if denoise_schedule == "adaptive":
            from flash_rt.models.pi05.adaptive import BUFFER_BYTES, TAG_VALUES, Adaptive
            self._adaptive = Adaptive(self.norm_stats, 5 if adaptive_window is None else adaptive_window)
            sizes["a_x"] = BUFFER_BYTES
            self._outputs += TAG_VALUES
        self._checkpoint_path = None if weights is not None else str(checkpoint_dir / "model.safetensors")
        if weights is None and not pathlib.Path(self._checkpoint_path).exists():
            raise FileNotFoundError(f"safetensors not found at {self._checkpoint_path}")

        import flash_rt.flash_rt_kernels as fvk
        # The weights are what they are, whatever the caller has PyTorch set to: inference mode, autocast.
        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", enabled=False):
            if adaptive_readout is not None:
                from flash_rt.models.pi05.adaptive import readout
                tokenizer_sha256 = None
                if lite_store is not None:
                    from flash_rt.frontends.torch._pi05_fused_lite_weights import lite_tokenizer

                    self._lite_tokenize, tokenizer_sha256 = lite_tokenizer()
                heads = readout(adaptive_readout, checkpoint_dir, lite_store=lite_store,
                                tokenizer_sha256=tokenizer_sha256)
                self._adaptive.heads = {
                    code: torch.from_numpy(head).to(self.device).contiguous() for code, head in heads.items()
                }
            self._checkpoint = Checkpoint(self._checkpoint_path if weights is None else weights, self.device)
            if lite_store is not None:
                from flash_rt.frontends.torch._pi05_fused_lite_weights import Store
                self._lite_store = Store(lite_store, self.device)
            self._weights = self._make_weights(grid)
            self._buffers = {name: torch.zeros(size, dtype=torch.uint8, device=self.device)
                             for name, size in sizes.items()}
        self._stream = torch.cuda.Stream(self.device)
        self._host = fvk.GraphHostCall([(size, False) for size in P.inputs(self.chunk_size)], self._outputs, bf16_outputs=False)
        # Its thread must not outlive the interpreter, whoever keeps this object: the process would end in a crash.
        self._sleep = weakref.finalize(self, self._host.sleep)
        self._arguments = None
        # The adaptive graph also depends on state presence, even at the same token count.
        self._prompt_pipeline_cache: dict = {}
        self._tokens = np.zeros(P.MAX_TOKENS, np.uint32)
        torch.cuda.synchronize()

    def _backend(self, compact):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
            raise RuntimeError("the fused NVFP4 Pi0.5 pipeline runs on SM120")
        if compact:
            from flash_rt.frontends.torch import _pi05_fused_lite_weights as aw
            from flash_rt.models.pi05 import pipeline_rtx_fused_lite as ap
            return ap, aw.prompt_tables
        return P, prompt_tables

    def _make_weights(self, grid):
        if self._lite_store is None:
            return Weights(self._checkpoint, grid)
        from flash_rt.frontends.torch import _pi05_fused_lite_weights as aw
        return aw.Weights(self._checkpoint, grid, self._lite_store)

    # ── Prompt ────────────────────────────────────────────────────────────

    @serialized
    def set_prompt(self, prompt_text: str, state=None) -> None:
        """The prompt of the calls from here on; ``state``: the normalized
        robot state, for policies that have it in the prompt."""
        tokenize = getattr(self, "_lite_tokenize", _prompt_token_ids)
        ids = tokenize(prompt_text, max_len=PI05_STATE_PROMPT_MAX_LEN, state=state)
        self._set_tokens(ids, state=state is not None)

    def _set_tokens(self, ids, *, state=False) -> None:
        ids = np.asarray(ids, np.int64)
        if not 1 <= ids.size <= P.MAX_TOKENS:
            raise ValueError(f"the fused NVFP4 Pi0.5 pipeline takes prompts of 1 to {P.MAX_TOKENS} tokens, got {ids.size}")
        if ids.min() < 0 or ids.max() >= self._weights.vocabulary:
            raise ValueError(f"token ids of 0 to {self._weights.vocabulary - 1} expected, got {ids.min()} to {ids.max()}")
        tokens = np.zeros(P.MAX_TOKENS, np.uint32)
        tokens[:ids.size] = ids
        if self.calibrated:
            self._graph(ids.size, state=state)  # Keep the previous prompt if graph creation fails.
        self._state_prompt = state
        self._tokens, self.current_prompt_len = tokens, ids.size

    @serialized
    def warm_state_prompt_buckets(self, prompt_text: str, states, sample_observation: "dict | None" = None) -> list:
        """Make the graphs for the prompt with every one of ``states``;
        returns the prompt lengths. ``sample_observation``: to calibrate with
        where that has not been done."""
        states = [states] if isinstance(states, np.ndarray) and states.ndim == 1 else list(states)
        if not states:
            raise ValueError("states must contain at least one representative state")
        lengths = set()
        for state in states:
            self.set_prompt(prompt_text, state=state)
            if not self.calibrated:
                self.calibrate(sample_observation)
            lengths.add(self.current_prompt_len)
        return sorted(lengths)

    # ── Calibration ───────────────────────────────────────────────────────

    @serialized
    def calibrate(self, observations, *, percentile: float = 100.0, max_samples: "int | None" = None,
                  verbose: bool = False) -> None:
        """Set the gains from one or more real observations, by running the
        vision tower and the language model on them in FP32, with the prompt in
        use. The gains hold for every prompt.

        They come from the largest value of all samples, so ``percentile`` is
        100.0. The 99.9 that ``VLAModel.calibrate()`` passes when it is given
        none is taken to mean the same; anything else is a ValueError."""
        if percentile not in (100.0, 99.9):
            raise ValueError("the fused NVFP4 Pi0.5 pipeline calibrates to the largest value of all samples: "
                             f"percentile must be 100.0 (or the default of VLAModel.calibrate(), 99.9), got {percentile}")
        if not self.current_prompt_len:
            raise RuntimeError("set_prompt must be called before calibrate")
        if self.calibrated:
            logger.warning("calibrate() called a second time; returning without re-running.")
            return
        if self._checkpoint is None:
            raise RuntimeError("the weights this frontend was made from are not kept; construct a new one to calibrate again")
        observations = [observations] if isinstance(observations, dict) else list(observations)[:max_samples]
        if not observations:
            raise ValueError("observations must contain at least 1 sample")
        ids = self._tokens[:self.current_prompt_len].astype(np.int64)
        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", enabled=False), \
                torch.cuda.device(self.device):
            frames = [(np.stack(_pictures(o)), ids) for o in observations]
            if self._lite_store is None:
                self.gains = measure(self._checkpoint, frames)
            else:
                from flash_rt.frontends.torch import _pi05_fused_lite_weights as aw
                self.gains = aw.measure(self._checkpoint, frames, self._lite_store)
            self._stream.synchronize()
            self._prompt_pipeline_cache.clear()              # they have the addresses of the constants before
            self._arguments = self._weights.arguments(self.gains)
        if self._checkpoint_path is None:                    # do not keep a model in memory alive
            self._checkpoint = None
        if verbose:
            logger.info("Pi0.5 gains: %s", self.gains)
        self._graph(self.current_prompt_len)
        self.calibrated = True

    def calibrate_with_real_data(self, sample_observations) -> None:
        """Alias of :meth:`calibrate`."""
        self.calibrate(sample_observations)

    # ── The graph ─────────────────────────────────────────────────────────

    def _graph(self, tokens: int, *, state=None):
        """The call for prompts of so many tokens, made on first use."""
        if state is None:
            state = self._state_prompt
        key = tokens if self._adaptive is None else (tokens, state)
        if key not in self._prompt_pipeline_cache:
            from flash_rt.runtime.kernel_graph import KernelGraph
            layout = self._pipeline.Layout(tokens, *(() if self.chunk_size == P.HORIZON else (self.chunk_size,)))
            host, graph = self._host, KernelGraph()
            with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(self.device):
                tables = self._tables(layout, self.device)
                self._pipeline.policy(
                    graph, self._kernels, {name: t.data_ptr() for name, t in self._buffers.items()}, self._arguments,
                    {name: t.data_ptr() for name, t in tables.items()}, layout,
                    adaptive=self._adaptive, state=state,
                    host={"inputs": host.input_address(0), "actions": host.output_address, "done": host.done_address})
                self._prompt_pipeline_cache[key] = graph.build(), tables
                torch.cuda.synchronize()
                self._prime()
        return self._prompt_pipeline_cache[key][0]

    def _prime(self) -> None:
        """One early-start launch on the graphs' stream. Replays behind it have
        been measured to run their early-start edges tens of microseconds
        faster (driver 580); ordinary launches on the stream undo that, so
        nothing else is launched there."""
        address = self._buffers["inputs"].data_ptr()
        self._kernels["copy"].launch(self._stream.cuda_stream, early_start=True, grid=(1, 1, 1), count=0, input=address,
                                     output=address)

    # ── Calls ─────────────────────────────────────────────────────────────

    @serialized
    def infer(self, observation: dict, debug: bool = False, *, noise=None, generator=None,
              return_noise: bool = False) -> dict:
        """The actions for one observation.

        Args:
            observation: ``image`` and ``wrist_image``, or a list ``images`` of
                the two: uint8 RGB [224, 224, 3] in host memory.
            noise: [chunk_size, 32] values the denoising starts from; None: standard
                normal, from ``generator`` or PyTorch's default CPU generator.
                What is on the device, or drawn there by a CUDA generator, is
                first read back.
            return_noise: the noise under ``"noise"``.

        Returns:
            Physical actions of shape [chunk_size, 7] in FP32. The adaptive
            schedule also returns the chosen path and number of evaluations.
        """
        if not self.calibrated:
            raise RuntimeError("Pi0.5 is not calibrated: call calibrate([observation]) after set_prompt(), or use "
                               "VLAModel.predict() for automatic calibration")
        start = time.perf_counter()
        noise = self._noise(noise, generator)
        output = np.empty(self._outputs, np.float32)
        self._host.call(self._graph(self.current_prompt_len).executable, self._stream.cuda_stream,
                        (*_pictures(observation), self._tokens, noise.view(np.uint8)), output)
        raw = output[:self.chunk_size * P.ACTION_VALUES].reshape(self.chunk_size, P.ACTION_VALUES)
        self.latency_records.append((time.perf_counter() - start) * 1000)
        if debug:
            logger.info("Raw actions[0,:5]: %s; latency %.2f ms", raw[0, :5], self.latency_records[-1])
        result = {"actions": unnormalize_actions(raw, self.norm_stats)[:, :LIBERO_ACTION_DIM]}
        if self._adaptive is not None:
            paths = self._adaptive.paths[self._state_prompt]
            branch = int(output[raw.size])
            if not 0 <= branch < len(paths):
                raise RuntimeError(f"invalid adaptive branch {branch}")
            result["path"] = paths[branch]
            result["steps"] = len(result["path"])
        if return_noise:
            result["noise"] = noise.copy()
        return result

    def _noise(self, noise, generator) -> np.ndarray:
        shape = (self.chunk_size, P.ACTION_VALUES)
        if noise is None:
            device = generator.device if generator is not None else "cpu"
            noise = torch.empty(shape, dtype=torch.float32, device=device).normal_(
                generator=generator)
        elif generator is not None:
            raise ValueError("pass either noise or generator, not both")
        if torch.is_tensor(noise):
            noise = noise.detach().float().cpu().numpy()
        noise = np.ascontiguousarray(noise, np.float32)
        if noise.shape != shape:
            raise ValueError(f"noise must have shape {shape}, got {noise.shape}")
        return noise

    def stay_awake(self) -> None:
        """For a control loop that sleeps between its calls: until
        :meth:`sleep`, a thread keeps the core busy that :meth:`infer` was
        last called on. Behind a pause everything the loop does, its own
        Python too, would otherwise start on a slow core. The thread has the
        lowest priority there is (``SCHED_IDLE``): it makes way for any other
        at once, but the core does not rest. A loop pinned to a core
        (``os.sched_setaffinity``) is never moved away from it."""
        self._host.stay_awake()

    def sleep(self) -> None:
        """End :meth:`stay_awake`."""
        self._host.sleep()

    def get_latency_stats(self) -> dict:
        """Of all :meth:`infer` calls, in milliseconds."""
        if not self.latency_records:
            return {}
        t = np.array(self.latency_records)
        return {"count": len(t), "mean_ms": float(t.mean()), "std_ms": float(t.std()), "min_ms": float(t.min()),
                "max_ms": float(t.max()), "p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
                "hz": float(1000 / t.mean())}

    def __del__(self):
        if hasattr(self, "_sleep"):
            self._sleep()
        stream = getattr(self, "_stream", None)
        if stream is not None:               # a call that failed may have left the graph running
            try:
                stream.synchronize()
            except Exception:                # the interpreter is shutting down, or the device failed
                pass


def _lite_options(pi05_lite, num_steps, weights):
    options = {}
    if pi05_lite is not None:
        if num_steps is not None:
            raise ValueError("Pi0.5 Lite uses adaptive denoising, omit num_steps")
        if weights is not None:
            raise ValueError("Pi0.5 Lite requires an on-disk checkpoint")
        root = pathlib.Path(pi05_lite)
        for path in (root / "lite.pt", root / "heads/manifest.json", root / "heads/readout.npz"):
            if not path.is_file():
                raise FileNotFoundError(f"missing Pi0.5 Lite artifact: {path}. See docs/pi05_lite.md")
        options = dict(lite_store=root / "lite.pt", denoise_schedule="adaptive",
                       adaptive_readout=root / "heads", adaptive_window=5)
    return options


class Pi05TorchFrontendRtxFusedNvfp4(_FusedFrontend):
    """Run Fused, or supply a calibrated Lite directory for adaptive inference.

    Args:
        checkpoint_dir: a directory with ``model.safetensors`` (openpi or
            LeRobot names) and the norm statistics.
        chunk_size: actions of a call, 1 to 64 as the checkpoint is trained
            (default 10). Only 10 for Lite.
        num_steps: uniform denoising steps for Fused (default 10). Omit for Lite.
        weights: a mapping of checkpoint tensors in place of the file for Fused.
        pi05_lite: directory with lite.pt and the matching heads/ directory.
            Lite selects the number of evaluations on the GPU and returns
            the same ten actions per call. See docs/pi05_lite.md.
    """

    def __init__(self, checkpoint_dir, num_views: int = P.VIEWS, chunk_size: int = P.HORIZON, num_steps: int | None = None,
                 vision_pool_factor: int = 1, vision_num_layers: "int | None" = None, cache_frames: int = 1,
                 state_prompt_mode: str = "exact", weights=None, *, pi05_lite=None):
        options = _lite_options(pi05_lite, num_steps, weights)
        super().__init__(checkpoint_dir, num_views=num_views, chunk_size=chunk_size, num_steps=num_steps,
                         vision_pool_factor=vision_pool_factor, vision_num_layers=vision_num_layers,
                         cache_frames=cache_frames, state_prompt_mode=state_prompt_mode, weights=weights, **options)


__all__ = ["Pi05TorchFrontendRtxFusedNvfp4"]
