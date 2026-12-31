"""The pi0.5 RTX frontend as a host drives it: the native frontend's class with what a host adds on top.

A host tokenises its own prompts (token ids), prepares its own views (``image_tensors``), keeps its own norm stats
and takes the actions normalised on the device; it holds the calibration as a value (saved, loaded, the same in
every process) and runs a batch of observations in one pass. :func:`host_frontend_class` mixes this into the native
class a hardware resolves to (the shared RTX frontend, the fused SM80/SM90 bindings); the native frontends do not
know about it. It reads the native frontend's internals, so a change there is followed here (the host's tests and its
bit-for-bit checks against the native frontend say where).
"""

from __future__ import annotations

import ctypes
import functools

import numpy as np
import torch
import torch.nn.functional as F

from flash_rt.frontends.torch.pi05_rtx import (  # noqa: F401  (the names the moved methods use)
    IMG_HW,
    PI05_STATE_PROMPT_MAX_LEN,
    Pi05CFGBatchedPipeline,
    Pi05Pipeline,
    Pi05TorchFrontendRtx,
    _precompute_decoder_styles,
    bf16,
)
from flash_rt.hosts.lerobot import _rtc
from flash_rt.models.pi05._lifecycle import serialized
from flash_rt.models.pi05.pipeline_rtx import ACTION_DIM, DEC_D, DEC_L


def check_token_ids(ids, table) -> None:
    """Refuse prompt ids outside the embedding table while they are host integers: the device looks rows up by
    address, so an id outside the table would read whatever lies there (another tokenizer's ids, a checkpoint of
    another vocabulary)."""
    vocab = int(table.shape[0])
    low, high = min(ids), max(ids)
    if low < 0 or high >= vocab:
        raise ValueError(f"prompt token ids must be in [0, {vocab}), the embedding table's rows; got {low} to {high}")


def check_views(views: int) -> None:
    if views < 1:
        raise ValueError(f"{views} camera views; the pipeline takes one or more")


def check_identity(theirs: dict, mine: dict, *, any_views: bool) -> None:
    """A calibration is of one model, tier and set of shapes. ``any_views``: a frontend that has measured nothing yet
    takes the calibration's camera count for its own."""
    for key in [*mine, *sorted(set(theirs) - set(mine))]:
        value = mine.get(key)
        if theirs.get(key) != value and not (any_views and key == "num_views" and theirs.get(key)):
            raise ValueError(f"calibration was measured with {key}={theirs.get(key)!r}; "
                             f"this frontend has {key}={value!r}")


class HostPi05Mixin:
    """What a host adds to a pi0.5 RTX frontend; mixed in front of the native class."""

    def __init__(self, *args, norm_stats="auto", **kwargs):
        # ``norm_stats``: "auto" finds them beside ``checkpoint_dir`` (the
        # native way), a dict uses it, None runs without them (only
        # :meth:`infer_normalized` is available then).
        if not ((isinstance(norm_stats, str) and norm_stats == "auto")
                or norm_stats is None or isinstance(norm_stats, dict)):
            raise ValueError(f"norm_stats must be 'auto', a dict or None, got {norm_stats!r}")
        self._host_norm_stats = norm_stats
        super().__init__(*args, **kwargs)

    def _load_norm_stats(self, checkpoint_dir) -> None:
        held = self._host_norm_stats
        if isinstance(held, str):
            if checkpoint_dir is None:
                raise ValueError("norm_stats='auto' looks beside checkpoint_dir; pass the "
                                 "stats or norm_stats=None with in-memory weights")
            super()._load_norm_stats(checkpoint_dir)
            return
        self.norm_stats = held

    def infer(self, observation, *args, **kwargs):
        if self.pipeline is not None and self.norm_stats is None:
            raise RuntimeError(
                "infer returns robot actions and needs norm stats; this frontend "
                "was built with norm_stats=None, use infer_normalized")
        return super().infer(observation, *args, **kwargs)

    def reload_weights(self, source) -> float:
        """The native reload, then what the host set up on top: the prompt from
        token ids and the batched pass's derived tensors."""
        call = getattr(self, "_last_prompt_call", None)
        tokens = call is not None and call[0] == "tokens"
        if tokens:
            self._last_prompt_call = None       # the native reload replays text prompts only
        try:
            seconds = super().reload_weights(source)
        finally:
            if tokens:
                self._last_prompt_call = call
        if getattr(self, "_fp8_batch", None) is not None:
            self._fp8_batch.refresh_derived()
        for pipe in self._live_pipelines():
            if getattr(pipe, "_host_guided", None) is not None:
                pipe._host_guided.forget_styles()
        if tokens:
            self.set_prompt_tokens(call[1], per_frame=call[2])
        torch.cuda.synchronize()
        return seconds

    # ── views a host prepared (observation["image_tensors"]) ──

    def _stack_images(self, observation: dict) -> torch.Tensor:
        pre = self._host_image_tensors(observation)
        if pre is not None:
            return pre.clone()
        return super()._stack_images(observation)

    def _fill_img_buf(self, observation: dict):
        """Views a host prepared are copied as they are on the current stream
        (returns True: the replay is ordered after them); other inputs go the
        native way."""
        pre = self._host_image_tensors(observation)
        if pre is None:
            return super()._fill_img_buf(observation)
        if getattr(self, "_isomorphic", False):
            raise ValueError(
                "arithmetic='train_isomorphic' stages uint8 frames through the trainer's pixel "
                "map; got views a host prepared (image_tensors)")
        self._img_buf.copy_(pre)
        return True

    def _order_before_replay(self, stream: torch.cuda.Stream) -> None:
        if getattr(self, "_uint8_staging", None) is not None:
            super()._order_before_replay(stream)
            return
        # no uint8 frame staged yet (views a host prepared): the same order on an event of our own
        replay = getattr(self.pipeline, "_graph_stream", None)
        if getattr(self.pipeline, "_graph", None) is None or replay is None:
            return
        handle = getattr(replay, "value", replay) or 0
        if handle == stream.cuda_stream:
            return
        ready = getattr(self, "_views_ready", None)
        if ready is None:
            ready = self._views_ready = torch.cuda.Event()
        ready.record(stream)
        torch.cuda.ExternalStream(handle).wait_event(ready)

    CALIBRATION_FORMAT = 1
    BATCH_ROWS_MAX = 16

    @serialized
    def set_num_views(self, views: int) -> None:
        """Take ``views`` cameras from the next prompt on. A pipeline is built for one count: those there are go, and
        the calibration measured on them."""
        check_views(views)
        if views == self.num_views:
            return
        torch.cuda.synchronize()
        if getattr(self, "_fp8_batch", None) is not None:
            self._fp8_batch.release()
            self._fp8_batch = None
        self.num_views = views
        self._img_buf = torch.empty(views, IMG_HW, IMG_HW, 3, dtype=bf16, device="cuda")
        self._uint8_staging = None
        self._calibration_state, self.calibration_provisional = None, False
        # the native rebuild of what the prefix length sizes, asked for at the same prompt capacity
        capacity, self.max_prompt_len = self.max_prompt_len, 0
        self._ensure_prompt_capacity(capacity)

    @serialized
    def set_prompt_tokens(self, token_ids, *, per_frame: bool = True) -> None:
        """Set the prompt from token ids a host already produced.

        For a host that tokenises on its own side (LeRobot's processor writes
        the task and the discretised state into the ids): the ids are embedded
        as given, at their real length, with no padding ids. ``per_frame``
        says the ids change with every observation, which selects the pipeline
        mode a state prompt selects in :meth:`set_prompt`.
        """
        if self._rl_config is not None:
            raise ValueError("Pi0.5 RL CFG mode takes text prompts")
        ids = [int(t) for t in token_ids]
        if not ids:
            raise ValueError("token_ids is empty")
        if per_frame and len(ids) > PI05_STATE_PROMPT_MAX_LEN:
            raise ValueError(
                f"{len(ids)} prompt tokens exceed the state-prompt capacity "
                f"{PI05_STATE_PROMPT_MAX_LEN}")
        check_token_ids(ids, self.embedding_weight)
        self._last_prompt_call = ("tokens", tuple(ids), bool(per_frame))
        if self._set_prompt_tokens_on_device(ids, per_frame):
            return

        weight = self.embedding_weight
        if weight.device.type != "cuda":
            weight = weight.to(device="cuda")
        embeds = F.embedding(
            torch.tensor(ids, dtype=torch.long, device="cuda"), weight)
        embeds = (embeds * float(embeds.shape[-1] ** 0.5)).contiguous()
        embeds_np = np.ascontiguousarray(embeds.view(torch.uint16).cpu().numpy())
        prompt_len = len(ids)
        self._last_prompt_len = prompt_len

        if self._state_prompt_mode == "fixed" and per_frame:
            self._set_prompt_fixed(prompt_len)
        else:
            self._set_prompt_per_length(True if per_frame else None, prompt_len)
        self.attn_backend.set_fixed_shape(
            bool(getattr(self.pipeline, "_fixed_shape", False)))
        self.pipeline.set_language_embeds(embeds_np)
        self._frame_count = 0
        if not self.calibrated and getattr(self, "_calibration_state", None) is not None:
            # A pipeline built for a new prompt length takes the calibration
            # every other pipeline of this frontend has, not one of its own.
            self._apply_calibration_state()

    def _set_prompt_tokens_on_device(self, ids, per_frame: bool) -> bool:
        """The ids embedded on the replay stream of the pipeline they select, as the native ``set_prompt`` embeds
        a state prompt (``_set_prompt_on_device``, ``Pi05Pipeline.set_language_tokens``): only the ids leave host
        memory, and nothing waits for the device. False when that pipeline is not built and captured yet; the host
        path builds it."""
        if self._pipeline_cls is not Pi05Pipeline or not self.use_cuda_graph:
            return False
        table = self.embedding_weight
        if not isinstance(table, torch.Tensor) or table.device.type != "cuda" or table.dtype != bf16:
            return False
        n = len(ids)
        fixed = self._state_prompt_mode == "fixed" and per_frame
        pipe = self._fixed_pipeline if fixed else self._prompt_pipeline_cache.get(n)
        if type(pipe) is not Pi05Pipeline or getattr(pipe, "_graph", None) is None:
            return False
        if fixed:
            self._set_prompt_fixed(n)
        else:
            self._set_prompt_per_length(True if per_frame else None, n)
        if self.pipeline is not pipe:
            return False    # the prompt capacity grew, which drops the captured pipelines
        self._last_prompt_len = n
        self.attn_backend.set_fixed_shape(bool(pipe._fixed_shape))
        pipe.set_language_tokens(np.asarray(ids, dtype=np.int64), table.data_ptr(), float(table.shape[1] ** 0.5))
        self._frame_count = 0
        return True

    def effective_precision(self) -> dict:
        """The precision this frontend computes in, after every option and
        environment override has been applied."""
        int8 = bool(self._force_int8_decoder or self._use_int8_encoder or self._use_int8_vision)
        fp8 = bool(self.use_fp8 and not self._force_bf16 and not self._force_int8_decoder)
        return {
            "fp8": fp8,
            "int8": int8,
            "prefix": self._prefix_precision if fp8 else "bf16",
            "decoder": self._decoder_precision if fp8 else "bf16",
            "decoder_kernel": "skinny" if self._skinny_weights_wanted() else "cublaslt",
        }

    def weights_digest(self) -> str:
        """A digest of the model as loaded (every converted tensor's name,
        shape, dtype and the integer sum of its bits); cheap enough to take
        at every calibration."""
        import hashlib
        h = hashlib.sha256()
        for name in sorted(self._ckpt_bf16):
            t = self._ckpt_bf16[name]
            if not isinstance(t, torch.Tensor):
                h.update(f"{name}={t!r};".encode())
                continue
            flat = t.detach().contiguous().view(-1)
            bits = flat.view(torch.int16) if flat.element_size() == 2 else flat.view(torch.int32)
            total = 0
            for part in bits.split(1 << 26):
                total += int(torch.sum(part, dtype=torch.int64))
            h.update(f"{name}:{tuple(t.shape)}:{t.dtype}:{total};".encode())
        return h.hexdigest()

    def _calibration_identity(self) -> dict:
        return {
            "model": "pi05",
            "hardware": self.hardware,
            "precision": self.effective_precision(),
            "num_views": self.num_views,
            "chunk_size": self.chunk_size,
            "num_steps": self._num_steps,
            "vision_num_layers": self._vision_num_layers,
            "vision_pool_factor": self._vision_pool_factor,
            "state_prompt_mode": self._state_prompt_mode,
            "prefix_features": bool(self._prefix_features),
            "weights": self.weights_digest(),
        }

    def calibration_state(self) -> dict:
        """The calibration of this frontend as a plain dict (JSON-safe): the
        activation scales by name, how they were measured, and the identity
        of what they were measured on. :meth:`load_calibration_state` takes
        it back, here or in another process."""
        if not self.calibrated or self.pipeline is None:
            raise RuntimeError("calibration_state needs a calibrated frontend")
        if self.calibration_provisional:
            raise RuntimeError("only blank images have been seen: no calibration on a real observation yet")
        scales = {name: float(buf.download_new((1,), np.float32)[0])
                  for name, buf in sorted(self.pipeline.fp8_act_scales.items())}
        how = getattr(self, "_calibration_how", {"method": "unknown"})
        return {"format": self.CALIBRATION_FORMAT, "identity": self._calibration_identity(),
                "scales": scales, **how}

    def load_calibration_state(self, state: dict) -> None:
        """Take a calibration from :meth:`calibration_state`.

        The identity must be this frontend's (same model weights, precision,
        views, chunk, steps and prompt mode) or it is refused with the first
        field that differs; a frontend that holds no calibration takes the
        state's camera count (:meth:`set_num_views`). The scales go into the current pipeline, which
        is then warmed up, autotuned and captured; with per-length
        pipelines every later pipeline gets the same scales when it is first
        used (:meth:`set_prompt_tokens`). Before any prompt is set the state
        is checked and held, and applied at the first
        :meth:`set_prompt_tokens`. A pipeline that reads a scale the state
        does not carry is refused.
        """
        if int(state.get("format", -1)) != self.CALIBRATION_FORMAT:
            raise ValueError(f"calibration format {state.get('format')!r}, expected {self.CALIBRATION_FORMAT}")
        theirs = state.get("identity", {})
        check_identity(theirs, self._calibration_identity(), any_views=not self.holds_calibration)
        self.set_num_views(theirs["num_views"])
        previous = getattr(self, "_calibration_state", None)
        self._calibration_state = {"scales": dict(state["scales"]),
                                   "how": {k: v for k, v in state.items()
                                           if k not in ("format", "identity", "scales")}}
        if self.pipeline is not None:
            try:
                self._apply_calibration_state()
                self._spread_calibration_state()
            except BaseException:
                self._restore_calibration(previous)
                raise
        self.calibration_provisional = False

    #: the held calibration was measured on blank warm-up images only
    calibration_provisional = False

    @property
    def holds_calibration(self) -> bool:
        """Whether a calibration (measured or loaded) is held for the pipelines to take."""
        return getattr(self, "_calibration_state", None) is not None

    def _private_noise(self) -> None:
        """Fill the staging noise from a generator of the frontend's own, so a
        calibration or warm-up pass neither depends on nor advances the host's
        CUDA random stream."""
        gen = getattr(self, "_calibration_generator", None)
        if gen is None:
            gen = self._calibration_generator = torch.Generator(device="cuda")
        gen.manual_seed(0)
        self._noise_buf.normal_(generator=gen)

    def _restore_calibration(self, previous) -> None:
        """After a calibration call failed part way: the calibration held
        before it goes back into every live pipeline, or, without one, every
        pipeline is marked uncalibrated so its next use calibrates again."""
        self._calibration_state = previous
        if previous is not None:
            for pipe in self._live_pipelines():
                self._upload_held_scales(pipe)
            return
        for pipe in self._live_pipelines():
            pipe.fp8_calibrated = False
            pipe._graph = None
        self.calibrated = False
        self.graph_recorded = False

    def _upload_held_scales(self, pipe) -> None:
        """The held scales into ``pipe``'s scale buffers (the addresses its
        captured graph reads), and the scalars NVFP4 derives from them."""
        for name, value in self._calibration_state["scales"].items():
            pipe._fp8_scale_buf(name).upload(np.array([value], dtype=np.float32))
        pipe.fp8_calibrated = True
        refresh = getattr(pipe, "_ffn_fp4_refresh", None)
        if refresh is not None and getattr(pipe, "_ffn_fp4_slot", None):
            refresh()

    def _spread_calibration_state(self) -> None:
        """Every other live pipeline takes the held calibration: a captured
        one in place, an uncaptured one when it is next used."""
        for pipe in self._live_pipelines():
            if pipe is self.pipeline:
                continue
            if getattr(pipe, "_graph", None) is not None:
                self._upload_held_scales(pipe)
            else:
                pipe.fp8_calibrated = False

    def _apply_calibration_state(self) -> None:
        """Put the held calibration into the current pipeline: scales, one
        warm-up pass on static scales, GEMM autotune, graph capture."""
        held = self._calibration_state
        pipe = self.pipeline
        if getattr(self, "_graph_torch_stream", None) is None:
            self._graph_torch_stream = torch.cuda.Stream()
        stream_int = self._graph_torch_stream.cuda_stream
        torch.cuda.synchronize()        # prompt and scale uploads ran on the default stream
        with torch.cuda.stream(self._graph_torch_stream):
            self._upload_held_scales(pipe)
            self._img_buf.zero_()
            self._copy_tensor_to_pipeline_buf_stream(self._img_buf, pipe.input_images_buf, stream_int)
            self._private_noise()
            self._copy_tensor_to_pipeline_buf_stream(self._noise_buf, pipe.input_noise_buf, stream_int)
            try:
                pipe.run_pipeline(stream=stream_int)
            except KeyError as exc:
                raise ValueError(f"the calibration has no scale for {exc}") from None
            self._cudart.cudaStreamSynchronize(ctypes.c_void_p(stream_int))
            missing = set(pipe.fp8_act_scales) - set(held["scales"])
            if missing:
                # read by this pipeline (now, or left from an earlier calibration) but not in the state
                raise ValueError(f"the calibration has no scale for {sorted(missing)[:4]}")
            pipe.autotune_gemms()
            self._record_infer_graph_if_enabled(stream_int)
        self.calibrated = True
        self.graph_recorded = self.use_cuda_graph
        how = held["how"]
        self._calibration_how = dict(how)
        self._precision_spec = self._snapshot_precision_spec(
            method=str(how.get("method", "loaded")), n=int(how.get("samples", 0)),
            percentile=how.get("percentile"))

    @serialized
    def calibrate_samples(self, samples, *, percentile: float = 99.9) -> None:
        """Calibrate on host-prepared samples, each with its own prompt.

        ``samples`` holds dicts with ``"prompt_tokens"`` (ids, as for
        :meth:`set_prompt_tokens`) and ``"image_tensors"``. Every sample runs
        the pipeline its prompt selects with dynamic scales; each scale is
        the ``percentile`` of its per-sample values (one sample: its value).
        The result is held as this frontend's calibration and applied as
        :meth:`load_calibration_state` applies one.
        """
        from flash_rt.core.calibration import accumulate_amax
        samples = list(samples)
        if not samples:
            raise ValueError("calibrate_samples needs at least one sample")
        if not 0.0 <= percentile <= 100.0:
            raise ValueError(f"percentile must be in [0, 100], got {percentile}")
        previous = getattr(self, "_calibration_state", None)
        self._calibration_state = None
        try:
            per_sample = self._measure_samples(samples)
        except BaseException:
            self._restore_calibration(previous)
            raise
        names = sorted(set().union(*per_sample))
        if any(set(d) != set(names) for d in per_sample):
            self._restore_calibration(previous)
            raise RuntimeError("samples measured different sets of activation scales")
        if len(per_sample) == 1:
            final = per_sample[0]
            how = {"method": "single_sample", "samples": 1, "percentile": None}
        else:
            amax = accumulate_amax([np.array([d[n] for n in names], dtype=np.float32) for d in per_sample],
                                   percentile=percentile)
            final = {n: float(v) for n, v in zip(names, amax)}
            how = {"method": "percentile", "samples": len(per_sample), "percentile": float(percentile)}
        self._calibration_state = {"scales": final, "how": how}
        try:
            self._apply_calibration_state()
            self._spread_calibration_state()
        except BaseException:
            self._restore_calibration(previous)
            raise
        self.calibration_provisional = False

    def _measure_samples(self, samples) -> list:
        """Every sample's activation maxima, each on the pipeline its prompt
        selects, with dynamic scales."""
        per_sample: list[dict] = []
        # The first pass lazily allocates scale buffers. CudaBuffer.device_zeros
        # submits their memset on the default stream, after the sync below.
        # Accumulate on that same stream so a late clear cannot erase a maximum.
        measurement = torch.cuda.default_stream()
        stream_int = measurement.cuda_stream
        for sample in samples:
            self.set_prompt_tokens(sample["prompt_tokens"])
            pipe = self.pipeline
            pipe.fp8_calibrated = False
            for buf in pipe.fp8_act_scales.values():
                buf.zero_()
            torch.cuda.synchronize()    # the prompt upload and the zeroing ran on the default stream
            with torch.cuda.stream(measurement):
                self._fill_img_buf({"image_tensors": sample["image_tensors"]})
                self._copy_tensor_to_pipeline_buf_stream(self._img_buf, pipe.input_images_buf, stream_int)
                self._private_noise()
                self._copy_tensor_to_pipeline_buf_stream(self._noise_buf, pipe.input_noise_buf, stream_int)
                pipe.run_pipeline(stream=stream_int)
                self._cudart.cudaStreamSynchronize(ctypes.c_void_p(stream_int))
            per_sample.append({name: float(buf.download_new((1,), np.float32)[0])
                               for name, buf in pipe.fp8_act_scales.items()})
        return per_sample

    @serialized
    def infer_normalized(self, observation: dict, *, noise=None, generator=None, guidance=None) -> torch.Tensor:
        """The model's actions for one observation, normalised, on the device.

        Returns a new ``(chunk_size, 32)`` bf16 tensor, ordered on the
        caller's current stream; nothing goes through the host. Device
        inputs (``observation["image_tensors"]``, a CUDA ``noise``) are read
        after the work already queued on the caller's stream. ``noise`` and
        ``generator`` are those of :meth:`infer`. ``guidance``
        (:class:`flash_rt.hosts.lerobot._rtc.Guidance`): the chunk these
        actions continue.
        """
        if self.pipeline is None:
            raise RuntimeError("set_prompt must be called before infer_normalized")
        if isinstance(self.pipeline, Pi05CFGBatchedPipeline):
            raise RuntimeError("infer_normalized does not take the RL CFG pipeline")
        if self._sde or self._denoise_trace or self._prefix_features:
            raise RuntimeError(
                "infer_normalized returns the actions only; use infer for "
                "the stochastic sampler, the denoise trace or prefix features")
        if getattr(self, "_isomorphic", False):
            raise RuntimeError("infer_normalized computes the deploy arithmetic; "
                               "use infer for arithmetic='train_isomorphic'")
        guided = self._guided_pass() if guidance is not None else None
        caller = torch.cuda.current_stream()
        self._graph_torch_stream.wait_stream(caller)
        use_full = self._use_full_pipeline_for_next_frame()
        with torch.cuda.stream(self._graph_torch_stream):
            stream_int = self._graph_torch_stream.cuda_stream
            self._fill_noise(self._noise_buf, noise, generator)
            self._copy_tensor_to_pipeline_buf_stream(
                self._noise_buf, self.pipeline.input_noise_buf, stream_int)
            if guided is not None:
                guided.load(guidance, self._noise_buf)
            if use_full:
                self._fill_img_buf(observation)
                self._copy_tensor_to_pipeline_buf_stream(
                    self._img_buf, self.pipeline.input_images_buf, stream_int)
            replay = getattr(self.pipeline, "_graph_stream", None)
            if getattr(self.pipeline, "_graph", None) is not None and \
                    int(getattr(replay, "value", replay) or 0) != int(stream_int):
                # A graph captured on another stream replays there: the
                # inputs queued on this one must have landed first.
                self._cudart.cudaStreamSynchronize(ctypes.c_void_p(stream_int))
            if guided is not None:
                out_ptr = guided.run(use_full, stream_int)
            elif use_full:
                out_ptr = self.pipeline.forward(stream=stream_int)
            else:
                out_ptr = self.pipeline.forward_decode_only(stream=stream_int)
            self._cudart.cudaMemcpyAsync(
                ctypes.c_void_p(self._noise_out.data_ptr()),
                ctypes.c_void_p(out_ptr),
                self._noise_out.numel() * 2, 3, stream_int)
        caller.wait_stream(self._graph_torch_stream)
        return self._noise_out.clone()

    @serialized
    def prepare_guidance(self) -> None:
        """Capture what a call with ``guidance`` replays for the current prompt's pipeline, if it is not there yet
        (tens of milliseconds, better not in the middle of a motion). The inputs of the last call are gone after it."""
        self._guided_pass()

    def _guided_pass(self) -> "GuidedPass":
        pipe = self.pipeline
        guided = getattr(pipe, "_host_guided", None)
        if guided is None or guided.native is not pipe._graph:      # the native graph was captured again
            pipe._host_guided = None
            guided = pipe._host_guided = GuidedPass(self, pipe)
        return guided

    def batch_refusal(self) -> str | None:
        """None when :meth:`infer_normalized_batch` runs on this frontend, else why it does not."""
        from flash_rt.hosts.lerobot._pi05_batch import check_frontend, missing_entries
        try:
            check_frontend(self)
        except ValueError as exc:
            return str(exc)
        if not self.holds_calibration:
            return "the frontend holds no calibration (calibrate_samples or load_calibration_state)"
        try:
            from flash_rt import flash_rt_fa2 as fa2
        except ImportError:
            fa2 = None
        missing = missing_entries(self.fvk, fa2)
        return f"the build lacks {', '.join(missing)}" if missing else None

    @serialized
    def infer_normalized_batch(self, image_tensors, prompt_tokens, *, noise) -> torch.Tensor:
        """The actions of several observations, normalised, on the device, in
        batched passes (:class:`~flash_rt.hosts.lerobot._pi05_batch.Pi05Fp8Batch`).

        ``image_tensors`` is ``(n, views, 224, 224, 3)`` in [-1, 1],
        ``prompt_tokens`` n lists of token ids (as :meth:`set_prompt_tokens`
        takes them, at most ``PI05_STATE_PROMPT_MAX_LEN`` each), ``noise``
        ``(n, chunk_size, 32)``. Returns a new ``(n, chunk_size, 32)`` bf16
        tensor ordered on the caller's current stream. An observation's result
        does not depend on the other observations' contents (its last bits can
        move with how many share a pass and with their longest prompt, which
        set the GEMM shapes); it is the calibrated FP8 arithmetic of
        :meth:`infer_normalized` with the library's decoder GEMMs, within FP8
        rounding of it, not its bits. The frontend must hold a calibration.
        One pass takes at most ``BATCH_ROWS_MAX`` observations.
        """
        why = self.batch_refusal()
        if why is not None:
            raise RuntimeError(f"infer_normalized_batch: {why}")
        n = len(prompt_tokens)
        if n < 1:
            raise ValueError("infer_normalized_batch needs at least one observation")
        from flash_rt.hosts.lerobot._pi05_batch import Pi05Fp8Batch
        rows = min(n, self.BATCH_ROWS_MAX)
        batch = getattr(self, "_fp8_batch", None)
        if batch is None or batch.B < rows:
            capacity = min(self.BATCH_ROWS_MAX, max(rows, 2 * batch.B if batch is not None else rows))
            if batch is not None:
                batch.release()
            self._fp8_batch = None
            self._fp8_batch = Pi05Fp8Batch(self, capacity, PI05_STATE_PROMPT_MAX_LEN)
        batch = self._fp8_batch
        if n <= batch.B:
            return batch.run(image_tensors, list(prompt_tokens), noise)
        parts = [batch.run(image_tensors[s:s + batch.B], list(prompt_tokens[s:s + batch.B]), noise[s:s + batch.B])
                 for s in range(0, n, batch.B)]
        return torch.cat(parts)

    def _host_image_tensors(self, observation: dict):
        """Views a host already preprocessed, or None.

        ``observation["image_tensors"]`` is ``(views, H, W, 3)`` (a tensor or
        a list of ``(H, W, 3)`` tensors) holding what the model takes, values
        in [-1, 1]; it is staged as given, with one cast to bf16, so a host's
        own resize and pixel mapping are the ones the model sees.
        """
        pre = observation.get("image_tensors")
        if pre is None:
            return None
        if not torch.is_tensor(pre):
            pre = torch.stack([torch.as_tensor(t) for t in pre])
        if tuple(pre.shape) != (self.num_views, IMG_HW, IMG_HW, 3):
            raise ValueError(
                f"image_tensors must be {(self.num_views, IMG_HW, IMG_HW, 3)}, "
                f"got {tuple(pre.shape)}")
        return pre.to(device="cuda", dtype=bf16)


class GuidedPass:
    """A pipeline's pass with :class:`~flash_rt.hosts.lerobot._rtc.Blend` behind every denoising step, in graphs of its
    own beside the native ones.

    The native loop calls ``_copy_rtc_prefix`` before and behind each step (with a prefix of no rows, nothing to do);
    while a graph is captured here, the one behind a step is the blend. The styles of the rows a policy takes as
    finished actions (``Guidance.clean``) are written into the buffers both graphs read, and back afterwards."""

    def __init__(self, frontend, pipe):
        self.frontend, self.pipe, self.native = frontend, pipe, pipe._graph
        state = _rtc.view(pipe.bufs["diffusion_noise"].ptr.value, (pipe.chunk_size, ACTION_DIM), bf16)
        self.blend = _rtc.Blend(state, pipe.num_steps)
        self._graphs, self._finished = {}, None
        if self.native is not None:
            handle = self._handle
            torch.cuda.synchronize()
            with torch.cuda.stream(torch.cuda.ExternalStream(handle.value or 0)):
                from flash_rt.subgraphs.capture import capture_graph

                whole = (True, False) if frontend._cache_frames > 1 else (True,)
                self._graphs = {full: capture_graph(pipe, handle,
                                                    lambda full=full: self._launch(full, handle.value or 0))
                                for full in whole}
            torch.cuda.synchronize()

    @property
    def _handle(self) -> ctypes.c_void_p:
        stream = self.pipe._graph_stream
        return stream if isinstance(stream, ctypes.c_void_p) else ctypes.c_void_p(int(stream or 0))

    def _launch(self, full: bool, stream: int) -> None:
        pipe, blend = self.pipe, self.blend
        calls = iter(range(2 * blend.steps))

        def around_a_step(prefix_len, stream=0):
            call = next(calls)
            if call % 2:
                blend.step(call // 2)

        pipe._copy_rtc_prefix = around_a_step
        pipe._decoder_one_kernel = lambda *args: False          # that kernel has no place between two steps
        try:
            (pipe.run_pipeline if full else pipe.transformer_decoder)(stream=stream)
        finally:
            del pipe._copy_rtc_prefix, pipe._decoder_one_kernel
        if next(calls, None) is not None:
            raise RuntimeError("the pi0.5 pipeline did not go through its denoising steps")

    def load(self, guidance, noise) -> None:
        self.blend.load(guidance, noise)
        if guidance.clean:
            if self._finished is None:
                self._finished = _rtc.FinishedRows(self._styles())
            self._finished.take(guidance.fixed)

    def run(self, full: bool, stream: int) -> int:
        if self.native is None:
            self._launch(full, stream)
            handle = ctypes.c_void_p(stream)
        else:
            handle = self._handle
            self._graphs[full].replay(handle)
        self.pipe._cudart.cudaStreamSynchronize(handle)
        if self._finished is not None:
            self._finished.take(0)
        return self.pipe.bufs["diffusion_noise"].ptr.value

    def forget_styles(self) -> None:
        """The model has other weights now, and the tables were written again from them."""
        self._finished = None

    def _styles(self) -> list:
        steps, rows, width = self.blend.steps, self.pipe.chunk_size, 3 * DEC_D
        by_layer = (steps, DEC_L, rows, width)
        shapes = {"attn": by_layer, "ffn": by_layer, "final": (steps, rows, width)}
        finished = finished_styles(self.frontend._ckpt_bf16)
        return [(_rtc.view(self.pipe.bufs[f"decoder_style_{name}"].ptr.value, shape, bf16), finished[name])
                for name, shape in shapes.items()]


def finished_styles(ckpt: dict) -> dict:
    """The adaptive norms' styles at time 0, one row for each norm, as the native table is made for the steps' times
    (which has no entry for it: sin(0) = 0 and cos(0) = 1, whatever the periods)."""
    embedding = torch.cat([torch.zeros(DEC_D // 2), torch.ones(DEC_D // 2)]).to("cuda", bf16)
    weight, bias = (ckpt[f"decoder_time_mlp_in_{part}"].to("cuda", bf16) for part in "wb")
    names = [n for n in ckpt if n.startswith(("decoder_time_mlp_out_", "decoder_pre_attn_norm_mod_",
                                              "decoder_pre_ffn_norm_mod_", "decoder_final_norm_mod_"))]
    # with no weight on its embedding, the table's only step gets this one's product
    at_zero = {**{n: ckpt[n] for n in names}, "decoder_time_mlp_in_w": torch.zeros_like(weight),
               "decoder_time_mlp_in_b": embedding @ weight + bias}
    made = _precompute_decoder_styles(at_zero, 1, 1)
    return {name: torch.from_numpy(np.ascontiguousarray(made[f"style_{name}"]).view(np.int16)).to("cuda").view(bf16)
            for name in ("attn", "ffn", "final")}


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The native pi0.5 frontend class ``native`` with :class:`HostPi05Mixin` in front."""
    if not (isinstance(native, type) and issubclass(native, Pi05TorchFrontendRtx)):
        raise TypeError(f"{native!r} is not a pi0.5 RTX frontend")
    return type(f"Host{native.__name__}", (HostPi05Mixin, native), {"__module__": __name__, "native": native})
