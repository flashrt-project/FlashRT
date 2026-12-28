"""The native π0 frontend as LeRobot drives it.

LeRobot gives token ids, prepared views, the normalised state and the noise, and takes normalised actions on the
device. The native frontend computes one prompt length at a time and calibrates again for every new one;
:class:`HostPi0Mixin` keeps a captured pipeline per prompt length over one set of weights, all of them with one
calibration, which is a value: measured on samples, saved, loaded, the same in every process. It reads the native
frontend's and pipeline's internals, so a change there is followed here.
"""

from __future__ import annotations

import collections
import functools

import numpy as np
import torch
import torch.nn.functional as F

from flash_rt.frontends.torch import pi0_rtx as native_module
from flash_rt.hosts.lerobot import _rtc
from flash_rt.hosts.lerobot._checkpoint import digest
from flash_rt.hosts.lerobot._pi05_frontend import check_identity, check_token_ids, check_views
from flash_rt.hosts.lerobot._same_bits import same_bits_runner
from flash_rt.hosts.lerobot._shapes import with_constants


class HostPi0Mixin:
    """See the module's text; mixed in front of the native class."""

    CALIBRATION_FORMAT = 1
    PIPELINES = 16                      # prompt lengths kept captured, the last used ones
    # The scales are this many times the largest values measured. In the backbone those differ up to 9 times from one
    # frame to the next, and what is above its scale is cut off; one bit of FP8's exponent less costs nothing.
    ROOM = 2.0
    calibration_provisional = False     # the held calibration was measured on blank warm-up images only

    def __init__(self, checkpoint_dir, **kwargs):
        self._held = None if kwargs.get("use_fp8", True) else {"scales": {}, "how": {}}     # FP16 has none
        self._by_length = collections.OrderedDict()
        super().__init__(checkpoint_dir, **kwargs)
        self.gemm = same_bits_runner(self.gemm)
        self._graph_torch_stream = torch.cuda.Stream()
        self._digest = digest({k: v for k, v in self._ckpt_fp16.items() if isinstance(v, torch.Tensor)})

    def _load_norm_stats(self, checkpoint_dir) -> None:
        self.norm_stats = None          # LeRobot normalises

    def set_num_views(self, views: int) -> None:
        """Take ``views`` cameras from the next prompt on; the pipelines there are go, and what was measured on them."""
        check_views(views)
        if views == self.num_views:
            return
        torch.cuda.synchronize()
        self._by_length.clear()
        self.pipeline, self.calibration_provisional = None, False
        if self._use_fp8:
            self._held = None
        self.num_views = views
        self.attn_backend = native_module.RtxFlashAttnBackend(
            num_views=views, encoder_seq_max=views * 256 + self.max_prompt_len, chunk_size=self.S_dec,
            num_encoder_layers=native_module.ENC_L, dtype=torch.float16)
        self._img_buf = torch.empty(views, *self._img_buf.shape[1:], dtype=self._img_buf.dtype, device="cuda")

    # ── a pipeline per prompt length ──

    def set_prompt_tokens(self, ids) -> None:
        """Select the pipeline of this prompt's length and give it the prompt."""
        ids = [int(i) for i in ids]
        if not 1 <= len(ids) <= self.max_prompt_len:
            raise ValueError(f"{len(ids)} prompt tokens; this frontend takes 1 to {self.max_prompt_len}")
        check_token_ids(ids, self.embedding_weight)
        pipe = self._by_length.get(len(ids))
        if pipe is None:
            if len(self._by_length) >= self.PIPELINES:
                torch.cuda.synchronize()
                self._by_length.popitem(last=False)
            self.pipeline = None
            super().set_prompt(ids)     # builds one
            self._by_length[len(ids)] = self.pipeline
            return
        self._by_length.move_to_end(len(ids))
        self.pipeline, self.current_prompt_len = pipe, len(ids)
        # into the buffer the captured graph copies from (the pipeline's own setter makes a new one)
        stream = self._graph_torch_stream
        with torch.cuda.stream(stream):
            embeds = F.embedding(torch.tensor(ids, device="cuda"), self.embedding_weight)
            embeds = (embeds * float(embeds.shape[-1] ** 0.5)).contiguous()
            self._copy_tensor_to_pipeline_buf_stream(embeds, pipe._lang_embeds_buf, stream.cuda_stream)

    def _stage(self, views, state, noise, stream) -> None:
        """The inputs into the current pipeline's buffers, on ``stream`` (the current one)."""
        pipe, handle = self.pipeline, stream.cuda_stream
        self._img_buf.copy_(views)
        self._noise_buf.copy_(noise)
        self._state_buf_host[0].copy_(state)
        for source, target in ((self._img_buf, pipe.input_images_buf), (self._noise_buf, pipe.input_noise_buf),
                               (self._state_buf_host, pipe.input_state_buf)):
            self._copy_tensor_to_pipeline_buf_stream(source, target, handle)

    @torch.no_grad()
    def chunk(self, ids, views, state, noise, guidance=None) -> torch.Tensor:
        """Token ids, views [V, 224, 224, 3] in [-1, 1], state [32] and noise [chunk, 32] -> the actions [chunk, 32],
        normalised, on the device in the caller's stream order. ``guidance``
        (:class:`flash_rt.hosts.lerobot._rtc.Guidance`): the chunk these actions continue."""
        self.set_prompt_tokens(ids)
        if self.pipeline._graph is None:
            self._capture()
        guided = self._guided() if guidance is not None else None
        caller, stream = torch.cuda.current_stream(), self._graph_torch_stream
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            self._stage(views, state, noise, stream)
            if guided is None:
                self.pipeline.forward()
            else:
                blend, graph = guided
                blend.load(guidance, self._noise_buf)
                graph.replay(self.pipeline._graph_stream)
            self._copy_from_pipeline(stream)
            out = self._noise_out.float()
        caller.wait_stream(stream)
        return out

    def prepare_guidance(self) -> None:
        """Capture what a call with ``guidance`` replays for the current prompt length, if it is not there yet. The
        inputs of the last call are gone after it."""
        self._guided()

    def _guided(self) -> tuple:
        """The current pipeline's pass with a blend behind every denoising step: ``(the blend, its graph)``."""
        from flash_rt.subgraphs.capture import capture_graph

        pipe, stream = self.pipeline, self._graph_torch_stream
        held = getattr(pipe, "_host_guided", None)
        if held is not None and held[0] is pipe._graph:
            return held[1:]
        noise = self._noise_buf
        blend = _rtc.Blend(_rtc.view(pipe.input_noise_buf.ptr.value, tuple(noise.shape), noise.dtype),
                           pipe.num_steps)

        def assemble(step, stream=0):           # a step begins: behind the one before it
            if step:
                blend.step(step - 1)
            type(pipe)._assemble_decoder_x(pipe, step, stream)

        def body():
            pipe._assemble_decoder_x = assemble
            try:
                pipe.run_pipeline(stream=stream.cuda_stream)
            finally:
                del pipe._assemble_decoder_x
            blend.step(blend.steps - 1)         # the pass ends with the last step

        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            graph = capture_graph(pipe, pipe._graph_stream, body)
        pipe._host_guided = (pipe._graph, blend, graph)
        return blend, graph

    def _copy_from_pipeline(self, stream) -> None:
        import ctypes

        self._cudart.cudaMemcpyAsync(ctypes.c_void_p(self._noise_out.data_ptr()), self.pipeline.input_noise_buf.ptr,
                                     self._noise_out.numel() * 2, 3, stream.cuda_stream)

    # ── one calibration for all of them ──

    @property
    def holds_calibration(self) -> bool:
        return self._held is not None

    def _give(self, pipe) -> None:
        """The held scales into ``pipe``, at the addresses its captured graph reads."""
        for name, value in self._held["scales"].items():
            pipe._fp8_scale_buf(name).upload(np.array([value], np.float32))
        pipe.fp8_calibrated = True

    def _capture(self) -> None:
        if self._held is None:
            raise RuntimeError("the frontend holds no calibration (calibrate_samples or load_calibration_state)")
        pipe = self.pipeline
        self._give(pipe)
        torch.cuda.synchronize()        # the prompt and the scales were uploaded on the default stream
        with torch.cuda.stream(self._graph_torch_stream):
            for buffer in (pipe.input_images_buf, pipe.input_noise_buf, pipe.input_state_buf):
                buffer.zero_()          # what the warm-up passes compute with
            pipe.record_infer_graph(external_stream_int=self._graph_torch_stream.cuda_stream)
        missing = sorted(set(pipe.fp8_act_scales) - set(self._held["scales"]))
        if missing:
            pipe._graph = None
            raise ValueError(f"the calibration has no scale for {missing[:4]}")

    def _hold(self, scales: dict, how: dict) -> None:
        self._held = {"scales": scales, "how": how}
        self.calibration_provisional = False
        torch.cuda.synchronize()
        for pipe in self._by_length.values():
            if pipe._graph is not None:
                self._give(pipe)
        torch.cuda.synchronize()

    def calibrate_samples(self, samples, *, percentile: float = 99.9) -> None:
        """Measure the scales on ``samples``, dicts with ``prompt_tokens``, ``image_tensors`` and ``state``; of several,
        each scale is the ``percentile`` of its values. Each is held :attr:`ROOM` times as large."""
        from flash_rt.core.calibration import accumulate_amax

        samples = list(samples)
        if not samples:
            raise ValueError("calibrate_samples needs at least one sample")
        if not 0.0 <= percentile <= 100.0:
            raise ValueError(f"percentile must be in [0, 100], got {percentile}")
        measured = [self._measure(sample) for sample in samples]
        names = sorted(measured[0])
        if len(samples) == 1:
            how = {"method": "single_sample", "samples": 1, "percentile": None}
            self._hold({n: v * self.ROOM for n, v in measured[0].items()}, how)
            return
        final = accumulate_amax([np.array([m[n] for n in names], np.float32) for m in measured], percentile=percentile)
        self._hold({n: float(v) * self.ROOM for n, v in zip(names, final)},
                   {"method": "percentile", "samples": len(samples), "percentile": float(percentile)})

    @torch.no_grad()
    def _measure(self, sample: dict) -> dict:
        """Every scale of one sample, on the pipeline of its prompt length with scales taken as it runs."""
        self.set_prompt_tokens(sample["prompt_tokens"])
        pipe, stream = self.pipeline, torch.cuda.default_stream()
        noise = torch.randn(self._noise_buf.shape, generator=torch.Generator().manual_seed(0))
        was, pipe.fp8_calibrated = pipe.fp8_calibrated, False
        try:
            for scale in pipe.fp8_act_scales.values():
                scale.zero_()
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                self._stage(sample["image_tensors"], sample["state"], noise, stream)
                pipe.run_pipeline(stream=stream.cuda_stream)
            torch.cuda.synchronize()
            return {name: float(scale.download_new((1,), np.float32)[0]) for name, scale in pipe.fp8_act_scales.items()}
        finally:
            pipe.fp8_calibrated = was
            if was:
                self._give(pipe)

    def _identity(self) -> dict:
        return {"model": "pi0", "precision": "fp8" if self._use_fp8 else "fp16",
                "expert": "fp8" if self._use_fp8_decoder else "fp16", "num_views": self.num_views, "chunk_size": self.chunk_size,
                "weights": self._digest}

    def calibration_state(self) -> dict:
        if not self._use_fp8:
            raise RuntimeError("the fp16 tier has no calibration")
        if self._held is None or self.calibration_provisional:
            raise RuntimeError("no calibration on a real observation yet")
        return {"format": self.CALIBRATION_FORMAT, "identity": self._identity(), "scales": dict(self._held["scales"]),
                **self._held["how"]}

    def load_calibration_state(self, state: dict) -> None:
        if state.get("format") != self.CALIBRATION_FORMAT or not state.get("scales"):
            raise ValueError("not a calibration of the pi0 pipeline")
        theirs = state.get("identity", {})
        check_identity(theirs, self._identity(), any_views=not self.holds_calibration)
        self.set_num_views(theirs["num_views"])
        self._hold({name: float(value) for name, value in state["scales"].items()},
                   {key: state.get(key) for key in ("method", "samples", "percentile")})


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type, steps: int = native_module.NUM_STEPS_DEFAULT) -> type:
    """The native π0 frontend class ``native`` as LeRobot drives it, denoising in ``steps`` steps."""
    if not (isinstance(native, type) and issubclass(native, native_module.Pi0TorchFrontendRtx)):
        raise TypeError(f"{native!r} is not a pi0 RTX frontend")
    if steps != native_module.NUM_STEPS_DEFAULT:
        module = with_constants(native.__module__, NUM_STEPS_DEFAULT=steps)
        module.Pi0Pipeline = functools.partial(module.Pi0Pipeline, num_steps=steps)
        native = getattr(module, native.__name__)
    return type(f"Host{native.__name__}", (HostPi0Mixin, native), {"__module__": __name__, "native": native})
