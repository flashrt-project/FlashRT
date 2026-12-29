"""The fused Pi0.5 frontend as a host drives it (:mod:`flash_rt.frontends.torch.pi05_rtx_fused_nvfp4`).

:class:`HostFusedMixin` has the interface :mod:`flash_rt.hosts.lerobot.pi05` drives: the host's token ids and views in,
its normalised actions out, and the pipeline's calibration, a power of two for every operand, as a value: measured on
samples, saved, loaded, the same for every prompt.

The kernels read pictures of 8 bits. A host's views are floats, resized from the camera's 8 bits, and are rounded back
to them: half a step of 255 at most.
"""

from __future__ import annotations

import contextlib
import functools
import json
import pathlib
import tempfile

import numpy as np
import torch

from flash_rt.hosts.lerobot import _rtc
from flash_rt.hosts.lerobot._attach import Unsupported
from flash_rt.hosts.lerobot._checkpoint import digest
from flash_rt.hosts.lerobot._groot_fused import GuidedGraph
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05._lifecycle import serialized


@contextlib.contextmanager
def statistics_of_one():
    """A directory with the statistics a native constructor reads, for its own infer() to un-normalise with. Here the
    host does that, so they change nothing."""
    with tempfile.TemporaryDirectory() as directory:
        stats = pathlib.Path(directory, "assets", "physical-intelligence", "libero", "norm_stats.json")
        stats.parent.mkdir(parents=True)
        stats.write_text(json.dumps({"actions": {"q01": [-1.0] * P.ACTION_VALUES, "q99": [1.0] * P.ACTION_VALUES}}))
        yield directory


def refusal(*, views: int, chunk_size: int, trained_rtc: bool = False) -> "str | None":
    """What the fused pipeline does not compute, of a policy with ``views`` cameras."""
    if views < P.VIEWS:
        return f"{views} camera; the fused pipeline takes {P.VIEWS}"
    if chunk_size > P.MAX_HORIZON:
        return f"a chunk_size of {chunk_size}; the fused pipeline computes {P.MAX_HORIZON} actions at most"
    if trained_rtc:
        return "rtc_config.mode='trained'; the fused pipeline has one time for all actions of a step"
    return None


class HostFusedMixin:
    CALIBRATION_FORMAT = 1
    #: the held calibration was measured on blank warm-up images only
    calibration_provisional = False

    def __init__(self, weights, **kwargs):
        with statistics_of_one() as directory:
            super().__init__(directory, weights=weights, **kwargs)
        self.norm_stats = None
        self.gains, self._how, self._source, self._digest = None, {}, weights, None
        self._blend, self._guiding = None, False
        self._staged = torch.empty(sum(P.inputs(self.chunk_size)), dtype=torch.uint8, pin_memory=True)
        pictures, words = P.VIEWS * P.PICTURE_BYTES, P.TOKEN_BYTES
        self._staged_pictures = self._staged[:pictures].view(P.VIEWS, P.SIDE, P.SIDE, 3)
        self._staged_noise = self._staged[pictures + words:].view(torch.float32).view(self.chunk_size, P.ACTION_VALUES)
        self._inputs = (*self._staged_pictures.numpy(), self._staged_noise.view(torch.uint8).numpy())

    def effective_precision(self) -> dict:
        return {"fp8": True, "int8": False, "prefix": "nvfp4", "decoder": "nvfp4", "decoder_kernel": "fused"}

    def set_num_views(self, views: int) -> None:
        if views != self.num_views:
            raise Unsupported(f"{views} camera views in the batch; the fused pipeline takes {self.num_views} "
                              "(the other precisions take any number)")

    # ── a call ──

    @serialized
    def set_prompt_tokens(self, token_ids, *, per_frame: bool = True) -> None:
        """The prompt of the calls from here on. A length seen for the first time takes the making of its graph."""
        self._set_tokens(token_ids)

    @serialized
    def infer_normalized(self, observation: dict, *, noise, guidance=None) -> torch.Tensor:
        """The normalised actions [chunk_size, 32] for ``image_tensors``, views [2, 224, 224, 3] in [-1, 1]; with
        ``guidance`` (:class:`flash_rt.hosts.lerobot._rtc.Guidance`) from the graph that has a blend behind every
        denoising step."""
        if not self.calibrated:
            raise RuntimeError("the fused pipeline is not calibrated: calibrate_samples() comes first")
        if guidance is not None:
            if guidance.clean:
                raise Unsupported(refusal(views=P.VIEWS, chunk_size=self.chunk_size, trained_rtc=True))
            self._own_blend().load(guidance, noise.to(self.device))
        self._stage(observation["image_tensors"], noise)
        *pictures, start = self._inputs
        output = np.empty(self.chunk_size * P.ACTION_VALUES, np.float32)
        self._guiding = guidance is not None
        try:
            graph = self._graph(self.current_prompt_len)
        finally:
            self._guiding = False
        self._host.call(graph.executable, self._stream.cuda_stream, (*pictures, self._tokens, start), output)
        return torch.from_numpy(output.reshape(self.chunk_size, P.ACTION_VALUES)).to(self.device)

    def _stage(self, views: torch.Tensor, noise: torch.Tensor) -> None:
        """The views as pictures of 8 bits and the noise, in host memory; all the caller's stream had to do is done."""
        self._staged_pictures.copy_(pictures_of_8_bits(views), non_blocking=True)
        self._staged_noise.copy_(noise.float(), non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()

    # ── a chunk that continues the one before (flash_rt.hosts.lerobot._rtc) ──

    @serialized
    def prepare_guidance(self) -> None:
        """Make the graph of a guided call with this prompt, if it is not there yet."""
        self._own_blend()
        self._guiding = True
        try:
            self._graph(self.current_prompt_len)
        finally:
            self._guiding = False

    def _own_blend(self):
        if self._blend is None:
            actions = self._buffers["a_x"].view(torch.float32).view(-1, P.ACTION_VALUES)[:self.chunk_size]
            self._blend = _rtc.Blend(actions, self._num_steps)
        return self._blend

    def _graph(self, tokens: int, *, state=None):
        if not self._guiding:
            return super()._graph(tokens, state=state)
        key = f"{tokens}, guided"
        if key not in self._prompt_pipeline_cache:
            self._prompt_pipeline_cache[key] = self._guided_graph(tokens)
        return self._prompt_pipeline_cache[key][0]

    def _guided_graph(self, tokens: int) -> tuple:
        """The native ``policy`` as the native ``_graph`` records it, into a graph with the blend behind every step."""
        kernels, stream, blend, host = self._kernels, self._stream, self._blend, self._host
        buffers = {name: t.data_ptr() for name, t in self._buffers.items()}

        def behind(graph, node, step):
            def launch(_stream):
                with torch.cuda.stream(stream):
                    blend.step(step)

            node = graph.add_captured(launch, stream=stream.cuda_stream, after=[node])
            # the next kernel starts early behind a kernel, which a captured node is not: one that does nothing
            return graph.add(kernels["copy"], after=[node], grid=(1, 1, 1), count=0, input=buffers["inputs"],
                             output=buffers["inputs"])

        layout = self._pipeline.Layout(tokens, self.chunk_size)
        graph = GuidedGraph(kernels[f"{layout.expert}_decode"], behind)
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(self.device):
            tables = self._tables(layout, self.device)
            self._pipeline.policy(
                graph, kernels, buffers, self._arguments, {name: t.data_ptr() for name, t in tables.items()}, layout,
                host={"inputs": host.input_address(0), "actions": host.output_address, "done": host.done_address})
            if graph.steps != blend.steps:
                raise RuntimeError(f"the native call ends {graph.steps} denoising steps, expected {blend.steps}")
            graph.build()
            torch.cuda.synchronize()
            self._prime()
        return graph, tables

    # ── the gains as a calibration ──

    @property
    def holds_calibration(self) -> bool:
        return self.calibrated

    @serialized
    def calibrate_samples(self, samples, *, percentile: float = 100.0) -> None:
        """Measure the gains on every sample (``image_tensors`` and ``prompt_tokens`` each). They come from the largest
        value of all, as natively: 99.9, which a host passes when it is told nothing, means the same."""
        from flash_rt.frontends.torch._pi05_fused_nvfp4_weights import measure

        if percentile not in (100.0, 99.9):
            raise ValueError("the fused pipeline calibrates to the largest value of all samples: percentile must be "
                             f"100.0 (or the default, 99.9), got {percentile}")
        samples = list(samples)
        if not samples:
            raise ValueError("calibrate_samples needs at least one sample")
        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", enabled=False), \
                torch.cuda.device(self.device):
            seen = [(pictures_of_8_bits(s["image_tensors"]), np.asarray(s["prompt_tokens"], np.int64)) for s in samples]
            self._take(measure(self._checkpoint, seen))
        self._how = {"method": "largest", "samples": len(samples)}

    def _take(self, gains: dict) -> None:
        """Compute with ``gains`` from here on."""
        self._stream.synchronize()
        self._prompt_pipeline_cache.clear()         # the graphs have the addresses of the constants before
        self._arguments = self._weights.arguments(gains)
        self.gains, self.calibrated = gains, True

    def _identity(self) -> dict:
        if self._digest is None:
            self._digest = digest(self._source)
        return {"model": "pi05", "frontend": self.native.__name__, "weights": self._digest}

    def calibration_state(self) -> dict:
        if not self.calibrated:
            raise RuntimeError("calibration_state needs a calibration")
        if self.calibration_provisional:
            raise RuntimeError("only blank images have been seen: no calibration on a real observation yet")
        return {"format": self.CALIBRATION_FORMAT, "identity": self._identity(), "gains": self.gains, **self._how}

    @serialized
    def load_calibration_state(self, state: dict) -> None:
        if state.get("format") != self.CALIBRATION_FORMAT or not isinstance(state.get("gains"), dict):
            raise ValueError("not a calibration of the fused Pi0.5 pipeline")
        mine, theirs = self._identity(), state.get("identity", {})
        for key, value in mine.items():
            if theirs.get(key) != value:
                raise ValueError(f"calibration was measured with {key}={theirs.get(key)!r}; "
                                 f"this frontend has {key}={value!r}")
        gains = json.loads(json.dumps(state["gains"]))          # its own, whatever the caller does with the dict
        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", enabled=False), \
                torch.cuda.device(self.device):
            self._take(gains)
        self._how, self.calibration_provisional = {key: state.get(key) for key in ("method", "samples")}, False


def pictures_of_8_bits(views: torch.Tensor) -> torch.Tensor:
    """Views in [-1, 1] as the 8-bit pictures the kernels read."""
    if tuple(views.shape) != (P.VIEWS, P.SIDE, P.SIDE, 3):
        raise Unsupported(f"views shaped {tuple(views.shape)}; the fused pipeline takes {(P.VIEWS, P.SIDE, P.SIDE, 3)}")
    return ((views.float() + 1) * 127.5).round_().clamp_(0, 255).to(torch.uint8)


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The fused Pi0.5 frontend class ``native`` as a host drives it."""
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4

    if not (isinstance(native, type) and issubclass(native, Pi05TorchFrontendRtxFusedNvfp4)):
        raise TypeError(f"{native!r} is not a fused Pi0.5 frontend")
    return type(f"Host{native.__name__}", (HostFusedMixin, native), {"__module__": __name__, "native": native})
