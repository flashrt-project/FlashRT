"""The fused GR00T N1.7 frontends as a host drives them (:mod:`flash_rt.frontends.torch.groot_n17_rtx_fused`).

The native frontend is made for one prompt layout and makes its weights there. :class:`HostFusedMixin` has the
interface :mod:`flash_rt.hosts.lerobot.groot` drives: :meth:`fork` gives a frontend for another layout over the same
weights, and what the SM120 pipeline takes from its first frame, the two global scales of the cross-attention
operands, is a calibration held as a value: measured on samples, saved, loaded and the same for every layout. The SM89
pipeline keeps nothing from a frame, so there is nothing to hold.
"""

from __future__ import annotations

import functools
import inspect
import sys

import torch

from flash_rt.hosts.lerobot import _rtc
from flash_rt.hosts.lerobot._checkpoint import digest
from flash_rt.models.groot_n17 import pipeline_rtx_fused as P
from flash_rt.runtime.kernel_graph import KernelGraph

OPERANDS = ("text", "image")


def refusal(row: dict) -> "str | None":
    """What in this row (:func:`flash_rt.hosts.lerobot.groot.model_rows`) the fused pipeline does not compute."""
    tokens, images, grids = row["key"]
    try:
        P.check_shapes(views=list(grids), image_tokens=len(images), text_tokens=tokens - len(images))
    except ValueError as exc:
        return str(exc)
    return None


class StepEnds:
    """Mixed in front of a graph the native ``policy`` is recorded into: ``behind(graph, node, step)`` adds what
    follows the kernel that ends a denoising step and returns the node the rest of the call waits for."""

    def __init__(self, last_kernel, behind):
        super().__init__()
        self._last_kernel, self._behind, self.steps = last_kernel, behind, 0

    def add(self, kernel, **arguments):
        node = super().add(kernel, **arguments)
        if kernel is self._last_kernel:
            node = self._behind(self, node, self.steps)
            self.steps += 1
        return node


class GuidedGraph(StepEnds, KernelGraph):
    pass


class HostFusedMixin:
    CALIBRATION_FORMAT = 1

    def __init__(self, *args, steps: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        # shared by every fork: the weights once made, the calibration, the denoising steps
        self._shared = {"weights": None, "scales": None, "how": None, "digest": None, "steps": int(steps)}
        self._construction_keys = frozenset(self.__dict__) | {"_construction_keys"}

    # ── one set of weights for every layout ──

    def fork(self):
        """A frontend for another prompt layout over this one's weights and calibration."""
        child = object.__new__(type(self))
        child.__dict__.update({name: self.__dict__[name] for name in self._construction_keys})
        child.latency_records = []
        return child

    def _make_weights(self, position: torch.Tensor, steps: int) -> None:
        if self._shared["weights"] is None:
            before = dict(self.__dict__)
            super()._make_weights(position, steps)
            self._shared["weights"] = {name: value for name, value in self.__dict__.items()
                                       if name not in before or before[name] is not value}
        self.__dict__.update(self._shared["weights"])
        self._weights = dict(self._weights)         # the addresses of this layout's scales are written into it

    def set_prompt(self, *, aux: dict, prompt: "str | None" = None) -> None:
        self._blend = None
        super().set_prompt(aux=aux, prompt=prompt, num_inference_timesteps=self._shared["steps"])
        if self._keeps_scales and self._shared["scales"] is not None:
            for name, scale in zip(OPERANDS, self._operand_scales):
                scale.fill_(self._shared["scales"][name])
            self._image_alpha.copy_(self._operand_scales[1] * self._image_kv[3])

    # ── a chunk that continues the one before (flash_rt.hosts.lerobot._rtc) ──

    _blend, _guiding = None, False

    def infer(self, state_normalized, *, guidance=None, **kwargs):
        """The native call; with ``guidance`` its graph has a blend behind every denoising step."""
        if guidance is None:
            return super().infer(state_normalized, **kwargs)
        blend = self._own_blend()
        torch.cuda.current_stream(self.device).wait_stream(self._stream)        # the call before may still read it
        blend.load(guidance, kwargs["initial_noise"].reshape(blend.state.shape).to(self.device))
        self._guiding = True
        try:
            return super().infer(state_normalized, **kwargs)
        finally:
            self._guiding = False

    def prepare_guidance(self) -> None:
        """Make that graph, if it is not there yet."""
        self._own_blend()
        self._guiding = True
        try:
            self._graph("device")
        finally:
            self._guiding = False

    def _own_blend(self):
        if self._blend is None:
            self._blend = _rtc.Blend(self._buffers["actions"].view(P.HORIZON, P.ACTION_VALUES), self._shared["steps"])
        return self._blend

    def _graph(self, source: str):
        if not self._guiding:
            return super()._graph(source)
        name = f"{source}, guided"
        if name not in self._graphs:
            self._graphs[name] = self._guided_graph(source)
        return self._graphs[name]

    def _guided_graph(self, source: str):
        """The native ``policy`` as the native ``_graph`` records it, into a graph that puts the blend behind every
        denoising step."""
        if source == "host":
            raise RuntimeError("a call with guidance has its inputs on the device")
        kernels, stream, blend = self._kernels, self._stream, self._blend

        def behind(graph, node, step):
            def launch(_stream):
                with torch.cuda.stream(stream):
                    blend.step(step)

            node = graph.add_captured(launch, stream=stream.cuda_stream, after=[node])
            if "clear_tile_words" in kernels:
                # the next step starts early behind a kernel, which a captured node is not: one that does nothing
                node = graph.add(kernels["clear_tile_words"], after=[node], count=0,
                                 words=self._buffers.pointers["v_tile_words"])
            return node

        policy = sys.modules[type(self).native.__module__].P.policy
        arguments = {"frame": source == "device"}
        if "captured" in inspect.signature(policy).parameters:
            arguments.update(captured=self._captured(), stream=stream.cuda_stream)
        with torch.cuda.device(self.device):
            graph = GuidedGraph(kernels["action_decode_out"], behind)
            policy(graph, kernels, self._buffers.pointers, self._weights, self._dims, **arguments)
            if graph.steps != blend.steps:
                raise RuntimeError(f"the native call ends {graph.steps} denoising steps, expected {blend.steps}")
            graph.build()
            if "clear_tile_words" in kernels:
                self._prime()
            torch.cuda.synchronize()
        return graph

    # ── the two scales as a calibration ──

    @property
    def _keeps_scales(self) -> bool:
        return self._DIT_QUANT == "nvfp4_fused"

    @property
    def holds_calibration(self) -> bool:
        return self._shared["scales"] is not None or not self._keeps_scales

    def calibrate_samples(self, samples, *, percentile: float = 99.9, num_inference_timesteps: "int | None" = None):
        """Measure the scales on every sample (an aux dict each); of several, each scale is their ``percentile``."""
        import numpy as np

        from flash_rt.core.calibration import accumulate_amax

        samples = list(samples)
        if not samples:
            raise ValueError("calibrate_samples needs at least one sample")
        if not self._keeps_scales:
            return
        self._shared["scales"], previous = None, self._shared["scales"]
        try:
            measured = []
            for aux in samples:
                probe = self.fork()
                probe.set_prompt(aux=aux)
                measured.append(torch.cat(probe._operand_scales).tolist())
        except BaseException:
            self._shared["scales"] = previous
            raise
        final = measured[0] if len(measured) == 1 else accumulate_amax(
            [np.asarray(m, np.float32) for m in measured], percentile=percentile).tolist()
        self._shared["scales"] = dict(zip(OPERANDS, map(float, final)))
        self._shared["how"] = {"method": "single_sample" if len(samples) == 1 else "percentile",
                               "samples": len(samples), "percentile": None if len(samples) == 1 else float(percentile)}

    def _identity(self) -> dict:
        if self._shared["digest"] is None:
            self._shared["digest"] = digest(self._weights_mapping)
        return {"model": "groot_n17", "frontend": type(self).native.__name__, "embodiment_tag": self.embodiment_tag,
                "weights": self._shared["digest"]}

    def calibration_state(self) -> dict:
        if not self._keeps_scales:
            raise RuntimeError("this pipeline has nothing to calibrate")
        if self._shared["scales"] is None:
            raise RuntimeError("calibration_state needs a calibration")
        return {"format": self.CALIBRATION_FORMAT, "identity": self._identity(),
                "scales": dict(self._shared["scales"]), **self._shared["how"]}

    def load_calibration_state(self, state: dict) -> None:
        if not self._keeps_scales:
            raise ValueError("this pipeline has nothing to calibrate")
        if state.get("format") != self.CALIBRATION_FORMAT or set(state.get("scales") or ()) != set(OPERANDS):
            raise ValueError("not a calibration of the fused GR00T N1.7 pipeline")
        mine, theirs = self._identity(), state.get("identity", {})
        for key, value in mine.items():
            if theirs.get(key) != value:
                raise ValueError(f"calibration was measured with {key}={theirs.get(key)!r}; "
                                 f"this frontend has {key}={value!r}")
        self._shared["scales"] = {name: float(state["scales"][name]) for name in OPERANDS}
        self._shared["how"] = {key: state.get(key) for key in ("method", "samples", "percentile")}


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The fused GR00T N1.7 frontend class ``native`` as a host drives it."""
    from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused

    if not (isinstance(native, type) and issubclass(native, GrootN17TorchFrontendRtxFused)):
        raise TypeError(f"{native!r} is not a fused GR00T N1.7 frontend")
    return type(f"Host{native.__name__}", (HostFusedMixin, native), {"__module__": __name__, "native": native})
