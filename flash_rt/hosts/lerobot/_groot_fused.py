"""The fused GR00T N1.7 frontends as a host drives them (:mod:`flash_rt.frontends.torch.groot_n17_rtx_fused`).

The native frontend is made for one prompt layout and makes its weights there. :class:`HostFusedMixin` has the
interface :mod:`flash_rt.hosts.lerobot.groot` drives: :meth:`fork` gives a frontend for another layout over the same
weights, and what the SM120 pipeline takes from its first frame, the two global scales of the cross-attention
operands, is a calibration held as a value: measured on samples, saved, loaded and the same for every layout. The SM89
pipeline keeps nothing from a frame, so there is nothing to hold.
"""

from __future__ import annotations

import functools

import torch

from flash_rt.models.groot_n17 import pipeline_rtx_fused as P

OPERANDS = ("text", "image")


def refusal(row: dict) -> "str | None":
    """What in this row (:func:`flash_rt.hosts.lerobot.groot.model_rows`) the fused pipeline does not compute."""
    tokens, images, grids = row["key"]
    try:
        P.check_shapes(views=list(grids), image_tokens=len(images), text_tokens=tokens - len(images))
    except ValueError as exc:
        return str(exc)
    return None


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
        super().set_prompt(aux=aux, prompt=prompt, num_inference_timesteps=self._shared["steps"])
        if self._keeps_scales and self._shared["scales"] is not None:
            for name, scale in zip(OPERANDS, self._operand_scales):
                scale.fill_(self._shared["scales"][name])
            self._image_alpha.copy_(self._operand_scales[1] * self._image_kv[3])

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
            self._shared["digest"] = _digest(self._weights_mapping)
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


def _digest(weights) -> str:
    """A digest of the model's tensors: names, shapes, types and the sum of their bits."""
    import hashlib

    h, ints = hashlib.sha256(), {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    for name in sorted(weights.keys()):
        value = weights[name].detach().contiguous()
        total = int(value.view(-1).view(ints[value.element_size()]).sum(dtype=torch.int64)) if value.numel() else 0
        h.update(f"{name}:{tuple(value.shape)}:{value.dtype}:{total};".encode())
    return h.hexdigest()


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The fused GR00T N1.7 frontend class ``native`` as a host drives it."""
    from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused

    if not (isinstance(native, type) and issubclass(native, GrootN17TorchFrontendRtxFused)):
        raise TypeError(f"{native!r} is not a fused GR00T N1.7 frontend")
    return type(f"Host{native.__name__}", (HostFusedMixin, native), {"__module__": __name__, "native": native})
