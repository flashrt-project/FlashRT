"""The fused Pi0.5 frontend for the RTX 4090 as a host drives it (:mod:`flash_rt.frontends.torch.pi05_rtx_fused_sm89`).

:class:`HostFusedSm89Mixin` has the interface :mod:`flash_rt.hosts.lerobot.pi05` drives. The pipeline measures its
scales as it runs, so there is no calibration to hold; and it computes all denoising steps in one launch, so there is
no place between two of them for real-time chunking.
"""

from __future__ import annotations

import functools

import torch

from flash_rt.hosts.lerobot._attach import Unsupported
from flash_rt.hosts.lerobot._pi05_fused import pictures_of_8_bits, statistics_of_one
from flash_rt.models.pi05 import pipeline_rtx_fused_sm89 as P

OTHERS = "(the other precisions take it)"
RTC = "real-time chunking; the fused pipeline for the RTX 4090 computes all denoising steps in one launch"


def refusal(*, views: int, chunk_size: int, rtc: bool = False) -> "str | None":
    """What the pipeline does not compute, of a policy with ``views`` cameras."""
    if views < P.VIEWS:
        return f"{views} camera; the fused pipeline takes {P.VIEWS}"
    if chunk_size != P.HORIZON:
        return f"a chunk_size of {chunk_size}; the fused pipeline for the RTX 4090 computes {P.HORIZON} actions"
    return RTC if rtc else None


class HostFusedSm89Mixin:
    holds_calibration = True                # it needs none
    calibration_provisional = False

    def __init__(self, weights, **kwargs):
        with statistics_of_one() as directory:
            super().__init__(directory, weights=weights, **kwargs)
        self.norm_stats = None

    def effective_precision(self) -> dict:
        return {"fp8": False, "int8": True, "prefix": "int8", "decoder": "int4", "decoder_kernel": "fused"}

    def set_num_views(self, views: int) -> None:
        if views != self.num_views:
            raise Unsupported(f"{views} camera views in the batch; the fused pipeline takes {self.num_views} "
                              "(the other precisions take any number)")

    def set_prompt_tokens(self, token_ids, *, per_frame: bool = True) -> None:
        """The prompt of the calls from here on. A length seen for the first time takes the making of its graph."""
        if len(token_ids) > self.max_prompt_len:
            raise Unsupported(f"a prompt of {len(token_ids)} tokens, the robot's state among them; the fused pipeline "
                              f"for the RTX 4090 takes {self.max_prompt_len} {OTHERS}")
        super().set_prompt_tokens(token_ids)

    def infer_normalized(self, observation: dict, *, noise, guidance=None) -> torch.Tensor:
        """The normalised actions [10, 32] for ``image_tensors``, views [2, 224, 224, 3] in [-1, 1]."""
        if guidance is not None:
            raise Unsupported(f"{RTC} {OTHERS}")
        if not self.current_prompt_len:
            raise RuntimeError("set_prompt_tokens comes first")
        host = self._host
        # Both wait for what the caller's stream had to do.
        torch.from_numpy(host.pictures).copy_(pictures_of_8_bits(observation["image_tensors"]))
        host.noise.copy_(noise)
        host.done[0] = 0
        try:
            self._graph(self.current_prompt_len).launch(self._stream.cuda_stream)
            self._await_done()
        except BaseException:               # an interrupt too: the graph may still use the host memory
            self._stream.synchronize()
            raise
        return torch.from_numpy(host.actions.copy()).to(self.device)

    def prepare_guidance(self) -> None:
        raise Unsupported(f"{RTC} {OTHERS}")

    def calibrate_samples(self, samples, *, percentile: float = 100.0) -> None:
        """Nothing: the kernels measure every operand they write."""

    def calibration_state(self) -> dict:
        raise RuntimeError("this pipeline has nothing to calibrate")

    def load_calibration_state(self, state: dict) -> None:
        raise ValueError("this pipeline has nothing to calibrate")


@functools.lru_cache(maxsize=None)
def host_frontend_class(native: type) -> type:
    """The fused Pi0.5 frontend class ``native`` for the RTX 4090 as a host drives it."""
    from flash_rt.frontends.torch.pi05_rtx_fused_sm89 import Pi05TorchFrontendRtxFusedSm89

    if not (isinstance(native, type) and issubclass(native, Pi05TorchFrontendRtxFusedSm89)):
        raise TypeError(f"{native!r} is not the fused Pi0.5 frontend for the RTX 4090")
    return type(f"Host{native.__name__}", (HostFusedSm89Mixin, native), {"__module__": __name__, "native": native})
