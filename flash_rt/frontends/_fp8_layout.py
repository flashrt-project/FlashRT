"""Shared FP8 layout selection for frontends."""

from __future__ import annotations

from typing import Optional


def select_fp8_layout(hardware: Optional[str], fp8_layout: Optional[str], kernels=None) -> str:
    """Choose the FP8 weight layout used by RTX frontend kernels.

    ``kn`` is the existing SM120 path: weights are stored as [K,N] and use
    ``fp8_nn_dev``. ``nk`` is the SM89 and SM90 path: weights are stored
    as [N,K] and use ``fp8_nt_dev`` (cuBLASLt rejects the FP8 no-transpose
    descriptor on both). On SM120 a frontend that packs both passes its
    ``kernels``: where the loaded cuBLASLt has no FP8 kernels for [K,N]
    weights (cuBLASLt 12, the CUDA 12.8 wheels) it gets ``nk``.
    """
    if fp8_layout is not None:
        if fp8_layout not in ("kn", "nk"):
            raise ValueError(f"fp8_layout must be 'kn' or 'nk', got {fp8_layout!r}")
        return fp8_layout

    def sm120_layout():                     # the library is asked only on SM120
        return "nk" if kernels is not None and not kn_available(kernels) else "kn"

    if hardware in ("rtx_sm89", "rtx_sm90"):
        return "nk"
    if hardware == "rtx_sm120":
        return sm120_layout()
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            if (major, minor) in ((8, 9), (9, 0)):
                return "nk"
            if major == 12:
                return sm120_layout()
    except Exception:
        pass
    return "kn"


def kn_available(kernels) -> bool:
    """Whether ``kernels``' cuBLASLt has FP8 kernels for ``[K, N]`` weights on
    this GPU (a build without the query is taken to have them)."""
    probe = getattr(kernels, "fp8_kn_available", None)
    if probe is None:
        return True
    if probe not in _KN:
        _KN[probe] = bool(probe())
    return _KN[probe]


_KN: dict = {}


class Fp8WeightsNK:
    """A ``GemmRunner`` whose FP8 weights are stored ``[N, K]``.

    A pipeline written for ``[K, N]`` weights calls ``fp8_descale_fp16``; here
    that call runs ``fp8_nt_dev_fp16`` with the same arguments (activation,
    weight, output, M, N, K, activation scale, weight scale, stream), the
    weight pointer being the ``[N, K]`` tensor, and likewise the row-count
    entries (``fp8_descale_fp16_at`` and the ``at_*`` queries by kind). The
    other ``[K, N]`` FP8 entries (``fp8_nn_*``) have no twin here and are
    refused; everything else is the runner's."""

    _TWINS = {"fp8_descale_fp16": "fp8_nt_dev_fp16", "fp8_descale_fp16_at": "fp8_nt_dev_fp16_at"}
    _KINDS = {"fp8_descale_fp16": "fp8_nt_dev_fp16"}

    def __init__(self, runner):
        self.runner = runner

    def __getattr__(self, name):
        if name == "runner":                      # not set yet (copy, unpickling)
            raise AttributeError(name)
        if name.startswith(("fp8_nn", "autotune_fp8_nn")):
            raise AttributeError(f"{name} takes FP8 weights stored [K, N]; this runner's are [N, K]")
        return getattr(self.runner, self._TWINS.get(name, name))

    def _kind(self, kind):
        if kind.startswith("fp8_nn"):
            raise ValueError(f"the at_* kind {kind!r} takes FP8 weights stored [K, N]; this runner's are [N, K]")
        return self._KINDS.get(kind, kind)

    def at_config(self, kind, *args):
        return self.runner.at_config(self._kind(kind), *args)

    def at_runs(self, kind, *args):
        return self.runner.at_runs(self._kind(kind), *args)

    def at_match(self, kind, *args):
        return self.runner.at_match(self._kind(kind), *args)


def fp8_runner(runner, layout: str):
    """``runner`` for FP8 weights of ``layout``."""
    if layout == "kn" or isinstance(runner, Fp8WeightsNK):
        return runner
    return Fp8WeightsNK(runner)


def to_nk(weight):
    """A ``[K, N]`` FP8 weight as ``[N, K]``: the same bytes, transposed."""
    import torch

    if weight.element_size() != 1:
        raise TypeError(f"an FP8 weight has one-byte elements, got {weight.dtype}")
    return weight.view(torch.uint8).t().contiguous().view(weight.dtype)


def out_slice(weight, layout: str, lo: int, hi: int):
    """The output columns ``lo:hi`` of an FP8 weight of ``layout``, contiguous."""
    return (weight[:, lo:hi] if layout == "kn" else weight[lo:hi]).contiguous()
