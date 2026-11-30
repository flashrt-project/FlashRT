"""FlashRT -- Pi0.5 torch frontend bound to datacenter Ampere (SM80: A100, A800).

A target binding of the fused BF16 lowerings
(:class:`~flash_rt.frontends.torch.pi05_rtx_fused.Pi05TorchFrontendRtxFused`),
with its arithmetic option: ``arithmetic="deploy"`` (the default) or
``arithmetic="train_isomorphic"``, the arithmetic a training engine computes
too (FlashRT-Train's ``cuda_sm80`` target with its aligned settings). SM80
has no thread block clusters: the action rows' attention runs the split and
the backend's attention in ``deploy``, and the stated attention takes its
block-a-tile form at 32 rows in ``train_isomorphic``. BF16 is the tier
validated on SM80, bound by construction. See ``docs/pi05_sm80.md``.

Usage::

    from flash_rt.frontends.torch.pi05_rtx_sm80 import Pi05TorchFrontendRtxSm80
    fe = Pi05TorchFrontendRtxSm80(checkpoint_dir, num_views=2, chunk_size=10,
                                  arithmetic="train_isomorphic")
"""

from __future__ import annotations

from typing import Mapping, Optional

from flash_rt.frontends.torch.pi05_rtx_fused import Pi05TorchFrontendRtxFused, check_fused_options
from flash_rt.models.pi05.pipeline_rtx_fused import Pi05PipelineFused

HARDWARE = "rtx_sm80"
TARGET_NAME = "SM80 (A100 / A800)"


def check_sm80_options(*, environ: Optional[Mapping[str, str]] = None, **options) -> None:
    """:func:`check_fused_options` for this target."""
    check_fused_options(target=HARDWARE, target_name=TARGET_NAME, binding="Pi05TorchFrontendRtxSm80",
                        environ=environ, **options)


class Pi05PipelineSm80(Pi05PipelineFused):
    """The fused BF16 pipeline of the SM80 binding (no cluster kernels in an SM80 build). In train_isomorphic its
    GEMMs run the algorithms FlashRT-Train's cuda_sm80 target pins: chosen at the trainer's reference width of
    8 samples, where the library's choice for a call's own rows may split the inner dimension."""

    ISOMORPHIC_GEMM_SAMPLES = 8


class Pi05TorchFrontendRtxSm80(Pi05TorchFrontendRtxFused):
    """Pi0.5 on SM80 (A100 / A800): the RTX frontend on its fused BF16 pipeline."""

    _pipeline_cls = Pi05PipelineSm80
    HARDWARE = HARDWARE
    TARGET_NAME = TARGET_NAME
