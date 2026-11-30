"""FlashRT -- Pi0.5 torch frontend bound to Hopper (SM90, H100).

A target binding of the fused BF16 lowerings
(:class:`~flash_rt.frontends.torch.pi05_rtx_fused.Pi05TorchFrontendRtxFused`):
it names the target, and the build may add the target's own kernel (the
one-launch action-row attention over a thread block cluster,
``-DFLASHRT_ENABLE_PI05_SM90=ON``). The shared frontend picks FP8 whenever
the GPU reports compute capability 8.9 or later, which on SM90 would select
FP8 GEMM kernels and an FP8 weight layout that were never validated there;
BF16 is the one tier validated on SM90, bound here by construction. See
``docs/pi05_sm90.md`` for the supported tuple and the validation gaps.

Usage::

    from flash_rt.frontends.torch.pi05_rtx_sm90 import Pi05TorchFrontendRtxSm90
    fe = Pi05TorchFrontendRtxSm90(checkpoint_dir, num_views=3, chunk_size=50)
    fe.set_prompt("pick up the black bowl and place it on the plate")
    fe.calibrate([observation])   # BF16: warms the buffers, captures the graph
    actions = fe.infer(observation)["actions"]
"""

from __future__ import annotations

from typing import Mapping, Optional

from flash_rt.frontends.torch.pi05_rtx_fused import (  # noqa: F401  (the binding's public names)
    ARITHMETIC_MODES,
    Pi05TorchFrontendRtxFused,
    check_fused_options,
    decoder_passes_selected,
    flow_timesteps_f32,
    frame_value_table,
    time_embedding_f32,
)
from flash_rt.models.pi05.pipeline_rtx_sm90 import Pi05PipelineSm90

HARDWARE = "rtx_sm90"
TARGET_NAME = "SM90 (H100)"


def check_sm90_options(*, environ: Optional[Mapping[str, str]] = None, **options) -> None:
    """:func:`check_fused_options` for this target: refuse every option that
    selects another tier or kernel family, before a checkpoint is read."""
    check_fused_options(target=HARDWARE, target_name=TARGET_NAME, binding="Pi05TorchFrontendRtxSm90",
                        environ=environ, **options)


class Pi05TorchFrontendRtxSm90(Pi05TorchFrontendRtxFused):
    """Pi0.5 on Hopper (SM90): the RTX frontend on its fused BF16 pipeline."""

    _pipeline_cls = Pi05PipelineSm90
    HARDWARE = HARDWARE
    TARGET_NAME = TARGET_NAME
