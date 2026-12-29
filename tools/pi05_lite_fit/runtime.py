"""Resolve the benchmark policy by CUDA capability."""

from __future__ import annotations

def is_thor(use_fa4=False):
    import torch

    thor = torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0)
    if use_fa4 and not thor:
        raise ValueError("--use-fa4 is only available on Thor")
    return thor


def frontend(use_fa4=False):
    if is_thor(use_fa4):
        from flash_rt.frontends.torch.pi05_thor_lite import Pi05TorchFrontendThorLite

        return Pi05TorchFrontendThorLite
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4

    return Pi05TorchFrontendRtxFusedNvfp4


def backend_info(model):
    """Include the Thor GEMM binary alongside the kernels in flash_rt_kernels."""
    if not hasattr(model, "use_fa4"):
        return {}
    from flash_rt import flash_rt_pi05_thor
    from flash_rt.frontends.torch import _pi05_thor_lite_weights
    from flash_rt.models.pi05 import pipeline_thor_lite
    from flash_rt.models.pi05.adaptive import digest

    return {
        "thor_kernels_sha256": digest(flash_rt_pi05_thor.__file__),
        "thor_pipeline_sha256": digest(pipeline_thor_lite.__file__),
        "thor_weights_sha256": digest(_pi05_thor_lite_weights.__file__),
        "use_fa4": model.use_fa4,
    }
