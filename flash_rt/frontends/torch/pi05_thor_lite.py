"""Torch Pi0.5 Lite inference on NVIDIA Jetson AGX Thor (SM110)."""

from __future__ import annotations

import torch

from flash_rt.frontends.torch import _pi05_thor_lite_weights as thor
from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import _FusedFrontend, _lite_options
from flash_rt.models.pi05.pipeline_thor_lite import Pipeline


class Pi05TorchFrontendThorLite(_FusedFrontend):
    """Run the adaptive Pi0.5 Lite policy on SM110 from a fitted bundle."""

    def __init__(
        self,
        checkpoint_dir,
        num_views=2,
        chunk_size=10,
        num_steps=None,
        vision_pool_factor=1,
        vision_num_layers=None,
        cache_frames=1,
        state_prompt_mode="exact",
        *,
        pi05_lite=None,
        use_fa4=False,
    ):
        if pi05_lite is None:
            raise ValueError("Pi0.5 Thor Lite requires pi05_lite")
        self.use_fa4 = use_fa4
        options = _lite_options(pi05_lite, num_steps, None)
        super().__init__(
            checkpoint_dir,
            num_views=num_views,
            chunk_size=chunk_size,
            num_steps=num_steps,
            vision_pool_factor=vision_pool_factor,
            vision_num_layers=vision_num_layers,
            cache_frames=cache_frames,
            state_prompt_mode=state_prompt_mode,
            **options,
        )

    def _backend(self, *_):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0):
            raise RuntimeError("Pi0.5 Thor Lite needs SM110")
        return Pipeline(self.use_fa4), thor.prompt_tables

    def _make_weights(self, grid):
        return thor.Weights(self._checkpoint, grid, self._lite_store, self._kernels)
