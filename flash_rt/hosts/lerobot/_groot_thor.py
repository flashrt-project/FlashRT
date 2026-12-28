"""The native GR00T N1.7 frontends of Thor, fed with frames as a host has them: token ids and pixel values.

The native graph makes the image embeddings from ``pixel_values`` and the text's from ``input_ids`` itself. What a host
needs besides, and :class:`ThorFrames` adds in front of the native class:

* a prompt set from those inputs alone (the native ``set_prompt`` also reads ``pixel_features`` and
  ``llm_input_embeds``, which exist only where the model's own code has run the vision tower);
* the activation maxima measured on such a frame, by the shadow the RTX frontends measure theirs with;
* another prompt of the same layout on the same graph: its token ids are embedded every frame;
* an ``infer`` that takes the frame, and the strided attention library from where this machine's build is.

It reads the native frontends' internals, so a change there is followed here.
"""

from __future__ import annotations

import os

import torch

from flash_rt.frontends.torch.groot_n17_rtx_fp8 import _GrootN17FP8BackboneMixin as _Rtx
from flash_rt.hosts._targets import LIBRARY_VARIABLES


class ThorFrames:
    """In front of ``GrootN17TorchFrontendThorFP8`` (or its NVFP4 action head), behind ``HostGrootMixin``."""

    # what HostGrootMixin asks of a frontend: here the image rows are always made in the graph, by the FP8 ViT, and
    # the backbone's weights stay as they were loaded
    _image_embeds_from_pixels = True
    _own_image_embeds = True
    _image_path_fp16 = False
    _fp8_backbone_nk = False
    _FP8_BACKBONE_LISTS = ()

    # the measurement on one frame, as the RTX frontends make it
    _layout = _Rtx._layout
    _measure_own_amax = _Rtx._measure_own_amax
    _merge_image_rows = _Rtx._merge_image_rows
    _patch_embed_fp16 = _Rtx._patch_embed_fp16
    _use_merger_fp16 = _Rtx._use_merger_fp16

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # made once here, so every fork takes them over (the native code makes them at the first prompt)
        self._derived = {}
        self._use_merger_fp16()
        self._embed_tokens_bf16 = self._embed_tokens_w.to(torch.bfloat16).contiguous()

    def _load_fmha_strided(self) -> None:
        path = os.environ.get(LIBRARY_VARIABLES["libfmha_fp16_strided.so"])
        if not path:
            super()._load_fmha_strided()
            return
        import flash_rt.flash_rt_kernels as fvk

        fvk.load_fmha_strided_library(path)

    def _settle_shadow(self) -> None:
        if self.__dict__.pop("_fp16_shadow_weights", None) is not None:
            torch.cuda.empty_cache()

    def _ensure_act_scales(self, aux: dict) -> None:
        self._calibrate_own_image_embeds(aux)

    def set_prompt(self, *, aux: dict, prompt: "str | None" = None) -> None:
        # of these two only the prompt's length is read when the frame has pixel values and token ids
        absent = torch.zeros(1, aux["input_ids"].shape[-1], 1)
        super().set_prompt(aux={**aux, "pixel_features": absent, "llm_input_embeds": absent}, prompt=prompt)

    def run_backbone_graph(self, aux: dict) -> torch.Tensor:
        ids = aux["input_ids"].reshape(-1).to(self.device)
        self._kbb_llm_base.copy_(self._embed_tokens_bf16[ids])
        return super().run_backbone_graph(aux)

    def infer(self, state_normalized, *, aux: "dict | None" = None, **kwargs):
        if aux is not None:
            self._backbone_features = self.run_backbone_graph(aux)
        return super().infer(state_normalized, **kwargs)
