"""Bind the Pi0.5 weight layout, input staging and operators together at setup."""

from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import torch

from flash_rt.amd.hardware.capabilities_rdna import RDNA3

from .pipeline import Pi05PipelineRdna


def _load_weights(weights, kernels, max_prompt_len):
    weights["encoder_ffn_gate_up_w"] = torch.cat(
        (weights.pop("encoder_ffn_gate_w"), weights.pop("encoder_ffn_up_w")),
        dim=-1,
    ).contiguous()
    return {
        key: value.to("cuda", non_blocking=False).contiguous()
        for key, value in weights.items()
    }


@dataclass(frozen=True)
class Pi05RdnaProfile:
    make_backends: Callable
    pipeline: type = Pi05PipelineRdna
    load_weights: Callable = _load_weights
    prompt_device: str = "cuda"
    make_tokenizer: Optional[Callable] = None
    image_upload: Optional[Callable] = None


def select_profile(caps, kernels, **config):
    if caps is not RDNA3:
        return Pi05RdnaProfile(caps.make_backends)

    from . import w7900d

    if not w7900d.enabled(caps, **config):
        return Pi05RdnaProfile(caps.make_backends)

    views = config["num_views"]
    if views == 2:
        w7900d.require_kernels(kernels)
    return Pi05RdnaProfile(
        make_backends=partial(w7900d.make_backends, num_views=views),
        pipeline=w7900d.Pi05PipelineW7900d,
        load_weights=partial(w7900d.load_weights, num_views=views),
        prompt_device="cpu",
        make_tokenizer=w7900d.tokenizer_cache(),
        image_upload=w7900d.ImageUpload,
    )
