"""BF16 Pi0.5 execution on Radeon Pro W7900D."""

import os
from functools import lru_cache

import numpy as np
import torch

from flash_rt.amd.hardware.capabilities_rdna import RDNA3

from .pipeline import PATCHES_PER_VIEW, Pi05PipelineRdna


def enabled(caps, *, num_views, num_steps, chunk_size, cache_frames):
    if caps is not RDNA3 or num_steps != 10 or cache_frames != 1:
        return False
    if (num_views, chunk_size) not in ((2, 10), (3, 50)):
        return False
    # Preserve explicit requests for the existing GEMM policy.
    if (os.getenv("FLASHRT_RDNA35_HIP_SMALLM", "1") != "1"
            or "FLASHRT_RDNA35_GEMM_AUTOTUNE" in os.environ
            or "FLASHRT_RDNA35_GEMM_ALGOS" in os.environ):
        return False
    # Several workstation and gaming cards share the same ISA. Check the
    # device on which the frontend will actually allocate its tensors.
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (props.name == "AMD Radeon Pro W7900D"
            and props.gcnArchName.split(":", 1)[0] == caps.gpu_arch)


def tokenizer_cache():
    # Cache only the processors for this frontend. Always tokenize the
    # current state, including updates with an unchanged prompt length.
    @lru_cache(maxsize=2)
    def create(factory, **kwargs):
        return factory(**kwargs)

    return create


def validate_patch(weights):
    # Flattening loses the channel count and kernel geometry checked by conv2d.
    weight = weights["vision_patch_embedding_w"]
    bias = weights["vision_patch_embedding_b"]
    if weight.shape != (1152, 3, 14, 14) or bias.shape != (1152,):
        raise ValueError(
            "W7900D SigLIP patch projection expects OIHW (1152, 3, 14, 14) "
            f"and bias (1152,), got {tuple(weight.shape)} and {tuple(bias.shape)}")


class ImageUpload:
    """Stage validated uint8 views in one transfer before graph replay."""

    def __init__(self, out):
        self.host = torch.empty(out.shape, device="cpu", dtype=torch.uint8, pin_memory=True)
        self.array = self.host.numpy()
        self.pixels = torch.empty_like(out, dtype=torch.uint8)
        self.indices = torch.empty_like(out, dtype=torch.int32)
        # Use the original CPU arithmetic, including rounding near pixel 127.
        values = np.arange(256, dtype=np.float32) / 127.5 - 1.0
        self.lut = torch.from_numpy(values).to(out.dtype).to(out.device)

    def copy(self, out, images):
        for index, image in enumerate(images):
            np.copyto(self.array[index], image)
        # Complete the upload before reusing host storage, even on a failed frame.
        self.pixels.copy_(self.host)
        self.indices.copy_(self.pixels)
        torch.index_select(self.lut, 0, self.indices.view(-1), out=out.view(-1))


def load_weight(name, value):
    if name == "embedding_weight":
        # Lookup runs before capture. Transfer only the embedded prompt.
        return value
    return value.to("cuda").contiguous()


def load_weights(cpu_weights, kernels, max_prompt_len):
    validate_patch(cpu_weights)
    gate = cpu_weights.pop("encoder_ffn_gate_w")
    up = cpu_weights.pop("encoder_ffn_up_w")
    merged = torch.cat((gate.to("cuda"), up.to("cuda")), dim=-1)
    del gate, up
    weights = {k: load_weight(k, v) for k, v in cpu_weights.items()}
    weights["encoder_ffn_gate_up_w"] = merged
    return weights


class Pi05PipelineW7900d(Pi05PipelineRdna):
    """Keep the shared layer traversal, with a matrix multiply for patch extraction."""

    def _vision_patch(self, images_nhwc):
        # SigLIP has non-overlapping 14x14 patches. Flatten CHW within
        # each patch to match the convolution reduction and BF16 bias add.
        # The first block overwrites vision_norm before reading it.
        rows = self.num_views * PATCHES_PER_VIEW
        x = self.buf["vision_norm"].view(-1)[:rows * 588].view(rows, 588)
        patches = images_nhwc.view(self.num_views, 16, 14, 16, 14, 3).permute(0, 1, 3, 5, 2, 4)
        x.view_as(patches).copy_(patches)
        weight = self.w["vision_patch_embedding_w"].flatten(1)
        out = self.buf["vision_x"]
        torch.mm(x, weight.t(), out=out.view(rows, -1))
        out.add_(self.w["vision_patch_embedding_b"])
        self._save("patch", out.view(self.num_views, 16, 16, -1).permute(0, 3, 1, 2))
        out.add_(self.w["vision_position_embedding"])
