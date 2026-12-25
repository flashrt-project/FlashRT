"""BF16 Pi0.5 execution on Radeon Pro W7900D."""

import os
from functools import lru_cache

import numpy as np
import torch

from flash_rt.amd.hardware.capabilities_rdna import RDNA3
from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend, Rdna3GemmBackend

from . import encoder_geglu
from .pipeline import ENC_HD, PATCHES_PER_VIEW, Pi05PipelineRdna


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


_PREFIX_WEIGHTS = (
    "vision_attn_qkv_w", "vision_attn_o_w", "vision_ffn_up_w", "vision_ffn_down_w",
    "encoder_attn_qkv_w", "encoder_attn_o_w", "encoder_ffn_down_w",
)


def load_weight(name, value):
    if name == "embedding_weight":
        # Lookup runs before capture. Transfer only the embedded prompt.
        return value
    value = value.to("cuda").contiguous()
    if name in _PREFIX_WEIGHTS:
        # Keep the converter's logical K x N shape, but store N x K.
        return value.mT.contiguous().mT
    return value


def load_weights(cpu_weights, kernels, max_prompt_len, *, num_views):
    validate_patch(cpu_weights)
    gate = cpu_weights.pop("encoder_ffn_gate_w")
    up = cpu_weights.pop("encoder_ffn_up_w")
    # Three views already have 768 image tokens, outside the packed kernel.
    if num_views == 2 and encoder_geglu.supported(kernels, max_prompt_len):
        merged = encoder_geglu.load_layers(gate, up)
    else:
        merged = torch.cat((gate.to("cuda").mT, up.to("cuda").mT), dim=1).mT
    del gate, up
    weights = {k: load_weight(k, v) for k, v in cpu_weights.items()}
    weights["encoder_ffn_gate_up_w"] = merged
    return weights


class PrefixGemm(Rdna3GemmBackend):
    """Use an exact-shape heuristic without timing different reductions at first use."""

    def __init__(self, kernels, dtype):
        super().__init__(kernels, dtype, native_nt=True, autotune=False)
        self._prepared_rows = set()

    def _prepare_down(self, rows):
        # hipBLASLt swaps N and M. Down has 16 column tiles, so six
        # 96-row tiles give 96 workgroups. Prefer a smaller row tile
        # past that boundary. SIA1 selects the measured long-K variant.
        prefer = self._runner.prefer_bf16_nt
        if rows <= 6 * 96:
            prefer(rows, 2048, 16384, "_MT128x96x32_", "_SIA1_")
        else:
            prefer(rows, 2048, 16384, "_MT128x80x32_")
        self._prepared_rows.add(rows)

    def linear(self, out, x, weight, bias=None, *, weight_transposed=False,
               reference_rows=None):
        if not weight_transposed and weight.ndim == 2 and weight.stride() == (1, weight.shape[0]):
            weight = weight.t()
            weight_transposed = True
            rows = x.shape[0]
            if (weight.shape == (2048, 16384) and 513 <= rows <= 712
                    and rows not in self._prepared_rows):
                self._prepare_down(rows)
        return super().linear(out, x, weight, bias, weight_transposed=weight_transposed,
                              reference_rows=reference_rows)


class Pi05PipelineW7900d(Pi05PipelineRdna):
    """Keep the shared layer traversal, with a matrix multiply for patch extraction."""

    def _encoder_geglu(self, hidden, norm, weight, gate_up, gate, up):
        if weight.ndim == 2:
            return super()._encoder_geglu(hidden, norm, weight, gate_up, gate, up)
        rows = norm.shape[0]
        if not self.ops.merged_encoder_ffn or not 513 <= rows <= 712:
            # The ATen comparison path can change providers after loading.
            return super()._encoder_geglu(
                hidden, norm, encoder_geglu.unpack(weight), gate_up, gate, up)
        encoder_geglu.run(self.ops.fvk.pi05_encoder_geglu_rdna3_w7900d,
                          hidden, norm, weight, gate_up)

    def _init_rope(self):
        # OpenPI casts both rotary buffers to BF16 when loading the
        # policy, then promotes them for FP32 phase multiplication.
        dim = torch.arange(0, ENC_HD, 2, dtype=torch.float32, device="cpu")
        freq = (1.0 / (10000 ** (dim / ENC_HD))).to(self.dtype)
        self._positions = torch.arange(self.prefix_capacity + self.chunk_size, device=self.device)
        phase = torch.outer(self._positions.float(), freq.to(self.device, torch.float32))
        self._rope_cos = phase.cos().to(self.dtype)
        self._rope_sin = phase.sin().to(self.dtype)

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


def require_kernels(kernels):
    if not callable(getattr(kernels, "pi05_decoder_w7900d_rdna", None)):
        raise RuntimeError(
            "Missing pi05_decoder_w7900d_rdna. Rebuild with bash scripts/amd/build_amd.sh gfx1100")
    if not callable(getattr(kernels.RdnaGemmRunner, "prefer_bf16_nt", None)):
        raise RuntimeError(
            "Missing prefer_bf16_nt. Rebuild with bash scripts/amd/build_amd.sh gfx1100")


def make_backends(kernels, dtype, *, num_views):
    gemm = DecoderGemm if num_views == 2 else PrefixGemm
    return gemm(kernels, dtype), Rdna3AttentionBackend(kernels)


class DecoderGemm(PrefixGemm):
    """Store each prepared decoder matrix as one tiled N-by-K copy."""

    def prepare_smallm_weight(self, weight):
        # Only the four ten-row projections are tiled. Keep the stock
        # N-by-K transpose for the action residual and other small GEMMs.
        if (self.hip_smallm and weight.shape in ((1024, 2560), (2048, 1024),
                                                (1024, 8192), (4096, 1024))
                and weight.device.type == "cuda" and weight.dtype == self.dtype
                and weight.is_contiguous()):
            k, n = weight.shape
            tiles = weight.t().view(n // 16, 16, k // 16, 16).transpose(1, 2)
            self._smallm_weights[weight.data_ptr()] = (weight, tiles.contiguous())
            return
        super().prepare_smallm_weight(weight)

    def _smallm_gemm(self, out, x, weight_nt, bias=None, *, accumulate=False):
        if weight_nt.ndim == 4:
            rows, inner = x.shape
            columns = out.shape[1]
            if weight_nt.shape != (columns // 16, inner // 16, 16, 16):
                raise ValueError("Pi0.5 W7900D decoder tile geometry mismatch")
            if x.data_ptr() % 32:
                x = x.clone()
            if rows == 10 and bias is None and not accumulate:
                # The frontend normally runs on the active device. Avoid
                # entering a device context for every projection in that case.
                device = x.get_device()
                args = (out.data_ptr(), x.data_ptr(), weight_nt.data_ptr(),
                        rows, columns, inner, torch.cuda.current_stream(device).cuda_stream)
                if device == torch.cuda.current_device():
                    self.fvk.pi05_decoder_w7900d_rdna(*args)
                else:
                    with torch.cuda.device(device):
                        self.fvk.pi05_decoder_w7900d_rdna(*args)
                return
            weight_nt = weight_nt.transpose(1, 2).reshape(columns, inner)
        super()._smallm_gemm(out, x, weight_nt, bias, accumulate=accumulate)
