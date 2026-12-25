"""BF16 Pi0.5 GeGLU layout for W7900D prefix rows 513 through 712."""

import os

import torch


PACKED = (1024, 128, 2, 2, 16, 8)


def supported(kernels, max_prompt_len):
    # Pick one layout for the entire lifetime of the pipeline. Every legal
    # prompt must fit, including compact and full-capacity execution.
    return (
        1 <= max_prompt_len <= 200
        and os.getenv("FLASHRT_RDNA35_HIP_ENCODER_FFN", "1") == "1"
        and callable(getattr(kernels, "pi05_encoder_geglu_rdna3_w7900d", None))
    )


def _rotate(tiles, direction, out=None):
    # Each 96-column stripe starts 128 K elements later, modulo 2048.
    # Index both halves of [gate | up] before interleaving their tiles.
    stripe = torch.arange(2048, device=tiles.device).view(2, 1024).t() // 6
    k = torch.arange(128, device=tiles.device)
    index = (k[None, :, None] + direction * 8 * stripe[:, None, :]) % 128
    return torch.gather(tiles, 1, index[..., None, None, None].expand_as(tiles), out=out)


def pack(weight, *, out=None):
    """Preorder Gate and Up fragments for sequential K reads."""
    if weight.shape != (2048, 32768) or weight.dtype != torch.bfloat16:
        raise ValueError("Pi0.5 W7900D GeGLU requires BF16 [2048,32768] weights")
    tiles = weight.t().view(2, 1024, 16, 128, 2, 8).permute(1, 3, 0, 4, 2, 5)
    if out is not None and (out.shape != PACKED or out.dtype != weight.dtype
                            or out.device != weight.device or not out.is_contiguous()):
        raise ValueError("Invalid Pi0.5 W7900D packed weight destination")
    return _rotate(tiles, 1, out)


def unpack(packed):
    """Restore the logical matrix for the split comparison provider."""
    if packed.shape != PACKED or packed.dtype != torch.bfloat16:
        raise ValueError("Invalid Pi0.5 W7900D packed weights")
    tiles = _rotate(packed, -1).permute(2, 0, 4, 1, 3, 5)
    return tiles.contiguous().view(32768, 2048).t()


def load_layers(gate, up):
    # Transpose on device one layer at a time. The final encoder
    # block stops after writing its KV cache.
    if any(w.shape != (18, 2048, 16384) or w.dtype != torch.bfloat16 for w in (gate, up)):
        raise ValueError("Invalid Pi0.5 W7900D encoder weights")
    packed = torch.empty((17, *PACKED), device="cuda", dtype=torch.bfloat16)
    layer = packed.new_empty(32768, 2048)
    for dst, g, u in zip(packed, gate, up):
        layer[:16384].copy_(g.to("cuda").t())
        layer[16384:].copy_(u.to("cuda").t())
        pack(layer.t(), out=dst)
    return packed


def run(kernel, out, x, packed, scratch):
    rows = x.shape[0] if x.ndim == 2 else 0
    if (not 513 <= rows <= 712 or x.shape != (rows, 2048)
            or out.shape != (rows, 16384) or packed.shape != PACKED
            or scratch.numel() < ((rows + 15) // 16) * 16 * 4096
            or x.device.type != "cuda"
            or any(t.dtype != torch.bfloat16 or t.device != x.device
                   or not t.is_contiguous() for t in (out, x, packed, scratch))):
        raise ValueError("Invalid Pi0.5 W7900D GeGLU buffers")
    with torch.cuda.device(x.device):
        kernel(out.data_ptr(), x.data_ptr(), packed.data_ptr(), scratch.data_ptr(),
               rows, torch.cuda.current_stream(x.device).cuda_stream)
