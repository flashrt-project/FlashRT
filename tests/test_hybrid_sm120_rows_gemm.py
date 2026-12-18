"""Rows GEMM of libflashrt_hybrid_sm120 against an FP64 product of the exactly dequantized weight.

Real checkpoint tensors when FRT_TEST_HYBRID_CKPT names a Qwen3.5-family mixed checkpoint, else synthetic ones
with a wide dynamic range. Every format, rows 1..16, all epilogues, split and unsplit K.
"""
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")

from flash_rt import hybrid_sm120 as hy
from flash_rt.models.qwen3_5.reference_torch import Checkpoint, dequant_fp8, dequant_nvfp4

CKPT = os.environ.get("FRT_TEST_HYBRID_CKPT", "")


def synthetic(fmt, N, K, gen):
    if fmt == hy.NVFP4:
        w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
        # E4M3 block scales over a wide range (incl. subnormals)
        sf = torch.randint(1, 0x7E, (N, K // 16), dtype=torch.uint8, device="cuda", generator=gen).view(torch.float8_e4m3fn)
        return w, sf, 0.37
    if fmt == hy.FP8:
        w = torch.randint(0, 256, (N, K), dtype=torch.uint8, device="cuda", generator=gen)
        w[(w & 0x7F) == 0x7F] = 0x11  # no NaN codes
        return w.view(torch.float8_e4m3fn), None, 0.013
    return (torch.randn(N, K, device="cuda", generator=gen) * 0.05).to(torch.bfloat16), None, 1.0


def real(fmt):
    ck = Checkpoint(CKPT)
    p = ck.prefix + "layers.0."
    if fmt == hy.NVFP4:
        n = p + "mlp.gate_proj"
        return ck.get(n + ".weight", "cuda"), ck.get(n + ".weight_scale", "cuda"), float(ck.get(n + ".weight_scale_2", "cpu"))
    if fmt == hy.FP8:
        n = p + "linear_attn.in_proj_z"
        return ck.get(n + ".weight", "cuda"), None, float(ck.get(n + ".weight_scale", "cpu"))
    return ck.get(p + "linear_attn.in_proj_a.weight", "cuda").repeat(4, 1)[:192], None, 1.0


def dense(fmt, w, sf, scale):
    if fmt == hy.NVFP4:
        return dequant_nvfp4(w, sf, torch.tensor(scale)).double()
    if fmt == hy.FP8:
        return dequant_fp8(w, torch.tensor(scale)).double()
    return w.double()


@pytest.mark.parametrize("fmt", [hy.NVFP4, hy.FP8, hy.BF16])
@pytest.mark.parametrize("R", [1, 3, 8, 11, 16])
@pytest.mark.parametrize("split", [None, 0])
def test_rows_gemm(fmt, R, split):
    gen = torch.Generator(device="cuda").manual_seed(1234 + fmt * 100 + R)
    if CKPT:
        w, sf, scale = real(fmt)
    else:
        N, K = (384, 1024) if fmt != hy.BF16 else (192, 512)
        w, sf, scale = synthetic(fmt, N, K, gen)
    N = w.shape[0]
    K = w.shape[1] * (2 if fmt == hy.NVFP4 else 1)
    pw = hy.pack_segments(fmt, [(w.view(torch.uint8) if fmt != hy.BF16 else w, sf.view(torch.uint8) if sf is not None else None, scale)])
    units = K // hy.UNIT_K[fmt]
    if split == 0 and (16 if R > 8 else 8) * (K + 8) * 2 > 96 * 1024:
        return  # unsplit K does not fit the staged activations: not a valid configuration
    g = hy.RowsGemm(pw, 16, split_k=units if split == 0 else None)
    x = (torch.randn(R, K, device="cuda", generator=gen) * 3).to(torch.bfloat16)
    ref = (x.double() @ dense(fmt, w, sf, scale).t())
    y = torch.empty(R, N, dtype=torch.bfloat16, device="cuda")
    g(x.data_ptr(), K, y.data_ptr(), N, R, hy.EPI_BF16)
    yf = torch.empty(R, N, dtype=torch.float32, device="cuda")
    g(x.data_ptr(), K, yf.data_ptr(), N, R, hy.EPI_F32)
    base = (torch.randn(R, N, device="cuda", generator=gen)).to(torch.bfloat16)
    ya = base.clone()
    g(x.data_ptr(), K, ya.data_ptr(), N, R, hy.EPI_ADD)
    torch.cuda.synchronize()
    err = (yf.double() - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-5, f"fp32 relative error {err}"
    assert (y.float() - ref.to(torch.bfloat16).float()).abs().max().item() <= 0.0079 * ref.abs().max().item()
    want = (base.float() + ref.to(torch.bfloat16).float()).to(torch.bfloat16)
    mism = (ya != want).float().mean().item()
    assert mism < 0.01, f"residual add mismatch fraction {mism}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
