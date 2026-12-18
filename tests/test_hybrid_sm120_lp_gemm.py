"""Low-precision tensor-core GEMM (prefill) of libflashrt_hybrid_sm120.

1. exactness: against an FP64 product of the dequantized activations (as quantized by frt_hy_quant_rows) and the
   dequantized weights — only FP32 accumulation differs;
2. the quantization error vs the BF16 activations (reported, bounded loosely).
Real checkpoint tensors when FRT_TEST_HYBRID_CKPT is set, else synthetic.
"""
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")

from flash_rt import hybrid_sm120 as hy
from flash_rt.models.qwen3_5.reference_torch import Checkpoint, dequant_fp8, dequant_nvfp4, _E2M1

CKPT = os.environ.get("FRT_TEST_HYBRID_CKPT", "")


def weights(fmt, gen):
    if CKPT:
        ck = Checkpoint(CKPT)
        p = ck.prefix + "layers.0."
        if fmt == hy.NVFP4:
            n = p + "mlp.gate_proj"
            return (ck.get(n + ".weight", "cuda"), ck.get(n + ".weight_scale", "cuda").view(torch.uint8),
                    float(ck.get(n + ".weight_scale_2", "cpu")))
        n = p + "linear_attn.in_proj_z"
        return ck.get(n + ".weight", "cuda").view(torch.uint8), None, float(ck.get(n + ".weight_scale", "cpu"))
    N, K = 384, 1024
    if fmt == hy.NVFP4:
        return (torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=gen),
                torch.randint(1, 0x7E, (N, K // 16), dtype=torch.uint8, device="cuda", generator=gen), 0.37)
    w = torch.randint(0, 256, (N, K), dtype=torch.uint8, device="cuda", generator=gen)
    w[(w & 0x7F) == 0x7F] = 0x11
    return w, None, 0.013


def dense(fmt, w, sf, scale):
    if fmt == hy.NVFP4:
        return dequant_nvfp4(w, sf.view(torch.float8_e4m3fn), torch.tensor(scale)).double()
    return dequant_fp8(w.view(torch.float8_e4m3fn), torch.tensor(scale)).double()


def dequant_x(fmt, xq, xsf, xgs, M, K):
    if fmt == hy.NVFP4:
        lut = _E2M1.to(xq.device).double()
        q = xq[: M * K // 2].view(M, K // 2)
        v = torch.stack([lut[(q & 0xF).long()], lut[(q >> 4).long()]], -1).view(M, K)
        s = xsf[: M * K // 16].view(M, K // 16).view(torch.float8_e4m3fn).double().repeat_interleave(16, 1)
        return v * s * xgs[:M, None].double()
    return xq[: M * K].view(M, K).view(torch.float8_e4m3fn).double() * xgs[:M, None].double()


@pytest.mark.parametrize("fmt", [hy.NVFP4, hy.FP8])
@pytest.mark.parametrize("M", [17, 100, 300])
def test_lp_gemm(fmt, M):
    gen = torch.Generator(device="cuda").manual_seed(fmt * 10 + M)
    w, sf, scale = weights(fmt, gen)
    N = w.shape[0]
    K = w.shape[1] * (2 if fmt == hy.NVFP4 else 1)
    pw = hy.pack_segments(fmt, [(w, sf, scale)])
    ds = hy.DenseScratch(0, max_rows=512, max_k=K)
    lin = hy.Linear([pw], 16, ds)
    x = (torch.randn(M, K, device="cuda", generator=gen) * 2).to(torch.bfloat16)
    x[:, :7] *= 40  # outlier channels
    y = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    yf = torch.empty(M, N, dtype=torch.float32, device="cuda")
    lin(x, yf, M, hy.EPI_F32)
    xq = dequant_x(fmt, ds.xq, ds.xsf, ds.xgs, M, K)
    lin(x, y, M, hy.EPI_BF16)
    torch.cuda.synchronize()
    W = dense(fmt, w, sf, scale)
    ref_q = xq @ W.t()
    ref = x.double() @ W.t()
    err = ((yf.double() - ref_q).abs().max() / ref_q.abs().max()).item()
    assert err < 1e-5, f"vs quantized-activation product: {err}"
    qerr = ((yf.double() - ref).norm() / ref.norm()).item()
    print(f"fmt {fmt} M {M}: exact err {err:.2e}, activation quantization rel L2 {qerr:.3e}")
    assert qerr < (0.12 if fmt == hy.NVFP4 else 0.04)
    assert ((y.double() - ref_q).abs().max() / ref_q.abs().max()).item() < 0.01


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
