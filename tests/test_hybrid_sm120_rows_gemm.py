"""GEMMs of libflashrt_hybrid_sm120 on checkpoint-layout weights against FP64 products.

Rows GEMM (R <= 16): exact dequantization, so the reference is the FP64 product of the dequantized weight and the
BF16 activations (only FP32 accumulation and the output rounding differ). Long rows (cuBLASLt): the reference is
the FP64 product of the dequantized weight and the dequantized per-tensor quantized activations; the quantization
error itself is bounded separately.

Real checkpoint tensors when FRT_TEST_HYBRID_CKPT names a Qwen3.5-family mixed checkpoint, else synthetic ones
with a wide dynamic range. Every format; segments with scalar and per-row scales; all epilogues; tiles per block.
"""
import os

import pytest
import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0) or not hy.available(),
    reason="needs an SM 12.0 GPU and libflashrt_hybrid_sm120 (-DFLASHRT_ENABLE_HYBRID_SM120=ON)")
from flash_rt.models.qwen3_5.reference_torch import Checkpoint

CKPT = os.environ.get("FRT_TEST_HYBRID_CKPT", "")
E2M1 = [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]


def synthetic(fmt, N, K, gen):
    if fmt == hy.NVFP4:
        w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
        # E4M3 block scales over a wide range (incl. subnormals)
        sf = torch.randint(1, 0x7E, (N, K // 16), dtype=torch.uint8, device="cuda", generator=gen)
        return w, sf
    if fmt == hy.FP8:
        w = torch.randint(0, 256, (N, K), dtype=torch.uint8, device="cuda", generator=gen)
        w[(w & 0x7F) == 0x7F] = 0x11  # no NaN codes
        return w, None
    return (torch.randn(N, K, device="cuda", generator=gen) * 0.05).to(torch.bfloat16), None


def real(fmt):
    ck = Checkpoint(CKPT)
    p = ck.prefix + "layers.0."
    if fmt == hy.NVFP4:
        n = p + "mlp.gate_proj"
        return ck.get(n + ".weight", "cuda"), ck.get(n + ".weight_scale", "cuda").view(torch.uint8)
    if fmt == hy.FP8:
        return ck.get(p + "linear_attn.in_proj_z.weight", "cuda").view(torch.uint8), None
    return ck.get(p + "linear_attn.in_proj_a.weight", "cuda").repeat(4, 1)[:192].contiguous(), None


def weight(fmt, gen, N, K, kind):
    """A PackedWeight and its FP64 dense value [N, K] (scales included). kind: 'one' (one scalar segment),
    'segs' (three scalar segments), 'rows' (two scalar segments + a per-row one)."""
    if CKPT:
        w, sf = real(fmt)
        N, K = w.shape[0], w.shape[1] * (2 if fmt == hy.NVFP4 else 1)
    else:
        w, sf = synthetic(fmt, N, K, gen)
    if fmt == hy.NVFP4:
        lut = torch.tensor(E2M1, dtype=torch.float64, device="cuda")
        v = torch.stack([lut[(w & 15).long()], lut[(w >> 4).long()]], -1).view(N, K)
        d = v * sf.view(torch.float8_e4m3fn).double().repeat_interleave(16, 1)
    elif fmt == hy.FP8:
        d = w.view(torch.float8_e4m3fn).double()
    else:
        d = w.double()
    q = 128 if fmt == hy.NVFP4 else 16      # NVFP4 segment boundaries: multiples of 128 rows
    b1, b2 = (N // 3) // q * q, (2 * N // 3) // q * q
    if kind == "one":
        segs, rs = [(N, 0.37)], None
    elif kind == "segs":
        segs, rs = [(b1, 0.37), (b2, 0.013), (N, 2.5)], None
    else:
        rs = torch.rand(N, device="cuda", generator=gen) + 0.25
        segs = [(b1, 0.37), (b2, 0.013), (N, None)]
        rs[:b1], rs[b1:b2] = 0.37, 0.013
    scale = torch.empty(N, dtype=torch.float64, device="cuda")
    st = 0
    for e, s in segs:
        scale[st:e] = s if s is not None else rs[st:e].double()
        st = e
    pw = hy.PackedWeight(fmt, hy._flat(w), hy.to_blocked(sf) if sf is not None else None, N, K, segs, row_scale=rs)
    return pw, d * scale[:, None]


@pytest.mark.parametrize("fmt", [hy.NVFP4, hy.FP8, hy.BF16])
@pytest.mark.parametrize("R", [1, 3, 8, 11, 16])
@pytest.mark.parametrize("kind", ["one", "segs", "rows"])
def test_rows_gemm(fmt, R, kind):
    gen = torch.Generator(device="cuda").manual_seed(1234 + fmt * 100 + R)
    pw, W = weight(fmt, gen, 768, 2048, kind)
    K, N = pw.K, pw.N
    x = (torch.randn(R, K, device="cuda", generator=gen) * 2).to(torch.bfloat16)
    ref = x.double() @ W.t()
    # tiles per block x K split across blocks (kb > 1: partial sums through the workspace)
    for tpb, kb in ((0, 0), (1, 1), (2, 1), (4, 1), (4, 2), (2, 3), (1, 2)):
        hy.TPB, hy.KB = tpb, kb
        for epi in (hy.EPI_BF16, hy.EPI_F32, hy.EPI_ADD):
            base = (torch.randn(R, N, device="cuda", generator=gen)).to(torch.bfloat16)
            y = base.clone() if epi == hy.EPI_ADD else torch.zeros(R, N, device="cuda",
                                                                   dtype=torch.float32 if epi == hy.EPI_F32 else torch.bfloat16)
            hy.RowsGemm(pw)(x.data_ptr(), K, y.data_ptr(), N, R, epi)
            want = ref + (base.double() if epi == hy.EPI_ADD else 0)
            err = ((y.double() - want).abs().max() / want.abs().max()).item()
            tol = 1e-5 if epi == hy.EPI_F32 else 1e-2   # BF16 output (ADD: two roundings)
            assert err < tol, (fmt, R, kind, tpb, kb, epi, err)
    hy.TPB, hy.KB = 0, 0
    assert not hy.rows_workspace()[1].any()   # counters left zero


@pytest.mark.parametrize("R", [1, 8, 9, 16])
def test_rows_gemm_long_k(R):
    """Long K (>= 64 chunks): by shape 4 tiles per block and K in two blocks; repeatable bits; == no split."""
    gen = torch.Generator(device="cuda").manual_seed(77 + R)
    N, K = 4096, 8192 * 2
    w, sf = synthetic(hy.NVFP4, N, K, gen)
    pw = hy.PackedWeight(hy.NVFP4, hy._flat(w), hy.to_blocked(sf), N, K, [(N, 0.37)])
    x = (torch.randn(R, K, device="cuda", generator=gen)).to(torch.bfloat16)
    outs = []
    for kb in (0, 0, 1):
        hy.KB = kb
        y = torch.zeros(R, N, device="cuda", dtype=torch.float32)
        hy.RowsGemm(pw)(x.data_ptr(), K, y.data_ptr(), N, R, hy.EPI_F32)
        outs.append(y)
    hy.KB = 0
    assert torch.equal(outs[0], outs[1])
    rel = ((outs[0] - outs[2]).abs().max() / outs[2].abs().max()).item()
    assert rel < 1e-5, rel
    assert not hy.rows_workspace()[1].any()


@pytest.mark.parametrize("fmt", [hy.NVFP4, hy.FP8, hy.BF16])
@pytest.mark.parametrize("R", [17, 40, 300])
@pytest.mark.parametrize("kind", ["one", "segs", "rows"])
def test_long_rows(fmt, R, kind):
    gen = torch.Generator(device="cuda").manual_seed(4321 + fmt * 100 + R)
    pw, W = weight(fmt, gen, 768, 2048, kind)
    K, N = pw.K, pw.N
    # rows of different magnitude (the per-tensor scale must cover them)
    x = (torch.randn(R, K, device="cuda", generator=gen) * (torch.rand(R, 1, device="cuda", generator=gen) * 4 + 0.1)).to(torch.bfloat16)
    scratch = hy.PrefillScratch(max_rows=512, max_k=K, max_rowscaled_n=N)
    lin = hy.Linear([pw], 16, scratch)
    for epi in (hy.EPI_BF16, hy.EPI_ADD, hy.EPI_F32):
        base = torch.randn(R, N, device="cuda", generator=gen).to(torch.bfloat16)
        y = base.clone() if epi == hy.EPI_ADD else torch.zeros(
            R, N, dtype=torch.float32 if epi == hy.EPI_F32 else torch.bfloat16, device="cuda")
        lin(x, y, R, epi)
        # dequantized activations from the scratch
        s = scratch.xscale.double().item()
        if fmt == hy.NVFP4:
            lut = torch.tensor(E2M1, dtype=torch.float64, device="cuda")
            q = scratch.xq[: R * K // 2].view(R, K // 2)
            v = torch.stack([lut[(q & 15).long()], lut[(q >> 4).long()]], -1).view(R, K)
            Rp, Cp = (R + 127) // 128 * 128, (K // 16 + 3) // 4 * 4
            sf = scratch.xsf[: Rp * Cp].view(-1, 32, 4, 4).transpose(1, 2).reshape(Rp // 128, Cp // 4, 128, 4)
            sf = sf.permute(0, 2, 1, 3).reshape(Rp, Cp)[:R, : K // 16].view(torch.float8_e4m3fn).double()
            xd = v * sf.repeat_interleave(16, 1) * s
        elif fmt == hy.FP8:
            Rp, Cp = (R + 127) // 128 * 128, (K // 32 + 3) // 4 * 4
            sf = scratch.xsf[: Rp * Cp].view(-1, 32, 4, 4).transpose(1, 2).reshape(Rp // 128, Cp // 4, 128, 4)
            sf = sf.permute(0, 2, 1, 3).reshape(Rp, Cp)[:R, : K // 32].double()
            xd = scratch.xq[: R * K].view(R, K).view(torch.float8_e4m3fn).double() * torch.exp2(sf - 127).repeat_interleave(32, 1)
        else:
            xd = x.double()
        want = xd @ W.t() + (base.double() if epi == hy.EPI_ADD else 0)
        err = ((y.double() - want).abs().max() / want.abs().max()).item()
        assert err < (1e-5 if epi == hy.EPI_F32 else 1e-2), (fmt, R, kind, epi, err)
        if epi == hy.EPI_BF16:
            qerr = ((xd - x.double()).norm() / x.double().norm()).item()
            assert qerr < {hy.NVFP4: 0.12, hy.FP8: 0.04, hy.BF16: 1e-12}[fmt], (fmt, qerr)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
