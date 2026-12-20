"""The hybrid library's kernel tests (tests/test_hybrid_sm120_*.py: kernels against PyTorch / FP64 references and their
unfused forms) on SM 8.0 (A100 / A800) against the sm_80 build (libflashrt_hybrid_sm80.so).

SM 8.0 has no FP8 / FP4 conversion and no block-scaled tensor-core format: a test that reaches one of those entries is
skipped (the binding refuses the quantizers by name, the rows FP4 GEMM returns 2 and cuBLASLt older than 12.9 plans
BF16 problems only, 27). Everything else -- the rows GEMMs, attention, DeltaNet, samplers, the certified head, the
drafter kernels -- runs as on SM 12.
"""
import functools
import importlib

import pytest
import torch

from flash_rt.hardware.rtx import hybrid_sm80

ON_SM80 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0) and hybrid_sm80.available()
if ON_SM80:
    hybrid_sm80.bind()

_NEEDS_FP8 = ("SM 8.0 has no FP8 / FP4 conversion", "frt_hy_lt_gemm failed (27)", "frt_hy_rows_fp4 failed (2)")


def _on_sm80(fn):
    @functools.wraps(fn)
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except RuntimeError as e:
            if any(s in str(e) for s in _NEEDS_FP8):
                pytest.skip("needs FP8 / FP4 instructions (not on SM 8.0)")
            raise
    return run


_MODULES = ("test_hybrid_sm120_ops", "test_hybrid_sm120_rows_gemm", "test_hybrid_sm120_decode_fusions",
            "test_hybrid_sm120_prefill", "test_hybrid_sm120_dflash2", "test_hybrid_sm120_cert_head")
for _name in _MODULES:
    _mod = importlib.import_module(_name)
    for _k, _v in vars(_mod).items():
        if _k.startswith("test_") and callable(_v):
            globals()[f"{_k}__{_name[len('test_hybrid_sm120_'):]}"] = _on_sm80(_v)
        elif hasattr(_v, "_pytestfixturefunction") or type(_v).__name__ == "FixtureFunctionDefinition":
            globals()[_k] = _v

pytestmark = pytest.mark.skipif(not ON_SM80, reason="needs an SM 8.0 GPU and libflashrt_hybrid_sm80.so")


def test_rows_fp4_refuses_sm80():
    """The warp-level block-scaled MMA does not exist on SM 8.0: the rows FP4 GEMM returns 2 instead of launching."""
    import ctypes
    hy = hybrid_sm80.bind()
    a = hy.RowsFp4Args()
    a.R, a.N, a.K = 1, 16, 64
    assert hy.lib().frt_hy_rows_fp4(ctypes.byref(a), None) == 2


def test_quantizers_refused_by_name():
    hy = hybrid_sm80.bind()
    for name in hybrid_sm80.QUANT_ENTRIES:
        with pytest.raises(RuntimeError, match="SM 8.0 has no FP8 / FP4 conversion"):
            hy.call(name)


@pytest.mark.parametrize("N,K", [(256, 256), (4096, 768), (2048, 4096)])
def test_nvfp4_image_is_the_rows_gemm_weight(N, K):
    """nvfp4_bf16 (the long-row image) holds code x block scale exactly: FP64 products of the image and of the
    oracle's dequantization are equal, and the rows GEMM of the packed weight gives their BF16 rounding."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    from flash_rt.models.qwen3_5.reference_torch import dequant_nvfp4
    g = torch.Generator(device="cuda").manual_seed(N + K)
    w = (torch.randn(N, K, device="cuda", generator=g) * torch.exp(torch.randn(N, K // 16, device="cuda", generator=g))
         .repeat_interleave(16, 1)).to(torch.bfloat16)
    pw = hy.pack_nvfp4(w)
    img = hy.nvfp4_bf16(pw).view(N, K)
    sf = hy.from_blocked(pw.sf, N, K // 16).view(torch.float8_e4m3fn)
    ref = dequant_nvfp4(pw.data.view(N, K // 2), sf, torch.ones((), device="cuda"))
    assert torch.equal(img.float(), ref)
    x = torch.randn(8, K, device="cuda", generator=g).to(torch.bfloat16)
    y = torch.zeros(8, N, dtype=torch.bfloat16, device="cuda")
    hy.Linear([pw], 16, None)(x, y, 8, hy.EPI_BF16)
    exact = ((x.double() @ ref.double().t()) * pw.segments[0][1]).float().to(torch.bfloat16)
    assert (y != exact).float().mean().item() < 2e-3      # FP32 accumulation against FP64: rare last-place flips


@pytest.mark.parametrize("N,K,M", [(4096, 12288, 17), (4096, 12288, 920), (24576, 4096, 64), (4096, 4096, 300)])
def test_long_rows_one_accumulator(N, K, M):
    """Long rows on the exact BF16 image: one FP32 accumulator per output (lt_split_k -1), so the product is the FP64
    product rounded once up to rare last-place flips; the library's default for narrow outputs over a long K (K split,
    partial sums rounded to BF16) moves 40% of the outputs."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    g = torch.Generator(device="cuda").manual_seed(N + K + M)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    pw = hy.pack_nvfp4(w)
    opt = hy.LinearOptions(nvfp4_long="w4a16", fp8_long="w8a16", lt_split_k=-1, lt_nvfp4_from=17)
    lin = hy.Linear([pw], 16, hy.PrefillScratch(1024, K, 4096), opt=opt)
    x = (torch.randn(M, K, device="cuda", generator=g) * torch.exp(0.7 * torch.randn(K, device="cuda", generator=g))
         ).to(torch.bfloat16)
    y = torch.zeros(M, N, dtype=torch.bfloat16, device="cuda")
    lin(x, y, M, hy.EPI_BF16)
    img = hy.nvfp4_bf16(pw).view(N, K)
    exact = ((x[:32].double() @ img.double().t()) * pw.segments[0][1]).float().to(torch.bfloat16)
    assert (y[:32] != exact).float().mean().item() < 1e-2


def _lt_unsplit(hy, w, x, M, N, K, alpha):
    """cuBLASLt's single-accumulator BF16 product bf16(alpha * x . w^T)."""
    import ctypes
    y = torch.zeros(M, N, dtype=torch.bfloat16, device="cuda")
    al = torch.full((1,), alpha, device="cuda")
    a = hy.LtGemmArgs()
    a.format, a.w, a.x, a.ldx, a.alpha = hy.BF16, w.data_ptr(), x.data_ptr(), x.stride(0), al.data_ptr()
    a.M, a.N, a.K, a.y, a.ldy, a.out_f32, a.accumulate, a.split_k = M, N, K, y.data_ptr(), N, 0, 0, -1
    hy._lt(a, torch.cuda.current_stream())
    return y


def _operands(M, N, K):
    g = torch.Generator(device="cuda").manual_seed(M + N + K)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    x = (torch.randn(M + 3, K, device="cuda", generator=g) * torch.exp(0.7 * torch.randn(K, device="cuda", generator=g))
         ).to(torch.bfloat16)
    return w, x


@pytest.mark.parametrize("M,N,K", [(17, 4096, 4096), (100, 130, 256), (920, 4096, 12288), (1024, 12352, 4096),
                                   (333, 10240, 1152 + 128), (64, 24576, 4096)])
def test_gemm_bf16_tiles(M, N, K):
    """The SM80 GEMM keeps one FP32 accumulator per output with k ascending, whatever the tile: every tile (ragged
    edges included) gives the same bits, the FP64 product rounded once up to rare last-place flips, and leaves the
    rows and columns outside M x N alone."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    w, x = _operands(M, N, K)
    sc = torch.full((N,), 0.000648135261144489, device="cuda")
    exact = ((x[:M].double() @ w.double().t()) * sc.double()).float().to(torch.bfloat16)
    first = None
    for tile in (0, 44, 43, 42, 34, 33, 32):
        y = torch.full((M + 3, N + 6), 7.0, dtype=torch.bfloat16, device="cuda")
        hybrid_sm80.gemm_bf16(w, x, y, M, N, K, sc, hy.EPI_BF16, tile)
        assert (y[M:] == 7).all() and (y[:, N:] == 7).all()
        out = y[:M, :N].clone()
        if first is None:
            first = out
            assert (out != exact).float().mean().item() < 1e-2
        assert torch.equal(out, first), tile


@pytest.mark.parametrize("M,N,K", [(920, 4096, 12288), (1024, 12352, 4096), (64, 24576, 4096)])
def test_gemm_bf16_is_the_unsplit_vendor_product(M, N, K):
    """At the prefill shapes the bits are cuBLASLt's unsplit algorithm's (the same single accumulator)."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    w, x = _operands(M, N, K)
    alpha = 0.000648135261144489
    ref = _lt_unsplit(hy, w, x, M, N, K, alpha)
    y = torch.zeros(M, N, dtype=torch.bfloat16, device="cuda")
    hybrid_sm80.gemm_bf16(w, x, y, M, N, K, torch.full((N,), alpha, device="cuda"), hy.EPI_BF16)
    assert torch.equal(y, ref)


def test_gemm_bf16_epilogues():
    """Per-column scales multiply the FP32 accumulator before the one BF16 rounding; FRT_HY_EPI_ADD is the rows GEMM's
    residual form y = bf16(y + bf16(acc * scale)); no scale vector means 1."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    M, N, K = 200, 1024, 2048
    g = torch.Generator(device="cuda").manual_seed(7)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    x = torch.randn(M, K, device="cuda", generator=g).to(torch.bfloat16)
    y = torch.zeros(M, N, dtype=torch.bfloat16, device="cuda")
    y1 = torch.zeros(M, N, dtype=torch.bfloat16, device="cuda")
    hybrid_sm80.gemm_bf16(w, x, y, M, N, K, None, hy.EPI_BF16)
    hybrid_sm80.gemm_bf16(w, x, y1, M, N, K, torch.ones(N, device="cuda"), hy.EPI_BF16)
    assert torch.equal(y, y1)
    sc = torch.rand(N, device="cuda", generator=g) * 0.01 + 1e-4
    acc = x.double() @ w.double().t()
    hybrid_sm80.gemm_bf16(w, x, y, M, N, K, sc, hy.EPI_BF16)
    exact = (acc * sc.double()).float().to(torch.bfloat16)
    assert (y != exact).float().mean().item() < 5e-3          # FP32 accumulation against FP64
    prod = y.clone()
    base = torch.randn(M, N, device="cuda", generator=g).to(torch.bfloat16)
    y = base.clone()
    hybrid_sm80.gemm_bf16(w, x, y, M, N, K, sc, hy.EPI_ADD)
    assert torch.equal(y, (base.float() + prod.float()).to(torch.bfloat16))


@pytest.mark.parametrize("fmt", ["nvfp4", "fp8_rows"])
def test_long_rows_round_like_the_rows_gemm(fmt):
    """hybrid_sm80.Linear: 17 rows (the SM80 GEMM on the exact image) against the same 16 rows on the rows GEMM, both
    epilogues: the same scales and rounding form, so only FP32 summation order differs (rare last-place flips)."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    N, K = 2048, 4096
    g = torch.Generator(device="cuda").manual_seed(11)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    pw = hy.pack_nvfp4(w) if fmt == "nvfp4" else hy.pack_fp8_rows(w)
    opt = hy.LinearOptions(nvfp4_long="w4a16", fp8_long="w8a16", lt_split_k=-1, lt_nvfp4_from=17)
    lin = hybrid_sm80.Linear([pw], 16, hy.PrefillScratch(64, K, N), opt=opt)
    x = torch.randn(17, K, device="cuda", generator=g).to(torch.bfloat16)
    for epi in (hy.EPI_BF16, hy.EPI_ADD):
        base = torch.randn(17, N, device="cuda", generator=g).to(torch.bfloat16)
        ya, yb = base.clone(), base.clone()
        lin(x, ya, 16, epi)
        lin(x, yb, 17, epi)
        assert (ya[:16] != yb[:16]).float().mean().item() < 5e-3
