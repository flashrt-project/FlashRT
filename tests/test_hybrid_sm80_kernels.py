"""The hybrid library's kernel tests (tests/test_hybrid_sm120_*.py: kernels against PyTorch / FP64 references and their
unfused forms) on SM 8.0 (A100 / A800) against the sm_80 build (libflashrt_hybrid_sm80.so).

SM 8.0 has no FP8 / FP4 conversion and no block-scaled tensor-core format: a test that reaches one of those entries is
skipped (the binding refuses the quantizers by name, the rows FP4 GEMM returns 2 and cuBLASLt older than 12.9 plans
BF16 problems only, 27). Everything else -- the rows GEMMs, attention, DeltaNet, samplers, the certified head, the
drafter kernels -- runs as on SM 12.
"""
import contextlib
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


@pytest.mark.parametrize("M,N,K", [(17, 4096, 4096), (100, 136, 256), (920, 4096, 12288), (1024, 12352, 4096),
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
        y = torch.full((M + 3, N + 8), 7.0, dtype=torch.bfloat16, device="cuda")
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


@contextlib.contextmanager
def _long_rows(mode):
    """hybrid_sm80.LONG = mode inside the block (the mode a model would have been loaded with)."""
    was, hybrid_sm80.LONG = hybrid_sm80.LONG, mode
    try:
        yield
    finally:
        hybrid_sm80.LONG = was


@pytest.mark.parametrize("fmt", ["nvfp4", "fp8_rows"])
def test_long_rows_round_like_the_rows_gemm(fmt):
    """hybrid_sm80.Linear in the bf16 mode: 17 rows (the SM80 GEMM on the exact image) against the same 16 rows on
    the rows GEMM, both epilogues: the same scales and rounding form, so only FP32 summation order differs (rare
    last-place flips). In the s8 mode (the default) the 17 rows are the INT8 reading: within a few percent of the
    rows GEMM's, and no BF16 image is made for them."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    N, K = 2048, 4096
    g = torch.Generator(device="cuda").manual_seed(11)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    pack = hy.pack_nvfp4 if fmt == "nvfp4" else hy.pack_fp8_rows
    opt = hy.LinearOptions(nvfp4_long="w4a16", fp8_long="w8a16", lt_split_k=-1, lt_nvfp4_from=17)
    x = torch.randn(17, K, device="cuda", generator=g).to(torch.bfloat16)
    with _long_rows("bf16"):
        lin = hybrid_sm80.Linear([pack(w)], 16, hy.PrefillScratch(64, K, N), opt=opt)
        for epi in (hy.EPI_BF16, hy.EPI_ADD):
            base = torch.randn(17, N, device="cuda", generator=g).to(torch.bfloat16)
            ya, yb = base.clone(), base.clone()
            lin(x, ya, 16, epi)
            lin(x, yb, 17, epi)
            assert (ya[:16] != yb[:16]).float().mean().item() < 5e-3
    with _long_rows("s8"):
        pw = pack(w)
        lin = hybrid_sm80.Linear([pw], 16, hy.PrefillScratch(64, K, N), opt=opt)
        ya = torch.zeros(17, N, dtype=torch.bfloat16, device="cuda")
        yb = torch.zeros(17, N, dtype=torch.bfloat16, device="cuda")
        lin(x, ya, 16, hy.EPI_BF16)
        lin(x, yb, 17, hy.EPI_BF16)
        assert pw.s8_q is not None and getattr(pw, "bf16", None) is None
        err = ((yb[:16].float() - ya[:16].float()).pow(2).sum() / ya[:16].float().pow(2).sum()).sqrt().item()
        assert 0 < err < 0.03


def test_long_row_modes():
    assert hybrid_sm80.LONG in hybrid_sm80.LONG_MODES
    hybrid_sm80.set_long_rows(None)
    hybrid_sm80.set_long_rows(hybrid_sm80.LONG)          # the current mode: nothing to change
    with pytest.raises(ValueError):
        hybrid_sm80.set_long_rows("fp8")


# ---------------------------------------------------------------------------------------------- prefill attention
@pytest.mark.parametrize("R,P", [(64, 0), (37, 300), (200, 900), (917, 1000), (917, 4100), (21, 4000), (33, 2000),
                                 (920, 12000)])
def test_attn_prefill_sm80(R, P):
    """The SM80 prefill attention (32 query rows per block) is the softmax attention of the FP64 reference as closely
    as the library's kernel is (both round the probabilities to BF16 before the value product, relative to another
    running maximum: last places differ, the error does not), with and without a cached prefix, whole and partial
    row tiles, and tiles cut by run boundaries; the counters are left zero; twice the same bits."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    g = torch.Generator(device="cuda").manual_seed(R + P)
    H, KV, D = 16, 4, 256
    T = P + R
    q = torch.randn(R, H * D, device="cuda", generator=g).to(torch.bfloat16)
    k = torch.randn(T, KV, D, device="cuda", generator=g).to(torch.bfloat16)
    v = torch.randn(T, KV, D, device="cuda", generator=g).to(torch.bfloat16)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    items = max(4 * R * H, 2 * sms * 128)
    o_part = torch.full((items * D,), float("nan"), dtype=torch.float32, device="cuda")     # stale scratch: unread
    ml = torch.full((items * 2,), float("nan"), dtype=torch.float32, device="cuda")
    ctr = torch.zeros(((R + 15) // 16) * KV, dtype=torch.int32, device="cuda")
    outs = []
    for entry in ("frt_hy_attn_prefill_sm80", "frt_hy_attn_prefill_sm80", "frt_hy_attn_prefill"):
        out = torch.full((R + 1, H * D + 8), 7.0, dtype=torch.bfloat16, device="cuda")
        hy.call(entry, q.data_ptr(), H * D, k.data_ptr(), v.data_ptr(), out.data_ptr(), out.stride(0), o_part.data_ptr(),
                ml.data_ptr(), ctr.data_ptr(), R, T, H, KV, D, 0, D ** -0.5, torch.cuda.current_stream().cuda_stream, 0)
        assert int(ctr.abs().sum()) == 0
        assert (out[R:] == 7).all() and (out[:, H * D:] == 7).all()
        outs.append(out[:R, : H * D].clone())
    assert torch.equal(outs[0], outs[1])
    ref = torch.empty(R, H, D, device="cuda")
    for h in range(H):                         # a head at a time: FP64 scores of R x T keys
        s = q.double().view(R, H, D)[:, h] @ k.double()[:, h // (H // KV)].t() * D ** -0.5
        s = s.masked_fill(~torch.ones(R, T, dtype=torch.bool, device="cuda").tril(P), float("-inf"))
        ref[:, h] = (torch.softmax(s, -1) @ v.double()[:, h // (H // KV)]).float()
    ref = ref.reshape(R, H * D)
    err = lambda o: (o.float() - ref).abs()
    assert err(outs[0]).max().item() < 3e-2
    assert err(outs[0]).mean().item() <= 1.1 * err(outs[2]).mean().item() + 1e-6   # as close as the library's kernel
    assert (outs[0].float() - outs[2].float()).abs().max().item() < 2e-2


# ---------------------------------------------------------------------------------------------- INT8 long rows
def _s8_reference(x, w, sc):
    """The INT8 long-row arithmetic in PyTorch: (codes, scales) of both activation groups and of the weights, and
    the product before rounding; x [M, K] BF16, w [N, K] BF16, sc [N] the weight's own scales."""
    xf, wf = x.float(), w.float()
    K = xf.shape[1]
    cmax = xf.abs().amax(0)
    idx = torch.sort(-cmax, stable=True).indices[:32].sort().values     # 32 largest, ties to the lower channel
    flag = torch.zeros(K, dtype=torch.bool, device=x.device)
    flag[idx] = True

    def rows(v):
        mx = v.abs().amax(1)
        c127 = torch.full_like(mx, 127.0)   # tensor / tensor: IEEE division (tensor / scalar multiplies by 1 / scalar)
        inv = torch.where(mx > 0, c127 / mx, torch.zeros_like(mx))
        return torch.round(v * inv[:, None]).clamp(-127, 127), mx / c127

    xq, xs = rows(torch.where(flag[None], torch.zeros_like(xf), xf))
    xo, xos = rows(xf[:, idx])
    wq, ws = rows(wf)
    wo, wos = rows(wf[:, idx])
    return dict(idx=idx, xq=xq, xs=xs, xo=xo, xos=xos, wq=wq, ws=ws * sc, wo=wo, wos=wos * sc)


def _s8_inputs(M, N, K, seed):
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    x = (torch.randn(M, K, device="cuda", generator=g) * torch.exp(0.7 * torch.randn(K, device="cuda", generator=g))
         ).to(torch.bfloat16)
    x[:, 7] *= 60                       # a channel far above the rest
    x[min(3, M - 1), 11] = x[0, 13] = 3.0e4   # two channels with the same maximum: the tie goes to the lower one
    pw = hy.PackedWeight(hy.BF16, hy._flat(w), None, N, K, [(N // 2, 0.000648135261144489), (N, 0.0021)])
    return hy, w, x, pw


@pytest.mark.parametrize("M,N,K", [(17, 1024, 4096), (920, 4096, 12288), (333, 2048, 256), (64, 4096, 4096)])
def test_s8_operands(M, N, K):
    """The INT8 operands of a call are the PyTorch form's, bit for bit: the 32 channels of largest magnitude (ties to
    the lower channel, in channel order), each row's two groups quantized with their own maximum / 127, the second
    group's weights per output row; the weight image per output row."""
    hy, w, x, pw = _s8_inputs(M, N, K, M + N + K)
    r = _s8_reference(x, w, hybrid_sm80.scale_vector(pw))
    d = hybrid_sm80.s8_scratch(M, K, N, "cuda")
    hybrid_sm80.s8_operands(x, M, K, d)
    hybrid_sm80.s8_image(pw)
    rc = hy.lib().frt_hy_s8_outlier_weights(pw.s8_wt.data_ptr(), N, d.idx.data_ptr(),
                                            hybrid_sm80.scale_vector(pw).data_ptr(), d.wo.data_ptr(),
                                            d.wos.data_ptr(), torch.cuda.current_stream().cuda_stream)
    assert rc == 0
    i8 = lambda t, rows, cols: t[: rows * cols].view(rows, cols).view(torch.int8).float()
    assert torch.equal(d.idx.long(), r["idx"])
    flag = torch.zeros(K, dtype=torch.uint8, device="cuda")
    flag[r["idx"]] = torch.arange(1, 33, dtype=torch.uint8, device="cuda")
    assert torch.equal(d.flag[:K], flag)
    assert torch.equal(i8(d.xq, M, K), r["xq"]) and torch.equal(d.xs[:M], r["xs"])
    assert torch.equal(i8(d.xo, M, 32), r["xo"]) and torch.equal(d.xos[:M], r["xos"])
    assert torch.equal(i8(d.wo, N, 32), r["wo"]) and torch.equal(d.wos[:N], r["wos"])
    assert torch.equal(pw.s8_q.view(N, K).float(), r["wq"]) and torch.equal(pw.s8_ws, r["ws"])
    assert torch.equal(pw.s8_wt, w.t())


@pytest.mark.parametrize("fmt", ["nvfp4", "fp8"])
@pytest.mark.parametrize("N,K", [(1024, 4096), (24576, 4096), (4096, 12288), (2048, 256)])
def test_s8_second_group_weights_from_the_codes(fmt, N, K):
    """A quantized weight keeps no BF16 image for the INT8 long rows: the second group's weights come from its own
    codes in K-major order (NVFP4 nibbles and block scales, FP8 bytes) and are, bit for bit, what the image gives --
    through the image entry and in the PyTorch form."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    g = torch.Generator(device="cuda").manual_seed(N + K + len(fmt))
    w = torch.randn(N, K, device="cuda", generator=g)
    if fmt == "nvfp4":       # block magnitudes over a wide range: every code and many block scales occur
        pw = hy.pack_nvfp4((w * torch.exp(2 * torch.randn(N, K // 16, device="cuda", generator=g))
                            .repeat_interleave(16, 1)).to(torch.bfloat16))
    else:
        pw = hy.pack_fp8_rows((w * torch.exp(torch.randn(N, 1, device="cuda", generator=g))).to(torch.bfloat16))
    img = hybrid_sm80.bf16_image_of(pw).view(N, K)
    hybrid_sm80.s8_image(pw)
    assert getattr(pw, "bf16", None) is None
    assert pw.s8_wt.numel() == (N * K // 2 if fmt == "nvfp4" else N * K)
    d = hybrid_sm80.s8_scratch(8, K, N, "cuda")
    idx = torch.randperm(K, device="cuda", generator=g)[:32].sort().values
    idx[0], idx[1] = 0, 1                              # both nibbles of a byte, the first block
    idx = idx.sort().values.to(torch.int32)
    sc = hybrid_sm80.scale_vector(pw)
    stream = torch.cuda.current_stream().cuda_stream
    i8 = lambda t: t[: N * 32].view(N, 32).view(torch.int8).clone()
    wt = img.t().contiguous()
    assert hy.lib().frt_hy_s8_outlier_weights(wt.data_ptr(), N, idx.data_ptr(), sc.data_ptr(), d.wo.data_ptr(),
                                              d.wos.data_ptr(), stream) == 0
    wo_img, wos_img = i8(d.wo), d.wos[:N].clone()
    d.wo.zero_(), d.wos.zero_()
    assert hy.lib().frt_hy_s8_outlier_weights_packed(
        pw.s8_wt.data_ptr(), pw.s8_st.data_ptr() if pw.s8_st is not None else None, pw.fmt, N, idx.data_ptr(),
        sc.data_ptr(), d.wo.data_ptr(), d.wos.data_ptr(), stream) == 0
    assert torch.equal(i8(d.wo), wo_img) and torch.equal(d.wos[:N], wos_img)
    v = img[:, idx.long()].float()
    mx = v.abs().amax(1)
    c127 = torch.full_like(mx, 127.0)
    inv = torch.where(mx > 0, c127 / mx, torch.zeros_like(mx))
    assert torch.equal(wo_img.float(), torch.round(v * inv[:, None]).clamp(-127, 127))
    assert torch.equal(wos_img, mx / c127 * sc)


def test_s8_select_all_equal():
    """Equal maxima everywhere: the 32 lowest channels (a threshold bin holding every entry)."""
    x = torch.ones(40, 4096, dtype=torch.bfloat16, device="cuda")
    d = hybrid_sm80.s8_scratch(40, 4096, 16, "cuda")
    hybrid_sm80.s8_operands(x, 40, 4096, d)
    assert d.idx.tolist() == list(range(32))
    assert int(d.flag[:4096].ne(0).sum()) == 32


@pytest.mark.parametrize("M,N,K", [(17, 1024, 4096), (920, 4096, 12288), (333, 2048, 256), (200, 24576, 4096)])
@pytest.mark.parametrize("tile", [0, 44, 33])
def test_gemm_s8(M, N, K, tile):
    """frt_hy_gemm_s8 is the INT8 product of both groups (exact integers) scaled and summed in FP32 operation by
    operation, rounded to BF16 once -- bit for bit the PyTorch form, at any tile; FRT_HY_EPI_ADD adds it as the rows
    GEMM does. Against the exact BF16 product the INT8 reading stays within a few percent although one channel holds
    most of every row's energy."""
    hy, w, x, pw = _s8_inputs(M, N, K, M + N + K + 1)
    sc = hybrid_sm80.scale_vector(pw)
    r = _s8_reference(x, w, sc)
    d = hybrid_sm80.s8_scratch(M, K, N, "cuda")
    hybrid_sm80.s8_operands(x, M, K, d)
    y = torch.full((M + 2, N + 8), 7.0, dtype=torch.bfloat16, device="cuda")
    hybrid_sm80.gemm_s8(hybrid_sm80.s8_image(pw), d, y, M, hy.EPI_BF16, tile)
    rows = min(M, 48)
    acc1 = r["xq"][:rows].double() @ r["wq"].double().t()
    acc2 = r["xo"][:rows].double() @ r["wo"].double().t()
    v = acc1.float() * (r["xs"][:rows, None] * r["ws"][None]) + acc2.float() * (r["xos"][:rows, None] * r["wos"][None])
    assert torch.equal(y[:rows, :N], v.to(torch.bfloat16))
    assert (y[M:] == 7).all() and (y[:, N:] == 7).all()
    exact = (x[:rows].double() @ w.double().t()).float() * sc
    assert ((y[:rows, :N].float() - exact).pow(2).sum() / exact.pow(2).sum()).sqrt().item() < 0.03
    base = torch.randn(M + 2, N + 8, device="cuda").to(torch.bfloat16)
    y2 = base.clone()
    hybrid_sm80.gemm_s8(pw, d, y2, M, hy.EPI_ADD, tile)
    assert torch.equal(y2[:M, :N], (base[:M, :N].float() + y[:M, :N].float()).to(torch.bfloat16))
    assert torch.equal(y2[M:], base[M:]) and torch.equal(y2[:, N:], base[:, N:])
