"""The BF16 GEMMs that take the vision tower's next step into their epilogue (csrc/hybrid_sm110/gemm_bf16_fused.cu) and
its LayerNorm by rows (vit_ln_rows.cu) against the separate steps -- torch.addmm, torch's GELU, the residual add, the
RoPE and LayerNorm kernels -- bit for bit at the tower's shapes; the product also against FP64."""
import pytest
import torch

BF16 = torch.bfloat16
CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
pytestmark = pytest.mark.skipif(CAP not in ((10, 0), (11, 0)), reason="needs an SM 10.0 or 11.0 GPU")
TILES = [128, 192, 256]


@pytest.fixture(scope="module")
def hy():
    from flash_rt.hardware.thor import hybrid_sm110
    return hybrid_sm110.bind()


def _s():
    return torch.cuda.current_stream().cuda_stream


TOWER_ROWS = 3192


def _addmm(b, x, w):
    """torch.addmm(b, x, w.t()) as the tower calls it: at few rows PyTorch's cuBLAS takes another algorithm, whose bits
    are not those of the same rows in a call of thousands (131 rows of 1152 x 4304: 349 of 150912 values), so fewer rows
    are taken from a call padded to the tower's row count. The library's product has a row's bits at any row count."""
    M = x.shape[0]
    if M >= 700:
        return torch.addmm(b, x, w.t())
    full = torch.zeros(TOWER_ROWS, x.shape[1], dtype=BF16, device="cuda")
    full[:M] = x
    return torch.addmm(b, full, w.t())[:M].contiguous()


def _problem(M, N, K, seed=0):
    g = torch.Generator(device="cuda").manual_seed(M + N + K + seed)
    x = (torch.exp(torch.randn(M, K, device="cuda", generator=g)) * torch.randn(M, K, device="cuda", generator=g)).to(BF16)
    w = (torch.randn(N, K, device="cuda", generator=g) * K ** -0.5).to(BF16)
    return g, x, w, (torch.randn(N, device="cuda", generator=g) * 0.5).to(BF16)


def _eq(y, ref):
    torch.cuda.synchronize()
    assert bool(torch.isfinite(ref).all()) and float(ref.float().abs().max()) > 0.5
    bad = int((y.view(torch.int16) != ref.view(torch.int16)).sum())
    assert bad == 0, f"{bad} of {ref.numel()} values differ"


# (M, N, K): the tower's products -- patch embedding, qkv, proj, fc1, fc2, the merger's -- and rows that fill no tile
@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("M,N,K", [(3192, 1152, 1536), (3192, 1152, 1152), (3192, 1152, 4304), (798, 4608, 4608),
                                   (798, 4096, 4608), (1, 1152, 1152), (257, 1160, 1096)])
def test_bias(hy, tile, M, N, K):
    g, x, w, b = _problem(M, N, K)
    y = torch.full((M + 1, N + 8), 7.0, dtype=BF16, device="cuda")
    hy.call("frt_hy_gemm_bf16_bias_tile", x.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(), N + 8, M, N, K, tile,
            _s(), 0)
    ref = _addmm(b, x, w)
    _eq(y[:M, :N].contiguous(), ref)
    assert bool((y[M] == 7).all()) and bool((y[:, N:] == 7).all())
    n = min(M, 64)
    exact = x[:n].double() @ w.double().t() + b.double()
    assert float((y[:n, :N].double() - exact).abs().max()) <= 2 ** -8 * float(exact.abs().max())


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("M,N,K", [(3192, 4304, 1152), (1, 4304, 1152), (2070, 4304, 1152)])
def test_gelu(hy, tile, M, N, K):
    g, x, w, b = _problem(M, N, K)
    y = torch.empty(M, N, dtype=BF16, device="cuda")
    hy.call("frt_hy_gemm_bf16_bias_gelu", x.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(), N, M, N, K, tile, _s(), 0)
    ref = _addmm(b, x, w)
    torch.ops.aten.gelu.out(ref, approximate="tanh", out=ref)
    _eq(y, ref)


def test_gelu_on_every_value(hy):
    out = torch.empty(65536, dtype=BF16, device="cuda")
    assert hy.lib().frt_hy_gelu_bf16_values(out.data_ptr(), _s()) == 0
    x = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16).view(BF16)
    ref = torch.nn.functional.gelu(x, approximate="tanh")
    torch.cuda.synchronize()
    nan = torch.isnan(ref)
    assert torch.equal(torch.isnan(out), nan)
    bad = (out.view(torch.int16) != ref.view(torch.int16)) & ~nan
    assert not bool(bad.any()), f"{int(bad.sum())} inputs differ, e.g. {x[bad][:4].tolist()}"


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("M,N,K", [(3192, 1152, 4304), (3192, 1152, 1536), (131, 1152, 4304)])
@pytest.mark.parametrize("in_place", [True, False])
def test_residual(hy, tile, M, N, K, in_place):
    g, x, w, b = _problem(M, N, K)
    c = (torch.randn(M, N, device="cuda", generator=g) * 3).to(BF16)
    y = c.clone() if in_place else torch.empty(M, N, dtype=BF16, device="cuda")
    hy.call("frt_hy_gemm_bf16_bias_res", x.data_ptr(), w.data_ptr(), b.data_ptr(), (y if in_place else c).data_ptr(), N,
            y.data_ptr(), N, M, N, K, tile, _s(), 0)
    _eq(y, c + _addmm(b, x, w))


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("M", [3192, 2070, 5])
def test_rope(hy, tile, M):
    from flash_rt.hardware.thor import hybrid_sm110
    heads, D, K = 16, 72, 1152
    N = 3 * heads * D
    g, x, w, b = _problem(M, N, K)
    ang = torch.rand(M, D // 2, device="cuda", generator=g) * 40
    cs, sn = ang.cos().contiguous(), ang.sin().contiguous()
    perm = hybrid_sm110.bias_rope_perm(2 * heads, D, N).cuda()
    wp, bp = w[perm].contiguous(), b[perm].contiguous()
    y = torch.empty(M, N, dtype=BF16, device="cuda")
    hy.call("frt_hy_gemm_bf16_bias_rope", x.data_ptr(), wp.data_ptr(), bp.data_ptr(), cs.data_ptr(), sn.data_ptr(),
            y.data_ptr(), N, M, N, K, 2 * heads * D, D, tile, _s(), 0)
    ref = _addmm(b, x, w)
    hy.call("frt_hy_rope2d_qk_rows", ref.data_ptr(), M, heads, D, cs.data_ptr(), sn.data_ptr(), _s(), 0)
    _eq(y, ref)


@pytest.mark.parametrize("R,H", [(3192, 1152), (5, 1152), (921, 1024), (64, 768), (33, 1280)])
@pytest.mark.parametrize("res", [False, True])
def test_layernorm_rows(hy, R, H, res):
    g = torch.Generator(device="cuda").manual_seed(R + H)
    r = lambda *s, k=1.0: (torch.randn(*s, device="cuda", generator=g) * k).to(BF16)
    x, a, w, b = r(R, H, k=4.0), r(R, H), r(H), r(H, k=0.2)
    x[:, 7] *= 50
    outs = []
    for fn in ("frt_hy_layernorm_res", "frt_hy_layernorm_res_rows"):
        xx, y = x.clone(), torch.empty(R, H, dtype=BF16, device="cuda")
        hy.call(fn, xx.data_ptr(), H, a.data_ptr() if res else None, H if res else 0, w.data_ptr(), b.data_ptr(),
                y.data_ptr(), H, R, H, 1e-6, _s(), 0)
        outs.append((xx, y))
    _eq(outs[1][1], outs[0][1])
    _eq(outs[1][0], outs[0][0])


def test_refused_shapes(hy):
    p = torch.zeros(64, 4096, dtype=BF16, device="cuda").data_ptr()
    for args in ((p, p, p, p, 128, 0, 128, 128, 192), (p, p, p, p, 128, 4, 100, 128, 192), (p, p, p, p, 128, 4, 128, 100, 192),
                 (p, p, p, p, 64, 4, 128, 128, 192), (p + 2, p, p, p, 128, 4, 128, 128, 192), (p, p, p, p, 128, 4, 128, 128, 160)):
        with pytest.raises(RuntimeError):
            hy.call("frt_hy_gemm_bf16_bias_gelu", *args, _s(), 0)
