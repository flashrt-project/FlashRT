"""The VL self-attention's second MLP product on prompts of 128 rows or fewer (GR00T N1.7, FP8).

cuBLASLt offers no FP8 algorithm for 8192 -> 2048 at those row counts, so the pipelines run the product with
``VLSA_FC2_MIN_ROWS`` rows. Without a GPU: which row counts the products get. On a GPU whose GemmRunner has the FP8
products: the prompt's rows against the same product in FP32.
"""

import collections

import pytest

torch = pytest.importorskip("torch")

from flash_rt.models.groot_n17 import pipeline_rtx_fp8, pipeline_rtx_fp8_fused  # noqa: E402

D, FF, LAYERS = 2048, 8192, 4
MIN_ROWS = pipeline_rtx_fp8.VLSA_FC2_MIN_ROWS


class _Gemm:
    def __init__(self):
        self.products = []

    def fp8_descale_fp16(self, a, b, out, rows, n, k, *scales_and_stream):
        self.products.append((rows, n, k))


class _Kernels:
    def __getattr__(self, name):
        return lambda *args, **kwargs: 0


class _Attention:
    def get_slot_ptrs(self, site, layer):
        return dict.fromkeys("QKVO", 1)

    def run(self, *args, **kwargs):
        pass


def _products(pipeline, rows):
    gemm, ones = _Gemm(), collections.defaultdict(lambda: [1] * LAYERS)
    weights = collections.defaultdict(lambda: [1] * LAYERS, vlln_w=1, vlln_b=1)
    bufs, dims = collections.defaultdict(lambda: 1), {"T": rows, "D": D, "NH": 32, "HD": 64, "ff_inner": FF}
    if pipeline is pipeline_rtx_fp8:
        pipeline.vl_self_attn_forward(gemm, _Kernels(), bufs, weights, dims, ones, attn=_Attention())
    else:
        pipeline.vlln_vl_self_attn_forward(gemm, _Kernels(), bufs, weights, dims, ones, attn=_Attention(), llm_h=1,
                                           llm_delta=1)
    return gemm.products


@pytest.mark.parametrize("pipeline", [pipeline_rtx_fp8, pipeline_rtx_fp8_fused], ids=["fp8", "fp8_fused"])
@pytest.mark.parametrize("rows", [1, 78, 128, 129, 160, 512])
def test_only_the_second_mlp_product_of_a_short_prompt_gets_more_rows(pipeline, rows):
    products = _products(pipeline, rows)
    assert len(products) == 6 * LAYERS
    for at, (got, n, k) in enumerate(products):
        second = at % 6 == 5
        assert (n, k) == {4: (FF, D), 5: (D, FF)}.get(at % 6, (D, D))
        assert got == (max(rows, MIN_ROWS) if second else rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("rows", [40, 78, 128])
def test_the_prompts_rows_are_the_product(rows):
    fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
    gemm = fvk.GemmRunner()
    if not hasattr(gemm, "fp8_descale_fp16") or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("no FP8 products here")
    generator = torch.Generator("cuda").manual_seed(0)
    values = lambda *shape: torch.randn(*shape, device="cuda", generator=generator).to(  # noqa: E731
        torch.float8_e4m3fn)
    x, w = values(MIN_ROWS, FF), values(FF, D)
    x[rows:] = 0
    out = torch.empty(MIN_ROWS, D, dtype=torch.float16, device="cuda")
    x_scale, w_scale = (torch.tensor([s], device="cuda") for s in (0.5, 0.0625))
    try:
        gemm.fp8_descale_fp16(x.data_ptr(), w.data_ptr(), out.data_ptr(), MIN_ROWS, D, FF, x_scale.data_ptr(),
                              w_scale.data_ptr(), 0)
    except RuntimeError as e:
        pytest.skip(f"this device has no such product in this layout: {e}")
    torch.cuda.synchronize()
    exact = x[:rows].float() @ w.float() * 0.5 * 0.0625
    assert (out[:rows].float() - exact).norm() <= 1e-3 * exact.norm()
