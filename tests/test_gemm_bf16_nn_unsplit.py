"""``GemmRunner.bf16_nn_unsplit``: the BF16 product on an algorithm that
keeps the inner dimension in one piece.

Needs a CUDA GPU and a ``flash_rt_kernels`` build; skips otherwise.

  * the configuration it reports has split-K 1 for every shape;
  * a row's bits do not depend on how many rows are multiplied with it (the
    library's default may change the order of a row's sum with the row
    count; this entry does not). Not on SM80: there the library ranks
    unsplit algorithms of different families first for different row counts
    and they sum a row in different orders, so the SM80 binding runs
    ``bf16_nn_selected`` instead (docs/pi05_sm80.md) and the check skips;
  * where the library's default does not split either, the two entries give
    the same bits;
  * the product is the FP32 product within the rounding of the output.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

BF16 = torch.bfloat16
# (K, N): wide-to-narrow and narrow-to-wide projections and a square one.
SHAPES = [(4096, 1024), (1024, 4096), (2048, 2048)]
ROWS = [1, 10, 50, 51, 400, 788]


@pytest.fixture(scope="module")
def gemm():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    try:
        from flash_rt import flash_rt_kernels as kernels
    except ImportError:
        pytest.skip("flash_rt_kernels is not built")
    runner = kernels.GemmRunner()
    if not hasattr(runner, "bf16_nn_unsplit"):
        pytest.skip("built without GemmRunner.bf16_nn_unsplit")
    return runner


def _rand(*shape, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=generator).to(BF16).contiguous()


def _product(entry, a, b):
    rows, inner = a.shape
    out = torch.full((rows, b.shape[1]), float("nan"), dtype=BF16, device="cuda")
    entry(a.data_ptr(), b.data_ptr(), out.data_ptr(), rows, b.shape[1], inner, stream=0)
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("inner, outputs", SHAPES)
def test_the_configuration_does_not_split_the_inner_dimension(gemm, inner, outputs):
    for rows in ROWS:
        config = gemm.bf16_nn_unsplit_config(rows, outputs, inner)
        assert config["split_k"] == 1, (rows, config)
        assert set(config) == {"id", "tile", "stages", "split_k", "reduction", "swizzle", "custom", "cluster"}


@pytest.mark.parametrize("inner, outputs", SHAPES)
def test_a_row_does_not_depend_on_the_row_count(gemm, inner, outputs):
    if torch.cuda.get_device_capability(0) == (8, 0):
        pytest.skip("SM80: the library's unsplit algorithms differ by row count and sum a row in different "
                    "orders; the SM80 binding runs bf16_nn_selected instead")
    a = _rand(max(ROWS), inner, seed=1)
    b = (_rand(inner, outputs, seed=2).float() * inner ** -0.5).to(BF16).contiguous()
    whole = _product(gemm.bf16_nn_unsplit, a, b)
    for rows in ROWS:
        part = _product(gemm.bf16_nn_unsplit, a[:rows].contiguous(), b)
        assert torch.equal(part.view(torch.int16), whole[:rows].view(torch.int16)), rows
    # a row alone, taken from the middle
    alone = _product(gemm.bf16_nn_unsplit, a[37:38].contiguous(), b)
    assert torch.equal(alone.view(torch.int16), whole[37:38].view(torch.int16))


@pytest.mark.parametrize("inner, outputs", SHAPES)
def test_against_the_fp32_product(gemm, inner, outputs):
    a = _rand(50, inner, seed=3)
    b = (_rand(inner, outputs, seed=4).float() * inner ** -0.5).to(BF16).contiguous()
    out = _product(gemm.bf16_nn_unsplit, a, b).double()
    exact = a.double() @ b.double()
    # FP32 accumulation of `inner` terms of unit scale, then one BF16 rounding.
    tolerance = exact.abs() * 2.0 ** -8 + inner * 2.0 ** -22
    assert bool(((out - exact).abs() <= tolerance).all())


def test_it_is_the_default_entry_where_the_default_does_not_split(gemm):
    """Many rows: the library's default for the shape keeps K whole, and the
    two entries are one arithmetic. (For a few rows of a wide inner
    dimension the default may split; that is what the entry is for.)"""
    inner, outputs, rows = 4096, 1024, 788
    a = _rand(rows, inner, seed=5)
    b = (_rand(inner, outputs, seed=6).float() * inner ** -0.5).to(BF16).contiguous()
    unsplit = _product(gemm.bf16_nn_unsplit, a, b)
    default = _product(gemm.bf16_nn, a, b)
    assert torch.equal(unsplit.view(torch.int16), default.view(torch.int16))
