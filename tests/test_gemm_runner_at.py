"""``GemmRunner.*_at``: ``fp16_nn``, ``bf16_nn``, ``fp8_nt_dev``,
``fp8_descale_fp16``, ``fp8_nt_dev_fp16`` and ``fp8_nn_dev`` on M rows with the algorithm the plain entry runs for
``select_rows`` rows, run by the fastest algorithm with the same bits.

Needs a CUDA GPU and a ``flash_rt_kernels`` build; skips otherwise. The
shapes are the GR00T N1.7 batched pass's (one sample's rows; the select rows
as the pass picks them, and for the FP8 ones also one sample's): the library
splits the inner dimension for some of them at one sample's rows and not at
sixteen samples'.

  * sixteen samples' rows in one call are each sample's rows alone, bit for
    bit; and where ``select_rows`` is one sample's rows, the plain entry's
    bits on them (the FP8 entries with scales of no special value);
  * self-check: the plain entry on the sixteen samples' rows gives other
    bits for some shape (another algorithm);
  * an algorithm picked for one row may not run more: ``at_runs`` says so
    and the entry refuses;
  * the match keeps the selected algorithm's split of the inner dimension,
    and on FP8 rejects candidates of the same family that accumulate
    otherwise.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

SAMPLES = 16
# kind, one sample's rows, N, K, select rows
SHAPES = [("bf16_nn", 41, 1536, 1536, 41), ("bf16_nn", 40, 1536, 3072, 40), ("bf16_nn", 24, 1536, 2048, 64),
          ("bf16_nn", 1, 1024, 132, 32), ("bf16_nn", 1, 1536, 1024, 32),
          ("fp16_nn", 128, 2048, 4096, 128), ("fp16_nn", 512, 1024, 1024, 512),
          ("fp8_descale_fp16", 41, 6144, 1536, 656), ("fp8_descale_fp16", 41, 6144, 1536, 41),
          ("fp8_descale_fp16", 149, 2048, 6144, 256), ("fp8_descale_fp16", 128, 2048, 4096, 2048),
          ("fp8_nt_dev", 41, 1536, 6144, 656), ("fp8_nt_dev", 41, 1536, 6144, 41),
          ("fp8_nt_dev", 41, 4608, 1536, 656),
          ("fp8_nt_dev_fp16", 41, 6144, 1536, 656), ("fp8_nt_dev_fp16", 149, 2048, 6144, 256),
          ("fp8_nt_dev_fp16", 128, 2048, 4096, 2048),
          ("fp8_nn_dev", 50, 2048, 2048, 50), ("fp8_nn_dev", 50, 1024, 4096, 50)]
TYPES = {"fp16_nn": (torch.float16, torch.float16), "bf16_nn": (torch.bfloat16, torch.bfloat16),
         "fp8_nt_dev": (torch.float8_e4m3fn, torch.bfloat16),
         "fp8_descale_fp16": (torch.float8_e4m3fn, torch.float16),
         "fp8_nt_dev_fp16": (torch.float8_e4m3fn, torch.float16),
         "fp8_nn_dev": (torch.float8_e4m3fn, torch.bfloat16)}


def _here(kind):
    """Whether this library has kernels for the kind (cuBLASLt 12 has no FP8 kernels for a [K, N] weight on
    SM120)."""
    if kind not in ("fp8_descale_fp16", "fp8_nn_dev"):
        return True
    from flash_rt import flash_rt_kernels as kernels
    probe = getattr(kernels, "fp8_kn_available", None)
    return probe is None or bool(probe())


@pytest.fixture(scope="module")
def gemm():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    try:
        from flash_rt import flash_rt_kernels as kernels
    except ImportError:
        pytest.skip("flash_rt_kernels is not built")
    runner = kernels.GemmRunner()
    if not hasattr(runner, "fp16_nn_at"):
        pytest.skip("built without GemmRunner.*_at")
    return runner


def _operand(shape, dtype, seed):
    """Values of random sign and binary exponent in [-7, 3] (sums that need more bits than an accumulator)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    mantissa = torch.rand(shape, generator=g, device="cuda") + 1.0
    exponent = torch.randint(-7, 4, shape, generator=g, device="cuda")
    sign = torch.randint(0, 2, shape, generator=g, device="cuda") * 2 - 1
    return (sign * torch.ldexp(mantissa, exponent)).to(dtype).contiguous()


def _operands(kind, per, N, K):
    a_type, d_type = TYPES[kind]
    a = _operand((SAMPLES * per, K), a_type, 1)
    w = _operand((N, K) if kind.startswith("fp8_nt") else (K, N), a_type, 2)
    scales = torch.tensor([0.0371, 0.1906], device="cuda")     # the FP8 entries' two scales
    return a, w, scales, d_type


def _product(gemm, kind, a, w, scales, d_type, N, select=None):
    rows, K = a.shape
    out = torch.full((rows, N), float("nan"), dtype=d_type, device="cuda")
    extra = (scales[0:].data_ptr(), scales[1:].data_ptr()) if kind.startswith("fp8") else ()
    if select is None:
        getattr(gemm, kind)(a.data_ptr(), w.data_ptr(), out.data_ptr(), rows, N, K, *extra, 0)
    else:
        getattr(gemm, kind + "_at")(a.data_ptr(), w.data_ptr(), out.data_ptr(), rows, N, K, *extra, select, 0)
    torch.cuda.synchronize()
    return out.view(torch.int16)


@pytest.mark.parametrize("kind, per, N, K, select", SHAPES)
def test_a_samples_rows_are_the_same_bits_in_a_call_of_any_rows(gemm, kind, per, N, K, select):
    if not _here(kind):
        pytest.skip(f"this cuBLASLt has no {kind} kernels")
    a, w, scales, d_type = _operands(kind, per, N, K)
    assert gemm.at_runs(kind, SAMPLES * per, N, K, select)
    whole = _product(gemm, kind, a, w, scales, d_type, N, select)
    for b in (0, 5, SAMPLES - 1):
        rows = a[b * per:(b + 1) * per]
        alone = _product(gemm, kind, rows, w, scales, d_type, N, select)
        assert torch.equal(alone, whole[b * per:(b + 1) * per]), b
        if select == per:
            assert torch.equal(alone, _product(gemm, kind, rows, w, scales, d_type, N)), b
    assert not torch.isnan(whole.view(d_type).float()).any()


def test_self_check_the_plain_entry_on_more_rows_moves_a_row(gemm):
    moved = []
    for kind, per, N, K, _ in [shape for shape in SHAPES if _here(shape[0])]:
        a, w, scales, d_type = _operands(kind, per, N, K)
        whole = _product(gemm, kind, a, w, scales, d_type, N)
        moved.append(not torch.equal(whole[:per], _product(gemm, kind, a[:per], w, scales, d_type, N)))
    assert any(moved), moved


def test_an_algorithm_for_one_row_that_cannot_run_more_is_refused(gemm):
    a = _operand((SAMPLES, 132), torch.bfloat16, 3)
    w = _operand((132, 1024), torch.bfloat16, 4)
    assert gemm.at_runs("bf16_nn", 1, 1024, 132, 1)
    if gemm.at_runs("bf16_nn", SAMPLES, 1024, 132, 1):
        pytest.skip("this library's algorithm for one row of this shape runs more")
    with pytest.raises(RuntimeError, match="cannot run"):
        _product(gemm, "bf16_nn", a, w, None, torch.bfloat16, 1024, 1)


def test_the_match_keeps_the_split_and_rejects_another_accumulation(gemm):
    for kind, per, N, K, select in [shape for shape in SHAPES if _here(shape[0])]:
        report = gemm.at_match(kind, SAMPLES * per, N, K, select)
        assert 1 <= report["equal"] <= report["candidates"], (kind, report)
        assert report["matched"]["split_k"] == report["selected"]["split_k"], (kind, report)
        assert report["matched"]["reduction"] == report["selected"]["reduction"], (kind, report)
    if _here("fp8_descale_fp16"):
        report = gemm.at_match("fp8_descale_fp16", SAMPLES * 41, 6144, 1536, 41)
        assert report["equal"] < report["candidates"], report


def test_unknown_kinds_and_shapes_are_refused(gemm):
    with pytest.raises(ValueError):
        gemm.at_config("int8_nn", 16, 16, 16, 16)
    with pytest.raises(ValueError):
        gemm.at_runs("bf16_nn", 0, 16, 16, 16)


def test_the_nk_fp16_entry_is_the_fp32_product_within_its_rounding(gemm):
    """fp8_nt_dev_fp16: the weight [N, K], the product scaled by the two device scales, rounded to FP16."""
    M, N, K = 41, 2048, 1536
    a, w, scales, _ = _operands("fp8_nt_dev_fp16", M, N, K)
    a = a[:M]
    out = _product(gemm, "fp8_nt_dev_fp16", a, w, scales, torch.float16, N).view(torch.float16).double()
    exact = (a.double() @ w.double().t()) * float(scales[0]) * float(scales[1])
    assert torch.allclose(out, exact, rtol=2 ** -10, atol=2 ** -14 * float(exact.abs().max()))
