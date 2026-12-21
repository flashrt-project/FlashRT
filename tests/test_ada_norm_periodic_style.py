"""The adaptive norms with a repeating style against the norms they copy.

Row r of a periodic-style norm reads style row r % style_rows; the original
reads style row r. With the styles tiled to every row, both must give the
same bits. GPU only; skipped without CUDA or without the kernels in the build.
"""

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
if not hasattr(fvk, "ada_rms_norm_style_fp8_periodic"):
    pytest.skip("built without FLASHRT_ENABLE_PERIODIC_STYLE_NORMS", allow_module_level=True)

DIM = 1024
EPS = 1e-6


def _case(chunk, samples, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = chunk * samples
    bf = torch.bfloat16

    def r(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(bf)

    return {
        "rows": rows,
        "x": r(rows, DIM, scale=3.0),
        "res": r(rows, DIM, scale=3.0),
        "gate": r(rows, DIM),
        "weight": (1.0 + 0.1 * torch.randn(DIM, generator=g, device="cuda")).to(bf),
        "style": r(chunk, 3 * DIM, scale=0.5),
        "scale": torch.tensor([0.05], device="cuda"),
    }


def _empty(rows, fp8=False):
    if fp8:
        return torch.empty(rows, DIM, dtype=torch.uint8, device="cuda")
    return torch.empty(rows, DIM, dtype=torch.bfloat16, device="cuda")


@pytest.mark.parametrize("chunk,samples", [(50, 1), (50, 4), (10, 8), (7, 3)])
def test_periodic_style_norms_bitwise_with_tiled_style(chunk, samples):
    c = _case(chunk, samples, seed=chunk * 100 + samples)
    rows = c["rows"]
    tiled = c["style"].repeat(samples, 1).contiguous()
    p = lambda t: t.data_ptr()  # noqa: E731

    # ada_rms_norm_style (BF16 out)
    out_a, gate_a, out_b, gate_b = _empty(rows), _empty(rows), _empty(rows), _empty(rows)
    fvk.ada_rms_norm_style(p(c["x"]), p(c["weight"]), p(tiled), p(out_a), p(gate_a), rows, DIM, EPS)
    assert fvk.ada_rms_norm_style_periodic(p(c["x"]), p(c["weight"]), p(c["style"]), p(out_b), p(gate_b),
                                           rows, DIM, chunk, EPS) == 0
    torch.cuda.synchronize()
    assert torch.equal(out_a.view(torch.int16), out_b.view(torch.int16))
    assert torch.equal(gate_a.view(torch.int16), gate_b.view(torch.int16))

    # ada_rms_norm_style_fp8
    out_a, out_b = _empty(rows, fp8=True), _empty(rows, fp8=True)
    fvk.ada_rms_norm_style_fp8(p(c["x"]), p(c["weight"]), p(tiled), p(out_a), p(gate_a), rows, DIM, EPS,
                               p(c["scale"]))
    assert fvk.ada_rms_norm_style_fp8_periodic(p(c["x"]), p(c["weight"]), p(c["style"]), p(out_b), p(gate_b),
                                               rows, DIM, chunk, EPS, p(c["scale"])) == 0
    torch.cuda.synchronize()
    assert torch.equal(out_a, out_b)
    assert torch.equal(gate_a.view(torch.int16), gate_b.view(torch.int16))

    # gate_residual_ada_norm_fp8 (updates the residual in place)
    res_a, res_b = c["res"].clone(), c["res"].clone()
    fvk.gate_residual_ada_norm_fp8(p(res_a), p(c["x"]), p(c["gate"]), p(c["weight"]), p(tiled), p(out_a),
                                   p(gate_a), rows, DIM, EPS, p(c["scale"]))
    assert fvk.gate_residual_ada_norm_fp8_periodic(p(res_b), p(c["x"]), p(c["gate"]), p(c["weight"]),
                                                   p(c["style"]), p(out_b), p(gate_b), rows, DIM, chunk, EPS,
                                                   p(c["scale"])) == 0
    torch.cuda.synchronize()
    assert torch.equal(res_a.view(torch.int16), res_b.view(torch.int16))
    assert torch.equal(out_a, out_b)
    assert torch.equal(gate_a.view(torch.int16), gate_b.view(torch.int16))


def test_periodic_style_reads_the_period_not_the_row():
    """Self-check of the comparison above: a different style row changes the output."""
    c = _case(50, 2, seed=7)
    rows = c["rows"]
    p = lambda t: t.data_ptr()  # noqa: E731
    shifted = torch.roll(c["style"], 1, dims=0).repeat(2, 1).contiguous()
    out_a, gate_a, out_b, gate_b = _empty(rows), _empty(rows), _empty(rows), _empty(rows)
    fvk.ada_rms_norm_style(p(c["x"]), p(c["weight"]), p(shifted), p(out_a), p(gate_a), rows, DIM, EPS)
    fvk.ada_rms_norm_style_periodic(p(c["x"]), p(c["weight"]), p(c["style"]), p(out_b), p(gate_b),
                                    rows, DIM, 50, EPS)
    torch.cuda.synchronize()
    assert not torch.equal(out_a.view(torch.int16), out_b.view(torch.int16))


def test_periodic_style_refuses_bad_shapes():
    c = _case(4, 1, seed=1)
    p = lambda t: t.data_ptr()  # noqa: E731
    out, gate = _empty(4), _empty(4)
    assert fvk.ada_rms_norm_style_periodic(p(c["x"]), p(c["weight"]), p(c["style"]), p(out), p(gate),
                                           4, DIM, 0, EPS) == -1
    assert fvk.ada_rms_norm_style_periodic(p(c["x"]), p(c["weight"]), p(c["style"]), p(out), p(gate),
                                           4, DIM - 1, 4, EPS) == -1
