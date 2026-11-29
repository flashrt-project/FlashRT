"""Fused BF16 passes of the Pi0.5 action expert against the kernels they replace.

Needs a CUDA GPU and a ``flash_rt_kernels`` build with
``-DFLASHRT_ENABLE_PI05_FUSED_BF16=ON``; skips otherwise.

  * ``pi05_dec_fused_residual_ada_norm`` must equal ``gate_mul_residual``
    followed by ``ada_rms_norm_style`` bit for bit, called with separate
    buffers and with the aliasing the pipeline uses (x is out, gate is
    gate_out);
  * the two action projections compute their own small GEMM, so they are
    held to the library path within one BF16 rounding of the projection.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

DIM = 1024
BF16 = torch.bfloat16


@pytest.fixture(scope="module")
def fvk():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    try:
        from flash_rt import flash_rt_kernels as kernels
    except ImportError:
        pytest.skip("flash_rt_kernels is not built")
    if not hasattr(kernels, "pi05_dec_fused_residual_ada_norm"):
        pytest.skip("built without FLASHRT_ENABLE_PI05_FUSED_BF16")
    return kernels


def _rand(*shape, scale=1.0, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(BF16).contiguous()


def _bits(tensor):
    return tensor.view(torch.int16)


@pytest.mark.parametrize("rows", [1, 10, 50, 64])
@pytest.mark.parametrize("aliased", [False, True])
def test_residual_ada_norm_is_the_two_kernels_it_replaces(fvk, rows, aliased):
    ones = torch.ones(DIM, dtype=BF16, device="cuda")
    for trial in range(8):
        x = _rand(rows, DIM, seed=3 * trial)
        residual = _rand(rows, DIM, scale=3.0, seed=3 * trial + 1)
        gate = _rand(rows, DIM, scale=0.5, seed=3 * trial + 2)
        style = _rand(rows, 3 * DIM, scale=0.3, seed=100 + trial)

        res_ref = residual.clone()
        out_ref, gate_ref = torch.zeros_like(x), torch.zeros_like(x)
        fvk.gate_mul_residual(res_ref.data_ptr(), x.data_ptr(), gate.data_ptr(), rows * DIM, stream=0)
        fvk.ada_rms_norm_style(res_ref.data_ptr(), ones.data_ptr(), style.data_ptr(),
                               out_ref.data_ptr(), gate_ref.data_ptr(), rows, DIM, 1e-6, stream=0)

        res = residual.clone()
        if aliased:
            out, gate_out = x.clone(), gate.clone()
            x_in, gate_in = out, gate_out
        else:
            out, gate_out = torch.zeros_like(x), torch.zeros_like(x)
            x_in, gate_in = x, gate
        rc = fvk.pi05_dec_fused_residual_ada_norm(
            x_in.data_ptr(), res.data_ptr(), gate_in.data_ptr(), ones.data_ptr(), style.data_ptr(),
            out.data_ptr(), gate_out.data_ptr(), rows, DIM, 1e-6, 0)
        torch.cuda.synchronize()
        assert rc == 0
        assert torch.equal(_bits(res), _bits(res_ref))
        assert torch.equal(_bits(out), _bits(out_ref))
        assert torch.equal(_bits(gate_out), _bits(gate_ref))


def test_residual_ada_norm_refuses_other_widths(fvk):
    buffer = torch.zeros(4, 512, dtype=BF16, device="cuda")
    rc = fvk.pi05_dec_fused_residual_ada_norm(
        buffer.data_ptr(), buffer.data_ptr(), buffer.data_ptr(), buffer.data_ptr(),
        buffer.data_ptr(), buffer.data_ptr(), buffer.data_ptr(), 4, 512, 1e-6, 0)
    assert rc != 0


@pytest.mark.parametrize("rows", [10, 50])
def test_action_in_norm_against_the_library_path(fvk, rows):
    noise, w_in, b_in = _rand(rows, 32), _rand(32, DIM, scale=0.1, seed=1), _rand(DIM, scale=0.1, seed=2)
    ones = torch.ones(DIM, dtype=BF16, device="cuda")
    style = _rand(rows, 3 * DIM, scale=0.3, seed=3)

    x = torch.zeros(rows, DIM, dtype=BF16, device="cuda")
    out, gate = torch.zeros_like(x), torch.zeros_like(x)
    assert fvk.pi05_dec_fused_action_in_norm(
        noise.data_ptr(), w_in.data_ptr(), b_in.data_ptr(), x.data_ptr(), ones.data_ptr(),
        style.data_ptr(), out.data_ptr(), gate.data_ptr(), rows, 1e-6, 0) == 0
    torch.cuda.synchronize()

    projection = (noise.float() @ w_in.float()).to(BF16).float() + b_in.float()
    reference = projection.to(BF16)
    # One BF16 rounding of the projection is the summation-order freedom.
    assert (x.float() - reference.float()).abs().max() <= 2 * torch.finfo(BF16).eps * reference.float().abs().max()
    out_ref, gate_ref = torch.zeros_like(x), torch.zeros_like(x)
    fvk.ada_rms_norm_style(x.data_ptr(), ones.data_ptr(), style.data_ptr(),
                           out_ref.data_ptr(), gate_ref.data_ptr(), rows, DIM, 1e-6, stream=0)
    torch.cuda.synchronize()
    # Given the projected row, the norm is the shared kernel's bit for bit.
    assert torch.equal(_bits(out), _bits(out_ref))
    assert torch.equal(_bits(gate), _bits(style[:, 2 * DIM:]))


@pytest.mark.parametrize("rows", [10, 50])
def test_action_out_residual_against_the_library_path(fvk, rows):
    x, w_out, b_out = _rand(rows, DIM), _rand(DIM, 32, scale=0.05, seed=1), _rand(32, scale=0.05, seed=2)
    noise = _rand(rows, 32, seed=3)
    action = torch.zeros(rows, 32, dtype=BF16, device="cuda")
    updated = noise.clone()
    trace_x, trace_delta = torch.zeros_like(action), torch.zeros_like(action)
    assert fvk.pi05_dec_fused_action_out_residual(
        x.data_ptr(), w_out.data_ptr(), b_out.data_ptr(), action.data_ptr(), updated.data_ptr(),
        trace_x.data_ptr(), trace_delta.data_ptr(), rows, 0) == 0
    torch.cuda.synchronize()

    reference = ((x.float() @ w_out.float()).to(BF16).float() + b_out.float()).to(BF16)
    assert (action.float() - reference.float()).abs().max() <= 2 * torch.finfo(BF16).eps * reference.float().abs().max()
    # The update and the trace are exact functions of the action it wrote.
    assert torch.equal(_bits(updated), _bits((noise.float() + action.float()).to(BF16)))
    assert torch.equal(_bits(trace_x), _bits(noise))
    assert torch.equal(_bits(trace_delta), _bits(action))
