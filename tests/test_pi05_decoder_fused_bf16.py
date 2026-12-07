"""Fused BF16 passes of Pi0.5 against the kernels they replace.

Needs a CUDA GPU and a ``flash_rt_kernels`` build with
``-DFLASHRT_ENABLE_PI05_FUSED_BF16=ON``; skips otherwise.

  * ``pi05_dec_fused_residual_ada_norm`` must equal ``gate_mul_residual``
    followed by ``ada_rms_norm_style`` bit for bit, called with separate
    buffers and with the aliasing the pipeline uses (x is out, gate is
    gate_out);
  * ``pi05_fused_residual_rms_norm`` must equal ``residual_add`` followed
    by ``rms_norm`` bit for bit, with separate buffers and with x as out;
  * ``pi05_fused_residual_rms_norm_f32w`` and ``pi05_fused_rms_norm_f32w``
    (the norm's weight an FP32 vector) must equal the BF16-weight kernels bit
    for bit when the vector holds BF16 values, must read the vector as FP32
    otherwise, and are held to the FP32 formula within one BF16 rounding;
  * ``pi05_dec_fused_residual_ada_norm_f32m`` and
    ``pi05_dec_fused_action_in_norm_f32`` (FP32 modulation row, FP32
    projection parameters) must equal the BF16 kernels bit for bit when the
    FP32 operands hold BF16 values, and must read them as FP32 otherwise;
  * the chunked passes (``pi05_fused_geglu``, ``pi05_fused_qkv_split_rope``,
    ``pi05_fused_bias_qkv_split``) must equal the shared kernels they stand
    for bit for bit and refuse operands they cannot take;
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


@pytest.mark.parametrize("rows", [1, 16, 532, 788])
@pytest.mark.parametrize("aliased", [False, True])
def test_residual_rms_norm_is_the_two_kernels_it_replaces(fvk, rows, aliased):
    dim = 2048
    for trial in range(6):
        x = _rand(rows, dim, seed=3 * trial)
        residual = _rand(rows, dim, scale=3.0, seed=3 * trial + 1)
        weight = _rand(dim, scale=0.5, seed=100 + trial) + 1 if trial else torch.ones(dim, dtype=BF16, device="cuda")

        res_ref, out_ref = residual.clone(), torch.zeros_like(x)
        fvk.residual_add(res_ref.data_ptr(), x.data_ptr(), rows * dim, stream=0)
        fvk.rms_norm(res_ref.data_ptr(), weight.data_ptr(), out_ref.data_ptr(), rows, dim, 1e-6, stream=0)

        res = residual.clone()
        out = x.clone() if aliased else torch.zeros_like(x)   # the pipeline passes x as out
        x_in = out if aliased else x
        rc = fvk.pi05_fused_residual_rms_norm(
            x_in.data_ptr(), res.data_ptr(), weight.data_ptr(), out.data_ptr(), rows, dim, 1e-6, 0)
        torch.cuda.synchronize()
        assert rc == 0
        assert torch.equal(_bits(res), _bits(res_ref))
        assert torch.equal(_bits(out), _bits(out_ref))


def test_residual_rms_norm_refuses_other_widths(fvk):
    buffer = torch.zeros(4, 1024, dtype=BF16, device="cuda")
    assert fvk.pi05_fused_residual_rms_norm(
        buffer.data_ptr(), buffer.data_ptr(), buffer.data_ptr(), buffer.data_ptr(), 4, 1024, 1e-6, 0) != 0


def _f32m(fvk):
    if not hasattr(fvk, "pi05_dec_fused_residual_ada_norm_f32m"):
        pytest.skip("built without the FP32-modulation kernels")
    return fvk


@pytest.mark.parametrize("rows", [1, 10, 50])
def test_f32_modulation_norm_is_the_bf16_kernel_on_bf16_values(fvk, rows):
    """One modulation row of BF16 values for every row is the BF16 kernel's
    style repeated: the same residual, norm and gate."""
    fvk = _f32m(fvk)
    ones = torch.ones(DIM, dtype=BF16, device="cuda")
    for trial in range(6):
        x = _rand(rows, DIM, seed=3 * trial)
        residual = _rand(rows, DIM, scale=3.0, seed=3 * trial + 1)
        gate = _rand(rows, DIM, scale=0.5, seed=3 * trial + 2)
        style_row = _rand(3 * DIM, scale=0.3, seed=100 + trial)
        style = style_row.expand(rows, -1).contiguous()
        modulation = style_row.float().contiguous()

        res_ref, out_ref, gate_ref = residual.clone(), torch.zeros_like(x), torch.zeros_like(x)
        assert fvk.pi05_dec_fused_residual_ada_norm(
            x.data_ptr(), res_ref.data_ptr(), gate.data_ptr(), ones.data_ptr(), style.data_ptr(),
            out_ref.data_ptr(), gate_ref.data_ptr(), rows, DIM, 1e-6, 0) == 0
        res, out, gate_out = residual.clone(), x.clone(), gate.clone()      # the pipeline's aliasing
        assert fvk.pi05_dec_fused_residual_ada_norm_f32m(
            out.data_ptr(), res.data_ptr(), gate_out.data_ptr(), modulation.data_ptr(),
            out.data_ptr(), gate_out.data_ptr(), rows, DIM, 1e-6, 0) == 0
        torch.cuda.synchronize()
        assert torch.equal(_bits(res), _bits(res_ref))
        assert torch.equal(_bits(out), _bits(out_ref))
        assert torch.equal(_bits(gate_out), _bits(gate_ref))


@pytest.mark.parametrize("rows", [10, 50])
def test_f32_action_in_norm_is_the_bf16_kernel_on_bf16_values(fvk, rows):
    fvk = _f32m(fvk)
    ones = torch.ones(DIM, dtype=BF16, device="cuda")
    for trial in range(4):
        noise = _rand(rows, 32, seed=7 * trial)
        w_in = _rand(32, DIM, scale=0.1, seed=7 * trial + 1)
        b_in = _rand(DIM, scale=0.1, seed=7 * trial + 2)
        style_row = _rand(3 * DIM, scale=0.3, seed=7 * trial + 3)
        style = style_row.expand(rows, -1).contiguous()
        outs = []
        for f32 in (False, True):
            x, out, gate = (torch.zeros(rows, DIM, dtype=BF16, device="cuda") for _ in range(3))
            if f32:
                w, b, m = w_in.float().contiguous(), b_in.float().contiguous(), style_row.float().contiguous()
                rc = fvk.pi05_dec_fused_action_in_norm_f32(
                    noise.data_ptr(), w.data_ptr(), b.data_ptr(), x.data_ptr(), m.data_ptr(),
                    out.data_ptr(), gate.data_ptr(), rows, 1e-6, 0)
            else:
                rc = fvk.pi05_dec_fused_action_in_norm(
                    noise.data_ptr(), w_in.data_ptr(), b_in.data_ptr(), x.data_ptr(), ones.data_ptr(),
                    style.data_ptr(), out.data_ptr(), gate.data_ptr(), rows, 1e-6, 0)
            torch.cuda.synchronize()
            assert rc == 0
            outs.append((x, out, gate))
        for reference, got in zip(*outs):
            assert torch.equal(_bits(got), _bits(reference))


def test_f32_modulation_kernels_read_fp32_and_refuse_what_they_cannot_take(fvk):
    fvk, rows = _f32m(fvk), 16
    generator = torch.Generator(device="cuda").manual_seed(3)
    modulation = (0.3 * torch.randn(3 * DIM, device="cuda", generator=generator)).contiguous()
    rounded = modulation.to(BF16).float().contiguous()
    x, residual, gate = _rand(rows, DIM, seed=1), _rand(rows, DIM, scale=3.0, seed=2), _rand(rows, DIM, scale=0.5, seed=3)

    def run(vector):
        res, out, gate_out = residual.clone(), torch.zeros_like(x), torch.zeros_like(x)
        assert fvk.pi05_dec_fused_residual_ada_norm_f32m(
            x.data_ptr(), res.data_ptr(), gate.data_ptr(), vector.data_ptr(), out.data_ptr(),
            gate_out.data_ptr(), rows, DIM, 1e-6, 0) == 0
        torch.cuda.synchronize()
        return res, out, gate_out

    res, out, gate_out = run(modulation)
    # the gate is the FP32 gate rounded to BF16; the norm is the FP32 formula within one BF16 rounding
    assert torch.equal(_bits(gate_out), _bits(modulation[2 * DIM:].to(BF16).expand(rows, -1)))
    row = res.double()
    exact = row * torch.rsqrt(row.square().mean(dim=1, keepdim=True) + 1e-6) * (1 + modulation[:DIM].double()) + modulation[DIM:2 * DIM].double()
    assert (out.float() == exact.to(BF16).float()).float().mean().item() > 0.98
    assert not torch.equal(_bits(out), _bits(run(rounded)[1]))          # control: the rounded row is another modulation
    # other widths and an unaligned modulation row launch nothing
    narrow = torch.zeros(4, 512, dtype=BF16, device="cuda")
    assert fvk.pi05_dec_fused_residual_ada_norm_f32m(
        narrow.data_ptr(), narrow.data_ptr(), narrow.data_ptr(), modulation.data_ptr(), narrow.data_ptr(),
        narrow.data_ptr(), 4, 512, 1e-6, 0) != 0
    untouched = torch.zeros(rows, DIM, dtype=BF16, device="cuda")
    assert fvk.pi05_dec_fused_residual_ada_norm_f32m(
        x.data_ptr(), untouched.data_ptr(), gate.data_ptr(), modulation.data_ptr() + 4, untouched.data_ptr(),
        untouched.data_ptr(), rows, DIM, 1e-6, 0) != 0
    assert not bool(untouched.any())


def _f32w(fvk):
    if not hasattr(fvk, "pi05_fused_residual_rms_norm_f32w"):
        pytest.skip("built without the FP32-weight norms")
    return fvk


@pytest.mark.parametrize("rows", [1, 16, 532, 788])
@pytest.mark.parametrize("aliased", [False, True])
def test_f32_weight_norms_are_the_bf16_weight_kernels_on_bf16_values(fvk, rows, aliased):
    """A vector of BF16 values is the same multiplier either way: the sum of
    squares, its reduction and the rounding are the BF16-weight kernels'."""
    fvk, dim = _f32w(fvk), 2048
    for trial in range(6):
        x = _rand(rows, dim, seed=3 * trial)
        residual = _rand(rows, dim, scale=3.0, seed=3 * trial + 1)
        weight = _rand(dim, scale=0.5, seed=100 + trial) + 1 if trial else torch.ones(dim, dtype=BF16, device="cuda")
        weight_f32 = weight.float().contiguous()

        res_ref, out_ref = residual.clone(), torch.zeros_like(x)
        assert fvk.pi05_fused_residual_rms_norm(
            x.data_ptr(), res_ref.data_ptr(), weight.data_ptr(), out_ref.data_ptr(), rows, dim, 1e-6, 0) == 0
        res = residual.clone()
        out = x.clone() if aliased else torch.zeros_like(x)   # the pipeline passes x as out
        x_in = out if aliased else x
        rc = fvk.pi05_fused_residual_rms_norm_f32w(
            x_in.data_ptr(), res.data_ptr(), weight_f32.data_ptr(), out.data_ptr(), rows, dim, 1e-6, 0)
        torch.cuda.synchronize()
        assert rc == 0
        assert torch.equal(_bits(res), _bits(res_ref))
        assert torch.equal(_bits(out), _bits(out_ref))

        # The norm alone: the shared rms_norm, and the row is not written.
        plain_ref, plain = torch.zeros_like(x), torch.zeros_like(x)
        fvk.rms_norm(residual.data_ptr(), weight.data_ptr(), plain_ref.data_ptr(), rows, dim, 1e-6, stream=0)
        kept = residual.clone()
        rc = fvk.pi05_fused_rms_norm_f32w(kept.data_ptr(), weight_f32.data_ptr(), plain.data_ptr(), rows, dim, 1e-6, 0)
        torch.cuda.synchronize()
        assert rc == 0
        assert torch.equal(_bits(plain), _bits(plain_ref))
        assert torch.equal(_bits(kept), _bits(residual))


def test_f32_weight_norms_read_the_vector_as_fp32(fvk):
    """A weight between two BF16 values: the result is the FP32 formula's
    within one BF16 rounding, and it is not what the rounded weight gives."""
    fvk, rows, dim = _f32w(fvk), 64, 2048
    generator = torch.Generator(device="cuda").manual_seed(11)
    weight = (1.0 + 0.3 * torch.randn(dim, device="cuda", generator=generator)).contiguous()
    rounded = weight.to(BF16).float().contiguous()
    assert not torch.equal(weight, rounded)
    x = _rand(rows, dim, seed=5)
    residual = _rand(rows, dim, scale=3.0, seed=6)

    def run(vector):
        res, out, plain = residual.clone(), torch.zeros_like(x), torch.zeros_like(x)
        assert fvk.pi05_fused_residual_rms_norm_f32w(
            x.data_ptr(), res.data_ptr(), vector.data_ptr(), out.data_ptr(), rows, dim, 1e-6, 0) == 0
        assert fvk.pi05_fused_rms_norm_f32w(
            res.data_ptr(), vector.data_ptr(), plain.data_ptr(), rows, dim, 1e-6, 0) == 0
        torch.cuda.synchronize()
        return res, out, plain

    res, out, plain = run(weight)
    assert torch.equal(_bits(out), _bits(plain))         # the same row, the same norm
    row = res.double()
    exact = row * torch.rsqrt(row.square().mean(dim=1, keepdim=True) + 1e-6) * weight.double()
    step = torch.maximum(exact.abs(), torch.tensor(1e-30, device="cuda", dtype=torch.float64))
    step = torch.pow(2.0, torch.floor(torch.log2(step)) - 7)      # one BF16 unit at the value
    assert bool(((out.double() - exact).abs() <= step).all())
    assert (out.float() == exact.to(BF16).float()).float().mean().item() > 0.99
    # control: the rounded vector is another multiplier
    _, out_rounded, _ = run(rounded)
    assert not torch.equal(_bits(out), _bits(out_rounded))


def test_f32_weight_norms_refuse_what_they_cannot_take(fvk):
    fvk = _f32w(fvk)
    narrow = torch.zeros(4, 1024, dtype=BF16, device="cuda")
    wide, other = torch.zeros(4, 2048, dtype=BF16, device="cuda"), torch.zeros(4, 2048, dtype=BF16, device="cuda")
    weight = torch.ones(2048 + 1, dtype=torch.float32, device="cuda")
    assert fvk.pi05_fused_residual_rms_norm_f32w(
        narrow.data_ptr(), narrow.data_ptr(), weight.data_ptr(), narrow.data_ptr(), 4, 1024, 1e-6, 0) != 0
    assert fvk.pi05_fused_rms_norm_f32w(narrow.data_ptr(), weight.data_ptr(), wide.data_ptr(), 4, 1024, 1e-6, 0) != 0
    # an FP32 vector that is not 8-byte aligned; the norm alone in place
    assert fvk.pi05_fused_residual_rms_norm_f32w(
        wide.data_ptr(), other.data_ptr(), weight.data_ptr() + 4, wide.data_ptr(), 4, 2048, 1e-6, 0) != 0
    assert fvk.pi05_fused_rms_norm_f32w(wide.data_ptr(), weight.data_ptr() + 4, other.data_ptr(), 4, 2048, 1e-6, 0) != 0
    assert fvk.pi05_fused_rms_norm_f32w(wide.data_ptr(), weight.data_ptr(), wide.data_ptr(), 4, 2048, 1e-6, 0) != 0
    assert not bool(wide.any()) and not bool(other.any())


def _special_values(count, seed):
    """BF16 values across magnitudes, signs and zeros; products of two reach
    below the smallest normal float, where both kernels flush to zero."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    exponent = torch.randint(-80, 8, (count,), device="cuda", generator=generator).float()
    value = torch.randn(count, device="cuda", generator=generator) * torch.pow(2.0, exponent)
    value[::97] = 0.0
    value[1::97] = -0.0
    return value.to(BF16).contiguous()


@pytest.mark.parametrize("count", [8, 2048 * 4 - 8, 2048 * 4, 2048 * 4 + 8, 788 * 16384])
@pytest.mark.parametrize("in_place", [False, True])
def test_geglu_is_gate_geglu(fvk, count, in_place):
    for trial, make in enumerate((lambda seed: _rand(count, scale=2.0, seed=seed), lambda seed: _special_values(count, seed))):
        gate, up = make(10 * trial + 1), make(10 * trial + 2)
        reference = torch.zeros(count, dtype=BF16, device="cuda")
        fvk.gate_geglu(gate.data_ptr(), up.data_ptr(), reference.data_ptr(), count, stream=0)
        out = up.clone() if in_place else torch.zeros(count, dtype=BF16, device="cuda")
        rc = fvk.pi05_fused_geglu(gate.data_ptr(), (out if in_place else up).data_ptr(), out.data_ptr(), count, 0)
        torch.cuda.synchronize()
        assert rc == 0
        assert torch.equal(_bits(out), _bits(reference))


@pytest.mark.parametrize("rows, heads, head_dim", [(788, 8, 256), (1, 8, 256), (50, 8, 256), (33, 3, 64)])
def test_qkv_split_rope_is_the_shared_kernel(fvk, rows, heads, head_dim):
    qkv = _rand(rows, (heads + 2) * head_dim, seed=rows)
    generator = torch.Generator(device="cuda").manual_seed(rows + 1)
    angle = torch.rand(rows, head_dim // 2, device="cuda", generator=generator) * 6.2831853
    rope = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1).reshape(rows, head_dim).to(BF16).contiguous()

    def buffers():
        return (torch.zeros(rows, heads * head_dim, dtype=BF16, device="cuda"),
                torch.zeros(rows, head_dim, dtype=BF16, device="cuda"),
                torch.zeros(rows, head_dim, dtype=BF16, device="cuda"))

    q_ref, k_ref, v_ref = buffers()
    fvk.qkv_split_rope(qkv.data_ptr(), rope.data_ptr(), q_ref.data_ptr(), k_ref.data_ptr(), v_ref.data_ptr(),
                       rows, heads * head_dim, head_dim, head_dim, head_dim, stream=0)
    q, k, v = buffers()
    rc = fvk.pi05_fused_qkv_split_rope(qkv.data_ptr(), rope.data_ptr(), q.data_ptr(), k.data_ptr(),
                                       v.data_ptr(), rows, heads, head_dim, 0)
    torch.cuda.synchronize()
    assert rc == 0
    assert torch.equal(_bits(q), _bits(q_ref))
    assert torch.equal(_bits(k), _bits(k_ref))
    assert torch.equal(_bits(v), _bits(v_ref))


@pytest.mark.parametrize("rows, dim", [(768, 1152), (1, 1152), (511, 64)])
def test_bias_qkv_split_is_the_bias_then_the_split(fvk, rows, dim):
    qkv = _rand(rows, 3 * dim, seed=rows)
    bias = _rand(3 * dim, scale=0.3, seed=rows + 1)
    biased = qkv.clone()
    fvk.add_bias_bf16(biased.data_ptr(), bias.data_ptr(), rows, 3 * dim, stream=0)
    refs = [torch.zeros(rows, dim, dtype=BF16, device="cuda") for _ in range(3)]
    fvk.qkv_split(biased.data_ptr(), *(r.data_ptr() for r in refs), rows, dim, dim, dim, stream=0)
    outs = [torch.zeros(rows, dim, dtype=BF16, device="cuda") for _ in range(3)]
    kept = qkv.clone()
    rc = fvk.pi05_fused_bias_qkv_split(qkv.data_ptr(), bias.data_ptr(), *(o.data_ptr() for o in outs),
                                       rows, dim, 0)
    torch.cuda.synchronize()
    assert rc == 0
    assert torch.equal(_bits(qkv), _bits(kept))      # the projection is left as it was
    for out, ref in zip(outs, refs):
        assert torch.equal(_bits(out), _bits(ref))


def test_chunked_passes_refuse_what_they_cannot_take(fvk):
    """Refused (-1) with nothing launched and nothing written, so the caller
    runs the shared kernel instead."""
    buffer = torch.full((4, 3 * 256), 3.0, dtype=BF16, device="cuda")
    kept = buffer.clone()
    pointer = buffer.data_ptr()
    assert fvk.pi05_fused_geglu(pointer + 2, pointer, pointer, 64, 0) == -1          # unaligned
    assert fvk.pi05_fused_geglu(pointer, pointer, pointer, 60, 0) == -1              # not whole chunks
    assert fvk.pi05_fused_qkv_split_rope(pointer, pointer, pointer, pointer + 2, pointer, 1, 1, 256, 0) == -1
    assert fvk.pi05_fused_qkv_split_rope(pointer, pointer, pointer, pointer, pointer, 1, 1, 100, 0) == -1
    assert fvk.pi05_fused_bias_qkv_split(pointer, pointer, pointer, pointer, pointer + 2, 1, 256, 0) == -1
    assert fvk.pi05_fused_bias_qkv_split(pointer, pointer, pointer, pointer, pointer, 1, 100, 0) == -1
    torch.cuda.synchronize()
    assert torch.equal(_bits(buffer), _bits(kept))
