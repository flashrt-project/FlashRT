"""The kernels of stated arithmetic (csrc/kernels/shared_arith) against a host
evaluation of what they state.

Needs a CUDA GPU and a ``flash_rt_kernels`` build with
``-DFLASHRT_ENABLE_SHARED_ARITH=ON``; skips otherwise.

  * ``shared_linear_ordered``: per output element the lanes of fma chains
    over the inner index, their tree sum and the bias, evaluated exactly on
    the host (rationals, one rounding per operation), bit for bit; one
    descending chain is another sum; a row alone is the row in a batch; BF16
    inputs are their FP32 values;
  * ``shared_euler_step``: ``x + dt * v`` with the product and the sum
    rounded apart, and its BF16 rounding;
  * ``shared_affine_step``: ``(a x + b v) + sigma eps`` with every product
    and sum rounded on its own (FP32 on the host), the coefficients read from
    the device; one rounding of the whole expression is other bits; without
    ``eps`` the mean alone;
  * ``shared_silu``: ``x / (1 + exp(-x))`` within the device exponential's
    last place; ``shared_widen_bf16``: exact;
  * ``shared_attention``: a softmax attention within the rounding of BF16
    weights; a row alone is the row in a batch; what lies behind the valid
    keys does not matter; a device count is the count; rows stored with
    their rotary pairs adjacent give the bits of the model's column order;
  * ``shared_vision_attention``: a softmax attention over 256 tokens within
    the rounding of BF16 logits and probabilities.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def fvk():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    try:
        from flash_rt import flash_rt_kernels as kernels
    except ImportError:
        pytest.skip("flash_rt_kernels is not built")
    if not hasattr(kernels, "shared_linear_ordered"):
        pytest.skip("built without FLASHRT_ENABLE_SHARED_ARITH")
    return kernels


def _round_f32(value: Fraction) -> np.float32:
    """The FP32 nearest to a rational, ties to even (normal range)."""
    if value == 0:
        return np.float32(0.0)
    sign, magnitude = (-1 if value < 0 else 1), abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length() - 24
    while magnitude / Fraction(2) ** exponent >= 2 ** 24:
        exponent += 1
    while magnitude / Fraction(2) ** exponent < 2 ** 23:
        exponent -= 1
    scaled = magnitude / Fraction(2) ** exponent
    mantissa, rest = divmod(scaled.numerator, scaled.denominator)
    half = Fraction(rest, scaled.denominator)
    if half > Fraction(1, 2) or (half == Fraction(1, 2) and mantissa % 2):
        mantissa += 1
    return np.float32(sign * float(Fraction(mantissa) * Fraction(2) ** exponent))


def _fma(a, b, c):
    return _round_f32(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def _add(a, b):
    return _round_f32(Fraction(float(a)) + Fraction(float(b)))


def _ordered(x, w, lanes, bias, order=None):
    p = [np.float32(0.0)] * lanes
    for position, k in enumerate(range(len(x)) if order is None else order):
        p[position % lanes] = _fma(x[k], w[k], p[position % lanes])
    while len(p) > 1:                        # pairwise in index order
        p = [_add(p[i], p[i + 1]) for i in range(0, len(p), 2)]
    return p[0] if bias is None else _add(p[0], bias)


@pytest.mark.parametrize("rows, inner, outputs, bias, bf16, lanes", [
    (9, 96, 5, True, False, 32), (3, 32, 7, False, True, 1), (1, 64, 3, True, False, 32), (3, 77, 4, True, False, 32)])
def test_linear_is_the_stated_sum(fvk, rows, inner, outputs, bias, bf16, lanes):
    generator = torch.Generator(device="cuda").manual_seed(rows * 100 + inner)
    x = torch.randn(rows, inner, device="cuda", generator=generator)
    w = (0.2 * torch.randn(outputs, inner, device="cuda", generator=generator)).contiguous()
    b = (0.1 * torch.randn(outputs, device="cuda", generator=generator)).contiguous()
    x_in = x.to(torch.bfloat16).contiguous() if bf16 else x.contiguous()
    out = torch.full((rows, outputs), float("nan"), device="cuda")
    assert fvk.shared_linear_ordered(x_in.data_ptr(), w.data_ptr(), b.data_ptr() if bias else 0, out.data_ptr(),
                                     rows, inner, outputs, lanes, bf16, 0) == 0
    torch.cuda.synchronize()
    got, xh, wh, bh = out.cpu().numpy(), x_in.float().cpu().numpy(), w.cpu().numpy(), b.cpu().numpy()
    other = 0
    for r in range(rows):
        for o in range(outputs):
            start = bh[o] if bias else None
            assert got[r, o].tobytes() == _ordered(xh[r], wh[o], lanes, start).tobytes(), (r, o)
            other += got[r, o] != _ordered(xh[r], wh[o], 1, start, order=list(reversed(range(inner))))
    assert other > 0                         # control: one descending chain is another sum
    alone = torch.full((1, outputs), float("nan"), device="cuda")
    last = x_in[rows - 1:].contiguous()
    assert fvk.shared_linear_ordered(last.data_ptr(), w.data_ptr(), b.data_ptr() if bias else 0, alone.data_ptr(),
                                     1, inner, outputs, lanes, bf16, 0) == 0
    torch.cuda.synchronize()
    assert alone.cpu().numpy().tobytes() == got[rows - 1:].tobytes()
    assert fvk.shared_linear_ordered(x_in.data_ptr(), w.data_ptr(), 0, out.data_ptr(), rows, inner, outputs, 8, bf16, 0) != 0


def test_euler_step_rounds_the_product_then_the_sum(fvk):
    generator = torch.Generator(device="cuda").manual_seed(4)
    x = torch.randn(1600, device="cuda", generator=generator)
    v = (3 * torch.randn(1600, device="cuda", generator=generator)).contiguous()
    dt = float(np.float32(-1.0) / np.float32(10))
    out = torch.zeros_like(x)
    rounded = torch.zeros(1600, dtype=torch.bfloat16, device="cuda")
    assert fvk.shared_euler_step(x.data_ptr(), v.data_ptr(), dt, out.data_ptr(), rounded.data_ptr(), 1600, 0) == 0
    torch.cuda.synchronize()
    product = (np.float64(np.float32(dt)) * v.cpu().numpy().astype(np.float64)).astype(np.float32)   # exact in float64, one rounding
    expected = np.array([_round_f32(Fraction(float(a)) + Fraction(float(p))) for a, p in zip(x.cpu().numpy(), product)], dtype=np.float32)
    assert out.cpu().numpy().tobytes() == expected.tobytes()
    assert torch.equal(rounded.view(torch.int16), out.to(torch.bfloat16).view(torch.int16))
    in_place = x.clone()
    assert fvk.shared_euler_step(in_place.data_ptr(), v.data_ptr(), dt, in_place.data_ptr(), 0, 1600, 0) == 0
    torch.cuda.synchronize()
    assert torch.equal(in_place, out)


def test_affine_step_rounds_every_product_and_sum(fvk):
    if not hasattr(fvk, "shared_affine_step"):
        pytest.skip("built before shared_affine_step")
    generator = torch.Generator(device="cuda").manual_seed(6)
    n = 1600
    x = torch.randn(n, device="cuda", generator=generator)
    v = (3 * torch.randn(n, device="cuda", generator=generator)).contiguous()
    eps = torch.randn(n, device="cuda", generator=generator)
    # two steps' [a, b, sigma]: the launch reads the second from the device
    coef = torch.tensor([[1.0, -0.1, 0.0], [0.9790439, -0.13018, 0.18257418]], device="cuda")
    at = coef[1].data_ptr()
    out = torch.zeros_like(x)
    rounded = torch.zeros(n, dtype=torch.bfloat16, device="cuda")
    assert fvk.shared_affine_step(x.data_ptr(), v.data_ptr(), eps.data_ptr(), at, at + 4, at + 8, out.data_ptr(),
                                  rounded.data_ptr(), n, 0) == 0
    torch.cuda.synchronize()
    a, b, s = (np.float32(c) for c in coef[1].cpu().numpy())
    xh, vh, eh = x.cpu().numpy(), v.cpu().numpy(), eps.cpu().numpy()
    expected = (a * xh + b * vh) + s * eh                     # NumPy FP32: every operation rounded on its own
    assert expected.dtype == np.float32 and out.cpu().numpy().tobytes() == expected.tobytes()
    assert torch.equal(rounded.view(torch.int16), out.to(torch.bfloat16).view(torch.int16))
    # control: the expression rounded once is another number for some elements
    once = (np.float64(a) * xh.astype(np.float64) + np.float64(b) * vh.astype(np.float64)
            + np.float64(s) * eh.astype(np.float64)).astype(np.float32)
    assert (once != expected).any()
    # without eps the mean alone; in place
    mean = x.clone()
    assert fvk.shared_affine_step(mean.data_ptr(), v.data_ptr(), 0, at, at + 4, 0, mean.data_ptr(), 0, n, 0) == 0
    torch.cuda.synchronize()
    assert mean.cpu().numpy().tobytes() == (a * xh + b * vh).tobytes()


def test_silu_and_widen(fvk):
    generator = torch.Generator(device="cuda").manual_seed(5)
    x = (4 * torch.randn(4096, device="cuda", generator=generator)).contiguous()
    out = torch.zeros_like(x)
    assert fvk.shared_silu(x.data_ptr(), out.data_ptr(), x.numel(), 0) == 0
    torch.cuda.synchronize()
    exact = x.double() / (1 + torch.exp(-x.double()))
    assert bool(((out.double() - exact).abs() <= 2.0 ** -22 * exact.abs() + 1e-30).all())
    half = x.to(torch.bfloat16).contiguous()
    wide = torch.zeros_like(x)
    assert fvk.shared_widen_bf16(half.data_ptr(), wide.data_ptr(), x.numel(), 0) == 0
    torch.cuda.synchronize()
    assert torch.equal(wide, half.float())


BF16 = torch.bfloat16


def _bf16(*shape, seed=0, scale=1.0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (scale * torch.randn(*shape, device="cuda", generator=generator)).to(BF16).contiguous()


def _attention(fvk, q, k, v, count, *, counts=None, pairs=False):
    out = torch.full_like(q, float("nan"))
    rc = fvk.shared_attention(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                              counts.data_ptr() if counts is not None else 0, count, q.shape[-1] ** -0.5,
                              1, 1, q.shape[0], q.shape[1], q.numel(), k.numel(), pairs, 0)
    torch.cuda.synchronize()
    assert rc == 0
    return out


@pytest.mark.parametrize("rows, keys, count", [(400, 866, 831), (6248, 781, 781), (70, 64, 33), (9, 40, 1)])
def test_attention_is_a_softmax_attention_of_its_rows_alone(fvk, rows, keys, count):
    q, k, v = _bf16(rows, 256, seed=1), _bf16(keys, 256, seed=2), _bf16(keys, 256, seed=3)
    out = _attention(fvk, q, k, v, count)
    scores = q.double() @ k[:count].double().T / 16.0
    exact = torch.softmax(scores, dim=1) @ v[:count].double()
    # BF16 weights relative to the row's largest: each within 2^-9 of itself
    assert bool(((out.double() - exact).abs() <= 2.0 ** -7 * (torch.softmax(scores, dim=1) @ v[:count].double().abs()) + 2.0 ** -7 * exact.abs() + 1e-6).all())
    bits = out.view(torch.int16)
    # what lies behind the valid keys does not matter
    k_dirty, v_dirty = k.clone(), v.clone()
    k_dirty[count:], v_dirty[count:] = float("nan"), float("inf")
    assert torch.equal(_attention(fvk, q, k_dirty, v_dirty, count).view(torch.int16), bits)
    # a device count is the count
    device_count = torch.tensor([count], dtype=torch.int32, device="cuda")
    assert torch.equal(_attention(fvk, q, k, v, 7, counts=device_count).view(torch.int16), bits)
    # a row alone, and rows that start another block
    middle = rows // 2
    assert torch.equal(_attention(fvk, q[middle:middle + 1].contiguous(), k, v, count).view(torch.int16), bits[middle:middle + 1])
    assert torch.equal(_attention(fvk, q[5:].contiguous(), k, v, count).view(torch.int16), bits[5:])
    # rows stored with their rotary pairs adjacent: the model's column order is read back
    def paired(x):
        return torch.stack([x[:, :128], x[:, 128:]], dim=2).reshape(x.shape).contiguous()
    assert torch.equal(_attention(fvk, paired(q), paired(k), v, count, pairs=True).view(torch.int16), bits)


def test_attention_refuses_what_it_does_not_take(fvk):
    q, k = _bf16(8, 256, seed=1), _bf16(8, 256, seed=2)
    out = torch.zeros_like(q)
    def launch(count=8, head_dim=256, pairs=False):
        return fvk.shared_attention(q.data_ptr(), k.data_ptr(), k.data_ptr(), out.data_ptr(), 0, count, 0.0625,
                                    1, 1, 8, head_dim, q.numel(), k.numel(), pairs, 0)
    assert launch(count=0) != 0            # a group without a key
    assert launch(head_dim=250) != 0       # not whole 16-byte pieces
    assert launch(head_dim=512) != 0
    assert launch(head_dim=72, pairs=True) != 0
    torch.cuda.synchronize()
    assert not bool(out.any())


def test_vision_attention_is_a_softmax_attention(fvk):
    views, heads, dim = 2, 16, 72
    q, k, v = (_bf16(views, 256, heads, dim, seed=s) for s in (1, 2, 3))
    out = torch.full_like(q, float("nan"))
    stats = torch.zeros(2, views * heads * 256, device="cuda")
    rc = fvk.shared_vision_attention(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), stats[0].data_ptr(),
                                     stats[1].data_ptr(), dim ** -0.5, views, 256, heads, dim, 0)
    torch.cuda.synchronize()
    assert rc == 0
    qh, kh, vh = (x.double().permute(0, 2, 1, 3) for x in (q, k, v))          # [views, heads, tokens, dim]
    probabilities = torch.softmax(qh @ kh.transpose(-1, -2) * dim ** -0.5, dim=-1)
    exact = (probabilities @ vh).permute(0, 2, 1, 3)
    bound = (probabilities @ vh.abs()).permute(0, 2, 1, 3) * 2.0 ** -5 + 1e-3
    assert bool(((out.double() - exact).abs() <= bound).all())
    assert fvk.shared_vision_attention(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), stats[0].data_ptr(),
                                       stats[1].data_ptr(), dim ** -0.5, views, 128, heads, dim, 0) != 0
