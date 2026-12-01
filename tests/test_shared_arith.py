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
  * ``shared_attention_view``: from the kernel's own scores the stated
    maximum, weights, segment sums and sum bit for bit, the output from its
    segments' products bit for bit, controls of another structure; the
    launch's choices (the blocks a row tile is spread over, the rows a block)
    do not change a bit;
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


SEGMENT = 128     # G of attention.cuh's definition: the keys of a segment
_COEF = np.array([0.0, 0.6931471805599453, 0.2402265069591007, 0.05550410866482158, 0.009618129107628477,
                  0.0013333558146428443, 0.00015403530393381608, 1.5252733804059841e-05], dtype=np.float32)


def _fma32(a, b, c):
    """fma in FP32, rounded once: the product is exact in float64, TwoSum gives the sum's error, and a sum that
    falls on a tie between two FP32 neighbours goes the way of the error."""
    a, b, c = (np.asarray(x, dtype=np.float32).astype(np.float64) for x in (a, b, c))
    p = a * b
    s = p + c
    bb = s - p
    err = (p - (s - bb)) + (c - bb)
    r = s.astype(np.float32)
    r64 = r.astype(np.float64)
    up = np.nextafter(r, np.float32(np.inf)).astype(np.float64)
    down = np.nextafter(r, np.float32(-np.inf)).astype(np.float64)
    lo, hi = np.where(r64 > s, down, r64), np.where(r64 > s, r64, up)
    tie = (r64 != s) & ((lo + hi) * 0.5 == s)
    return np.where(tie & (err > 0), hi, np.where(tie & (err < 0), lo, r64)).astype(np.float32)


def _bf16_bits(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _weights(t, m, count):
    """e of the definition from the kernel's t [rows, keys] and M [rows]."""
    n = np.rint(t).astype(np.float32)
    f, below = (t - n).astype(np.float32), (m[:, None] - n).astype(np.float32)
    g = np.full_like(t, _COEF[7])
    for j in range(6, 0, -1):
        g = _fma32(f, g, np.full_like(t, _COEF[j]))
    g = _fma32(f, g, np.ones_like(t))
    e = np.ldexp(g, -np.minimum(below, 64).astype(np.int32)).astype(np.float32)
    e[below > 64] = 0
    e[:, count:] = 0
    return e


def _chunk(e, k0, k1):
    a = [np.zeros(e.shape[0], np.float32) for _ in range(4)]
    for key in range(k0, k1):          # lane i: the keys with (k mod 8) in {2 i, 2 i + 1}, ascending from +0
        a[(key % 8) // 2] = a[(key % 8) // 2] + e[:, key]
    return (a[0] + a[1]) + (a[2] + a[3])


def _segment_sums(e, count, segment):
    out = []
    for s0 in range(0, count, segment):
        total = np.zeros(e.shape[0], np.float32)
        for k0 in range(s0, min(s0 + segment, count), 32):
            total = total + _chunk(e, k0, min(k0 + 32, count))
        out.append(total)
    return out


def _ascending(parts):
    total = np.zeros_like(parts[0])
    for part in parts:
        total = total + part
    return total


def _pairwise(parts):
    parts = list(parts)
    while len(parts) > 1:
        parts = [parts[i] + parts[i + 1] for i in range(0, len(parts) - 1, 2)] + ([parts[-1]] if len(parts) % 2 else [])
    return parts[0]


def _attention_view(fvk, q, k, v, counts, *, spread=0, block_rows=0, view=True, host_count=0, pairs=False):
    """q [groups, rows, 256], k and v [groups, keys, 256]; the kernel's out and, with view, w, l, t, M, l_j, A_j."""
    groups, rows, hd = q.shape
    keys = k.shape[1]
    w_pitch, seg_pitch = (keys + 7) // 8 * 8, (keys + SEGMENT - 1) // SEGMENT
    out = torch.full_like(q, float("nan"))
    d = torch.tensor(counts, dtype=torch.int32, device="cuda")
    f32 = dict(device="cuda", dtype=torch.float32)
    w = torch.zeros(groups, rows, w_pitch, device="cuda", dtype=torch.int16)
    l, m = torch.zeros(groups, rows, **f32), torch.zeros(groups, rows, **f32)
    t = torch.zeros(groups, rows, w_pitch, **f32)
    l_seg, a_seg = torch.zeros(groups, rows, seg_pitch, **f32), torch.zeros(groups, rows, seg_pitch, hd, **f32)
    ptr = (lambda x: x.data_ptr()) if view else (lambda x: 0)
    rc = fvk.shared_attention_view(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), 0 if host_count else d.data_ptr(),
                                   host_count, hd ** -0.5, groups, 1, rows, hd, rows * hd, keys * hd, pairs,
                                   ptr(w), ptr(l), ptr(t), ptr(m), ptr(l_seg), ptr(a_seg), w_pitch, seg_pitch, spread, block_rows, 0)
    torch.cuda.synchronize()
    assert rc == 0
    result = {"out": out.view(torch.int16).cpu().numpy().view(np.uint16)}
    if view:
        result.update(w=w.cpu().numpy().view(np.uint16), l=l.cpu().numpy(), t=t.cpu().numpy(), m=m.cpu().numpy(),
                      l_seg=l_seg.cpu().numpy(), a_seg=a_seg.cpu().numpy())
    return result


def _launch_available(fvk, spread, block_rows):
    """Whether the device runs this launch choice (clusters for a spread, shared memory for a block shape)."""
    if hasattr(fvk, "shared_attention_launch_available"):
        return bool(fvk.shared_attention_launch_available(spread, block_rows))
    return torch.cuda.get_device_capability()[0] >= 9 or (spread <= 1 and block_rows == 0)


ATTENTION_CASES = [(1, 400, 866, [866]), (3, 70, 1100, [1, 1025, 600]), (4, 40, 300, [31, 32, 33, 300]),
                   (3, 33, 260, [128, 129, 255])]


@pytest.mark.parametrize("groups, rows, keys, counts, spread, block_rows", [c + (0, 0) for c in ATTENTION_CASES] + [
    (2, 200, 1100, [1025, 700], 1, 64)])   # the walk of one block a tile: scores kept (700 keys) and taken again (1025)
def test_attention_is_the_stated_definition(fvk, groups, rows, keys, counts, spread, block_rows):
    """From the kernel's own t: M, w, the l_j and l bit for bit; from its A_j: out bit for bit; t and the A_j
    within their accumulations' bounds; controls (no segments, segments of 64, the segments pairwise, the weights
    divided first) that are other bits."""
    if not _launch_available(fvk, spread, block_rows):
        pytest.skip(f"the device does not run spread {spread}, block_rows {block_rows}")
    q, k, v = _bf16(groups, rows, 256, seed=11), _bf16(groups, keys, 256, seed=12), _bf16(groups, keys, 256, seed=13)
    got = _attention_view(fvk, q, k, v, counts, spread=spread, block_rows=block_rows)
    c = np.float32(np.float64(np.float32(256 ** -0.5)) * 1.4426950408889634)
    other = dict(chain=0, seg64=0, pairwise=0, normalized=0, out_pairwise=0)
    for g, count in enumerate(counts):
        qd, kd, vd = q[g].double().cpu().numpy(), k[g, :count].double().cpu().numpy(), v[g, :count].double().cpu().numpy()
        t = got["t"][g][:, :count]
        dot, mag = qd @ kd.T, np.abs(qd) @ np.abs(kd).T
        assert (np.abs(t - dot * c) <= 18 * 6.0e-8 * mag * c + 1e-30).all()          # 16 steps of 16 products
        m = np.rint(t).max(axis=1).astype(np.float32)
        assert m.tobytes() == got["m"][g].tobytes()
        e = _weights(t, m, count)
        assert (got["w"][g][:, :count] == _bf16_bits(e)).all()
        lj = _segment_sums(e, count, SEGMENT)
        l = _ascending(lj)
        assert np.stack(lj, axis=1).tobytes() == np.ascontiguousarray(got["l_seg"][g][:, :len(lj)]).tobytes()
        assert l.tobytes() == got["l"][g].tobytes()
        other["chain"] += int((_ascending(_segment_sums(e, count, 1 << 30)) != l).sum())
        other["seg64"] += int((_ascending(_segment_sums(e, count, 64)) != l).sum())
        other["pairwise"] += int((_pairwise(lj) != l).sum())
        other["normalized"] += int((_bf16_bits(e / l[:, None]) != got["w"][g][:, :count]).sum())
        # A_j within the bound of its segment's sum; out from the kernel's A_j in ascending order, one division
        wv = got["w"][g][:, :count].astype(np.uint32) << 16
        wd = wv.view(np.float32).astype(np.float64)
        parts = []
        for j in range(len(lj)):
            lo, hi = j * SEGMENT, min((j + 1) * SEGMENT, count)
            exact, size = wd[:, lo:hi] @ vd[lo:hi], np.abs(wd[:, lo:hi]) @ np.abs(vd[lo:hi])
            part = got["a_seg"][g][:, j, :]
            assert (np.abs(part - exact) <= 10 * 6.0e-8 * size + 1e-30).all()      # 8 steps of 16 products
            parts.append(part.astype(np.float32))
        total = _ascending(parts)
        assert (_bf16_bits(total / l[:, None]) == got["out"][g]).all()
        other["out_pairwise"] += int((_bf16_bits(_pairwise(parts) / l[:, None]) != got["out"][g]).sum())
    if max(counts) > 2 * SEGMENT:
        assert other["chain"] > 0 and other["seg64"] > 0, other
    if max(counts) > 3 * SEGMENT:      # (with three segments the pairwise combine is the ascending one)
        assert other["pairwise"] > 0, other
    assert other["normalized"] > 0, other


@pytest.mark.parametrize("groups, rows, keys, counts", ATTENTION_CASES[:2] + [(2, 900, 866, [866, 801])])
def test_attention_launch_choices_do_not_change_a_bit(fvk, groups, rows, keys, counts):
    """The blocks a row tile's segments are spread over (1: one block walks them; fewer than the segments: passes),
    the rows a block, q and k stored with their rotary pairs adjacent, the view's outputs, a host count: the same
    output bits; a group alone is the group in a batch."""
    q, k, v = _bf16(groups, rows, 256, seed=21), _bf16(groups, keys, 256, seed=22), _bf16(groups, keys, 256, seed=23)
    def paired(x):
        return torch.stack([x[..., :128], x[..., 128:]], dim=-1).reshape(x.shape).contiguous()
    qp, kp = paired(q), paired(k)
    bits = _attention_view(fvk, q, k, v, counts, view=False)["out"]
    assert (_attention_view(fvk, q, k, v, counts)["out"] == bits).all()
    for spread in (0, 1, 2, 3, 8):
        for block_rows in (0, 32, 64):
            if not _launch_available(fvk, spread, block_rows):
                continue
            assert (_attention_view(fvk, q, k, v, counts, spread=spread, block_rows=block_rows, view=False)["out"] == bits).all(), (spread, block_rows)
            assert (_attention_view(fvk, qp, kp, v, counts, spread=spread, block_rows=block_rows, view=False, pairs=True)["out"] == bits).all(), \
                ("pairs", spread, block_rows)
    last = groups - 1
    alone = _attention_view(fvk, q[last:].contiguous(), k[last:].contiguous(), v[last:].contiguous(), counts[last:],
                            view=False, host_count=counts[last])["out"]
    assert (alone == bits[last:]).all()


SPLIT_CASES = [(1, 1, 80, 562, [562]),                    # an action expert's rows over one sample's keys
               (1, 1, 4416, 552, [552]),                  # a prefix's rows, eight heads a key head
               (16, 1, 80, 562, [562 - 7 * i for i in range(16)]),
               (3, 2, 70, 1100, [1, 1025, 600]), (4, 1, 40, 300, [31, 32, 33, 300]), (2, 1, 900, 2100, [2100, 1500])]


@pytest.mark.parametrize("groups, minor, rows, keys, counts", SPLIT_CASES)
def test_attention_split_and_stream_are_the_walk(fvk, groups, minor, rows, keys, counts):
    """A device without clusters: a block a segment of a row tile (the split) and the walk streamed in pieces of 64
    rows a block give the walk's bits,
    q and k stored with their rotary pairs adjacent or not, a host count, launch after launch (each tile's ticket back
    at zero); the launch's own choice is one of them. With counts on the device the host count is not a bound."""
    if torch.cuda.get_device_capability()[0] >= 9:
        pytest.skip("the split is a launch of devices without clusters")
    if not hasattr(fvk, "shared_attention_form"):
        pytest.skip("flash_rt_kernels without shared_attention_form")
    q = _bf16(groups, rows, minor, 256, seed=31)
    k, v = _bf16(groups, keys, minor, 256, seed=32), _bf16(groups, keys, minor, 256, seed=33)
    def paired(x):
        return torch.stack([x[..., :128], x[..., 128:]], dim=-1).reshape(x.shape).contiguous()
    d = torch.tensor(counts, dtype=torch.int32, device="cuda")
    def run(form, qq=q, kk=k, pairs=False, host=False):
        out = torch.full_like(qq, float("nan"))
        code = fvk.shared_attention_form(qq.data_ptr(), kk.data_ptr(), v.data_ptr(), out.data_ptr(),
                                         0 if host else d.data_ptr(), counts[0] if host else 7, 0.0625, groups, minor,
                                         rows, 256, rows * minor * 256, keys * minor * 256, pairs, form, 0)
        torch.cuda.synchronize()
        assert code == 0, (form, code)
        return out.view(torch.int16)
    walk = run(1)
    for form in (2, 3):
        for _ in range(3):
            assert torch.equal(run(form), walk), form
        assert torch.equal(run(form, paired(q), paired(k), pairs=True), walk), form
        if len(set(counts)) == 1:
            assert torch.equal(run(form, host=True), walk), form
    assert torch.equal(run(0), walk)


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
    def view(spread=0, block_rows=0):
        return fvk.shared_attention_view(q.data_ptr(), k.data_ptr(), k.data_ptr(), out.data_ptr(), 0, 8, 0.0625,
                                         1, 1, 8, 256, q.numel(), k.numel(), False, 0, 0, 0, 0, 0, 0, 8, 1,
                                         spread, block_rows, 0)
    assert view(spread=9) != 0             # more blocks than a cluster takes
    assert view(block_rows=48) != 0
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

