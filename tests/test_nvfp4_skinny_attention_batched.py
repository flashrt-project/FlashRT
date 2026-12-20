"""``nvfp4_skinny_partials_attention_batched``: the skinny partials attention for several samples in one launch.

  * each sample is ``nvfp4_skinny_partials_attention`` run on that sample alone, bit for bit (self attention
    over its own rows; cross attention over its own K / V rows at its valid count), with and without PDL;
  * keys past a sample's valid count, and the other samples' rows and keys, change no bit of it; a valid count
    outside [1, rows held] counts as its nearest end;
  * it is close to a float64 reference, and the comparison sees one key too many;
  * bad arguments are refused.

GPU only (a GPU_ARCH=120 build with the skinny NVFP4 family).
"""

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
if not hasattr(fvk, "nvfp4_skinny_partials_attention_batched"):
    pytest.skip("built without the batched skinny partials attention", allow_module_level=True)

HEADS = 32
SPLITS = 3


def _scalars(gen):
    a_gs = torch.tensor([0.75], dtype=torch.float32, device="cuda")
    w_gs = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    return a_gs, w_gs


def _partials(n_rows, n_proj, gen):
    return torch.randn(SPLITS, n_rows, n_proj, generator=gen, device="cuda") * 0.6


def _bias(n_proj, gen):
    return (torch.randn(n_proj, generator=gen, device="cuda") * 0.2).to(torch.bfloat16)


def _kv(n_rows, kv_ld, gen):
    m = (torch.randn(n_rows, kv_ld, generator=gen, device="cuda") * 0.8).to(torch.bfloat16)
    return m


def _batched(part, a_gs, w_gs, bias, n_proj, k, v, kv_ld, kv_rows, used, out, batch, rows, hd, pdl=True):
    rc = fvk.nvfp4_skinny_partials_attention_batched(
        part.data_ptr(), SPLITS, a_gs.data_ptr(), w_gs.data_ptr(), bias.data_ptr(), n_proj,
        0 if k is None else k.data_ptr(), 0 if v is None else v.data_ptr(), kv_ld, kv_rows,
        0 if used is None else used.data_ptr(), k is not None, out.data_ptr(), batch, rows, HEADS, hd,
        hd ** -0.5, pdl, 0)
    torch.cuda.synchronize()
    return rc


def _alone(part, a_gs, w_gs, bias, n_proj, k, v, kv_ld, kv_seq, rows, hd, pdl=True):
    out = torch.zeros(rows, HEADS * hd, dtype=torch.bfloat16, device="cuda")
    rc = fvk.nvfp4_skinny_partials_attention(
        part.data_ptr(), SPLITS, a_gs.data_ptr(), w_gs.data_ptr(), bias.data_ptr(), n_proj,
        0 if k is None else k.data_ptr(), 0 if v is None else v.data_ptr(), kv_ld, kv_seq, k is not None,
        out.data_ptr(), rows, HEADS, hd, hd ** -0.5, pdl, 0)
    torch.cuda.synchronize()
    assert rc == 0
    return out


def _bits(t):
    return t.view(torch.int16)


def _self_case(batch, rows, hd, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n_proj = 3 * HEADS * hd
    part = _partials(batch * rows, n_proj, gen)
    return part, _bias(n_proj, gen), n_proj


def _cross_case(batch, rows, kv_rows, hd, seed):
    """Q partials of one head block; K / V column slices of one wider matrix (as the cross K / V GEMM writes
    them: kv_ld past the two)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n_proj = HEADS * hd
    kv_ld = 4 * HEADS * hd
    part = _partials(batch * rows, n_proj, gen)
    kv = _kv(batch * kv_rows, kv_ld, gen)
    k, v = kv[:, :HEADS * hd], kv[:, 2 * HEADS * hd:3 * HEADS * hd]
    return part, _bias(n_proj, gen), n_proj, kv, k, v, kv_ld


@pytest.mark.parametrize("pdl", [True, False])
@pytest.mark.parametrize("hd", [48, 64])
@pytest.mark.parametrize("batch", [1, 3, 16])
def test_self_attention_each_sample_is_the_kernel_alone(batch, hd, pdl):
    rows = 41
    part, bias, n_proj = _self_case(batch, rows, hd, seed=batch * 100 + hd)
    a_gs, w_gs = _scalars(None)
    out = torch.zeros(batch * rows, HEADS * hd, dtype=torch.bfloat16, device="cuda")
    assert _batched(part, a_gs, w_gs, bias, n_proj, None, None, 0, rows, None, out, batch, rows, hd, pdl) == 0
    for b in range(batch):
        ref = _alone(part[:, b * rows:(b + 1) * rows].contiguous(), a_gs, w_gs, bias, n_proj, None, None, 0, rows,
                     rows, hd, pdl)
        assert torch.equal(_bits(out[b * rows:(b + 1) * rows]), _bits(ref)), b


@pytest.mark.parametrize("pdl", [True, False])
@pytest.mark.parametrize("hd", [48, 64])
@pytest.mark.parametrize("used, kv_rows", [(None, 128), ([24], 24), ([16, 21, 24], 24), ([129, 200, 57, 1], 200),
                                           ([64, 63, 32, 33], 64)])
def test_cross_attention_each_sample_is_the_kernel_alone_at_its_length(used, kv_rows, hd, pdl):
    rows = 41
    batch = 3 if used is None else len(used)
    part, bias, n_proj, _, k, v, kv_ld = _cross_case(batch, rows, kv_rows, hd, seed=kv_rows + batch)
    a_gs, w_gs = _scalars(None)
    used_dev = None if used is None else torch.tensor(used, dtype=torch.int32, device="cuda")
    out = torch.zeros(batch * rows, HEADS * hd, dtype=torch.bfloat16, device="cuda")
    assert _batched(part, a_gs, w_gs, bias, n_proj, k, v, kv_ld, kv_rows, used_dev, out, batch, rows, hd, pdl) == 0
    for b in range(batch):
        n = kv_rows if used is None else used[b]
        ref = _alone(part[:, b * rows:(b + 1) * rows].contiguous(), a_gs, w_gs, bias, n_proj,
                     k[b * kv_rows:], v[b * kv_rows:], kv_ld, n, rows, hd, pdl)
        assert torch.equal(_bits(out[b * rows:(b + 1) * rows]), _bits(ref)), (b, n)


def test_keys_past_the_valid_count_and_other_samples_change_no_bit():
    rows, kv_rows, hd, used = 41, 64, 48, [40, 64, 17]
    batch = len(used)
    part, bias, n_proj, kv, k, v, kv_ld = _cross_case(batch, rows, kv_rows, hd, seed=7)
    a_gs, w_gs = _scalars(None)
    used_dev = torch.tensor(used, dtype=torch.int32, device="cuda")

    def run():
        out = torch.zeros(batch * rows, HEADS * hd, dtype=torch.bfloat16, device="cuda")
        assert _batched(part, a_gs, w_gs, bias, n_proj, k, v, kv_ld, kv_rows, used_dev, out, batch, rows, hd) == 0
        return out

    before = run()
    for b, n in enumerate(used):
        kv[b * kv_rows + n:(b + 1) * kv_rows] = 1e4          # past the valid count
    assert torch.equal(_bits(run()), _bits(before))
    kv[kv_rows:kv_rows + used[1]] *= -2.0                     # sample 1's valid keys and values
    after = run()
    assert not torch.equal(_bits(after[rows:2 * rows]), _bits(before[rows:2 * rows]))
    assert torch.equal(_bits(after[:rows]), _bits(before[:rows]))
    assert torch.equal(_bits(after[2 * rows:]), _bits(before[2 * rows:]))
    before = after
    part[:, :rows] *= -3.0                                  # sample 0's queries
    after = run()
    assert not torch.equal(_bits(after[:rows]), _bits(before[:rows]))
    assert torch.equal(_bits(after[rows:]), _bits(before[rows:]))

    # self: another sample's rows change no bit of this one
    part, bias, n_proj = _self_case(batch, rows, hd, seed=8)
    out0 = torch.zeros(batch * rows, HEADS * hd, dtype=torch.bfloat16, device="cuda")
    assert _batched(part, a_gs, w_gs, bias, n_proj, None, None, 0, rows, None, out0, batch, rows, hd) == 0
    part[:, rows:2 * rows] += 5.0
    out1 = torch.zeros_like(out0)
    assert _batched(part, a_gs, w_gs, bias, n_proj, None, None, 0, rows, None, out1, batch, rows, hd) == 0
    assert torch.equal(_bits(out1[:rows]), _bits(out0[:rows]))
    assert torch.equal(_bits(out1[2 * rows:]), _bits(out0[2 * rows:]))
    assert not torch.equal(_bits(out1[rows:2 * rows]), _bits(out0[rows:2 * rows]))


def test_a_valid_count_outside_the_rows_held_counts_as_its_nearest_end():
    rows, kv_rows, hd = 41, 64, 48
    part, bias, n_proj, _, k, v, kv_ld = _cross_case(4, rows, kv_rows, hd, seed=9)
    a_gs, w_gs = _scalars(None)

    def run(used):
        out = torch.zeros(4 * rows, HEADS * hd, dtype=torch.bfloat16, device="cuda")
        used = torch.tensor(used, dtype=torch.int32, device="cuda")
        assert _batched(part, a_gs, w_gs, bias, n_proj, k, v, kv_ld, kv_rows, used, out, 4, rows, hd) == 0
        return out

    assert torch.equal(_bits(run([0, -5, 65, 1000])), _bits(run([1, 1, 64, 64])))


def _reference(q, k, v, hd):
    """float64 attention per head: q [rows, H*hd], k / v [n, H*hd]."""
    rows, n = q.shape[0], k.shape[0]
    q = q.double().view(rows, HEADS, hd).transpose(0, 1)
    k = k.double().view(n, HEADS, hd).transpose(0, 1)
    v = v.double().view(n, HEADS, hd).transpose(0, 1)
    p = torch.softmax(q @ k.transpose(1, 2) * hd ** -0.5, dim=-1)
    return (p @ v).transpose(0, 1).reshape(rows, HEADS * hd)


def test_close_to_a_float64_reference_that_sees_one_key_too_many():
    rows, kv_rows, hd, used = 41, 48, 48, [30, 48]
    batch = len(used)
    part, bias, n_proj, _, k, v, kv_ld = _cross_case(batch, rows, kv_rows, hd, seed=11)
    a_gs, w_gs = _scalars(None)
    used_dev = torch.tensor(used, dtype=torch.int32, device="cuda")
    out = torch.zeros(batch * rows, HEADS * hd, dtype=torch.bfloat16, device="cuda")
    assert _batched(part, a_gs, w_gs, bias, n_proj, k, v, kv_ld, kv_rows, used_dev, out, batch, rows, hd) == 0
    alpha = float(a_gs.item() * w_gs.item())
    q = (part.sum(0) * alpha + bias.float()).to(torch.bfloat16)
    b, n = 0, used[0]
    sl = slice(b * rows, (b + 1) * rows)
    good = _reference(q[sl], k[:n], v[:n], hd)
    extra = _reference(q[sl], k[:n + 1], v[:n + 1], hd)
    err = (out[sl].double() - good).abs().max().item()
    err_extra = (out[sl].double() - extra).abs().max().item()
    assert err < 2e-2, err
    assert err_extra > 4 * err, (err, err_extra)


def test_bad_arguments_are_refused():
    rows, hd = 41, 48
    part, bias, n_proj = _self_case(2, rows, hd, seed=1)
    a_gs, w_gs = _scalars(None)
    out = torch.zeros(2 * rows, HEADS * hd, dtype=torch.bfloat16, device="cuda")
    used = torch.tensor([3, 4], dtype=torch.int32, device="cuda")
    assert _batched(part, a_gs, w_gs, bias, n_proj, None, None, 0, rows + 1, None, out, 2, rows, hd) != 0
    assert _batched(part, a_gs, w_gs, bias, n_proj, None, None, 0, rows, used, out, 2, rows, hd) != 0
    assert _batched(part, a_gs, w_gs, bias, n_proj, None, None, 0, rows, None, out, 0, rows, hd) != 0
    assert _batched(part, a_gs, w_gs, bias, n_proj, None, None, 0, rows, None, out, 2, rows, 32) != 0
    _, _, _, _, k, v, kv_ld = _cross_case(2, rows, 2000, hd, seed=2)
    assert _batched(part, a_gs, w_gs, bias, n_proj, k, v, kv_ld, 2000, None, out, 2, rows, hd) != 0
    # more keys than one block's shared memory stages (~480 at hd 48 on sm_120): refused, not launched
    if torch.cuda.get_device_capability() == (12, 0):
        assert _batched(part, a_gs, w_gs, bias, n_proj, k, v, kv_ld, 640, None, out, 2, rows, hd) != 0
        assert _batched(part, a_gs, w_gs, bias, n_proj, k, v, kv_ld, 448, None, out, 2, rows, hd) == 0
