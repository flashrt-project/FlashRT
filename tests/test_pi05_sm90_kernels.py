"""The SM90 attention of the Pi0.5 action rows against the stages it replaces.

Needs an SM90 GPU and a ``flash_rt_kernels`` build with
``-DFLASHRT_ENABLE_PI05_SM90=ON``; skips otherwise.

  * ``pi05_dec_attn_cluster`` is held to an FP32 softmax attention within
    the rounding of BF16 probabilities, must ignore everything past the
    valid keys, must reproduce itself, and must refuse what it does not
    serve;
  * ``pi05_dec_attn_cluster_qkv`` must equal ``qkv_split_rope`` followed by
    ``pi05_dec_attn_cluster`` bit for bit, with the prefix length given
    either way, and must not read the cache past the prefix.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

BF16 = torch.bfloat16


@pytest.fixture(scope="module")
def fvk():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    if torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("needs an SM90 GPU")
    try:
        from flash_rt import flash_rt_kernels as kernels
    except ImportError:
        pytest.skip("flash_rt_kernels is not built")
    if not hasattr(kernels, "pi05_dec_attn_cluster"):
        pytest.skip("built without FLASHRT_ENABLE_PI05_SM90")
    return kernels


def _rand(*shape, scale=1.0, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(BF16).contiguous()


def _bits(tensor):
    return tensor.view(torch.int16)


def _attention(fvk, rows, kv_len, valid=None, seed=0, poison=True):
    """Run the kernel; return (output, FP32 reference) for 8 heads of width 256."""
    q = _rand(rows, 8, 256, seed=seed)
    k = _rand(kv_len + 16, 256, seed=seed + 1)
    v = _rand(kv_len + 16, 256, seed=seed + 2)
    used = kv_len if valid is None else valid
    if poison:   # nothing past the valid keys may reach the output
        k[used:] = float("nan")
        v[used:] = float("nan")
    out = torch.full((rows, 8, 256), float("nan"), dtype=BF16, device="cuda")
    seqused = None if valid is None else torch.tensor([valid], dtype=torch.int32, device="cuda")
    scratch = torch.empty(fvk.pi05_dec_attn_cluster_scratch_floats(rows, 8, kv_len),
                          dtype=torch.float32, device="cuda")
    rc = fvk.pi05_dec_attn_cluster(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), rows, 8, 256, kv_len,
        0 if seqused is None else seqused.data_ptr(), 1.0 / 16.0, scratch.data_ptr(), 0)
    torch.cuda.synchronize()
    assert rc == 0
    scores = (q.float().reshape(rows * 8, 256) @ k[:used].float().t()) / 16.0
    reference = (torch.softmax(scores, dim=-1) @ v[:used].float()).reshape(rows, 8, 256)
    return out, reference


@pytest.mark.parametrize("rows, kv_len", [
    # one CTA; a full cluster of one sub-block; the next layouts; the action
    # horizons over the prefix; the largest shape served
    (16, 64), (17, 65), (50, 63), (3, 512), (3, 513), (10, 535), (50, 831), (1, 831),
    (50, 1018), (50, 1025), (9, 1537), (64, 2048),
])
def test_attention_against_fp32_softmax(fvk, rows, kv_len):
    out, reference = _attention(fvk, rows, kv_len)
    assert torch.isfinite(out.float()).all()
    error = (out.float() - reference).norm() / reference.norm()
    assert error < 5e-3, float(error)


@pytest.mark.parametrize("rows, kv_len, valid", [(50, 831, 700), (10, 535, 530), (50, 831, 1)])
def test_attention_attends_only_the_valid_keys(fvk, rows, kv_len, valid):
    out, reference = _attention(fvk, rows, kv_len, valid=valid)
    assert torch.isfinite(out.float()).all()
    assert (out.float() - reference).norm() / reference.norm() < 5e-3


def test_attention_reproduces_itself(fvk):
    first, _ = _attention(fvk, 50, 831, poison=False)
    for _ in range(4):
        again, _ = _attention(fvk, 50, 831, poison=False)
        assert torch.equal(_bits(first), _bits(again))


def test_attention_refuses_what_it_does_not_serve(fvk):
    longest = fvk.pi05_dec_attn_cluster_max_kv_len()
    assert fvk.pi05_dec_attn_cluster_scratch_floats(50, 8, longest) > 0
    assert fvk.pi05_dec_attn_cluster_scratch_floats(50, 8, longest + 1) == 0
    buffer = torch.zeros(16, 8, 256, dtype=BF16, device="cuda")
    scratch = torch.zeros(1 << 16, dtype=torch.float32, device="cuda")
    pointers = [buffer.data_ptr()] * 4
    # another head width, more keys than a cluster takes
    assert fvk.pi05_dec_attn_cluster(*pointers, 16, 8, 128, 16, 0, 1.0, scratch.data_ptr(), 0) != 0
    assert fvk.pi05_dec_attn_cluster(*pointers, 16, 8, 256, longest + 1, 0, 1.0,
                                     scratch.data_ptr(), 0) != 0


def _projection(rows, seed):
    """A QKV projection [rows, 10 * 256] and the rows' RoPE (cos, sin) pairs [rows, 256]."""
    qkv = _rand(rows, 10 * 256, seed=seed)
    generator = torch.Generator(device="cuda").manual_seed(seed + 1)
    angle = torch.rand(rows, 128, device="cuda", generator=generator) * 6.2831853
    rope = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1).reshape(rows, 256)
    return qkv, rope.to(BF16).contiguous()


@pytest.mark.parametrize("rows, prefix, kv_len, by_pointer", [
    (50, 781, 831, False), (10, 525, 535, False), (50, 781, 831, True),
    (50, 600, 831, True),      # a shorter prompt in a fixed-shape graph
    (50, 768, 831, True),      # the action rows start on a CTA's first key
    (7, 60, 67, False), (9, 400, 409, True), (64, 1984, 2048, False),
])
def test_attention_from_the_projection_is_the_split_then_the_attention(fvk, rows, prefix, kv_len,
                                                                       by_pointer):
    """Bit for bit: RoPE applied in the kernel is qkv_split_rope's, and the
    action rows read from the projection are the rows the split would have
    appended to the cache."""
    qkv, rope = _projection(rows, seed=rows + prefix)
    k_cache = _rand(kv_len + 16, 256, seed=11)
    v_cache = _rand(kv_len + 16, 256, seed=12)
    scratch = torch.empty(fvk.pi05_dec_attn_cluster_scratch_floats(rows, 8, kv_len),
                          dtype=torch.float32, device="cuda")
    scale = 1.0 / 16.0

    # The two launches: split + RoPE appends K and V after the prefix.
    q = torch.zeros(rows, 8 * 256, dtype=BF16, device="cuda")
    k_ref, v_ref = k_cache.clone(), v_cache.clone()
    fvk.qkv_split_rope(qkv.data_ptr(), rope.data_ptr(), q.data_ptr(),
                       k_ref.data_ptr() + prefix * 256 * 2, v_ref.data_ptr() + prefix * 256 * 2,
                       rows, 8 * 256, 256, 256, 256, stream=0)
    used = torch.tensor([prefix + rows], dtype=torch.int32, device="cuda")
    reference = torch.zeros(rows, 8, 256, dtype=BF16, device="cuda")
    assert fvk.pi05_dec_attn_cluster(
        q.data_ptr(), k_ref.data_ptr(), v_ref.data_ptr(), reference.data_ptr(), rows, 8, 256, kv_len,
        used.data_ptr(), scale, scratch.data_ptr(), 0) == 0
    torch.cuda.synchronize()

    # One launch: nothing past the prefix is read from the cache.
    k_cache[prefix:] = float("nan")
    v_cache[prefix:] = float("nan")
    out = torch.full((rows, 8, 256), float("nan"), dtype=BF16, device="cuda")
    start = torch.tensor([prefix], dtype=torch.int32, device="cuda")
    # Given by pointer, the device value is the prefix and the integer is not read.
    assert fvk.pi05_dec_attn_cluster_qkv(
        qkv.data_ptr(), rope.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), out.data_ptr(),
        rows, 8, 256, kv_len, start.data_ptr() if by_pointer else 0,
        max(prefix - 37, 0) if by_pointer else prefix, scale, scratch.data_ptr(), 0) == 0
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    assert torch.equal(_bits(out), _bits(reference))


def test_attention_from_the_projection_refuses_a_prefix_past_the_keys(fvk):
    qkv, rope = _projection(8, seed=0)
    cache = torch.zeros(64, 256, dtype=BF16, device="cuda")
    out = torch.zeros(8, 8, 256, dtype=BF16, device="cuda")
    scratch = torch.zeros(1 << 16, dtype=torch.float32, device="cuda")
    assert fvk.pi05_dec_attn_cluster_qkv(
        qkv.data_ptr(), rope.data_ptr(), cache.data_ptr(), cache.data_ptr(), out.data_ptr(),
        8, 8, 256, 64, 0, 60, 1.0, scratch.data_ptr(), 0) != 0


def test_attention_refuses_unaligned_operands(fvk):
    q = torch.zeros(17, 8, 256, dtype=BF16, device="cuda")
    cache = torch.zeros(80, 256, dtype=BF16, device="cuda")
    scratch = torch.zeros(1 << 16, dtype=torch.float32, device="cuda")
    arguments = (16, 8, 256, 64, 0, 1.0, scratch.data_ptr(), 0)
    assert fvk.pi05_dec_attn_cluster(q.data_ptr(), cache.data_ptr(), cache.data_ptr(), q.data_ptr(),
                                     *arguments) == 0
    torch.cuda.synchronize()
    assert fvk.pi05_dec_attn_cluster(q.data_ptr() + 2, cache.data_ptr(), cache.data_ptr(), q.data_ptr(),
                                     *arguments) != 0
    assert fvk.pi05_dec_attn_cluster(q.data_ptr(), cache.data_ptr() + 2, cache.data_ptr(), q.data_ptr(),
                                     *arguments) != 0
    assert fvk.pi05_dec_attn_cluster(q.data_ptr(), cache.data_ptr(), cache.data_ptr() + 2, q.data_ptr(),
                                     *arguments) != 0
