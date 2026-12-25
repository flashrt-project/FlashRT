"""Dispatch and arithmetic tests for the W7900D encoder GeGLU path."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flash_rt.amd.models.pi05_rdna import encoder_geglu as geglu


def test_gate_up_layout_requires_supported_capacity_and_extension(monkeypatch):
    monkeypatch.delenv("FLASHRT_RDNA35_HIP_ENCODER_FFN", raising=False)
    kernels = SimpleNamespace(pi05_encoder_geglu_rdna3_w7900d=lambda: None)
    assert geglu.supported(kernels, 1)
    assert geglu.supported(kernels, 200)
    assert not geglu.supported(kernels, 201)
    assert not geglu.supported(kernels, 0)
    assert not geglu.supported(SimpleNamespace(), 200)
    monkeypatch.setenv("FLASHRT_RDNA35_HIP_ENCODER_FFN", "0")
    assert not geglu.supported(kernels, 200)


def test_gate_up_rejects_wrong_weight_or_layout():
    with pytest.raises(ValueError, match="weights"):
        geglu.pack(torch.empty(2048, 8, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="weights"):
        geglu.load_layers(torch.empty(1), torch.empty(1))
    with pytest.raises(ValueError, match="buffers"):
        arg = torch.empty(1, dtype=torch.bfloat16)
        geglu.run(None, arg, arg, arg, arg)


def test_gate_up_unpacked_route_uses_original_backend():
    from flash_rt.amd.models.pi05_rdna.w7900d import Pi05PipelineW7900d

    calls = []
    pipeline = Pi05PipelineW7900d.__new__(Pi05PipelineW7900d)
    pipeline.gemm = SimpleNamespace(linear=lambda *args: calls.append(args))
    pipeline.ops = SimpleNamespace(merged_encoder_ffn=True, gelu_mul_merged=lambda *args: calls.append(args))
    norm, hidden, tmp = object(), object(), object()
    weight = torch.empty(2, 6)
    pipeline._encoder_geglu(hidden, norm, weight, tmp, None, None)
    assert calls == [(tmp, norm, weight), (hidden, tmp)]


def test_gate_up_matches_separate_bf16_projections_and_activation():
    if not torch.cuda.is_available():
        pytest.skip("requires W7900D")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.name != "AMD Radeon Pro W7900D" or props.gcnArchName.split(":")[0] != "gfx1100":
        pytest.skip("requires W7900D")
    from flash_rt.amd import flash_rt_amd_kernels as kernels
    # Use one sign per output channel so exact dot products have no
    # cancellation. Mixed-sign WMMA sums can differ from scalar FP32 at
    # BF16 rounding boundaries even for powers of two.
    generator = torch.Generator(device="cuda").manual_seed(351)

    def sample(*shape):
        return torch.randint(0, 2, shape, generator=generator, device="cuda").bfloat16() / 16

    x = sample(712, 2048)
    weight = sample(32768, 2048).t()
    weight[:, ::3].neg_()
    packed = geglu.pack(weight)
    assert packed.is_contiguous()
    assert torch.equal(geglu.unpack(packed).view(torch.int16), weight.view(torch.int16))
    # Gate and Up start in different 96-column stripes. Probe both
    # sides of the first stripe and the wrap at column 1536.
    for column in (0, 31, 32, 95, 96, 1535, 1536, 16383, 16384, 16415, 16416, 32767):
        half, n = divmod(column, 16384)
        start = (column // 96 * 128) % 2048
        head = packed[n // 16, 0, half, :, n % 16].flatten()
        assert torch.equal(head, weight[start:start + 16, column])
    gate_up = (x.float() @ weight.float()).bfloat16()
    expected = x.new_empty((712, 16384))
    kernels.gelu_mul_merged_rdna(expected.data_ptr(), gate_up.data_ptr(), 712, 16384,
                                 torch.cuda.current_stream().cuda_stream)
    actual = torch.empty_like(expected)
    for rows in (513, 527, 528, 529, 544, 576, 577, 655, 670, 712):
        guarded = x.new_full(((rows + 15) // 16 * 16 + 2, 4096), 17)
        workspace = guarded[1:-1]
        actual.fill_(17)
        geglu.run(kernels.pi05_encoder_geglu_rdna3_w7900d,
                  actual[:rows], x[:rows], packed, workspace)
        assert torch.equal(actual[:rows].view(torch.int16), expected[:rows].view(torch.int16))
        assert (actual[rows:] == 17).all()
        assert (guarded[[0, -1]] == 17).all()

    with pytest.raises(ValueError, match="buffers"):
        geglu.run(None, actual, x, packed, workspace[:-1])
    with pytest.raises(ValueError, match="overlapping"):
        geglu.run(kernels.pi05_encoder_geglu_rdna3_w7900d,
                  actual, x, packed, actual)
