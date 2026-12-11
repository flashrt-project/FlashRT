"""Parity checks for the shared RDNA wave32 providers."""

from __future__ import annotations

import pytest


class _Rdna35TestKernels:
    """Test-only raw-pointer launch helpers for operator parity checks."""

    def __init__(self, module, torch):
        self.fvk = module
        self.torch = torch

    def _stream(self, tensor):
        return int(self.torch.cuda.current_stream(tensor.device).cuda_stream)

    def qkv_rope(self, q, k, v, qkv, cos, sin, position_start):
        self.fvk.qkv_rope_rdna(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), qkv.data_ptr(),
            cos.data_ptr(), sin.data_ptr(), qkv.shape[0], position_start,
            self._stream(qkv))

    def layer_norm(self, out, x, weight, bias, eps):
        self.fvk.layer_norm_rdna(
            out.data_ptr(), x.data_ptr(), weight.data_ptr(), bias.data_ptr(),
            x.numel() // x.shape[-1], x.shape[-1], eps, self._stream(x))

    def rms_norm(self, out, x, eps):
        self.fvk.rms_norm_rdna(
            out.data_ptr(), x.data_ptr(), x.numel() // x.shape[-1],
            x.shape[-1], eps, self._stream(x))

    def adarms(self, out, x, modulation, eps):
        self.fvk.adarms_rdna(
            out.data_ptr(), x.data_ptr(), modulation.data_ptr(),
            x.numel() // x.shape[-1], x.shape[-1], eps, self._stream(x))

    def gelu_mul(self, out, gate, up):
        self.fvk.gelu_mul_rdna(
            out.data_ptr(), gate.data_ptr(), up.data_ptr(), out.numel(),
            self._stream(out))

    def gelu_mul_merged(self, out, gate_up):
        self.fvk.gelu_mul_merged_rdna(
            out.data_ptr(), gate_up.data_ptr(), out.shape[0], out.shape[1],
            self._stream(out))

    def residual(self, out, update, residual, gate=None):
        self.fvk.residual_rdna(
            out.data_ptr(), update.data_ptr(), residual.data_ptr(),
            0 if gate is None else gate.data_ptr(), out.numel(), out.shape[-1],
            self._stream(out))

    def residual_rms(self, out_sum, out_norm, update, residual, eps):
        self.fvk.residual_rms_rdna(
            out_sum.data_ptr(), out_norm.data_ptr(), update.data_ptr(),
            residual.data_ptr(), out_sum.numel() // out_sum.shape[-1],
            out_sum.shape[-1], eps, self._stream(out_sum))

    def residual_adarms(
        self, out_sum, out_norm, update, residual, gate, modulation, eps,
    ):
        self.fvk.residual_adarms_rdna(
            out_sum.data_ptr(), out_norm.data_ptr(), update.data_ptr(),
            residual.data_ptr(), gate.data_ptr(), modulation.data_ptr(),
            out_sum.numel() // out_sum.shape[-1], out_sum.shape[-1], eps,
            self._stream(out_sum))

    def decoder_gqa(
        self, out, query, key, value, valid_prefix, suffix_start, *,
        split_key=False, keys_per_iteration=4,
    ):
        arguments = (
            out.data_ptr(), query.data_ptr(), key.data_ptr(), value.data_ptr(),
            query.shape[0], key.shape[0], query.shape[1], query.shape[2],
            valid_prefix, suffix_start, 0.0625,
        )
        if split_key:
            self.fvk.attention_decoder_gqa_splitkey_rdna(
                *arguments, keys_per_iteration, self._stream(query))
        else:
            self.fvk.attention_decoder_gqa_rdna(
                *arguments, self._stream(query))

    def encoder_gqa(self, out, query, key, value, valid_kv_rows):
        self.fvk.attention_encoder_gqa_rdna(
            out.data_ptr(), query.data_ptr(), key.data_ptr(), value.data_ptr(),
            query.shape[0], valid_kv_rows, query.shape[1], query.shape[2],
            self._stream(query))

    def smallm_gemm(
        self, out, x, weight_nt, bias=None, *, accumulate=False,
    ):
        function = (
            self.fvk.smallm_wmma_bf16_residual_rdna
            if accumulate else self.fvk.smallm_wmma_bf16_rdna
        )
        function(
            out.data_ptr(), x.data_ptr(), weight_nt.data_ptr(),
            0 if bias is None else bias.data_ptr(), x.shape[0], out.shape[1],
            x.shape[1], self._stream(x))


_WAVE32_ARCHS = frozenset({"gfx1100", "gfx1151", "gfx1201"})


def _require_wave32_device():
    torch = pytest.importorskip("torch")
    if getattr(torch.version, "hip", None) is None:
        pytest.skip("requires ROCm PyTorch")
    if not torch.cuda.is_available():
        pytest.skip("requires a visible ROCm device")
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    if arch.split(":", 1)[0] not in _WAVE32_ARCHS:
        pytest.skip("requires gfx1100, gfx1151 or gfx1201")
    return torch


def _require_rdna35_hip():
    torch = _require_wave32_device()
    from flash_rt.amd import flash_rt_amd_kernels as fvk
    from flash_rt.amd.hardware.capabilities_rdna import load_capabilities

    arch = torch.cuda.get_device_properties(0).gcnArchName
    load_capabilities(fvk, arch)
    kernels = _Rdna35TestKernels(fvk, torch)
    return torch, kernels


def test_bf16_gemm_matches_torch_reference():
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35GemmBackend

    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(17, 64, generator=generator, device="cuda",
                    dtype=torch.bfloat16)
    weight = torch.randn(64, 96, generator=generator, device="cuda",
                         dtype=torch.bfloat16)
    bias = torch.randn(96, generator=generator, device="cuda",
                       dtype=torch.bfloat16)
    out = torch.empty(17, 96, device="cuda", dtype=torch.bfloat16)
    Rdna35GemmBackend(kernels.fvk).linear(out, x, weight, bias)
    torch.testing.assert_close(out, torch.addmm(bias, x, weight),
                               atol=0, rtol=0)

    packed_weight = torch.randn(
        64, 192, generator=generator, device="cuda", dtype=torch.bfloat16)
    strided_weight = packed_weight[:, :96]
    assert not strided_weight.is_contiguous()
    Rdna35GemmBackend(kernels.fvk).linear(out, x, strided_weight, bias)
    torch.testing.assert_close(
        out, torch.addmm(bias, x, strided_weight), atol=7e-2, rtol=3e-2)


def test_bf16_gemm_supports_strided_output_rows():
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35GemmBackend

    generator = torch.Generator(device="cuda").manual_seed(9)
    x = torch.randn(
        17, 64, generator=generator, device="cuda", dtype=torch.bfloat16)
    left_weight = torch.randn(
        64, 96, generator=generator, device="cuda", dtype=torch.bfloat16)
    right_weight = torch.randn_like(left_weight)
    packed_output = torch.empty(
        17, 192, device="cuda", dtype=torch.bfloat16)
    left = packed_output[:, :96]
    right = packed_output[:, 96:]
    assert not left.is_contiguous()
    assert left.stride() == right.stride() == (192, 1)

    backend = Rdna35GemmBackend(kernels.fvk)
    backend.linear(left, x, left_weight)
    backend.linear(right, x, right_weight)

    torch.testing.assert_close(
        left, x @ left_weight, atol=7e-2, rtol=3e-2)
    torch.testing.assert_close(
        right, x @ right_weight, atol=7e-2, rtol=3e-2)


def test_split_ffn_views_use_safe_activation_fallback():
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F
    from flash_rt.amd.hardware.rdna35.ops import Rdna35TensorOps

    ops = Rdna35TensorOps(kernels.fvk, torch.bfloat16)
    ops.fused_decoder_ops = True
    generator = torch.Generator(device="cuda").manual_seed(10)
    packed = torch.randn(
        15, 8192, generator=generator, device="cuda", dtype=torch.bfloat16)
    gate = packed[:, :4096]
    up = packed[:, 4096:]
    output = torch.empty_like(gate, memory_format=torch.contiguous_format)

    ops.gelu_mul(output, gate, up)
    reference = (
        F.gelu(gate.float(), approximate="tanh") * up.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(output, reference, atol=0, rtol=0)


def test_gemm_backend_does_not_mutate_torch_tunable_state():
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35GemmBackend

    enabled = torch.cuda.tunable.is_enabled()
    tuning = torch.cuda.tunable.tuning_is_enabled()
    filename = torch.cuda.tunable.get_filename()
    backend = Rdna35GemmBackend(kernels.fvk)
    assert backend._runner is not None
    assert torch.cuda.tunable.is_enabled() == enabled
    assert torch.cuda.tunable.tuning_is_enabled() == tuning
    assert torch.cuda.tunable.get_filename() == filename


def test_pipeline_fallback_matches_float32_reference():
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F
    from flash_rt.amd.hardware.rdna35.ops import Rdna35TensorOps

    ops = Rdna35TensorOps(kernels.fvk, torch.bfloat16)
    ops.fused_large_ops = False

    generator = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn(8, 1024, generator=generator, device="cuda",
                    dtype=torch.bfloat16)
    weight = torch.randn(1024, generator=generator, device="cuda",
                         dtype=torch.bfloat16)
    bias = torch.randn(1024, generator=generator, device="cuda",
                       dtype=torch.bfloat16)
    out = torch.empty_like(x)
    ops.layer_norm(out, x, weight, bias)
    ref = F.layer_norm(x.float(), (1024,), weight.float(), bias.float()).to(
        torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=8e-3, rtol=3e-2)


def test_sdpa_gqa_shape_and_finiteness():
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35AttentionBackend

    generator = torch.Generator(device="cuda").manual_seed(13)
    q = torch.randn(15, 8, 256, generator=generator, device="cuda",
                    dtype=torch.bfloat16)
    k = torch.randn(527, 1, 256, generator=generator, device="cuda",
                    dtype=torch.bfloat16)
    v = torch.randn_like(k)
    out = torch.empty(15, 2048, device="cuda", dtype=torch.bfloat16)
    result = Rdna35AttentionBackend(kernels.fvk).gqa(
        q, k, v, valid_prefix=512, prefix_capacity=512, out=out)
    assert result.data_ptr() == out.data_ptr()
    assert torch.isfinite(out).all()


def test_compact_sdpa_gqa_matches_padded_layout():
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35AttentionBackend

    generator = torch.Generator(device="cuda").manual_seed(17)
    q = torch.randn(15, 8, 256, generator=generator, device="cuda",
                    dtype=torch.bfloat16)
    prefix = torch.randn(527, 1, 256, generator=generator, device="cuda",
                         dtype=torch.bfloat16)
    suffix = torch.randn(15, 1, 256, generator=generator, device="cuda",
                         dtype=torch.bfloat16)
    compact_k = torch.cat((prefix, suffix))
    compact_v = torch.randn_like(compact_k)
    padded_k = torch.zeros(727, 1, 256, device="cuda", dtype=torch.bfloat16)
    padded_v = torch.zeros_like(padded_k)
    padded_k[:527].copy_(compact_k[:527])
    padded_v[:527].copy_(compact_v[:527])
    padded_k[712:].copy_(compact_k[527:])
    padded_v[712:].copy_(compact_v[527:])

    backend = Rdna35AttentionBackend(kernels.fvk)
    compact = backend.gqa(
        q, compact_k, compact_v, valid_prefix=527, prefix_capacity=712)
    padded = backend.gqa(
        q, padded_k, padded_v, valid_prefix=527, prefix_capacity=712)
    torch.testing.assert_close(compact, padded, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("rows,position_start", [(15, 527), (559, 0)])
def test_hip_qkv_rope_matches_aten(rows, position_start):
    torch, kernels = _require_rdna35_hip()

    generator = torch.Generator(device="cuda").manual_seed(rows + 101)
    qkv = torch.randn(rows, 2560, generator=generator, device="cuda",
                      dtype=torch.bfloat16)
    phase = torch.randn(742, 128, generator=generator, device="cuda")
    rope_cos = phase.cos().to(torch.bfloat16)
    rope_sin = phase.sin().to(torch.bfloat16)
    q = torch.empty(rows, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.empty(rows, 1, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.empty_like(k)
    kernels.qkv_rope(
        q, k, v, qkv, rope_cos, rope_sin, position_start)

    positions = torch.arange(
        position_start, position_start + rows, device="cuda")
    cos = rope_cos[positions].unsqueeze(1)
    sin = rope_sin[positions].unsqueeze(1)

    def reference(value):
        pair = value.view(rows, value.shape[1], 128, 2)
        real, imag = pair.unbind(dim=-1)
        return torch.stack(
            (real * cos - imag * sin, imag * cos + real * sin), dim=-1
        ).reshape_as(value)

    q_flat, k_flat, v_flat = torch.split(qkv, (2048, 256, 256), dim=-1)
    torch.testing.assert_close(
        q, reference(q_flat.view(rows, 8, 256)), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        k, reference(k_flat.view(rows, 1, 256)), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v, v_flat.view_as(v), atol=0, rtol=0)


def test_hip_decoder_fusions_match_aten():
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F

    generator = torch.Generator(device="cuda").manual_seed(137)
    x = torch.randn(15, 1024, generator=generator, device="cuda",
                    dtype=torch.bfloat16)
    modulation = torch.randn(
        1, 3072, generator=generator, device="cuda", dtype=torch.bfloat16)
    scale, shift, gate = modulation.chunk(3, dim=-1)

    out = torch.empty_like(x)
    kernels.adarms(out, x, modulation, 1e-6)
    normalized = x.float() * torch.rsqrt(
        x.float().square().mean(dim=-1, keepdim=True) + 1e-6)
    reference = (
        normalized * (1.0 + scale.float()) + shift.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(out, reference, atol=2e-2, rtol=2e-2)

    update = torch.randn_like(x)
    out_sum = torch.empty_like(x)
    out_norm = torch.empty_like(x)
    kernels.residual_adarms(
        out_sum, out_norm, update, x, gate, modulation, 1e-6)
    reference_sum = (x.float() + update.float() * gate.float()).to(
        torch.bfloat16)
    normalized = reference_sum.float() * torch.rsqrt(
        reference_sum.float().square().mean(dim=-1, keepdim=True) + 1e-6)
    reference_norm = (
        normalized * (1.0 + scale.float()) + shift.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(out_sum, reference_sum, atol=0, rtol=0)
    torch.testing.assert_close(
        out_norm, reference_norm, atol=2e-2, rtol=2e-2)

    gate_values = torch.randn(
        15, 4096, generator=generator, device="cuda", dtype=torch.bfloat16)
    up_values = torch.randn_like(gate_values)
    activated = torch.empty_like(gate_values)
    kernels.gelu_mul(activated, gate_values, up_values)
    reference_activation = (
        F.gelu(gate_values.float(), approximate="tanh") * up_values.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(
        activated, reference_activation, atol=2e-2, rtol=2e-2)

    merged = torch.cat((gate_values, up_values), dim=-1)
    merged_activated = torch.empty_like(gate_values)
    kernels.gelu_mul_merged(merged_activated, merged)
    torch.testing.assert_close(
        merged_activated, reference_activation, atol=2e-2, rtol=2e-2)


def test_hip_large_shape_primitives_match_aten():
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F

    generator = torch.Generator(device="cuda").manual_seed(173)
    encoder = torch.randn(
        559, 2048, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    encoder_update = torch.randn_like(encoder)
    encoder_out = torch.empty_like(encoder)
    encoder_sum = torch.empty_like(encoder)

    kernels.rms_norm(encoder_out, encoder, 1e-6)
    reference_norm = encoder.float()
    reference_norm *= torch.rsqrt(
        reference_norm.square().mean(dim=-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(
        encoder_out, reference_norm.to(torch.bfloat16),
        atol=2e-2, rtol=2e-2)

    kernels.residual_rms(
        encoder_sum, encoder_out, encoder_update, encoder, 1e-6)
    reference_sum = (encoder_update.float() + encoder.float()).to(
        torch.bfloat16)
    reference_norm = reference_sum.float()
    reference_norm *= torch.rsqrt(
        reference_norm.square().mean(dim=-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(encoder_sum, reference_sum, atol=0, rtol=0)
    torch.testing.assert_close(
        encoder_out, reference_norm.to(torch.bfloat16),
        atol=2e-2, rtol=2e-2)

    vision = torch.randn(
        512, 1152, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    vision_update = torch.randn_like(vision)
    weight = torch.randn(
        1152, generator=generator, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn_like(weight)
    vision_out = torch.empty_like(vision)

    kernels.layer_norm(vision_out, vision, weight, bias, 1e-6)
    reference = F.layer_norm(
        vision.float(), (1152,), weight.float(), bias.float(), 1e-6)
    torch.testing.assert_close(
        vision_out, reference.to(torch.bfloat16), atol=2e-2, rtol=2e-2)

    kernels.residual(vision_out, vision_update, vision)
    reference = (vision_update.float() + vision.float()).to(torch.bfloat16)
    torch.testing.assert_close(vision_out, reference, atol=0, rtol=0)


@pytest.mark.parametrize(
    "query_rows,query_heads,kv_rows,valid_prefix,suffix_start,split_key",
    [
        (15, 8, 574, 559, 559, False),
        (15, 8, 574, 559, 559, True),
        (15, 8, 727, 527, 712, False),
        (15, 8, 727, 527, 712, True),
        (1, 1, 1025, 1025, 1025, True),
        (1, 16, 2048, 2048, 2048, True),
    ],
)
def test_hip_decoder_gqa_matches_sdpa(
    query_rows, query_heads, kv_rows, valid_prefix, suffix_start, split_key,
):
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F

    generator = torch.Generator(device="cuda").manual_seed(
        query_rows + query_heads + kv_rows + valid_prefix)
    query = torch.randn(
        query_rows, query_heads, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    key = torch.randn(
        kv_rows, 1, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    value = torch.randn_like(key)
    output = torch.empty(
        query_rows, query_heads * 256, device="cuda", dtype=torch.bfloat16)

    kernels.decoder_gqa(
        output, query, key, value, valid_prefix, suffix_start,
        split_key=split_key)

    mask = None
    if suffix_start != valid_prefix:
        mask = torch.zeros(
            query_rows, kv_rows, dtype=torch.bool, device="cuda")
        mask[:, :valid_prefix] = True
        mask[:, suffix_start:] = True
    reference = F.scaled_dot_product_attention(
        query.transpose(0, 1).unsqueeze(0),
        key.transpose(0, 1).unsqueeze(0),
        value.transpose(0, 1).unsqueeze(0),
        attn_mask=mask,
        enable_gqa=True,
    ).squeeze(0).transpose(0, 1).reshape_as(output)

    torch.testing.assert_close(output, reference, atol=3e-2, rtol=3e-2)


def test_row_owned_decoder_is_repeatable_with_padded_kv():
    torch, kernels = _require_rdna35_hip()
    generator = torch.Generator(device="cuda").manual_seed(1277)
    query = torch.randn(15, 8, 256, generator=generator, device="cuda",
                        dtype=torch.bfloat16)
    key = torch.randn(727, 1, 256, generator=generator, device="cuda",
                      dtype=torch.bfloat16)
    value = torch.randn(727, 1, 256, generator=generator, device="cuda",
                        dtype=torch.bfloat16)
    scores = query.float().transpose(0, 1) @ key[:, 0].float().T / 16
    scores[:, :, 527:712] = float("-inf")
    reference = (scores.softmax(dim=-1) @ value[:, 0].float()).transpose(0, 1)
    reference = reference.reshape(15, 2048).to(torch.bfloat16)

    # Uneven masked work exposed reuse of reduction scratch before all waves
    # had read it. Repeated launches must agree, including the first launch.
    outputs = torch.empty(256, 15, 2048, device="cuda", dtype=torch.bfloat16)
    for output in outputs:
        kernels.decoder_gqa(output, query, key, value, 527, 712, split_key=False)
    torch.testing.assert_close(
        outputs, reference.expand_as(outputs), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(
        outputs, outputs[:1].expand_as(outputs), atol=0, rtol=0)


@pytest.mark.parametrize("width", [1000, 1024, 2048, 4096])
def test_generic_layer_norm_is_repeatable(width):
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F

    generator = torch.Generator(device="cuda").manual_seed(width)
    x = torch.randn(512, width, generator=generator, device="cuda",
                    dtype=torch.bfloat16) * 3 + 1
    weight = torch.randn(width, generator=generator, device="cuda",
                         dtype=torch.bfloat16)
    bias = torch.randn(width, generator=generator, device="cuda",
                       dtype=torch.bfloat16)
    reference = F.layer_norm(
        x.float(), (width,), weight.float(), bias.float()).to(torch.bfloat16)

    # Widths other than 1152 use the generic kernel, whose variance reduction
    # must not overwrite mean scratch that another wave has not read yet.
    outputs = torch.empty(64, 512, width, device="cuda", dtype=torch.bfloat16)
    for output in outputs:
        kernels.layer_norm(output, x, weight, bias, 1e-6)
    torch.testing.assert_close(
        outputs, reference.expand_as(outputs), atol=8e-3, rtol=3e-2)
    torch.testing.assert_close(
        outputs, outputs[:1].expand_as(outputs), atol=0, rtol=0)


@pytest.mark.parametrize(
    "rows,valid_kv_rows,query_heads",
    [
        (559, 559, 8),
        (712, 559, 8),
        (1025, 1, 8),
        (4096, 1, 8),
        (4096, 4096, 1),
        (1, 1, 1),
        (17, 17, 1),
        (17, 17, 16),
    ],
)
def test_hip_encoder_gqa_matches_sdpa(rows, valid_kv_rows, query_heads):
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F

    generator = torch.Generator(device="cuda").manual_seed(
        rows + valid_kv_rows + query_heads)
    query = torch.randn(
        rows, query_heads, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    key = torch.randn(
        rows, 1, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    value = torch.randn_like(key)
    output = torch.empty(
        rows, query_heads * 256, device="cuda", dtype=torch.bfloat16)

    kernels.encoder_gqa(
        output, query, key, value, valid_kv_rows)
    reference = F.scaled_dot_product_attention(
        query.transpose(0, 1).unsqueeze(0),
        key[:valid_kv_rows].transpose(0, 1).unsqueeze(0),
        value[:valid_kv_rows].transpose(0, 1).unsqueeze(0),
        enable_gqa=True,
    ).squeeze(0).transpose(0, 1).reshape_as(output)

    torch.testing.assert_close(output, reference, atol=3e-2, rtol=3e-2)


def test_encoder_backend_routes_native_compact_and_padded(monkeypatch):
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F
    from flash_rt.amd.hardware.rdna35 import Rdna35AttentionBackend

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_ENCODER_ATTN", "1")
    generator = torch.Generator(device="cuda").manual_seed(1319)
    backend = Rdna35AttentionBackend(kernels.fvk)

    for rows, valid_kv_rows, prefix_capacity in (
        (559, 559, 559),
        (712, 559, 712),
    ):
        query = torch.randn(
            rows, 8, 256, generator=generator, device="cuda",
            dtype=torch.bfloat16)
        key = torch.randn(
            rows, 1, 256, generator=generator, device="cuda",
            dtype=torch.bfloat16)
        value = torch.randn_like(key)
        output = backend.gqa(
            query,
            key,
            value,
            valid_prefix=valid_kv_rows,
            prefix_capacity=prefix_capacity,
        )
        reference = F.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0),
            key[:valid_kv_rows].transpose(0, 1).unsqueeze(0),
            value[:valid_kv_rows].transpose(0, 1).unsqueeze(0),
            enable_gqa=True,
        ).squeeze(0).transpose(0, 1).reshape_as(output)
        torch.testing.assert_close(output, reference, atol=3e-2, rtol=3e-2)


def test_encoder_backend_routes_native_at_extended_row_limit(monkeypatch):
    torch, _kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35AttentionBackend

    class RecordNativeLaunch:
        called = False

        @staticmethod
        def attention_encoder_gqa_rdna(*_args):
            RecordNativeLaunch.called = True

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_ENCODER_ATTN", "1")
    generator = torch.Generator(device="cuda").manual_seed(1321)
    rows = 4096
    query = torch.randn(
        rows, 8, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    key = torch.randn(
        rows, 1, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    value = torch.randn_like(key)

    output = Rdna35AttentionBackend(RecordNativeLaunch()).gqa(
        query, key, value, valid_prefix=1, prefix_capacity=rows)
    assert RecordNativeLaunch.called
    assert output.shape == (rows, 2048)


def test_encoder_backend_keeps_dense_extended_shape_on_sdpa(monkeypatch):
    torch, _kernels = _require_rdna35_hip()
    import torch.nn.functional as F
    from flash_rt.amd.hardware.rdna35 import Rdna35AttentionBackend

    class RejectNativeLaunch:
        @staticmethod
        def attention_encoder_gqa_rdna(*_args):
            raise AssertionError("dense extended shape reached native GQA")

    called = False

    def fake_sdpa(query, _key, _value, **_kwargs):
        nonlocal called
        called = True
        return torch.zeros_like(query)

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_ENCODER_ATTN", "1")
    monkeypatch.setattr(F, "scaled_dot_product_attention", fake_sdpa)
    rows = 4096
    query = torch.zeros(
        rows, 8, 256, device="cuda", dtype=torch.bfloat16)
    key = torch.zeros(
        rows, 1, 256, device="cuda", dtype=torch.bfloat16)
    value = torch.zeros_like(key)

    output = Rdna35AttentionBackend(RejectNativeLaunch()).gqa(
        query, key, value, valid_prefix=rows, prefix_capacity=rows)
    assert called
    assert output.shape == (rows, 2048)


@pytest.mark.parametrize(
    ("rows", "valid_prefix", "expected"),
    [(661, 661, "sdpa"), (712, 661, "native")],
)
@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201"])
def test_discrete_rdna_encoder_keeps_dense_prefix_on_sdpa(
    monkeypatch, rows, valid_prefix, expected, arch,
):
    torch, _kernels = _require_rdna35_hip()
    import torch.nn.functional as F
    from flash_rt.amd.hardware.rdna35 import Rdna35AttentionBackend

    launched = []

    class TargetKernels:
        @staticmethod
        def build_info():
            return {"gpu_arch": arch}

        @staticmethod
        def attention_encoder_gqa_rdna(*_args):
            launched.append("native")

    def fake_sdpa(query, _key, _value, **_kwargs):
        launched.append("sdpa")
        return torch.zeros_like(query)

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_ENCODER_ATTN", "1")
    monkeypatch.setattr(F, "scaled_dot_product_attention", fake_sdpa)
    query = torch.zeros(rows, 8, 256, device="cuda", dtype=torch.bfloat16)
    key = torch.zeros(rows, 1, 256, device="cuda", dtype=torch.bfloat16)

    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    backend = Rdna3AttentionBackend if arch == "gfx1100" else Rdna35AttentionBackend
    backend(TargetKernels()).gqa(
        query, key, torch.zeros_like(key),
        valid_prefix=valid_prefix, prefix_capacity=rows)
    assert launched == [expected]


@pytest.mark.parametrize("keys_per_iteration", [1, 2, 4, 8])
def test_hip_decoder_gqa_splitkey_variants(keys_per_iteration):
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F

    generator = torch.Generator(device="cuda").manual_seed(
        251 + keys_per_iteration)
    query = torch.randn(
        15, 8, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    key = torch.randn(
        574, 1, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    value = torch.randn_like(key)
    output = torch.empty(
        15, 2048, device="cuda", dtype=torch.bfloat16)

    kernels.decoder_gqa(
        output, query, key, value, 559, 559, split_key=True,
        keys_per_iteration=keys_per_iteration)
    reference = F.scaled_dot_product_attention(
        query.transpose(0, 1).unsqueeze(0),
        key.transpose(0, 1).unsqueeze(0),
        value.transpose(0, 1).unsqueeze(0),
        enable_gqa=True,
    ).squeeze(0).transpose(0, 1).reshape_as(output)
    torch.testing.assert_close(output, reference, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize(
    "rows,inner,columns,with_bias",
    [
        (15, 1024, 2560, False),
        (15, 1024, 4096, True),
        (15, 4096, 1024, True),
        (15, 16384, 2048, False),
        (17, 1024, 32, True),
        (32, 1024, 32, True),
        (48, 1024, 32, True),
    ],
)
def test_hip_smallm_wmma_matches_torch(rows, inner, columns, with_bias):
    torch, kernels = _require_rdna35_hip()

    generator = torch.Generator(device="cuda").manual_seed(
        rows + inner + columns)
    x = torch.randn(
        rows, inner, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    weight = torch.randn(
        inner, columns, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    weight_nt = weight.t().contiguous()
    bias = None
    if with_bias:
        bias = torch.randn(
            columns, generator=generator, device="cuda",
            dtype=torch.bfloat16)
    output = torch.empty(
        rows, columns, device="cuda", dtype=torch.bfloat16)

    kernels.smallm_gemm(output, x, weight_nt, bias)
    reference = x @ weight
    if bias is not None:
        reference = reference + bias
    torch.testing.assert_close(output, reference, atol=7e-2, rtol=3e-2)


def test_hip_attention_and_smallm_support_graph_replay():
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F

    generator = torch.Generator(device="cuda").manual_seed(211)
    query = torch.randn(
        15, 8, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    key = torch.randn(
        574, 1, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    value = torch.randn_like(key)
    attention_output = torch.empty(
        15, 2048, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(
        15, 1024, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    weight_nt = torch.randn(
        32, 1024, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    bias = torch.randn(
        32, generator=generator, device="cuda", dtype=torch.bfloat16)
    gemm_output = torch.empty(
        15, 32, device="cuda", dtype=torch.bfloat16)

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        kernels.decoder_gqa(
            attention_output, query, key, value, 559, 559, split_key=True)
        kernels.smallm_gemm(gemm_output, x, weight_nt, bias)
    torch.cuda.current_stream().wait_stream(warmup_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernels.decoder_gqa(
            attention_output, query, key, value, 559, 559, split_key=True)
        kernels.smallm_gemm(gemm_output, x, weight_nt, bias)

    query.copy_(torch.randn_like(query))
    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.cuda.synchronize()

    attention_reference = F.scaled_dot_product_attention(
        query.transpose(0, 1).unsqueeze(0),
        key.transpose(0, 1).unsqueeze(0),
        value.transpose(0, 1).unsqueeze(0),
        enable_gqa=True,
    ).squeeze(0).transpose(0, 1).reshape_as(attention_output)
    gemm_reference = x @ weight_nt.t() + bias
    torch.testing.assert_close(
        attention_output, attention_reference, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(
        gemm_output, gemm_reference, atol=7e-2, rtol=3e-2)


def test_hip_encoder_attention_supports_graph_replay():
    torch, kernels = _require_rdna35_hip()
    import torch.nn.functional as F

    generator = torch.Generator(device="cuda").manual_seed(217)
    query = torch.randn(
        559, 8, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    key = torch.randn(
        559, 1, 256, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    value = torch.randn_like(key)
    output = torch.empty(
        559, 2048, device="cuda", dtype=torch.bfloat16)

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        kernels.encoder_gqa(output, query, key, value, 559)
    torch.cuda.current_stream().wait_stream(warmup_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernels.encoder_gqa(output, query, key, value, 559)

    query.copy_(torch.randn_like(query))
    graph.replay()
    torch.cuda.synchronize()
    reference = F.scaled_dot_product_attention(
        query.transpose(0, 1).unsqueeze(0),
        key.transpose(0, 1).unsqueeze(0),
        value.transpose(0, 1).unsqueeze(0),
        enable_gqa=True,
    ).squeeze(0).transpose(0, 1).reshape_as(output)
    torch.testing.assert_close(output, reference, atol=3e-2, rtol=3e-2)


def test_hipblaslt_runner_supports_graph_replay():
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35GemmBackend

    generator = torch.Generator(device="cuda").manual_seed(219)
    x = torch.randn(
        15, 1024, generator=generator, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(
        1024, 2560, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    output = torch.empty(
        15, 2560, device="cuda", dtype=torch.bfloat16)
    backend = Rdna35GemmBackend(kernels.fvk)

    # The first eager call selects and caches an algorithm. Graph capture must
    # then contain only the selected hipBLASLt launch, never the timing loop.
    backend.linear(output, x, weight)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.linear(output, x, weight)

    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        output, x @ weight, atol=7e-2, rtol=3e-2)


@pytest.mark.parametrize("rows", [15, 48])
def test_gemm_backend_routes_prepared_action_projection(monkeypatch, rows):
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35GemmBackend

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_SMALLM", "1")
    generator = torch.Generator(device="cuda").manual_seed(223)
    x = torch.randn(
        rows, 1024, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    weight = torch.randn(
        1024, 32, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    bias = torch.randn(
        32, generator=generator, device="cuda", dtype=torch.bfloat16)
    output = torch.empty(
        rows, 32, device="cuda", dtype=torch.bfloat16)

    backend = Rdna35GemmBackend(kernels.fvk)
    backend.prepare_smallm_weight(weight)
    backend.linear(output, x, weight, bias)

    torch.testing.assert_close(
        output, torch.addmm(bias, x, weight), atol=7e-2, rtol=3e-2)


def test_prepared_smallm_matches_fresh_views_of_stacked_weights(monkeypatch):
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35GemmBackend

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_SMALLM", "1")
    generator = torch.Generator(device="cuda").manual_seed(229)
    stacked = torch.randn(
        3, 1024, 2560, generator=generator, device="cuda",
        dtype=torch.bfloat16) * 0.03
    x = torch.randn(
        10, 1024, generator=generator, device="cuda", dtype=torch.bfloat16)
    backend = Rdna35GemmBackend(kernels.fvk)
    for layer in stacked:
        backend.prepare_smallm_weight(layer)

    launched = []
    native = backend._smallm_gemm

    def record(*args, **kwargs):
        launched.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(backend, "_smallm_gemm", record)
    output = torch.empty(10, 2560, device="cuda", dtype=torch.bfloat16)
    backend.linear(output, x, stacked[1])
    assert launched == [True]
    torch.testing.assert_close(
        output, x @ stacked[1], atol=7e-2, rtol=3e-2)

    launched.clear()
    backend.linear(output, x, stacked[1].clone())
    assert launched == []


def test_prepared_smallm_rejects_invalid_bias_before_raw_launch(monkeypatch):
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35GemmBackend

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_SMALLM", "1")
    x = torch.zeros(15, 1024, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(1024, 32, device="cuda", dtype=torch.bfloat16)
    output = torch.empty(15, 32, device="cuda", dtype=torch.bfloat16)
    invalid_bias = torch.zeros(31, device="cuda", dtype=torch.bfloat16)

    backend = Rdna35GemmBackend(kernels.fvk)
    backend.prepare_smallm_weight(weight)
    with pytest.raises(ValueError, match="GEMM bias"):
        backend.linear(output, x, weight, invalid_bias)


def test_gemm_backend_rejects_invalid_rank_before_stride_access():
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35GemmBackend

    backend = Rdna35GemmBackend(kernels.fvk)
    x = torch.zeros(1024, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(1024, 32, device="cuda", dtype=torch.bfloat16)
    output = torch.empty(32, device="cuda", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="linear rank"):
        backend.linear(output, x, weight)
    with pytest.raises(ValueError, match="linear-residual rank"):
        backend.linear_residual(output, x, weight)


def test_native_attention_rejects_invalid_output_shape():
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35AttentionBackend

    query = torch.zeros(15, 8, 256, device="cuda", dtype=torch.bfloat16)
    key = torch.zeros(574, 1, 256, device="cuda", dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    invalid_output = torch.empty(
        15, 1024, device="cuda", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="GQA output shape"):
        Rdna35AttentionBackend(kernels.fvk).gqa(
            query, key, value, valid_prefix=559, prefix_capacity=559,
            out=invalid_output)


@pytest.mark.parametrize("rows", [15, 48])
def test_gemm_backend_fuses_prepared_action_residual(monkeypatch, rows):
    torch, kernels = _require_rdna35_hip()
    from flash_rt.amd.hardware.rdna35 import Rdna35GemmBackend

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_SMALLM", "1")
    generator = torch.Generator(device="cuda").manual_seed(227)
    x = torch.randn(
        rows, 1024, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    weight = torch.randn(
        1024, 32, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    bias = torch.randn(
        32, generator=generator, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(
        rows, 32, generator=generator, device="cuda",
        dtype=torch.bfloat16)
    output = residual.clone()

    backend = Rdna35GemmBackend(kernels.fvk)
    backend.prepare_smallm_weight(weight)
    assert backend.linear_residual(output, x, weight, bias)

    projected = torch.addmm(bias, x, weight).to(torch.bfloat16)
    reference = (residual.float() + projected.float()).to(torch.bfloat16)
    torch.testing.assert_close(output, reference, atol=7e-2, rtol=3e-2)


@pytest.mark.parametrize("rows", [1, 10, 16, 17, 48])
@pytest.mark.parametrize("inner,columns", [(1024, 2560), (2048, 1024), (1024, 8192), (4096, 1024)])
def test_decoder_projection_shapes_preserve_bf16_residual_rounding(rows, inner, columns):
    torch, kernels = _require_rdna35_hip()
    generator = torch.Generator(device="cuda").manual_seed(rows + inner + columns)
    x = torch.randn(rows, inner, device="cuda", dtype=torch.bfloat16, generator=generator)
    weight_nt = torch.randn(columns, inner, device="cuda", dtype=torch.bfloat16, generator=generator)
    bias = torch.randn(columns, device="cuda", dtype=torch.bfloat16, generator=generator)
    projection = torch.empty(rows, columns, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(rows, columns, device="cuda", dtype=torch.bfloat16, generator=generator)
    output = residual.clone()

    kernels.smallm_gemm(projection, x, weight_nt, bias)
    reference = (x.float() @ weight_nt.float().t() + bias.float()).bfloat16()
    torch.testing.assert_close(projection, reference, atol=7e-2, rtol=3e-2)
    kernels.smallm_gemm(output, x, weight_nt, bias, accumulate=True)
    torch.testing.assert_close(output, projection + residual, atol=0, rtol=0)


def test_streamed_projection_replays_updated_inputs():
    torch, kernels = _require_rdna35_hip()
    x = torch.randn(10, 1024, device="cuda", dtype=torch.bfloat16)
    weight_nt = torch.randn(2560, 1024, device="cuda", dtype=torch.bfloat16)
    output = torch.empty(10, 2560, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        kernels.smallm_gemm(output, x, weight_nt)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernels.smallm_gemm(output, x, weight_nt)
    x.normal_()
    graph.replay()
    torch.cuda.synchronize()
    reference = (x.float() @ weight_nt.float().t()).bfloat16()
    torch.testing.assert_close(output, reference, atol=7e-2, rtol=3e-2)


# ── gfx1100 WMMA decoder GQA ──


def _require_rdna3_wmma_decoder():
    torch, kernels = _require_rdna35_hip()
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx1100":
        pytest.skip("the WMMA decoder GQA kernels are built for gfx1100 only")
    # A gfx1100 build must export them: a stale or misbuilt extension fails
    # here instead of skipping the default decoder route's tests.
    for name in ("attention_decoder_gqa_wmma_split_rdna",
                 "DecoderGqaWorkspaceRdna", "stream_capture_id_rdna"):
        assert callable(getattr(kernels.fvk, name, None)), (
            f"gfx1100 extension lacks {name}")
    return torch, kernels


def _hip_runtime():
    """ctypes handle of the HIP runtime torch loaded (never a second copy)."""
    import ctypes

    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if "libamdhip64" in line)
    return ctypes.CDLL(path)


class _StreamGate:
    """Holds streams at a point until the host releases them.

    Uses hipStreamWaitValue32 on HIP signal memory, so the held work stays
    queued however the device schedules other streams.
    """

    def __init__(self, torch):
        import ctypes

        self._ctypes = ctypes
        self._hip = _hip_runtime()
        self._signal = ctypes.c_void_p()
        assert self._hip.hipExtMallocWithFlags(  # hipMallocSignalMemory
            ctypes.byref(self._signal), ctypes.c_size_t(8),
            ctypes.c_uint(0x2)) == 0
        self._releaser = torch.cuda.Stream()
        self._write(0)

    def _write(self, value):
        ctypes = self._ctypes
        assert self._hip.hipStreamWriteValue32(
            ctypes.c_void_p(self._releaser.cuda_stream), self._signal,
            ctypes.c_uint32(value), ctypes.c_uint(0)) == 0
        self._releaser.synchronize()

    def hold(self, stream):
        ctypes = self._ctypes
        assert self._hip.hipStreamWaitValue32(  # hipStreamWaitValueEq
            ctypes.c_void_p(stream.cuda_stream), self._signal,
            ctypes.c_uint32(1), ctypes.c_uint(0x1),
            ctypes.c_uint32(0xFFFFFFFF)) == 0

    def release(self):
        self._write(1)

    def close(self):
        assert self._hip.hipFree(self._signal) == 0


def _gathered_gqa_reference(q, k, v, valid_prefix, suffix_start):
    """FP32 attention over the physically gathered valid K/V rows."""
    import torch

    keys = torch.cat((k[:valid_prefix], k[suffix_start:])).float()
    values = torch.cat((v[:valid_prefix], v[suffix_start:])).float()
    groups = q.shape[1] // k.shape[1]
    keys = keys.repeat_interleave(groups, dim=1).transpose(0, 1)
    values = values.repeat_interleave(groups, dim=1).transpose(0, 1)
    scores = q.float().transpose(0, 1) @ keys.transpose(1, 2)
    scores = scores * q.shape[2] ** -0.5
    attended = scores.softmax(dim=-1) @ values
    return attended.transpose(0, 1).reshape(q.shape[0], -1)


def _masked_decoder_inputs(torch, generator, sq, hq, skv, valid, suffix,
                           dim=256, kv_heads=1):
    q = torch.randn(sq, hq, dim, generator=generator, device="cuda",
                    dtype=torch.bfloat16)
    k = torch.randn(skv, kv_heads, dim, generator=generator, device="cuda",
                    dtype=torch.bfloat16)
    v = torch.randn(skv, kv_heads, dim, generator=generator, device="cuda",
                    dtype=torch.bfloat16)
    # Large masked rows make any leak from [valid, suffix) visible.
    k[valid:suffix].fill_(42)
    v[valid:suffix].fill_(-31)
    return q, k, v


class _RecordingKernels:
    """Forwards to the extension and records attention kernel launches."""

    def __init__(self, module):
        self.module = module
        self.calls = []

    def __getattr__(self, name):
        attribute = getattr(self.module, name)
        if not name.startswith("attention_"):
            return attribute

        def record(*args):
            self.calls.append(name)
            return attribute(*args)

        return record


def _wmma_variants(fvk):
    """Exercise the optional single-launch comparison only in builds with it."""
    return (True, False) if hasattr(fvk, "attention_decoder_gqa_wmma_rdna") else (True,)


def _launch_wmma_decoder(fvk, out, q, k, v, valid, suffix, *, split,
                         workspace=None):
    stream = int(__import__("torch").cuda.current_stream().cuda_stream)
    shape = (q.shape[0], k.shape[0], q.shape[1], 256, valid, suffix, 0.0625)
    if split:
        workspace = workspace or fvk.DecoderGqaWorkspaceRdna()
        assert fvk.attention_decoder_gqa_wmma_split_rdna(
            out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
            workspace, *shape, stream)
    else:
        if not hasattr(fvk, "attention_decoder_gqa_wmma_rdna"):
            pytest.skip("experimental single-launch WMMA comparison is unavailable")
        fvk.attention_decoder_gqa_wmma_rdna(
            out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
            *shape, stream)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("alias", [True, False])
@pytest.mark.parametrize(
    "sq,hq,skv,valid,suffix,peaked",
    [
        (10, 8, 535, 525, 525, False),
        (10, 8, 722, 525, 712, False),
        (10, 8, 722, 525, 722, True),
        (10, 8, 722, 1, 712, False),
        (16, 8, 2048, 1, 2048, True),
        (8, 16, 2048, 2048, 2048, False),
        (7, 3, 129, 100, 120, False),
        (3, 5, 17, 16, 16, True),
        (1, 1, 1, 1, 1, False),
        (13, 11, 300, 1, 299, False),
    ],
)
def test_rdna3_wmma_decoder_matches_gathered_fp32_reference(
    sq, hq, skv, valid, suffix, peaked, alias, split,
):
    torch, kernels = _require_rdna3_wmma_decoder()
    generator = torch.Generator(device="cuda").manual_seed(
        sq * 1000 + hq * 100 + skv + valid)
    q, k, v = _masked_decoder_inputs(
        torch, generator, sq, hq, skv, valid, suffix)
    if peaked:
        q.mul_(4)
    expected = _gathered_gqa_reference(q, k, v, valid, suffix)
    out = q.view(sq, -1) if alias else torch.empty(
        sq, hq * 256, device="cuda", dtype=torch.bfloat16)
    if split and sq * hq > 128:
        # The split workspace covers at most 128 query rows; the backend
        # routes larger inputs to the shared kernel.
        with pytest.raises(RuntimeError, match="unsupported"):
            _launch_wmma_decoder(
                kernels.fvk, out, q, k, v, valid, suffix, split=True)
        return
    _launch_wmma_decoder(kernels.fvk, out, q, k, v, valid, suffix, split=split)
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("route,binding", [
    ("split", "attention_decoder_gqa_wmma_split_rdna"),
    ("no_workspace", "attention_decoder_gqa_splitkey_rdna"),
    ("row_owned", "attention_decoder_gqa_rdna"),
    ("sdpa", None),
])
def test_rdna3_decoder_excludes_nan_padding_from_large_values(monkeypatch, route, binding):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    if route == "no_workspace":
        monkeypatch.setattr(Rdna3AttentionBackend, "workspaces_per_device", 0)
    elif route == "row_owned":
        monkeypatch.setenv("FLASHRT_RDNA3_HIP_GQA_FAST", "0")
        monkeypatch.setenv("FLASHRT_RDNA35_HIP_GQA_SPLIT_KEY", "0")
    elif route == "sdpa":
        monkeypatch.setenv("FLASHRT_RDNA35_HIP_GQA", "0")
    recorder = _RecordingKernels(kernels.fvk)
    backend = Rdna3AttentionBackend(recorder)
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(722, 1, 256, device="cuda", dtype=q.dtype)
    v = torch.zeros_like(k)
    # |V| == 2^14 forces the split merge to recompute every row. Only the
    # excluded K/V interval contains non-finite values.
    v[:, 0, 0] = 16384
    k[525:712] = float("nan")
    v[525:712] = float("nan")
    expected = _gathered_gqa_reference(q, k, v, 525, 712).to(q.dtype)
    out = backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712,
                      out=q.view(10, -1))
    assert recorder.calls == ([binding] if binding else [])
    assert torch.equal(out, expected)


@pytest.mark.parametrize("kv_rows", [535, 722])
def test_rdna3_forced_sdpa_compiles_fullgraph(monkeypatch, kv_rows):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_GQA", "0")
    backend = Rdna3AttentionBackend(kernels.fvk)
    generator = torch.Generator(device="cuda").manual_seed(4433)
    suffix = 525 if kv_rows == 535 else 712
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, kv_rows, 525, suffix)

    def run(q, k, v):
        return backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712)

    compiled = torch.compile(run, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(q, k, v), run(q, k, v), atol=0, rtol=0)


def test_rdna3_wmma_decoder_wrong_mask_fails_the_reference():
    # Negative control: the oracle must reject a launch that is told the
    # padded rows [525, 712) are valid.
    torch, kernels = _require_rdna3_wmma_decoder()
    generator = torch.Generator(device="cuda").manual_seed(4421)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    for split in _wmma_variants(kernels.fvk):
        out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
        _launch_wmma_decoder(kernels.fvk, out, q, k, v, 525, 525, split=split)
        assert not torch.allclose(out.float(), expected, atol=3e-2, rtol=3e-2)
        _launch_wmma_decoder(kernels.fvk, out, q, k, v, 525, 712, split=split)
        torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


def test_rdna3_wmma_decoder_rejects_unsupported_shapes():
    torch, kernels = _require_rdna3_wmma_decoder()
    fvk = kernels.fvk
    workspace = fvk.DecoderGqaWorkspaceRdna()
    for shape in ((17, 535, 8, 256, 525, 525), (10, 2049, 8, 256, 525, 525),
                  (10, 535, 8, 128, 525, 525), (10, 535, 8, 256, 0, 525),
                  (10, 535, 8, 256, 530, 525), (10, 535, 17, 256, 525, 525),
                  (1 << 20, 535, 1 << 20, 256, 525, 525)):
        if hasattr(fvk, "attention_decoder_gqa_wmma_rdna"):
            with pytest.raises(RuntimeError, match="unsupported"):
                fvk.attention_decoder_gqa_wmma_rdna(0, 0, 0, 0, *shape, 0.0625, 0)
        with pytest.raises(RuntimeError, match="unsupported"):
            fvk.attention_decoder_gqa_wmma_split_rdna(
                0, 0, 0, 0, workspace, *shape, 0.0625, 0)


@pytest.mark.parametrize("fast", ["1", "0"])
def test_rdna3_backend_routes_wmma_paths_and_fallbacks(monkeypatch, fast):
    # The optional single-launch comparison is absent from some builds.
    _, installed = _require_rdna35_hip()
    monkeypatch.delattr(installed.fvk, "attention_decoder_gqa_wmma_rdna", raising=False)
    torch, kernels = _require_rdna3_wmma_decoder()
    import torch.nn.functional as F
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    monkeypatch.setenv("FLASHRT_RDNA3_HIP_GQA_FAST", fast)
    generator = torch.Generator(device="cuda").manual_seed(1601)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    sdpa_calls = []
    real_sdpa = F.scaled_dot_product_attention

    def counting_sdpa(*args, **kwargs):
        sdpa_calls.append(1)
        return real_sdpa(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", counting_sdpa)

    def offset_copy(tensor, offset):
        storage = torch.empty(tensor.numel() + offset, device="cuda",
                              dtype=tensor.dtype)
        view = storage[offset:].view(tensor.shape)
        view.copy_(tensor)
        return view

    def run(*, q_off=0, k_off=0, v_off=0, out_off=0, separate=False):
        recorder = _RecordingKernels(kernels.fvk)
        backend = Rdna3AttentionBackend(recorder)
        work = offset_copy(q, q_off)
        key, value = offset_copy(k, k_off), offset_copy(v, v_off)
        out = (offset_copy(torch.zeros(10, 2048, device="cuda",
                                       dtype=torch.bfloat16), out_off)
               if separate else work.view(10, 2048))
        sdpa_calls.clear()
        backend.gqa(work, key, value, valid_prefix=525, prefix_capacity=712,
                    out=out)
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)
        return recorder.calls, len(sdpa_calls)

    native = ("attention_decoder_gqa_wmma_split_rdna" if fast == "1"
              else "attention_decoder_gqa_splitkey_rdna")
    assert run() == ([native], 0)
    assert run(separate=True) == ([native], 0)
    # Both kernels read Q, K and V with 16-byte vectors: misaligned storage
    # of any of them goes to SDPA under both toggle settings. Every native
    # kernel writes the output per element, so a misaligned separate output
    # stays native.
    for offsets in ({"q_off": 1}, {"k_off": 1}, {"v_off": 1}):
        assert run(**offsets) == ([], 1)
    assert run(out_off=1, separate=True) == ([native], 0)

    # Short key ranges keep the shared kernel instead of a second dispatch.
    backend = Rdna3AttentionBackend(_RecordingKernels(kernels.fvk))
    work = q.clone()
    backend.gqa(work, k[:40], v[:40], valid_prefix=30, prefix_capacity=712,
                out=work.view(10, 2048))
    assert backend.fvk.calls == ["attention_decoder_gqa_splitkey_rdna"]

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_GQA", "0")
    calls, sdpa = run()
    assert calls == [] and sdpa == 1
    monkeypatch.delenv("FLASHRT_RDNA35_HIP_GQA")


def test_rdna3_backend_row_owned_decoder_needs_only_k_aligned(monkeypatch):
    torch, kernels = _require_rdna3_wmma_decoder()
    import torch.nn.functional as F
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    # The legacy row-owned kernel reads K with 16-byte vectors but Q, V and
    # the output per element, so only a misaligned K leaves it for SDPA.
    monkeypatch.setenv("FLASHRT_RDNA3_HIP_GQA_FAST", "0")
    monkeypatch.setenv("FLASHRT_RDNA35_HIP_GQA_SPLIT_KEY", "0")
    generator = torch.Generator(device="cuda").manual_seed(1607)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    sdpa_calls = []
    real_sdpa = F.scaled_dot_product_attention

    def counting_sdpa(*args, **kwargs):
        sdpa_calls.append(1)
        return real_sdpa(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", counting_sdpa)

    def offset_copy(tensor, offset):
        storage = torch.empty(tensor.numel() + offset, device="cuda",
                              dtype=tensor.dtype)
        view = storage[offset:].view(tensor.shape)
        view.copy_(tensor)
        return view

    native = ["attention_decoder_gqa_rdna"]
    for q_off, k_off, v_off, out_off, calls in (
            (0, 0, 0, 0, native), (1, 0, 0, 0, native), (0, 0, 1, 0, native),
            (0, 0, 0, 1, native), (0, 1, 0, 0, [])):
        recorder = _RecordingKernels(kernels.fvk)
        out = offset_copy(torch.zeros(10, 2048, device="cuda",
                                      dtype=torch.bfloat16), out_off)
        sdpa_calls.clear()
        Rdna3AttentionBackend(recorder).gqa(
            offset_copy(q, q_off), offset_copy(k, k_off),
            offset_copy(v, v_off), valid_prefix=525, prefix_capacity=712,
            out=out)
        torch.cuda.synchronize()
        assert recorder.calls == calls
        assert len(sdpa_calls) == (0 if calls else 1)
        torch.testing.assert_close(out.float(), expected, atol=3e-2,
                                   rtol=3e-2)


def test_rdna3_backend_routes_out_of_domain_shapes_to_sdpa():
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    backend = Rdna3AttentionBackend(_RecordingKernels(kernels.fvk))
    generator = torch.Generator(device="cuda").manual_seed(733)
    for sq, hq, dim, kv_heads, skv, valid, capacity, suffix in (
        (10, 17, 256, 1, 535, 525, 712, 525),
        (10, 8, 128, 1, 722, 525, 712, 712),
        (4, 8, 256, 2, 294, 290, 712, 290),
    ):
        q, k, v = _masked_decoder_inputs(
            torch, generator, sq, hq, skv, valid, suffix, dim, kv_heads)
        out = torch.empty(sq, hq * dim, device="cuda", dtype=torch.bfloat16)
        result = backend.gqa(q, k, v, valid_prefix=valid,
                             prefix_capacity=capacity, out=out)
        assert result.data_ptr() == out.data_ptr()
        torch.testing.assert_close(
            out.float(), _gathered_gqa_reference(q, k, v, valid, suffix),
            atol=3e-2, rtol=3e-2)
    assert backend.fvk.calls == []


def test_rdna3_split_workspaces_follow_streams_and_captures():
    torch, kernels = _require_rdna3_wmma_decoder()
    import torch.nn.functional as F
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(1709)
    cases = []
    for skv, valid, capacity, suffix in ((535, 525, 712, 525),
                                         (722, 525, 712, 712),
                                         (722, 300, 712, 712)):
        q, k, v = _masked_decoder_inputs(
            torch, generator, 10, 8, skv, valid, suffix)
        cases.append((q, k, v, valid, capacity,
                      _gathered_gqa_reference(q, k, v, valid, suffix)))

    def launch(backend, case, work):
        _, k, v, valid, capacity, _ = case
        backend.gqa(work, k, v, valid_prefix=valid, prefix_capacity=capacity,
                    out=work.view(10, 2048))

    def check(work, case):
        torch.testing.assert_close(
            work.view(10, 2048).float(), case[5], atol=3e-2, rtol=3e-2)

    # Setup allocates each backend's workspace pool; nothing else does. A
    # capture before any eager call claims a prepared workspace.
    pool = Rdna3AttentionBackend.workspaces_per_device
    live = fvk.DecoderGqaWorkspaceRdna.live_count()
    cold = Rdna3AttentionBackend(_RecordingKernels(fvk))
    assert fvk.DecoderGqaWorkspaceRdna.live_count() == live + pool
    cold_work = cases[0][0].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch(cold, cases[0], cold_work)
    cold_work.copy_(cases[0][0])
    graph.replay()
    torch.cuda.synchronize()
    assert cold.fvk.calls == ["attention_decoder_gqa_wmma_split_rdna"]
    assert fvk.DecoderGqaWorkspaceRdna.live_count() == live + pool
    check(cold_work, cases[0])

    # Two backends, two streams: eager streams only claim pool workspaces.
    backends = [Rdna3AttentionBackend(fvk), Rdna3AttentionBackend(fvk)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    works = [[case[0].clone() for case in cases] for _ in streams]
    expected_live = fvk.DecoderGqaWorkspaceRdna.live_count()
    for backend, stream, stream_works in zip(backends, streams, works):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for case, work in zip(cases, stream_works):
                launch(backend, case, work)
        assert fvk.DecoderGqaWorkspaceRdna.live_count() == expected_live
    with torch.cuda.stream(streams[1]):
        launch(backends[0], cases[0], works[1][0])
    assert fvk.DecoderGqaWorkspaceRdna.live_count() == expected_live
    torch.cuda.synchronize()

    # Graphs: two live graphs of one backend on one stream, the same backend
    # on a second stream, and a separate backend. Capture allocates nothing
    # and every live graph holds a distinct workspace.
    plan = ((backends[0], streams[0]), (backends[0], streams[0]),
            (backends[0], streams[1]), (backends[1], streams[1]))
    graph_works = [cases[index % 3][0].clone() for index in range(len(plan))]
    graphs = []
    for index, (backend, stream) in enumerate(plan):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch(backend, cases[index % 3], graph_works[index])
        graphs.append(graph)
    assert fvk.DecoderGqaWorkspaceRdna.live_count() == expected_live
    held = [workspace.address for backend in backends
            for workspace in backend._workspaces[0] if workspace.graph_references]
    eager = [workspace.address for backend in backends
             for workspace in backend._eager_workspaces.values()]
    assert len(held) == len(plan)
    assert len(set(held + eager)) == len(plan) + 3

    outputs = [torch.empty(16, 10, 2048, device="cuda", dtype=torch.bfloat16)
               for _ in plan]
    torch.cuda.synchronize()
    for repeat in range(16):
        for index, (_, stream) in enumerate(plan):
            with torch.cuda.stream(stream):
                graph_works[index].copy_(cases[index % 3][0])
                graphs[index].replay()
                outputs[index][repeat].copy_(graph_works[index].view(10, 2048))
        # Concurrent eager work on the second stream uses its own workspace.
        with torch.cuda.stream(streams[1]):
            works[1][1].copy_(cases[1][0])
            launch(backends[1], cases[1], works[1][1])
    torch.cuda.synchronize()
    for index in range(len(plan)):
        expected = cases[index % 3][5]
        torch.testing.assert_close(
            outputs[index].float(), expected.expand_as(outputs[index]),
            atol=3e-2, rtol=3e-2)
    check(works[1][1], cases[1])

    # Forcing SDPA on a warmed backend also holds during capture.
    sdpa_calls = []
    real_sdpa = F.scaled_dot_product_attention

    def counting_sdpa(*args, **kwargs):
        sdpa_calls.append(1)
        return real_sdpa(*args, **kwargs)

    recorder = _RecordingKernels(fvk)
    warmed = Rdna3AttentionBackend(recorder)
    launch(warmed, cases[1], works[1][2])
    warmed.hip_gqa = False
    graph = torch.cuda.CUDAGraph()
    try:
        F.scaled_dot_product_attention = counting_sdpa
        with torch.cuda.graph(graph):
            launch(warmed, cases[1], works[1][2])
    finally:
        F.scaled_dot_product_attention = real_sdpa
    works[1][2].copy_(cases[1][0])
    graph.replay()
    torch.cuda.synchronize()
    assert recorder.calls == ["attention_decoder_gqa_wmma_split_rdna"]
    assert sdpa_calls == [1]
    check(works[1][2], cases[1])


def test_rdna3_split_capture_is_stable_under_interleaved_eager_work():
    torch, kernels = _require_rdna3_wmma_decoder()
    import gc
    import time
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(3301)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    recorder = _RecordingKernels(fvk)
    backend = Rdna3AttentionBackend(recorder)
    first, second, fresh = (torch.cuda.Stream(), torch.cuda.Stream(),
                            torch.cuda.Stream())
    works = [q.clone() for _ in range(4)]

    def launch(work):
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712,
                    out=work.view(10, 2048))

    def check(work):
        torch.testing.assert_close(
            work.view(10, 2048).float(), expected, atol=3e-2, rtol=3e-2)

    for stream, work in ((first, works[0]), (second, works[1])):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch(work)
    fresh.wait_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()
    live = fvk.DecoderGqaWorkspaceRdna.live_count()
    recorder.calls.clear()

    # Eager work on other streams while a capture is open (default global
    # capture mode, which rejects allocation): a warmed stream keeps its own
    # workspace, a new stream claims a prepared one, and the capture keeps
    # one workspace for all of its calls. Nothing is allocated.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=first):
        works[0].copy_(q)
        launch(works[0])
        assignment = dict(backend._capture_workspaces)
        with torch.cuda.stream(second):
            works[1].copy_(q)
            launch(works[1])
        with torch.cuda.stream(fresh):
            works[2].copy_(q)
            launch(works[2])
        assert backend._capture_workspaces == assignment
        works[3].copy_(q)
        launch(works[3])
        assert backend._capture_workspaces == assignment
    torch.cuda.synchronize()
    assert len(assignment) == 1
    assert fvk.DecoderGqaWorkspaceRdna.live_count() == live
    assert recorder.calls == ["attention_decoder_gqa_wmma_split_rdna"] * 4
    check(works[1])
    check(works[2])
    works[0].zero_()
    works[3].zero_()
    graph.replay()
    torch.cuda.synchronize()
    check(works[0])
    check(works[3])

    # Destroying the graph returns its workspace once its launches have
    # finished; the next capture reuses it without allocating.
    slot = next(iter(assignment.values()))
    assert slot.graph_references == 1
    del graph
    gc.collect()
    torch.cuda.synchronize()
    deadline = time.monotonic() + 5.0
    while slot.graph_references and time.monotonic() < deadline:
        time.sleep(0.01)
    assert slot.graph_references == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=first):
        launch(works[0])
        assert list(backend._capture_workspaces.values()) == [slot]
    assert fvk.DecoderGqaWorkspaceRdna.live_count() == live
    works[0].copy_(q)
    graph.replay()
    torch.cuda.synchronize()
    check(works[0])


@pytest.mark.parametrize("fast", ["1", "0"])
def test_rdna3_backend_keeps_misaligned_encoder_inputs_on_sdpa(monkeypatch,
                                                               fast):
    torch, kernels = _require_rdna3_wmma_decoder()
    import torch.nn.functional as F
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_ENCODER_ATTN", "1")
    monkeypatch.setenv("FLASHRT_RDNA3_HIP_GQA_FAST", fast)
    generator = torch.Generator(device="cuda").manual_seed(3313)
    q, k, v = _masked_decoder_inputs(torch, generator, 17, 8, 17, 16, 17)
    # A NaN in the masked V row: the native encoder never reads it, while
    # math SDPA would carry it through its zero weights.
    v[16] = float("nan")
    expected = _gathered_gqa_reference(q, k, v, 16, 17)
    sdpa_calls = []
    real_sdpa = F.scaled_dot_product_attention

    def counting_sdpa(*args, **kwargs):
        sdpa_calls.append(1)
        return real_sdpa(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", counting_sdpa)

    def offset_copy(tensor, offset):
        storage = torch.empty(tensor.numel() + offset, device="cuda",
                              dtype=tensor.dtype)
        view = storage[offset:].view(tensor.shape)
        view.copy_(tensor)
        return view

    # The encoder's fragment loads read Q and K 8 bytes at a time: a
    # 4-element offset keeps the native encoder, a 1-element offset takes
    # SDPA. It reads V and writes the output per element, so a 1-element
    # offset of either keeps it.
    native = ["attention_encoder_gqa_rdna"]
    for offsets, calls in (({}, native), ({"q": 4}, native), ({"q": 1}, []),
                           ({"k": 4}, native), ({"k": 1}, []),
                           ({"v": 1}, native), ({"out": 1}, native)):
        query = offset_copy(q, offsets.get("q", 0))
        key = offset_copy(k, offsets.get("k", 0))
        value = offset_copy(v, offsets.get("v", 0))
        out = (offset_copy(torch.zeros(17, 2048, device="cuda",
                                       dtype=torch.bfloat16), offsets["out"])
               if "out" in offsets else None)
        recorder = _RecordingKernels(kernels.fvk)
        sdpa_calls.clear()
        result = Rdna3AttentionBackend(recorder).gqa(
            query, key, value, valid_prefix=16, prefix_capacity=17, out=out)
        torch.cuda.synchronize()
        assert recorder.calls == calls
        assert len(sdpa_calls) == (0 if calls else 1)
        if calls:
            torch.testing.assert_close(result.float(), expected, atol=3e-2,
                                       rtol=3e-2)


def test_rdna3_split_graph_outlives_its_backend():
    torch, kernels = _require_rdna3_wmma_decoder()
    import gc
    import time
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(2203)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    work = q.clone()
    gc.collect()
    live = fvk.DecoderGqaWorkspaceRdna.live_count()

    backend = Rdna3AttentionBackend(fvk)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712,
                    out=work.view(10, 2048))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712,
                    out=work.view(10, 2048))
    torch.cuda.synchronize()
    del backend
    gc.collect()
    # Only the graph's workspace survives the backend.
    assert fvk.DecoderGqaWorkspaceRdna.live_count() == live + 1

    # Churn the allocator while the graph is live, keep the new tensors
    # alive, and replay on another stream: neither side may disturb the
    # other.
    fvk.DecoderGqaWorkspaceRdna.release_deferred()
    churn = [torch.full((1 << 20,), float("nan"), device="cuda")
             for _ in range(32)]
    other = torch.cuda.Stream()
    other.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(other):
        for _ in range(4):
            work.copy_(q)
            graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        work.view(10, 2048).float(), expected, atol=3e-2, rtol=3e-2)
    assert all(bool(torch.isnan(tensor).all()) for tensor in churn)
    del churn

    # Destroying the graph releases its workspace once its replays finish.
    del graph
    gc.collect()
    torch.cuda.synchronize()
    deadline = time.monotonic() + 5.0
    while (fvk.DecoderGqaWorkspaceRdna.live_count() != live
           and time.monotonic() < deadline):
        time.sleep(0.01)
    assert fvk.DecoderGqaWorkspaceRdna.live_count() == live
    assert fvk.DecoderGqaWorkspaceRdna.release_deferred() == 0


@pytest.mark.parametrize("sq,hq,skv,suffix", [
    (10, 8, 535, 525), (10, 8, 722, 712), (7, 3, 722, 712),
])
def test_rdna3_wmma_decoder_is_bitwise_repeatable_and_stays_in_bounds(
    sq, hq, skv, suffix,
):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    generator = torch.Generator(device="cuda").manual_seed(skv + sq * hq)
    q, k, v = _masked_decoder_inputs(
        torch, generator, sq, hq, skv, 525, suffix)
    expected = _gathered_gqa_reference(q, k, v, 525, suffix)
    recorder = _RecordingKernels(kernels.fvk)
    backend = Rdna3AttentionBackend(recorder)
    # Guard rows on both sides of the aliased query/output rows; 7 x 3 rows
    # leave the second row tile partial.
    storage = torch.full((sq + 2, hq, 256), 7.0, device="cuda",
                         dtype=torch.bfloat16)
    work = storage[1:sq + 1]
    results = torch.empty(64, sq, hq * 256, device="cuda",
                          dtype=torch.bfloat16)
    for repeat in range(64):
        work.copy_(q)
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712,
                    out=work.view(sq, hq * 256))
        results[repeat].copy_(work.view(sq, hq * 256))
    torch.cuda.synchronize()
    assert set(recorder.calls) == {"attention_decoder_gqa_wmma_split_rdna"}
    torch.testing.assert_close(
        results[0].float(), expected, atol=3e-2, rtol=3e-2)
    bits = results.view(torch.int16)
    assert torch.equal(bits, bits[:1].expand_as(bits))
    assert (storage[0] == 7).all() and (storage[sq + 1] == 7).all()


_CANCELLATION_CASES = {
    # exp(-1) rounds to 0.3671875 in BF16, so a one-term BF16 probability
    # times 128 cancels -47 exactly; the FP32 result is about 0.0648.
    "single": ((0, -1), (-47, 128)),
    # exp(-0.60546875) = 0.5458...: a two-term BF16 split (0.546875 and
    # -69/65536) times 65536 cancels -35840 + 69 exactly; the FP32 result is
    # about -0.0934.
    "double": ((0, 0, -0.60546875), (-35840, 69, 65536)),
}


def _cancellation_inputs(torch, case="single"):
    # Scores equal the first key coordinate; the remaining keys score -128
    # and carry no weight. Column 5 of V holds the cancelling values.
    scores, values = _CANCELLATION_CASES[case]
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = 16
    k = torch.zeros(535, 1, 256, device="cuda", dtype=torch.bfloat16)
    k[len(scores):, 0, 0] = -128
    v = torch.zeros_like(k)
    for index, (score, value) in enumerate(zip(scores, values)):
        k[index, 0, 0] = score
        v[index, 0, 5] = value
    return q, k, v


@pytest.mark.parametrize("case", sorted(_CANCELLATION_CASES))
@pytest.mark.parametrize("alias", [True, False])
def test_rdna3_wmma_decoder_keeps_probability_precision(alias, case):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    q, k, v = _cancellation_inputs(torch, case)
    expected = _gathered_gqa_reference(q, k, v, 525, 525)
    assert abs(float(expected[0, 5])) > 0.06

    def output(work):
        return work.view(10, 2048) if alias else torch.empty(
            10, 2048, device="cuda", dtype=torch.bfloat16)

    for split in _wmma_variants(kernels.fvk):
        work = q.clone()
        out = output(work)
        _launch_wmma_decoder(kernels.fvk, out, work, k, v, 525, 525, split=split)
        torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)
    recorder = _RecordingKernels(kernels.fvk)
    work = q.clone()
    out = output(work)
    Rdna3AttentionBackend(recorder).gqa(
        work, k, v, valid_prefix=525, prefix_capacity=712, out=out)
    assert recorder.calls == ["attention_decoder_gqa_wmma_split_rdna"]
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("before_first_gqa", [False, True])
def test_rdna3_split_cold_backend_eager_during_global_capture(before_first_gqa):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(4703)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    first = Rdna3AttentionBackend(_RecordingKernels(fvk))
    second = Rdna3AttentionBackend(_RecordingKernels(fvk))
    capture, eager, replay = (torch.cuda.Stream() for _ in range(3))
    captured = [q.clone(), q.clone()]
    cold_query, cold_out = q.clone(), torch.empty(
        10, 2048, device="cuda", dtype=torch.bfloat16)
    scratch = torch.empty_like(q)

    def call(backend, work, out=None):
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712,
                    out=work.view(10, 2048) if out is None else out)

    capture.wait_stream(torch.cuda.current_stream())
    eager.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture):
        call(first, q.clone())
    torch.cuda.synchronize()
    live = fvk.DecoderGqaWorkspaceRdna.live_count()
    graph = torch.cuda.CUDAGraph()
    # Global capture mode rejects any allocation from this thread.
    with torch.cuda.graph(graph, stream=capture, capture_error_mode="global"):
        if before_first_gqa:
            scratch.copy_(q)
        else:
            captured[0].copy_(q)
            call(first, captured[0])
        with torch.cuda.stream(eager):
            call(second, cold_query, cold_out)
        captured[1].copy_(q)
        call(first, captured[1])
    assert fvk.DecoderGqaWorkspaceRdna.live_count() == live
    eager.synchronize()
    torch.testing.assert_close(
        cold_out.float(), expected, atol=3e-2, rtol=3e-2)
    assert second.fvk.calls == ["attention_decoder_gqa_wmma_split_rdna"]
    for work in captured:
        work.zero_()
    # The replays must follow the zeroing above.
    replay.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(replay):
        for _ in range(8):
            graph.replay()
    replay.synchronize()
    for work in captured[1:] if before_first_gqa else captured:
        torch.testing.assert_close(
            work.view(10, 2048).float(), expected, atol=3e-2, rtol=3e-2)


def test_rdna3_split_concurrent_host_threads_share_one_backend():
    torch, kernels = _require_rdna3_wmma_decoder()
    import threading
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(4801)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    backend = Rdna3AttentionBackend(fvk)

    def call(work, out):
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712, out=out)

    # A finished capture whose graph stays live.
    graph_stream = torch.cuda.Stream()
    graph_stream.wait_stream(torch.cuda.current_stream())
    graph_work = q.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=graph_stream):
        call(graph_work, graph_work.view(10, 2048))
    torch.cuda.synchronize()

    calls = 24
    streams = [torch.cuda.Stream() for _ in range(3)]
    queries = [q.expand(calls, *q.shape).clone() for _ in streams]
    outputs = [torch.empty(calls, 10, 2048, device="cuda",
                           dtype=torch.bfloat16) for _ in streams]
    start = threading.Barrier(len(streams))
    errors = []

    def submit(index):
        try:
            stream = streams[index]
            stream.wait_stream(torch.cuda.default_stream())
            start.wait()
            with torch.cuda.stream(stream):
                for call_index in range(calls):
                    call(queries[index][call_index],
                         outputs[index][call_index])
        except BaseException as error:  # reported below
            errors.append(error)

    threads = [threading.Thread(target=submit, args=(index,))
               for index in range(len(streams))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    torch.cuda.synchronize()
    assert not errors, errors
    for output in outputs:
        torch.testing.assert_close(
            output.float(), expected.expand_as(output), atol=3e-2, rtol=3e-2)
    claimed = [backend._eager_workspaces[(0, stream.cuda_stream)].address
               for stream in streams]
    assert len(set(claimed)) == len(streams)
    graph_work.copy_(q)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        graph_work.view(10, 2048).float(), expected, atol=3e-2, rtol=3e-2)


def test_rdna3_split_workspace_returns_only_after_queued_replay_finishes():
    torch, kernels = _require_rdna3_wmma_decoder()
    import threading
    import time
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(4909)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    backend = Rdna3AttentionBackend(fvk)
    first, second, third = (torch.cuda.Stream() for _ in range(3))
    works = [q.clone() for _ in range(3)]
    one = torch.ones(1, dtype=torch.int32, device="cuda")
    # Completion markers written by the last node of each graph.
    markers = torch.zeros(3, dtype=torch.int32).pin_memory()

    def capture(index, stream):
        before = set(backend._capture_workspaces)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            works[index].copy_(q)
            backend.gqa(works[index], k, v, valid_prefix=525,
                        prefix_capacity=712, out=works[index].view(10, 2048))
            markers[index:index + 1].copy_(one, non_blocking=True)
        # The claim this capture published (claims stay until their graph
        # is gone).
        (key,) = set(backend._capture_workspaces) - before
        return graph, backend._capture_workspaces[key]

    for stream in (first, second, third):
        stream.wait_stream(torch.cuda.current_stream())
    # Both graphs exist before either replay is queued.
    graph, slot = capture(0, first)
    other_graph, other_slot = capture(1, second)
    assert other_slot is not slot
    assert slot.graph_references == other_slot.graph_references == 1
    torch.cuda.synchronize()
    markers.zero_()
    for work in works:
        work.zero_()
    torch.cuda.synchronize()
    gate = _StreamGate(torch)
    try:
        gate.hold(first)
        with torch.cuda.stream(first):
            graph.replay()
        with torch.cuda.stream(second):
            other_graph.replay()
        second.synchronize()
        # The other graph, with its own workspace, ran to completion while
        # this replay is held in the queue.
        assert markers.tolist() == [0, 1, 0]
        # Destroying the graph with its replay still queued keeps the
        # workspace with the replay.
        destroy = threading.Thread(target=graph.reset, daemon=True)
        destroy.start()
        destroy.join(timeout=1.0)
        assert slot.graph_references == 1
        assert markers[0] == 0
    finally:
        gate.release()
    destroy.join(timeout=10.0)
    assert not destroy.is_alive()
    deadline = time.monotonic() + 5.0
    while slot.graph_references and time.monotonic() < deadline:
        time.sleep(0.01)
    # Released only once the replay, including its final node, completed.
    assert slot.graph_references == 0
    assert markers[0] == 1
    gate.close()
    # It is claimed again while the other graph still holds its own.
    third_graph, third_slot = capture(2, third)
    assert third_slot is slot
    assert other_slot.graph_references == 1
    with torch.cuda.stream(third):
        third_graph.replay()
    torch.cuda.synchronize()
    assert markers.tolist() == [1, 1, 1]
    for work in works:
        torch.testing.assert_close(
            work.view(10, 2048).float(), expected, atol=3e-2, rtol=3e-2)


def test_rdna3_split_binding_records_nothing_for_another_stream_state():
    torch, kernels = _require_rdna3_wmma_decoder()

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(5101)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    workspace = fvk.DecoderGqaWorkspaceRdna()
    out = torch.zeros(10, 2048, device="cuda", dtype=torch.bfloat16)
    stream = int(torch.cuda.current_stream().cuda_stream)
    arguments = (out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
                 workspace, 10, 722, 8, 256, 525, 712, 0.0625, stream)
    assert fvk.stream_capture_id_rdna(stream) == -1
    # A claim made for a capture sequence does not cover eager work.
    assert fvk.attention_decoder_gqa_wmma_split_rdna(*arguments, 12345) is False
    torch.cuda.synchronize()
    assert not out.any()
    assert workspace.graph_references == 0
    assert fvk.attention_decoder_gqa_wmma_split_rdna(*arguments, -1) is True
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


def test_rdna3_split_eager_claim_never_reaches_a_graph_after_capture_begins():
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(5203)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    recorder = _RecordingKernels(fvk)
    backend = Rdna3AttentionBackend(recorder)
    stream, replay = torch.cuda.Stream(), torch.cuda.Stream()
    calls = 8
    captured_out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    eager_queries = q.expand(calls, *q.shape).clone()
    eager_out = torch.empty(calls, 10, 2048, device="cuda",
                            dtype=torch.bfloat16)
    warm_out = torch.empty_like(captured_out)

    def call(work, out):
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712, out=out)

    stream.wait_stream(torch.cuda.current_stream())
    replay.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call(q, warm_out)
    torch.cuda.synchronize()
    slot = backend._eager_workspaces[(0, stream.cuda_stream)]
    graph = torch.cuda.CUDAGraph()
    claim = backend._workspace

    def begin_capture_after_claim(*arguments):
        # The stream starts capturing between the eager claim and the launch.
        del backend._workspace
        result = claim(*arguments)
        assert result[:2] == (slot, -1)
        graph.capture_begin()
        return result

    backend._workspace = begin_capture_after_claim
    recorder.calls.clear()
    with torch.cuda.stream(stream):
        call(q, captured_out)
        graph.capture_end()
    # The split binding refused the stale eager claim; the shared kernel,
    # which needs no workspace, was captured instead.
    assert recorder.calls == ["attention_decoder_gqa_wmma_split_rdna",
                              "attention_decoder_gqa_splitkey_rdna"]
    assert slot.graph_references == 0
    assert (0, stream.cuda_stream) not in backend._eager_workspaces
    # Replays overlap eager calls that reacquire an available workspace.
    recorder.calls.clear()
    captured_out.zero_()
    replay.wait_stream(torch.cuda.current_stream())
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(replay):
        for _ in range(4):
            graph.replay()
    with torch.cuda.stream(stream):
        for index in range(calls):
            call(eager_queries[index], eager_out[index])
    torch.cuda.synchronize()
    assert recorder.calls == ["attention_decoder_gqa_wmma_split_rdna"] * calls
    assert slot.graph_references == 0
    torch.testing.assert_close(
        captured_out.float(), expected, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(
        eager_out.float(), expected.expand_as(eager_out), atol=3e-2,
        rtol=3e-2)


class _WorkspaceFactoryKernels(_RecordingKernels):
    """Records workspace provisioning; allocations fail after `limit`."""

    def __init__(self, module, limit):
        super().__init__(module)
        self.limit = limit
        self.created = 0
        factory = self

        class Workspaces:
            @staticmethod
            def provision(count, stream):
                # Like the binding: stops at the first failed allocation.
                pool = []
                while len(pool) < count and factory.created < factory.limit:
                    factory.created += 1
                    pool.append(module.DecoderGqaWorkspaceRdna())
                return pool

        self.DecoderGqaWorkspaceRdna = Workspaces


@pytest.mark.parametrize("variable,expected_calls", [
    ("FLASHRT_RDNA35_HIP_GQA", []),
    ("FLASHRT_RDNA3_HIP_GQA_FAST", ["attention_decoder_gqa_splitkey_rdna"]),
])
def test_rdna3_backend_provisions_workspaces_only_for_the_split_path(
        monkeypatch, variable, expected_calls):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    monkeypatch.setenv(variable, "0")
    generator = torch.Generator(device="cuda").manual_seed(5307)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    recorder = _WorkspaceFactoryKernels(kernels.fvk, limit=0)
    backend = Rdna3AttentionBackend(recorder)
    assert recorder.created == 0 and backend._workspaces == {}
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712, out=out)
    torch.cuda.synchronize()
    assert recorder.calls == expected_calls
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("limit,expected_call", [
    (0, "attention_decoder_gqa_splitkey_rdna"),
    (2, "attention_decoder_gqa_wmma_split_rdna"),
])
def test_rdna3_backend_survives_workspace_allocation_failure(
        limit, expected_call):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    generator = torch.Generator(device="cuda").manual_seed(5411)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    recorder = _WorkspaceFactoryKernels(kernels.fvk, limit=limit)
    backend = Rdna3AttentionBackend(recorder)
    assert recorder.created == limit
    assert sum(map(len, backend._workspaces.values())) == limit
    for alias in (True, False):
        recorder.calls.clear()
        work = q.clone()
        out = work.view(10, 2048) if alias else torch.empty(
            10, 2048, device="cuda", dtype=torch.bfloat16)
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712,
                    out=out)
        torch.cuda.synchronize()
        assert recorder.calls == [expected_call]
        torch.testing.assert_close(
            out.float(), expected, atol=3e-2, rtol=3e-2)


def _float64_gqa_reference(q, k, v):
    """Attention over every key in float64 (exact for these BF16 inputs).

    Computed on the CPU: this ROCm build's device softmax returns 0 for
    float64 weights such as e^-95.
    """
    keys = k[:, 0].double().cpu()
    scores = (q.double().cpu().reshape(-1, q.shape[-1]) @ keys.T) * 0.0625
    out = scores.softmax(-1) @ v[:, 0].double().cpu()
    return out.reshape(q.shape[0], -1).to(q.device)


def _legacy_decoder(fvk, q, k, v):
    """The shared split-key kernel on the same inputs (disjoint output)."""
    import torch

    out = torch.empty(q.shape[0], q.shape[1] * 256, device="cuda",
                      dtype=torch.bfloat16)
    fvk.attention_decoder_gqa_splitkey_rdna(
        out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
        q.shape[0], k.shape[0], q.shape[1], 256, k.shape[0], k.shape[0],
        0.0625, 4, int(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize()
    return out


def _quarter_cancellation_inputs(torch):
    # Key 0's score sums the quarter partials 2^18, 2^-6, -2^18 and 0, so a
    # left-to-right sum erases the 2^-6; key 1 scores 0 and the other keys
    # carry no weight. Column 5 of V holds +256 and -256, so the output is
    # about 0.125 if the small logit survives and 0 otherwise.
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = 2.0 ** 9
    q[:, :, 64] = 2.0 ** -3
    q[:, :, 128] = 2.0 ** 9
    k = torch.zeros(535, 1, 256, device="cuda", dtype=torch.bfloat16)
    k[0, 0, 0] = 2.0 ** 9
    k[0, 0, 64] = 2.0 ** -3
    k[0, 0, 128] = -2.0 ** 9
    k[2:, 0, 0] = -2.0 ** 9
    v = torch.zeros_like(k)
    v[0, 0, 5] = 256
    v[1, 0, 5] = -256
    return q, k, v


def _wide_value_inputs(torch):
    # Fifteen keys at logit -85.948486328125 (probability about 2^-124,
    # whose three-term split would leave a sub-normal tail) carry V = 2^125;
    # one key at logit 0 carries V = -30; the other keys carry no weight.
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = 16
    q[:, :, 1] = 16
    k = torch.zeros(535, 1, 256, device="cuda", dtype=torch.bfloat16)
    k[:15, 0, 0] = -86
    k[:15, 0, 1] = 0.051513671875
    k[16:, 0, 0] = -128
    v = torch.zeros_like(k)
    v[:15, 0, 5] = 2.0 ** 125
    v[15, 0, 5] = -30
    return q, k, v


@pytest.mark.parametrize("inputs", ["quarter_cancellation", "wide_values"])
@pytest.mark.parametrize("alias", [True, False])
def test_rdna3_wmma_decoder_matches_the_shared_kernel_on_adversarial_inputs(
        alias, inputs):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    make = {"quarter_cancellation": _quarter_cancellation_inputs,
            "wide_values": _wide_value_inputs}[inputs]
    q, k, v = make(torch)
    exact = _float64_gqa_reference(q, k, v)
    assert abs(float(exact[0, 5])) > 0.04
    # The shared split-key decoder is the parity reference.
    legacy = _legacy_decoder(kernels.fvk, q, k, v).double()
    torch.testing.assert_close(legacy, exact, atol=3e-2, rtol=3e-2)

    def output(work):
        return work.view(10, 2048) if alias else torch.empty(
            10, 2048, device="cuda", dtype=torch.bfloat16)

    results = []
    for split in _wmma_variants(kernels.fvk):
        work = q.clone()
        out = output(work)
        _launch_wmma_decoder(kernels.fvk, out, work, k, v, 535, 535,
                             split=split)
        torch.cuda.synchronize()
        results.append(out.double())
    recorder = _RecordingKernels(kernels.fvk)
    work = q.clone()
    out = output(work)
    Rdna3AttentionBackend(recorder).gqa(
        work, k, v, valid_prefix=525, prefix_capacity=712, out=out)
    torch.cuda.synchronize()
    assert recorder.calls == ["attention_decoder_gqa_wmma_split_rdna"]
    results.append(out.double())
    for result in results:
        torch.testing.assert_close(result, legacy, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(result, exact, atol=3e-2, rtol=3e-2)


def test_rdna3_split_binding_rejects_a_missing_workspace():
    torch, kernels = _require_rdna3_wmma_decoder()

    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(535, 1, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(TypeError):
        kernels.fvk.attention_decoder_gqa_wmma_split_rdna(
            q.data_ptr(), q.data_ptr(), k.data_ptr(), k.data_ptr(), None,
            10, 535, 8, 256, 525, 525, 0.0625,
            int(torch.cuda.current_stream().cuda_stream), -1)


def test_rdna3_backend_keeps_per_thread_streams_off_split_workspaces():
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    generator = torch.Generator(device="cuda").manual_seed(5501)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    recorder = _RecordingKernels(kernels.fvk)
    backend = Rdna3AttentionBackend(recorder)
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    # hipStreamPerThread is one handle for a different stream in each thread.
    per_thread = torch.cuda.ExternalStream(2)
    with torch.cuda.stream(per_thread):
        backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712, out=out)
    torch.cuda.synchronize()
    assert recorder.calls == ["attention_decoder_gqa_splitkey_rdna"]
    assert not backend._eager_workspaces
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


def test_rdna3_split_workspace_memory_returns_to_hip():
    torch, kernels = _require_rdna3_wmma_decoder()
    import gc
    import time
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(5603)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    work = q.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    gc.collect()
    assert fvk.DecoderGqaWorkspaceRdna.release_deferred() == 0
    live = fvk.DecoderGqaWorkspaceRdna.live_count()

    def settle(expected_live):
        deadline = time.monotonic() + 10.0
        while ((fvk.DecoderGqaWorkspaceRdna.live_count() != expected_live
                or fvk.DecoderGqaWorkspaceRdna.pending_frees())
               and time.monotonic() < deadline):
            time.sleep(0.01)
        assert fvk.DecoderGqaWorkspaceRdna.live_count() == expected_live
        assert fvk.DecoderGqaWorkspaceRdna.pending_frees() == 0
        torch.cuda.synchronize()
        return torch.cuda.mem_get_info()[0]

    backend = Rdna3AttentionBackend(fvk)
    workspace_bytes = backend._workspaces[0][0].bytes
    pool = len(backend._workspaces[0])
    with torch.cuda.stream(stream):
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712,
                    out=work.view(10, 2048))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712,
                    out=work.view(10, 2048))
    torch.cuda.synchronize()
    free_with_pool = settle(live + pool)
    # The backend goes first, then the graph that holds one workspace; no
    # later allocation or call is needed to give the memory back.
    del backend
    gc.collect()
    free_with_graph = settle(live + 1)
    assert free_with_graph - free_with_pool >= (pool - 1) * workspace_bytes
    del graph
    gc.collect()
    free_after = settle(live)
    assert free_after - free_with_graph >= workspace_bytes


def test_rdna3_split_binding_refuses_workspaces_held_by_another_graph():
    torch, kernels = _require_rdna3_wmma_decoder()
    import gc
    import time

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(5707)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    workspace = fvk.DecoderGqaWorkspaceRdna()
    capture_stream, other, third = (torch.cuda.Stream() for _ in range(3))
    graph_out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    outs = [torch.zeros(10, 2048, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)]
    for stream in (capture_stream, other, third):
        stream.wait_stream(torch.cuda.current_stream())

    def launch(out, stream, expected_capture):
        return fvk.attention_decoder_gqa_wmma_split_rdna(
            out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
            workspace, 10, 722, 8, 256, 525, 712, 0.0625, stream.cuda_stream,
            expected_capture)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        capture = fvk.stream_capture_id_rdna(capture_stream.cuda_stream)
        assert launch(graph_out, capture_stream, capture) is True
        # Another stream joined to the same capture may not share it.
        other.wait_stream(capture_stream)
        assert launch(outs[0], other, capture) is False
        capture_stream.wait_stream(other)
    torch.cuda.synchronize()
    assert workspace.graph_references == 1
    # Neither eager work nor another capture may use the graph's workspace.
    assert launch(outs[1], other, -1) is False
    later = torch.cuda.CUDAGraph()
    marker = torch.zeros(1, device="cuda")
    with torch.cuda.graph(later, stream=third):
        assert launch(outs[2], third,
                      fvk.stream_capture_id_rdna(third.cuda_stream)) is False
        marker.add_(1)  # keeps the refused capture from being empty
    torch.cuda.synchronize()
    assert not any(bool(out.any()) for out in outs)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        graph_out.float(), expected, atol=3e-2, rtol=3e-2)
    # Once the graph is gone, the workspace is free again.
    del graph, later
    gc.collect()
    deadline = time.monotonic() + 5.0
    while workspace.graph_references and time.monotonic() < deadline:
        time.sleep(0.01)
    assert launch(outs[1], other, -1) is True
    torch.cuda.synchronize()
    torch.testing.assert_close(outs[1].float(), expected, atol=3e-2, rtol=3e-2)


def test_rdna3_release_deferred_lets_other_threads_run():
    torch, kernels = _require_rdna3_wmma_decoder()
    import threading
    import time

    fvk = kernels.fvk
    held = torch.cuda.Stream()
    held.wait_stream(torch.cuda.current_stream())
    work = torch.zeros(1024, device="cuda")
    torch.cuda.synchronize()
    gate = _StreamGate(torch)
    gate.hold(held)
    with torch.cuda.stream(held):
        work.add_(1)
    # hipFree synchronizes the device, so freeing waits for the held stream,
    # which only another Python thread releases.
    releaser = threading.Thread(
        target=lambda: (time.sleep(0.3), gate.release()), daemon=True)
    workspace = fvk.DecoderGqaWorkspaceRdna()
    del workspace
    releaser.start()
    start = time.monotonic()
    assert fvk.DecoderGqaWorkspaceRdna.release_deferred() == 0
    assert time.monotonic() - start < 9.0
    releaser.join(timeout=10.0)
    torch.cuda.synchronize()
    assert float(work[0]) == 1.0
    gate.close()


def _parity_with_shared_kernel(torch, kernels, q, k, v):
    """Compare the split, optional single-launch, and public routes with split-key."""
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    legacy = _legacy_decoder(kernels.fvk, q, k, v).float()
    results = []
    for split in _wmma_variants(kernels.fvk):
        out = torch.empty_like(legacy, dtype=torch.bfloat16)
        _launch_wmma_decoder(kernels.fvk, out, q.clone(), k, v, k.shape[0],
                             k.shape[0], split=split)
        torch.cuda.synchronize()
        results.append(out.float())
    out = torch.empty_like(legacy, dtype=torch.bfloat16)
    recorder = _RecordingKernels(kernels.fvk)
    Rdna3AttentionBackend(recorder).gqa(
        q.clone(), k, v, valid_prefix=k.shape[0] - q.shape[0],
        prefix_capacity=k.shape[0] + 100, out=out)
    torch.cuda.synchronize()
    assert recorder.calls == ["attention_decoder_gqa_wmma_split_rdna"]
    results.append(out.float())
    for result in results:
        torch.testing.assert_close(result, legacy, atol=3e-2, rtol=3e-2)
    return legacy


def test_rdna3_wmma_decoder_gives_overflowing_scores_zero_weight():
    torch, kernels = _require_rdna3_wmma_decoder()

    # Key 0's quarter partials are -2^127 and -2^127: finite, but their sum
    # overflows to -inf, so the key gets zero weight. Key 1 scores 0 and
    # carries V = 3 in column 5; the other keys carry no weight.
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(535, 1, 256, device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = q[:, :, 64] = 2.0 ** 63
    k[0, 0, 0] = k[0, 0, 64] = -2.0 ** 64
    q[:, :, 255] = 16
    k[2:, 0, 255] = -128
    v = torch.zeros_like(k)
    v[0, 0, 5] = 7
    v[1, 0, 5] = 3
    legacy = _parity_with_shared_kernel(torch, kernels, q, k, v)
    assert bool(torch.isfinite(legacy).all())
    assert float(legacy[0, 5]) == 3.0


def test_rdna3_wmma_decoder_keeps_infinite_outputs_without_nan():
    torch, kernels = _require_rdna3_wmma_decoder()

    # 80 query rows over 528 keys that all score 0 (fewer than 16 key
    # chunks); the last V row holds +inf in column 5, so that output column
    # is +inf and the others stay finite.
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(528, 1, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.ones_like(k)
    v[527, 0, 5] = float("inf")
    legacy = _parity_with_shared_kernel(torch, kernels, q, k, v)
    assert float(legacy[0, 5]) == float("inf")
    assert not bool(torch.isnan(legacy).any())


def test_rdna3_wmma_decoder_cancels_opposing_overflowing_quarters():
    torch, kernels = _require_rdna3_wmma_decoder()

    # Key 0's quarter products are 2^127, 2^127, -2^127 and -2^127: every
    # pair of equal signs overflows, yet the dot product is 0. Key 1 also
    # scores 0; V column 5 holds 3 and 1, so the output there is 2.
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(535, 1, 256, device="cuda", dtype=torch.bfloat16)
    for dim, sign in ((0, 1), (64, 1), (128, -1), (192, -1)):
        q[:, :, dim] = 2.0 ** 63
        k[0, 0, dim] = sign * 2.0 ** 64
    q[:, :, 255] = 16
    k[2:, 0, 255] = -128
    v = torch.zeros_like(k)
    v[0, 0, 5], v[1, 0, 5] = 3, 1
    legacy = _parity_with_shared_kernel(torch, kernels, q, k, v)
    torch.testing.assert_close(
        legacy.double(), _float64_gqa_reference(q, k, v), atol=3e-2,
        rtol=3e-2)
    assert float(legacy[0, 5]) == 2.0


def test_rdna3_wmma_decoder_weights_wide_values_before_they_overflow():
    torch, kernels = _require_rdna3_wmma_decoder()

    # 80 query rows over 256 keys: key 0 scores 0, the others -87. Keys 32
    # and 33 (a later key chunk, where they carry local weight 1) hold
    # V = 2^127 in column 5 and key 0 holds 3; the weighted result is about
    # 8.6, not infinity.
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = 16
    k = torch.zeros(256, 1, 256, device="cuda", dtype=torch.bfloat16)
    k[1:, 0, 0] = -87
    v = torch.zeros_like(k)
    v[0, 0, 5] = 3
    v[32:34, 0, 5] = 2.0 ** 127
    exact = _float64_gqa_reference(q, k, v)
    legacy = _parity_with_shared_kernel(torch, kernels, q, k, v)
    torch.testing.assert_close(legacy.double(), exact, atol=3e-2, rtol=3e-2)
    assert 8.0 < float(exact[0, 5]) < 9.0


def test_rdna3_workspace_cannot_be_retained_by_a_second_graph():
    torch, kernels = _require_rdna3_wmma_decoder()

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(5809)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    workspace = fvk.DecoderGqaWorkspaceRdna()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    marker = torch.zeros(1, device="cuda")
    for stream in (first, second):
        stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=first):
        workspace.retain_for_capture(first.cuda_stream)
        assert fvk.attention_decoder_gqa_wmma_split_rdna(
            out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
            workspace, 10, 722, 8, 256, 525, 712, 0.0625, first.cuda_stream,
            fvk.stream_capture_id_rdna(first.cuda_stream)) is True
    assert workspace.graph_references == 1
    other = torch.cuda.CUDAGraph()
    with torch.cuda.graph(other, stream=second):
        with pytest.raises(RuntimeError, match="held by another graph"):
            workspace.retain_for_capture(second.cuda_stream)
        marker.add_(1)
    torch.cuda.synchronize()
    assert workspace.graph_references == 1


def test_rdna3_split_workspace_allocation_failure_leaves_no_hip_error():
    torch, kernels = _require_rdna3_wmma_decoder()
    import gc
    import os
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    hip = _hip_runtime()
    # Routine coverage injects the failure: a pool that cannot be provisioned
    # leaves the backend on the shared kernel, with no HIP error pending.
    generator = torch.Generator(device="cuda").manual_seed(6703)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    recorder = _WorkspaceFactoryKernels(fvk, limit=0)
    backend = Rdna3AttentionBackend(recorder)
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712, out=out)
    torch.cuda.synchronize()
    assert backend._workspaces == {}
    assert recorder.calls == ["attention_decoder_gqa_splitkey_rdna"]
    assert hip.hipPeekAtLastError() == 0
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)
    # A real hipMalloc failure means exhausting the device for every process
    # that shares it, so it runs only on request, on an exclusive GPU.
    if os.environ.get("FLASHRT_TEST_EXCLUSIVE_GPU") != "1":
        return
    fillers, workspaces = [], []
    torch.cuda.synchronize()
    try:
        # Use up the device memory, then allocate workspaces until hipMalloc
        # itself fails inside the constructor.
        for size in (1 << 30, 1 << 26, 1 << 22):
            while True:
                try:
                    fillers.append(torch.empty(size, dtype=torch.uint8,
                                               device="cuda"))
                except torch.OutOfMemoryError:
                    break
        with pytest.raises(RuntimeError, match="hipMalloc failed"):
            for _ in range(1 << 16):
                workspaces.append(fvk.DecoderGqaWorkspaceRdna())
        # The handled failure must not stay pending for later launches.
        assert hip.hipPeekAtLastError() == 0
        # Backend setup stops at the first failure and keeps what it has.
        pool = fvk.DecoderGqaWorkspaceRdna.provision(
            4, int(torch.cuda.current_stream().cuda_stream))
        assert len(pool) < 4
        workspaces.extend(pool)
        assert hip.hipPeekAtLastError() == 0
    finally:
        del fillers, workspaces
        gc.collect()
        assert fvk.DecoderGqaWorkspaceRdna.release_deferred() == 0
        torch.cuda.empty_cache()
    work = torch.ones(4, device="cuda")
    work.add_(1)
    torch.cuda.synchronize()
    assert float(work[0]) == 2.0


def test_rdna3_split_claims_never_query_destroyed_capture_streams():
    torch, kernels = _require_rdna3_wmma_decoder()
    import ctypes
    import gc
    import time
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    hip = _hip_runtime()
    generator = torch.Generator(device="cuda").manual_seed(5911)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    backend = Rdna3AttentionBackend(fvk)
    handle = ctypes.c_void_p()
    assert hip.hipStreamCreateWithFlags(ctypes.byref(handle),
                                        ctypes.c_uint(1)) == 0
    external = torch.cuda.ExternalStream(handle.value)
    work = q.clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=external):
        backend.gqa(work, k, v, valid_prefix=525, prefix_capacity=712,
                    out=work.view(10, 2048))
    torch.cuda.synchronize()
    claimed = next(iter(backend._capture_workspaces.values()))
    assert hip.hipStreamDestroy(handle) == 0
    del external
    # Later calls must not touch the destroyed stream's handle.
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    for _ in range(2):
        backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712, out=out)
        torch.cuda.synchronize()
        assert hip.hipPeekAtLastError() == 0
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)
    assert claimed in backend._capture_workspaces.values()
    # The claim is retired once its graph is gone.
    del graph
    gc.collect()
    deadline = time.monotonic() + 5.0
    while claimed.graph_references and time.monotonic() < deadline:
        time.sleep(0.01)
    backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712, out=out)
    torch.cuda.synchronize()
    assert claimed not in backend._capture_workspaces.values()
    assert hip.hipPeekAtLastError() == 0


@pytest.mark.parametrize("pool", [16, 0])
def test_rdna3_backend_serves_long_caches_without_the_split_key_flag(
        monkeypatch, pool):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    monkeypatch.setenv("FLASHRT_RDNA35_HIP_GQA_SPLIT_KEY", "0")
    generator = torch.Generator(device="cuda").manual_seed(6013)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 1500, 1490,
                                     1490)
    expected = _gathered_gqa_reference(q, k, v, 1490, 1490)
    recorder = _WorkspaceFactoryKernels(kernels.fvk, limit=pool)
    backend = Rdna3AttentionBackend(recorder)
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    backend.gqa(q, k, v, valid_prefix=1490, prefix_capacity=1490, out=out)
    torch.cuda.synchronize()
    # 1500 K/V rows exceed the row-owned kernel: the WMMA split path serves
    # the call; without a workspace it falls back to SDPA, never to a kernel
    # that cannot cover the rows.
    assert recorder.calls == (
        ["attention_decoder_gqa_wmma_split_rdna"] if pool else [])
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


def test_rdna3_concurrent_release_deferred_calls_return_together():
    torch, kernels = _require_rdna3_wmma_decoder()
    import threading
    import time

    fvk = kernels.fvk
    busy = torch.randn(4096, 4096, device="cuda")
    for _ in range(16):
        busy = busy @ busy
        busy = busy / busy.norm()
    workspaces = [fvk.DecoderGqaWorkspaceRdna() for _ in range(4)]
    del workspaces
    results = []
    threads = [threading.Thread(
        target=lambda: results.append(
            (fvk.DecoderGqaWorkspaceRdna.release_deferred(),
             time.monotonic())))
        for _ in range(2)]
    start = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20.0)
    assert [remaining for remaining, _ in results] == [0, 0]
    assert max(done for _, done in results) - start < 5.0


@pytest.mark.parametrize("where", ["capturing_stream", "other_thread"])
def test_rdna3_backend_setup_keeps_captures_in_progress_valid(where):
    torch, kernels = _require_rdna3_wmma_decoder()
    import threading
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    generator = torch.Generator(device="cuda").manual_seed(6151)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 535, 525, 525)
    expected = _gathered_gqa_reference(q, k, v, 525, 525)
    marker = torch.zeros(4, device="cuda")
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    if where == "capturing_stream":
        # Setup inside a global-mode capture of the current stream creates no
        # workspaces; the call it serves there records the shared kernel.
        recorder = _RecordingKernels(kernels.fvk)
        with torch.cuda.graph(graph, stream=stream):
            backend = Rdna3AttentionBackend(recorder)
            marker.add_(1)
            backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=525,
                        out=out)
        assert backend._workspaces == {}
        assert recorder.calls == ["attention_decoder_gqa_splitkey_rdna"]
        increments = 1
    else:
        # Another thread holds a global-mode capture while this thread sets
        # up a backend, whose workspace allocation must not invalidate it.
        began, built = threading.Event(), threading.Event()
        errors = []

        def capture():
            try:
                with torch.cuda.graph(graph, stream=stream):
                    marker.add_(1)
                    began.set()
                    assert built.wait(30)
                    marker.add_(1)
            except BaseException as error:  # reported below
                errors.append(error)
                began.set()

        thread = threading.Thread(target=capture)
        thread.start()
        assert began.wait(30)
        try:
            backend = Rdna3AttentionBackend(kernels.fvk)
        finally:
            built.set()
            thread.join(60)
        assert not errors, errors
        assert not thread.is_alive()
        assert sum(map(len, backend._workspaces.values())) == (
            backend.workspaces_per_device)
        backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=525, out=out)
        increments = 2
    graph.replay()
    torch.cuda.synchronize()
    assert (marker == increments).all()
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


def _fragment_cancellation_inputs(torch):
    # Key 0's products 2^18, 2^-6 and -2^18 lie in three 16-dimension
    # fragments of one head quarter (dimensions 0, 16 and 32); key 1 scores
    # 0 and the other keys carry no weight. V column 5 holds +256 and -256,
    # so the output is about 0.125 if the 2^-6 survives and 0 otherwise.
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(535, 1, 256, device="cuda", dtype=torch.bfloat16)
    q[:, :, 255] = 2.0 ** 9
    k[2:, 0, 255] = -2.0 ** 9
    for dim, (query, key) in ((0, (2.0 ** 9, 2.0 ** 9)),
                              (16, (2.0 ** -3, 2.0 ** -3)),
                              (32, (2.0 ** 9, -2.0 ** 9))):
        q[:, :, dim] = query
        k[0, 0, dim] = key
    v = torch.zeros_like(k)
    v[0, 0, 5], v[1, 0, 5] = 256, -256
    return q, k, v


def _key_cancellation_inputs(torch):
    # Keys 0, 4 and 32 share the largest logit and hold 2^22, 3/16 and
    # -2^22 in V column 7 (keys 0 and 4 in one 16-key tile, key 32 in a
    # later one); the other keys score -62.5. The output is 0.0625 if the
    # 3/16 survives the cancellation.
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(535, 1, 256, device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = 1
    k[:, 0, 0] = -1000
    k[[0, 4, 32], 0, 0] = 0
    v = torch.zeros_like(k)
    v[0, 0, 7], v[4, 0, 7], v[32, 0, 7] = 2.0 ** 22, 3.0 / 16, -2.0 ** 22
    return q, k, v


def _wide_underflow_inputs(torch):
    # 128 query rows over 2048 keys: key 0 scores 0, keys 1-43 score -95 and
    # hold the largest finite BF16 value in V column 3, the others score
    # -125. Each weight e^-95 lies far below FP32's normal range, yet the 43
    # keys contribute about 0.0805 to that column. (The shared kernel's
    # per-wave sums overflow on this input: a wave without key 0 weighs
    # those keys 1.)
    q = torch.zeros(16, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(2048, 1, 256, device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = 1
    k[:, 0, 0] = -2000
    k[0, 0, 0] = 0
    k[1:44, 0, 0] = -1520
    v = torch.zeros_like(k)
    v[1:44, 0, 3] = torch.finfo(torch.bfloat16).max
    return q, k, v


@pytest.mark.parametrize("inputs,column,magnitude", [
    ("fragment_cancellation", 5, 0.12),
    ("key_cancellation", 7, 0.06),
    ("quarter_cancellation", 5, 0.04),
    ("wide_values", 5, 0.04),
    ("wide_underflow", 3, 0.08),
])
def test_rdna3_wmma_decoder_computes_rows_outside_the_envelope_as_shared(
        inputs, column, magnitude):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    make = {"fragment_cancellation": _fragment_cancellation_inputs,
            "key_cancellation": _key_cancellation_inputs,
            "quarter_cancellation": _quarter_cancellation_inputs,
            "wide_values": _wide_value_inputs,
            "wide_underflow": _wide_underflow_inputs}[inputs]
    q, k, v = make(torch)
    rows, keys = q.shape[0], k.shape[0]
    exact = _float64_gqa_reference(q, k, v)
    assert abs(float(exact[0, column])) > magnitude
    legacy = _legacy_decoder(kernels.fvk, q, k, v)
    results = []
    for split in _wmma_variants(kernels.fvk):
        for alias in (True, False):
            work = q.clone()
            out = work.view(rows, -1) if alias else torch.empty_like(legacy)
            _launch_wmma_decoder(kernels.fvk, out, work, k, v, keys, keys,
                                 split=split)
            torch.cuda.synchronize()
            results.append(out.clone())
    recorder = _RecordingKernels(kernels.fvk)
    work = q.clone()
    Rdna3AttentionBackend(recorder).gqa(
        work, k, v, valid_prefix=keys - rows, prefix_capacity=keys + 100,
        out=work.view(rows, -1))
    torch.cuda.synchronize()
    assert recorder.calls == ["attention_decoder_gqa_wmma_split_rdna"]
    results.append(work.view(rows, -1).clone())
    finite = torch.isfinite(legacy)
    # Only the shared kernel's own overflow differs, in wide_underflow.
    assert bool(finite.all()) == (inputs != "wide_underflow")
    for result in results:
        assert torch.equal(result[finite], legacy[finite])
        assert bool(torch.isfinite(result).all())
        torch.testing.assert_close(result.double(), exact, atol=3e-2,
                                   rtol=3e-2)


class _DeviceFloats:
    """FP32 device memory at a raw address, for torch.as_tensor."""

    def __init__(self, address, count):
        self.__cuda_array_interface__ = {
            "shape": (count,), "typestr": "<f4", "data": (address, False),
            "version": 3, "strides": None}


def _envelope_ranges(torch, workspace):
    # R, then V, of every key-chunk state (row tile major) occupy the
    # final 96 floats and determine the merge kernel's envelope decision.
    return torch.as_tensor(
        _DeviceFloats(workspace.address + workspace.bytes - 96 * 4,
                      96),
        device="cuda").view(2, 48)


def _row_tiles_inside(recorded):
    """The merge kernel's decision per row tile from [R/V, tile, chunk]."""
    score, value = recorded[0].amax(1), recorded[1].amax(1)
    return ((score < 2.0 ** 40) & (value < 2.0 ** 14)
            & (score * value < 2.0 ** 16))


def test_rdna3_split_envelope_marks_only_row_tiles_outside_it():
    torch, kernels = _require_rdna3_wmma_decoder()

    fvk = kernels.fvk
    workspace = fvk.DecoderGqaWorkspaceRdna()
    ranges = _envelope_ranges(torch, workspace)
    generator = torch.Generator(device="cuda").manual_seed(6271)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 535, 535, 535)

    def run(q, v):
        ranges.fill_(-1)
        out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
        _launch_wmma_decoder(fvk, out, q.clone(), k, v, 535, 535, split=True,
                             workspace=workspace)
        torch.cuda.synchronize()
        # 80 rows: 5 row tiles of 9 key chunks (34 key tiles, 4 per chunk).
        recorded = ranges[:, :45].reshape(2, 5, 9).cpu()
        assert (recorded >= 0).all()  # every chunk state recorded R and V
        return recorded, out

    recorded, out = run(q, v)
    assert _row_tiles_inside(recorded).all()
    torch.testing.assert_close(
        out.float(), _gathered_gqa_reference(q, k, v, 535, 535), atol=3e-2,
        rtol=3e-2)

    # A large Q value in row 20 moves only its row tile (rows 16-31).
    large_q = q.clone()
    large_q.view(80, 256)[20, 3] = 2.0 ** 16
    recorded, out = run(large_q, v)
    assert _row_tiles_inside(recorded).tolist() == [
        True, False, True, True, True]
    legacy = _legacy_decoder(fvk, large_q, k, v).view(80, 256)
    assert torch.equal(out.view(80, 256)[16:32], legacy[16:32])

    # |V| = 2^15 in key 7: the first chunk of every row tile records it, so
    # every row tile leaves the envelope and every row equals the shared
    # kernel's.
    large_v = v.clone()
    large_v[7, 0, 9] = 2.0 ** 15
    recorded, out = run(q, large_v)
    assert (recorded[1, :, 0] == 2.0 ** 15).all()
    assert (recorded[1, :, 1:] < 2.0 ** 14).all()
    assert not _row_tiles_inside(recorded).any()
    assert torch.equal(out, _legacy_decoder(fvk, q, k, large_v))


def test_rdna3_wmma_decoder_stays_accurate_inside_the_envelope():
    torch, kernels = _require_rdna3_wmma_decoder()

    # Cancellations built against WMMA accumulation, with R * V just inside
    # the envelope: in every 16-dimension fragment of key 0, large products
    # of both signs cancel exactly ("mixed": equal magnitudes; "pairs":
    # random mantissas), or a fragment of positive products is cancelled by
    # the next ("build_up", a large partial sum). A small product at
    # dimension 255 sets key 0's score against key 1's 0; V column 5 holds
    # +V and -V for the two keys.
    fvk = kernels.fvk
    workspace = fvk.DecoderGqaWorkspaceRdna()
    ranges = _envelope_ranges(torch, workspace)
    generator = torch.Generator().manual_seed(6317)
    for trial in range(36):
        pattern = ("mixed", "pairs", "build_up")[trial % 3]
        exponent = 2 + trial % 12
        query = torch.zeros(256)
        key = torch.zeros(256)
        low, high = 2.0 ** (exponent // 2), 2.0 ** (exponent - exponent // 2)
        if pattern == "pairs":
            for dim in range(0, 254, 2):
                a, b = (1 + torch.rand(2, generator=generator)).bfloat16()
                query[dim] = query[dim + 1] = float(a) * low
                key[dim] = float(b) * high / 4
                key[dim + 1] = -float(b) * high / 4
        else:
            for fragment in range(16):
                dims = torch.arange(16 * fragment,
                                    16 * fragment + (14 if fragment >= 14
                                                     else 16))
                if pattern == "mixed":
                    signs = torch.ones(len(dims))
                    signs[torch.randperm(len(dims), generator=generator)[
                        :len(dims) // 2]] = -1
                else:
                    signs = torch.full((len(dims),),
                                       1.0 if fragment % 2 == 0 else -1.0)
                query[dims] = low
                key[dims] = signs * high
        query[255] = 2.0 ** -6
        key[255] = 2.0 ** (exponent - 12)
        products = query.double() * key.double()
        assert float(products[:255].sum()) == 0.0
        # R as the kernel bounds it: max |q| x max |k| and the largest
        # partial sum along each quarter's four fragments.
        quarters = products.view(4, 4, 16).sum(-1).cumsum(-1).abs().max()
        bound = (query.abs().view(4, 64).amax(1)
                 * key.abs().view(4, 64).amax(1)).max()
        score_range = max(float(quarters), float(bound))
        value = float(torch.tensor(0.95 * 2.0 ** 16 / score_range)
                      .bfloat16().float())
        q = query.view(1, 1, 256).repeat(10, 8, 1).bfloat16().cuda()
        k = torch.stack((key, torch.zeros(256))).view(2, 1, 256)
        k = k.bfloat16().cuda()
        v = torch.zeros(2, 1, 256, device="cuda", dtype=torch.bfloat16)
        v[0, 0, 5], v[1, 0, 5] = value, -value
        exact = _float64_gqa_reference(q, k, v)
        for split in _wmma_variants(kernels.fvk):
            ranges.fill_(-1)
            out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
            _launch_wmma_decoder(fvk, out, q.clone(), k, v, 2, 2, split=split,
                                 workspace=workspace)
            torch.cuda.synchronize()
            if split:
                # One key chunk for each of the five row tiles.
                recorded = ranges[:, :5].reshape(2, 5, 1).cpu()
                assert _row_tiles_inside(recorded).all(), (pattern, exponent)
            torch.testing.assert_close(out.double(), exact, atol=3e-2,
                                       rtol=3e-2)


def test_rdna3_backend_without_workspace_provisioning_uses_the_shared_kernel():
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    class Kernels(_RecordingKernels):
        # Exports the split kernels but no workspace provisioning, like a
        # mismatched extension build.
        DecoderGqaWorkspaceRdna = staticmethod(lambda: None)

    recorder = Kernels(kernels.fvk)
    backend = Rdna3AttentionBackend(recorder)
    assert backend._workspaces == {}
    generator = torch.Generator(device="cuda").manual_seed(6421)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712, out=out)
    torch.cuda.synchronize()
    assert recorder.calls == ["attention_decoder_gqa_splitkey_rdna"]
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


def test_rdna3_split_envelope_spans_all_key_chunks():
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    # Keys 0 and 100 (key chunks 0 and 1 of an 80-row call) both score 0;
    # the others score -128. Key 0's products +2^26 and -2^26 cancel exactly
    # and its chunk holds V = 0 only, so that chunk alone passes R * V; key
    # 100 holds V = 2 in column 5, so the output there is 1. A WMMA residue
    # on key 0's score would move it through the shared softmax denominator.
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(535, 1, 256, device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = q[:, :, 1] = 2.0 ** 13
    k[0, 0, 0], k[0, 0, 1] = 2.0 ** 13, -2.0 ** 13
    q[:, :, 255] = 16
    k[:, 0, 255] = -128
    k[[0, 100], 0, 255] = 0
    v = torch.zeros_like(k)
    v[100, 0, 5] = 2
    exact = _float64_gqa_reference(q, k, v)
    assert abs(float(exact[0, 5]) - 1.0) < 1e-6
    legacy = _legacy_decoder(kernels.fvk, q, k, v)
    results = []
    for split in _wmma_variants(kernels.fvk):
        out = torch.empty_like(legacy)
        _launch_wmma_decoder(kernels.fvk, out, q.clone(), k, v, 535, 535,
                             split=split)
        torch.cuda.synchronize()
        results.append(out)
    recorder = _RecordingKernels(kernels.fvk)
    work = q.clone()
    Rdna3AttentionBackend(recorder).gqa(
        work, k, v, valid_prefix=525, prefix_capacity=712,
        out=work.view(10, 2048))
    torch.cuda.synchronize()
    assert recorder.calls == ["attention_decoder_gqa_wmma_split_rdna"]
    results.append(work.view(10, 2048))
    for result in results:
        assert torch.equal(result, legacy)
        torch.testing.assert_close(result.double(), exact, atol=3e-2,
                                   rtol=3e-2)


def test_rdna3_split_reclaims_completed_eager_workspaces():
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    split = "attention_decoder_gqa_wmma_split_rdna"
    generator = torch.Generator(device="cuda").manual_seed(6529)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    recorder = _WorkspaceFactoryKernels(kernels.fvk, limit=3)
    backend = Rdna3AttentionBackend(recorder)
    assert sum(map(len, backend._workspaces.values())) == 3
    eager = backend._eager_workspaces
    gate = _StreamGate(torch)
    first, done, held, warmup, further = (
        torch.cuda.Stream() for _ in range(5))
    # The inputs were written on the current stream.
    for stream in (first, done, held, warmup, further):
        stream.wait_stream(torch.cuda.current_stream())
    outputs = []

    def call(stream):
        out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
        recorder.calls.clear()
        with torch.cuda.stream(stream):
            backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712,
                        out=out)
        outputs.append(out)
        return list(recorder.calls)

    # Two eager claims finish...
    assert call(first) == [split]
    assert call(done) == [split]
    first.synchronize()
    done.synchronize()
    first_slot = eager[(0, first.cuda_stream)]
    done_slot = eager[(0, done.cuda_stream)]
    assert first_slot.idle and done_slot.idle
    try:
        # ...and the third stays behind a closed gate: its launches cannot
        # run.
        gate.hold(held)
        assert call(held) == [split]
        held_slot = eager[(0, held.cuda_stream)]
        assert len({id(first_slot), id(done_slot), id(held_slot)}) == 3
        assert not held_slot.idle
        # With the pool exhausted, the warmup stream of a graph recapture
        # reclaims the oldest finished claim; no eager claim is permanent.
        assert call(warmup) == [split]
        assert eager[(0, warmup.cuda_stream)] is first_slot
        assert (0, first.cuda_stream) not in eager
        # The next stream takes the other finished claim; the pending claim
        # is never handed over.
        assert call(further) == [split]
        assert eager[(0, further.cuda_stream)] is done_slot
        assert eager[(0, held.cuda_stream)] is held_slot
        assert not held_slot.idle
    finally:
        gate.release()
        torch.cuda.synchronize()
        gate.close()
    # The capture that follows a finished warmup reclaims a workspace, so
    # warmup and capture run the same kernels.
    graph = torch.cuda.CUDAGraph()
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    recorder.calls.clear()
    with torch.cuda.graph(graph):
        backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712, out=out)
    assert recorder.calls == [split]
    assert held_slot in backend._capture_workspaces.values()
    graph.replay()
    torch.cuda.synchronize()
    for result in (*outputs, out):
        torch.testing.assert_close(result.float(), expected, atol=3e-2,
                                   rtol=3e-2)


def test_rdna3_eager_claim_skips_a_busy_recycled_slot():
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    recorder = _WorkspaceFactoryKernels(kernels.fvk, limit=2)
    backend = Rdna3AttentionBackend(recorder)
    busy, free = backend._workspaces[0]
    old, new = torch.cuda.Stream(), torch.cuda.Stream()
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(535, 1, 256, device="cuda", dtype=q.dtype)
    v = torch.ones_like(k)
    outs = [torch.empty(10, 2048, device="cuda", dtype=q.dtype) for _ in range(2)]
    torch.cuda.synchronize()
    gate = _StreamGate(torch)
    try:
        gate.hold(old)
        # Reproduce the native state of scratch recycled while its former
        # owner's work is queued. Neither slot has a Python claim.
        assert kernels.fvk.attention_decoder_gqa_wmma_split_rdna(
            outs[0].data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(), busy,
            10, 535, 8, 256, 525, 525, 0.0625, old.cuda_stream)
        assert not busy.idle and free.idle
        with torch.cuda.stream(new):
            for _ in range(2):
                backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712, out=outs[1])
        assert recorder.calls == ["attention_decoder_gqa_wmma_split_rdna"] * 2
        assert backend._eager_workspaces[(q.get_device(), new.cuda_stream)] is free
    finally:
        gate.release()
        torch.cuda.synchronize()
        gate.close()
    for out in outs:
        assert torch.equal(out, torch.ones_like(out))


def test_rdna3_workspace_first_use_and_handoff_while_default_stream_is_busy():
    torch, kernels = _require_rdna3_wmma_decoder()
    workspaces = kernels.fvk.DecoderGqaWorkspaceRdna
    assert workspaces.release_deferred() == 0
    old, new = torch.cuda.Stream(), torch.cuda.Stream()
    default = torch.cuda.default_stream()
    q = torch.zeros(10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(535, 1, 256, device="cuda", dtype=q.dtype)
    v = torch.ones_like(k)
    outs = [torch.empty(10, 2048, device="cuda", dtype=q.dtype) for _ in range(4)]

    def launch(workspace, stream, out):
        return kernels.fvk.attention_decoder_gqa_wmma_split_rdna(
            out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(), workspace,
            10, 535, 8, 256, 525, 525, 0.0625, stream.cuda_stream, -1)

    warmed, busy = workspaces(), workspaces()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with torch.cuda.stream(default):
        torch.cuda._sleep(100)  # initialize before measuring clock ticks
        begin.record()
        torch.cuda._sleep(1_000_000)
        end.record()
    end.synchronize()
    cycles = int(1_000_000 * 200 / max(begin.elapsed_time(end), 0.1))
    assert launch(warmed, old, outs[0])
    old.synchronize()
    # A finite delay keeps the assertion independent of another Python thread
    # releasing the GIL. Both handoffs must return before the delay finishes.
    with torch.cuda.stream(default):
        torch.cuda._sleep(cycles)
        end.record()
    fresh = workspaces()
    assert launch(fresh, new, outs[1])
    assert launch(warmed, new, outs[2])
    # A default-stream owner is also protected from premature handoff.
    assert launch(busy, default, outs[3])
    assert not launch(busy, new, outs[3])
    assert not end.query()
    torch.cuda.synchronize()
    assert busy.idle
    for out in outs:
        assert torch.equal(out, torch.ones_like(out))


def test_rdna3_workspace_checks_the_owning_device_of_an_explicit_stream():
    torch, kernels = _require_rdna3_wmma_decoder()
    if torch.cuda.device_count() < 2:
        pytest.skip("needs a second HIP device")
    fvk = kernels.fvk
    with torch.cuda.device(0):
        workspace = fvk.DecoderGqaWorkspaceRdna()
        local = torch.cuda.Stream()
    with torch.cuda.device(1):
        foreign = torch.cuda.Stream()

    # Zero query rows guarantee no attention kernel launch even if a build
    # lacks the device guard. The matching device reaches shape validation.
    def try_split(stream):
        fvk.attention_decoder_gqa_wmma_split_rdna(
            0, 0, 0, 0, workspace, 0, 535, 8, 256, 525, 525, 0.0625, stream)

    for current in (0, 1):
        with torch.cuda.device(current):
            with pytest.raises(RuntimeError, match="unsupported shape"):
                try_split(local.cuda_stream)
            with pytest.raises(ValueError, match="another device"):
                try_split(foreign.cuda_stream)
            with pytest.raises(ValueError, match="another device"):
                workspace.retain_for_capture(foreign.cuda_stream)
    with torch.cuda.device(1), pytest.raises(ValueError, match="another device"):
        try_split(0)
    assert workspace.graph_references == 0


def test_rdna3_split_capture_takes_the_finished_warmup_workspace():
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    split = "attention_decoder_gqa_wmma_split_rdna"
    generator = torch.Generator(device="cuda").manual_seed(6547)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    recorder = _WorkspaceFactoryKernels(kernels.fvk, limit=2)
    backend = Rdna3AttentionBackend(recorder)
    assert sum(map(len, backend._workspaces.values())) == 2
    outs = [torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)]

    def capture(out):
        graph = torch.cuda.CUDAGraph()
        recorder.calls.clear()
        with torch.cuda.graph(graph):
            backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712,
                        out=out)
        return graph, list(recorder.calls)

    # A cold capture holds one of the two workspaces while its graph lives.
    cold, calls = capture(outs[0])
    assert calls == [split]
    cold_slot = next(iter(backend._capture_workspaces.values()))
    # The warmup of the next capture claims the other one eagerly...
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    recorder.calls.clear()
    with torch.cuda.stream(warmup):
        backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712,
                    out=outs[1])
    assert recorder.calls == [split]
    warm_slot = backend._eager_workspaces[(0, warmup.cuda_stream)]
    assert warm_slot is not cold_slot
    # ...and once it has finished, the capture records the same kernels
    # with that workspace instead of falling back to the shared kernel.
    warmup.synchronize()
    graph, calls = capture(outs[2])
    assert calls == [split]
    assert cold_slot.graph_references == 1
    assert warm_slot.graph_references == 1
    cold.replay()
    graph.replay()
    torch.cuda.synchronize()
    for out in outs:
        torch.testing.assert_close(out.float(), expected, atol=3e-2,
                                   rtol=3e-2)


def test_rdna3_split_binding_refuses_a_busy_workspace_on_another_stream():
    torch, kernels = _require_rdna3_wmma_decoder()

    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(6553)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    workspace = fvk.DecoderGqaWorkspaceRdna()
    first, second, capture_stream = (torch.cuda.Stream() for _ in range(3))
    for stream in (first, second, capture_stream):
        stream.wait_stream(torch.cuda.current_stream())
    outs = [torch.zeros(10, 2048, device="cuda", dtype=torch.bfloat16)
            for _ in range(5)]
    graph = torch.cuda.CUDAGraph()
    marker = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()

    def launch(out, stream, expected_capture=-1):
        return fvk.attention_decoder_gqa_wmma_split_rdna(
            out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
            workspace, 10, 722, 8, 256, 525, 712, 0.0625, stream.cuda_stream,
            expected_capture)

    gate = _StreamGate(torch)
    seen = {}
    try:
        gate.hold(first)
        # The first stream's pair is queued behind the gate...
        assert launch(outs[0], first) is True
        # ...so its own stream may queue more (stream order covers it)...
        assert launch(outs[1], first) is True
        # ...but neither another eager stream nor a capture may take the
        # workspace while those pairs may still use it.
        assert launch(outs[2], second) is False
        assert not workspace.idle
        # torch.cuda.graph would synchronize the device, which waits for the
        # gate: begin the capture directly.
        with torch.cuda.stream(capture_stream):
            graph.capture_begin()
            try:
                seen["capture"] = launch(
                    outs[3], capture_stream,
                    fvk.stream_capture_id_rdna(capture_stream.cuda_stream))
                marker.add_(1)  # keeps the refused capture from being empty
            finally:
                graph.capture_end()
        assert seen["capture"] is False
        assert workspace.graph_references == 0
    finally:
        gate.release()
        torch.cuda.synchronize()
        gate.close()
    # Once they have finished, the workspace changes hands.
    assert workspace.idle
    assert launch(outs[4], second) is True
    torch.cuda.synchronize()
    assert not outs[2].any() and not outs[3].any()
    for out in (outs[0], outs[1], outs[4]):
        torch.testing.assert_close(out.float(), expected, atol=3e-2,
                                   rtol=3e-2)


@pytest.mark.parametrize("fast", ["1", "0"])
def test_rdna3_backend_runs_decoder_calls_on_the_tensor_device(monkeypatch,
                                                               fast):
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    monkeypatch.setenv("FLASHRT_RDNA3_HIP_GQA_FAST", fast)
    generator = torch.Generator(device="cuda").manual_seed(6563)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    guard = {"entered": [], "inside": False}
    calls = []

    class Kernels:
        def __getattr__(self, name):
            attribute = getattr(kernels.fvk, name)
            if not name.startswith(("attention_", "stream_capture_id_")):
                return attribute

            def record(*args):
                calls.append((name, guard["inside"]))
                return attribute(*args)

            return record

    backend = Rdna3AttentionBackend(Kernels())
    real_device = torch.cuda.device

    class Device:
        def __init__(self, index):
            self.index = index
            self.inner = real_device(index)

        def __enter__(self):
            guard["entered"].append(self.index)
            guard["inside"] = True
            return self.inner.__enter__()

        def __exit__(self, *exc):
            guard["inside"] = False
            return self.inner.__exit__(*exc)

    # Another device is current (simulated): HIP would resolve the default
    # stream handle and launch there.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", Device)
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712, out=out)
    monkeypatch.undo()
    torch.cuda.synchronize()
    assert guard["entered"] == [0]
    assert calls and all(inside for _, inside in calls)
    assert calls[-1][0] == ("attention_decoder_gqa_wmma_split_rdna"
                            if fast == "1"
                            else "attention_decoder_gqa_splitkey_rdna")
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


def test_rdna3_split_workspace_churn_does_not_wait_for_a_parked_stream():
    torch, kernels = _require_rdna3_wmma_decoder()
    import gc
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    gc.collect()
    assert fvk.DecoderGqaWorkspaceRdna.release_deferred() == 0
    parked = torch.cuda.Stream()
    gate = _StreamGate(torch)
    torch.cuda.synchronize()
    free_before = torch.cuda.mem_get_info()[0]
    try:
        # An unrelated stream waits on the device until the host releases
        # it, so any device-wide wait would wait for the gate.
        gate.hold(parked)
        for _ in range(6):
            backend = Rdna3AttentionBackend(fvk)
            pool = len(backend._workspaces[0])
            workspace_bytes = backend._workspaces[0][0].bytes
            del backend
            gc.collect()
        # Each backend recycled the memory its predecessor retired: device
        # memory holds one pool and the block whose free waits for the gate,
        # not one pool per backend.
        held = free_before - torch.cuda.mem_get_info()[0]
        assert held < 2 * pool * workspace_bytes
        assert fvk.DecoderGqaWorkspaceRdna.pending_frees() <= pool + 1
    finally:
        gate.release()
        torch.cuda.synchronize()
        gate.close()
    assert fvk.DecoderGqaWorkspaceRdna.release_deferred() == 0
    torch.cuda.synchronize()
    assert torch.cuda.mem_get_info()[0] - free_before > -pool * workspace_bytes


def test_rdna3_wmma_decoder_rejects_an_invalidated_capture():
    torch, kernels = _require_rdna3_wmma_decoder()
    import ctypes
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    hip = _hip_runtime()
    generator = torch.Generator(device="cuda").manual_seed(6577)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 535, 525, 525)
    recorder = _RecordingKernels(fvk)
    backend = Rdna3AttentionBackend(recorder)
    workspace = fvk.DecoderGqaWorkspaceRdna()
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    shape = (10, 535, 8, 256, 525, 525, 0.0625, stream.cuda_stream)
    pointers = (out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr())
    torch.cuda.synchronize()
    # Observations are recorded inside the capture and checked after it: the
    # capture end raises for the invalidated capture, which would otherwise
    # replace a failed assertion.
    seen = {}
    with pytest.raises(RuntimeError):
        with torch.cuda.graph(graph, stream=stream):
            # Querying a capturing stream invalidates its capture.
            hip.hipStreamQuery(ctypes.c_void_p(stream.cuda_stream))
            hip.hipGetLastError()
            seen["capture"] = fvk.stream_capture_id_rdna(stream.cuda_stream)
            # The split binding launches nothing on an unavailable state.
            seen["split"] = fvk.attention_decoder_gqa_wmma_split_rdna(
                *pointers, workspace, *shape)
            seen["split_pending"] = hip.hipPeekAtLastError()
            # The backend claims no workspace there and uses the shared
            # kernel, whose rejected launch the capture end reports.
            backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=525,
                        out=out)
            seen["calls"] = list(recorder.calls)
            seen["claims"] = (len(backend._eager_workspaces),
                              len(backend._capture_workspaces))
    hip.hipGetLastError()
    torch.cuda.synchronize()
    assert seen == {
        "capture": -3, "split": False, "split_pending": 0,
        "calls": ["attention_decoder_gqa_splitkey_rdna"], "claims": (0, 0)}


def test_rdna3_split_claims_nothing_where_the_capture_state_is_unknown():
    torch, kernels = _require_rdna3_wmma_decoder()
    import ctypes
    from unittest.mock import Mock
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    fvk = kernels.fvk
    hip = _hip_runtime()
    generator = torch.Generator(device="cuda").manual_seed(6619)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 535, 525, 525)
    recorder = _RecordingKernels(fvk)
    recorder.stream_capture_id_rdna = Mock(wraps=fvk.stream_capture_id_rdna)
    backend = Rdna3AttentionBackend(recorder)
    assert backend._workspaces[q.get_device()]
    workspace = fvk.DecoderGqaWorkspaceRdna()
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    blocking = ctypes.c_void_p()
    assert hip.hipStreamCreate(ctypes.byref(blocking)) == 0
    try:
        # A global-mode capture on a blocking stream makes HIP refuse to
        # report the legacy default stream's capture state.
        assert hip.hipStreamBeginCapture(blocking, ctypes.c_int(0)) == 0
        try:
            assert fvk.stream_capture_id_rdna(0) == -3
            # Neither a claim nor a launch happens on such a stream, and no
            # HIP error is left pending.
            with backend._lock:
                assert backend._workspace(q.get_device(), 0) is None
            recorder.stream_capture_id_rdna.assert_called_once_with(0)
            assert not backend._eager_workspaces
            assert fvk.attention_decoder_gqa_wmma_split_rdna(
                out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
                workspace, 10, 535, 8, 256, 525, 525, 0.0625, 0) is False
            assert hip.hipPeekAtLastError() == 0
        finally:
            graph = ctypes.c_void_p()
            # The queries left the capture intact.
            assert hip.hipStreamEndCapture(blocking, ctypes.byref(graph)) == 0
            if graph.value:
                assert hip.hipGraphDestroy(graph) == 0
    finally:
        hip.hipStreamDestroy(blocking)
    torch.cuda.synchronize()


def test_rdna3_split_warmup_and_capture_share_a_one_workspace_pool():
    torch, kernels = _require_rdna3_wmma_decoder()
    from flash_rt.amd.hardware.rdna3 import Rdna3AttentionBackend

    split = "attention_decoder_gqa_wmma_split_rdna"
    generator = torch.Generator(device="cuda").manual_seed(6661)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 722, 525, 712)
    expected = _gathered_gqa_reference(q, k, v, 525, 712)
    recorder = _WorkspaceFactoryKernels(kernels.fvk, limit=1)
    backend = Rdna3AttentionBackend(recorder)
    assert sum(map(len, backend._workspaces.values())) == 1
    # As in Pi0.5's record_graph: warm up on a fresh stream, synchronize,
    # then capture.
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    warm_out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    with torch.cuda.stream(warmup):
        backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712,
                    out=warm_out)
    torch.cuda.current_stream().wait_stream(warmup)
    torch.cuda.synchronize()
    assert recorder.calls == [split]
    graph = torch.cuda.CUDAGraph()
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    recorder.calls.clear()
    with torch.cuda.graph(graph):
        backend.gqa(q, k, v, valid_prefix=525, prefix_capacity=712, out=out)
    # The finished warmup's claim is released, so the capture records the
    # same kernels as the warmup ran.
    assert recorder.calls == [split]
    graph.replay()
    torch.cuda.synchronize()
    for result in (warm_out, out):
        torch.testing.assert_close(result.float(), expected, atol=3e-2,
                                   rtol=3e-2)


@pytest.mark.parametrize("scale", [0.125, 2.0 ** 24])
def test_rdna3_wmma_decoder_rejects_other_score_scales(scale):
    torch, kernels = _require_rdna3_wmma_decoder()

    # The magnitude envelope bounds score errors for the Pi0.5 scale 1/16.
    fvk = kernels.fvk
    generator = torch.Generator(device="cuda").manual_seed(6689)
    q, k, v = _masked_decoder_inputs(torch, generator, 10, 8, 535, 525, 525)
    out = torch.empty(10, 2048, device="cuda", dtype=torch.bfloat16)
    pointers = (out.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr())
    stream = int(torch.cuda.current_stream().cuda_stream)
    with pytest.raises(RuntimeError, match="score scale must be 1/16"):
        fvk.attention_decoder_gqa_wmma_split_rdna(
            *pointers, fvk.DecoderGqaWorkspaceRdna(), 10, 535, 8, 256, 525,
            525, scale, stream)
    if hasattr(fvk, "attention_decoder_gqa_wmma_rdna"):
        with pytest.raises(RuntimeError, match="score scale must be 1/16"):
            fvk.attention_decoder_gqa_wmma_rdna(*pointers, 10, 535, 8, 256, 525,
                                                525, scale, stream)
