from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline


def test_int8_geglu_projects_up_then_applies_gelu_on_the_same_stream():
    calls = Mock()
    pipe = SimpleNamespace(
        hardware="rtx_sm87",
        _int8_gemm_fused=calls.gemm,
        fvk=SimpleNamespace(gate_geglu=calls.geglu),
    )

    Pi05Pipeline._int8_geglu_gemm(
        pipe, 11, "encoder_ffn_up_w_0", 12, 13, 14, 10, 32, 64, 15, 16,
    )

    assert calls.mock_calls == [
        call.gemm(11, "encoder_ffn_up_w_0", 13, 10, 32, 64, 15, 16),
        call.geglu(12, 13, 14, 320, stream=16),
    ]


@pytest.mark.parametrize("hardware,weight_name,use_fused", [
    ("rtx_sm87", "encoder_ffn_up_w_0", True),
    ("rtx_sm87", "decoder_ffn_up_w_0", False),
    ("rtx_sm89", "encoder_ffn_up_w_0", False),
])
def test_int8_geglu_fusion_only_routes_orin_encoder(hardware, weight_name, use_fused):
    calls = Mock()
    calls.fused.return_value = 0
    calls.weight.return_value = (17, 18)
    pipe = SimpleNamespace(
        hardware=hardware,
        _weight_int8=calls.weight,
        _int8_gemm_fused=calls.gemm,
        fvk=SimpleNamespace(
            cutlass_int8_geglu_bf16out=calls.fused, gate_geglu=calls.geglu),
    )

    Pi05Pipeline._int8_geglu_gemm(
        pipe, 11, weight_name, 12, 13, 14, 10, 32, 64, 15, 16,
    )

    if use_fused:
        assert calls.mock_calls == [
            call.weight(weight_name),
            call.fused(11, 17, 15, 18, 12, 14, 10, 32, 64, stream=16),
        ]
    else:
        assert calls.mock_calls == [
            call.gemm(11, weight_name, 13, 10, 32, 64, 15, 16),
            call.geglu(12, 13, 14, 320, stream=16),
        ]
