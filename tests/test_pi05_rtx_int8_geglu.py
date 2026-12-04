from types import SimpleNamespace
from unittest.mock import Mock, call

from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline


def test_int8_geglu_projects_up_then_applies_gelu_on_the_same_stream():
    calls = Mock()
    pipe = SimpleNamespace(
        _int8_gemm_fused=calls.gemm,
        fvk=SimpleNamespace(gate_geglu=calls.geglu),
    )

    Pi05Pipeline._int8_geglu_gemm(
        pipe, 11, "ffn_up", 12, 13, 14, 10, 32, 64, 15, 16,
    )

    assert calls.mock_calls == [
        call.gemm(11, "ffn_up", 13, 10, 32, 64, 15, 16),
        call.geglu(12, 13, 14, 320, stream=16),
    ]
