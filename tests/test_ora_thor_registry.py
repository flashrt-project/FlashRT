"""Ora on Thor is registered one-to-one and load_model routes it (CPU only)."""
import pytest

from flash_rt.hardware import _PIPELINE_MAP


def test_pipeline_map_one_to_one():
    key = ("ora", "torch", "thor")
    assert _PIPELINE_MAP[key] == ("flash_rt.frontends.torch.ora_thor", "OraTorchFrontendThor")
    assert [k for k, v in _PIPELINE_MAP.items() if v == _PIPELINE_MAP[key]] == [key]


def test_load_model_refuses_other_targets():
    import flash_rt
    with pytest.raises(ValueError, match="hardware='thor'"):
        flash_rt.load_model("/nonexistent", config="ora", framework="torch", hardware="rtx_sm120")
    with pytest.raises(ValueError, match="precision flags"):
        flash_rt.load_model("/nonexistent", config="ora", framework="torch", hardware="thor", use_fp4=True)


def test_frontend_takes_three_cameras():
    from flash_rt.frontends.torch.ora_thor import OraTorchFrontendThor
    with pytest.raises(ValueError, match="num_views=3"):
        OraTorchFrontendThor("/nonexistent", num_views=2)
