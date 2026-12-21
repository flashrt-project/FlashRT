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



def test_frontend_picks_one_frame_per_camera_key():
    """The frontend takes obs["images"] or the three camera keys (the program checks the frames: CameraPrep.check)."""
    import numpy as np
    from flash_rt.frontends.torch.ora_thor import CAMERA_KEYS, OraTorchFrontendThor
    frames = [np.zeros((450, 600, 3), np.uint8) + k for k in range(3)]
    keyed = dict(zip(CAMERA_KEYS, frames))
    for obs in ({"images": frames}, keyed, {**keyed, "images": frames}):
        assert [int(a[0, 0, 0]) for a in OraTorchFrontendThor._frames(obs)] == [0, 1, 2]
    with pytest.raises(ValueError, match="wrist_image_right missing"):
        OraTorchFrontendThor._frames({k: keyed[k] for k in CAMERA_KEYS[:2]})
