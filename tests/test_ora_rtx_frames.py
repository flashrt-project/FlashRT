"""The frames of an observation against the program's cameras (CPU only): OraRtx.observe checks them with
CameraPrep.check before anything is written, on every card's program (OraRtx, OraRtxSm80, OraRtxSm90, OraThor)."""
import numpy as np
import pytest
import torch

from flash_rt.models.ora.image_rtx import CameraPrep

SHAPES = ((450, 600), (360, 640), (360, 640))


def _frames():
    return [np.full((h, w, 3), 7, np.uint8) for h, w in SHAPES]


def test_frames_of_the_cameras_pass():
    prep = CameraPrep(SHAPES, device="cpu")
    frames = _frames()
    out = prep.check(frames)
    assert all(a is f for a, f in zip(out, frames))                 # arrays are not copied
    t = torch.zeros(360, 640, 3, dtype=torch.uint8)
    assert prep.check(frames[:2] + [t])[2] is t
    flipped = [f[:, ::-1] for f in frames]                         # views, as numpy assigns them
    assert all(a is f for a, f in zip(prep.check(tuple(flipped)), flipped))


@pytest.mark.parametrize("n", [0, 2, 4])
def test_a_frame_per_camera(n):
    frames = (_frames() * 2)[:n]
    with pytest.raises(ValueError, match=f"3 camera frames expected, got {n}"):
        CameraPrep(SHAPES, device="cpu").check(frames)


@pytest.mark.parametrize("i, frame", [
    (1, np.zeros((1, 640, 3), np.uint8)),                  # broadcastable into the buffer
    (0, np.zeros((360, 640, 3), np.uint8)),                # another camera's shape
    (2, np.zeros((360, 640), np.uint8)),
    (2, np.zeros((360, 640, 3), np.float32)),
    (2, torch.zeros(1, 640, 3, dtype=torch.uint8)),
    (2, torch.zeros(360, 640, 3, dtype=torch.float32)),
])
def test_each_frame_is_uint8_of_its_camera(i, frame):
    frames = _frames()
    frames[i] = frame
    with pytest.raises(ValueError, match=f"camera frame {i}: HWC uint8 of shape"):
        CameraPrep(SHAPES, device="cpu").check(frames)


def test_observe_refuses_before_writing():
    """A program with only its camera buffers: the refusal comes before any other state is touched, and the
    buffers keep the previous frames."""
    from flash_rt.models.ora.program_rtx import OraRtx
    m = object.__new__(OraRtx)
    m.prep = CameraPrep(SHAPES, device="cpu")
    for f in m.prep.frames:
        f.fill_(3)
    for frames in (_frames()[:2], _frames()[:2] + [np.zeros((1, 640, 3), np.uint8)]):
        with pytest.raises(ValueError, match="camera frame"):
            m.observe(frames, np.zeros(20, np.float32))
    assert all(int(f.min()) == 3 and int(f.max()) == 3 for f in m.prep.frames)
