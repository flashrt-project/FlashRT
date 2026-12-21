"""Thor's one-kernel camera preprocessing (frt_hy_camera_patches) gives CameraPrep.run's patches bitwise: resized
(both directions, one, none), any frame content."""
import numpy as np
import pytest
import torch

from flash_rt.hardware.thor import hybrid_sm110

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0) or not hybrid_sm110.available(),
    reason="needs an SM 11.0 GPU and libflashrt_hybrid_sm110.so")


@pytest.mark.parametrize("shapes", [((450, 600),) * 3, ((540, 960), (320, 512), (320, 512)), ((448, 608), (480, 640)),
                                    ((256, 352),), ((448, 600),)])
@pytest.mark.parametrize("kind", ["noise", "smooth", "edges"])
def test_camera_patches_equal(shapes, kind):
    hybrid_sm110.bind()
    from flash_rt.models.ora.image_rtx import CameraPrep
    from flash_rt.models.ora.image_thor import CameraPatchesThor
    rng = np.random.default_rng(hash((shapes, kind)) % 2**32)
    prep = CameraPrep(shapes, 16, 2, 2, "cuda")
    for f, (h, w) in zip(prep.frames, shapes):
        if kind == "noise":
            a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        elif kind == "smooth":
            a = np.kron(rng.integers(0, 256, (h // 10 + 1, w // 10 + 1, 3), dtype=np.uint8),
                        np.ones((10, 10, 1), np.uint8))[:h, :w]
        else:
            a = np.where(rng.random((h, w, 1)) < 0.5, 0, 255).astype(np.uint8).repeat(3, 2)
        f.copy_(torch.from_numpy(np.ascontiguousarray(a)))
    ref = prep.run().clone()
    prep.patches.fill_(float("nan"))
    out = CameraPatchesThor(prep).run()
    torch.cuda.synchronize()
    assert torch.equal(ref.view(torch.int16), out.view(torch.int16))
