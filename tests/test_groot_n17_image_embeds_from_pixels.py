"""GR00T N1.7 RTX FP8/NVFP4 with the image embeddings made in the backbone graph from pixel values.

  * by default a frame's ``pixel_values`` is not read: the actions are the bits of the same frames without them;
  * with ``image_embeds_from_pixels=True`` the ViT and the merger run in the graph on the pixels, and the actions
    stay with those from the given image embeddings (``llm_input_embeds``) and with the frames' reference actions.

GPU, ``FLASHRT_GROOT_N17_CHECKPOINT`` (Isaac layout) and ``GROOT_N17_FRAMES``: a ``torch.save``d list of frames,
each a dict as ``set_prompt(aux=...)`` takes it with ``pixel_values`` too, plus ``state``, ``noise`` and
``action_pred`` (the reference policy's actions for that noise).
"""

import os

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

CKPT = os.environ.get("FLASHRT_GROOT_N17_CHECKPOINT")
FRAMES = os.environ.get("GROOT_N17_FRAMES")
pytestmark = pytest.mark.skipif(not (CKPT and FRAMES and os.path.isdir(CKPT) and os.path.isfile(FRAMES)),
                                reason="needs FLASHRT_GROOT_N17_CHECKPOINT and GROOT_N17_FRAMES")


def _actions(cls, frames, **options):
    fe = cls(CKPT, num_views=2, embodiment_tag=os.environ.get("GROOT_N17_EMBODIMENT", "libero_sim"), **options)
    fe.set_prompt(aux=frames[0])
    out = [torch.as_tensor(fe.infer(f["state"], aux=f, initial_noise=f["noise"])).float().cpu().reshape(1, 40, 132)
           for f in frames]
    del fe
    torch.cuda.empty_cache()
    return out


def _cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(a @ b / (a.norm() * b.norm()))


@pytest.mark.parametrize("tier", ["fp8", "nvfp4"])
def test_pixel_values_are_read_only_when_asked(tier):
    if tier == "fp8":
        from flash_rt.frontends.torch.groot_n17_rtx_fp8 import GrootN17TorchFrontendRtxFP8 as cls
    else:
        from flash_rt.frontends.torch.groot_n17_rtx_fp4 import GrootN17TorchFrontendRtxFP4 as cls
    frames = torch.load(FRAMES, weights_only=False)[:4]
    embeds_only = [{k: v for k, v in f.items() if k != "pixel_values"} for f in frames]
    default = _actions(cls, frames)
    assert all(torch.equal(a, b) for a, b in zip(default, _actions(cls, embeds_only)))
    pixels = _actions(cls, frames, image_embeds_from_pixels=True)
    for a, b, f in zip(pixels, default, frames):
        used = (slice(None), slice(0, 16), slice(0, 7))
        assert _cos(a[used], b[used]) > 0.998, _cos(a[used], b[used])
        if "action_pred" in f:
            ref = f["action_pred"].reshape(1, 40, 132).float()
            assert _cos(a[used], ref[used]) > 0.997, _cos(a[used], ref[used])
