"""The GR00T N1.7 RTX FP8 frontends show their base frontend's constructor parameters.

flash_rt.load_model forwards options by the class signature (embodiment_tag among them); a constructor that only
showed ``*args, **kwargs`` would lose them, and the frontend would run the default embodiment's heads.
"""

import inspect

import pytest

pytest.importorskip("torch")

from flash_rt.frontends.torch.groot_n17_rtx import GrootN17TorchFrontendRtx  # noqa: E402
from flash_rt.frontends.torch.groot_n17_rtx_fp4 import GrootN17TorchFrontendRtxFP4  # noqa: E402
from flash_rt.frontends.torch.groot_n17_rtx_fp8 import (  # noqa: E402
    GrootN17TorchFrontendRtxFP8,
    GrootN17TorchFrontendRtxFP8FP16DiT,
)


@pytest.mark.parametrize("cls", [GrootN17TorchFrontendRtxFP8, GrootN17TorchFrontendRtxFP8FP16DiT,
                                 GrootN17TorchFrontendRtxFP4])
def test_the_base_parameters_and_the_options(cls):
    base = inspect.signature(GrootN17TorchFrontendRtx).parameters
    got = inspect.signature(cls).parameters
    assert list(got)[:len(base)] == list(base)
    for name, p in base.items():
        assert (got[name].kind, got[name].default) == (p.kind, p.default), name
    extra = {name: p for name, p in got.items() if name not in base}
    assert set(extra) == {"fp8_layout", "image_embeds_from_pixels"}
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in extra.values())
    assert extra["fp8_layout"].default is None and extra["image_embeds_from_pixels"].default is False


def test_a_subclass_with_its_own_constructor_keeps_its_signature():
    class Own(GrootN17TorchFrontendRtxFP8):
        def __init__(self, checkpoint_path, *, mine=1):
            super().__init__(checkpoint_path)

    assert list(inspect.signature(Own).parameters) == ["checkpoint_path", "mine"]
