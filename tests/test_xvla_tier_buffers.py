"""X-VLA's text encoder runs on the tiers that have no NVFP4 buffers (fp8, bf16). CPU only."""

from unittest import mock

import pytest

pytest.importorskip("torch")

try:
    from flash_rt.models.xvla import pipeline_rtx as native
except (ImportError, OSError) as exc:
    pytest.skip(f"the pipeline does not import here: {exc}", allow_module_level=True)


class _Buffers(dict):
    """Every buffer but the NVFP4 operands, which only that tier allocates."""

    def __missing__(self, name):
        if name in ("a4_1024", "asf4_1024"):
            raise KeyError(name)
        return mock.MagicMock()


def test_the_text_encoder_without_the_nvfp4_buffers():
    pipe = object.__new__(native.XVLARTXPipeline)
    for name in dir(native.XVLARTXPipeline):
        if name.startswith("_") and not name.startswith("__"):
            setattr(pipe, name, mock.MagicMock())       # the kernels' launchers
    layer = mock.MagicMock()
    layer.get = lambda name, default=None: None         # no NVFP4 weights
    pipe.use_fp4, pipe.fvk, pipe.B = False, mock.MagicMock(), _Buffers()
    pipe.W, pipe.dims = _Buffers(enc=[layer] * 12), native.XVLADims()
    pipe.encode_forward()
    assert pipe._gemm_bias.called
