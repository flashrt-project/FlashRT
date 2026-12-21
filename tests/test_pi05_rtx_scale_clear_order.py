"""pi0.5 RTX scale buffers are cleared before another stream writes them.

``CudaBuffer`` clears on the legacy default stream; the calibration passes
write the scales on a stream of their own. Each test holds the legacy stream
busy so the clear is late, writes the buffer on another stream at once, and
checks that the written value is what stays.
"""

import ctypes

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_D2D = 3


@pytest.fixture
def late_clears(monkeypatch):
    import flash_rt.core.cuda_buffer as cb

    real = cb._cudart.cudaMemset

    def late(*args):
        with torch.cuda.stream(torch.cuda.default_stream()):
            torch.cuda._sleep(50_000_000)
        return real(*args)

    torch.cuda.synchronize()
    monkeypatch.setattr(cb._cudart, "cudaMemset", late)
    return cb


def _write_on(stream, cb, buf, value):
    cb._cudart.cudaMemcpyAsync(buf.ptr, ctypes.c_void_p(value.data_ptr()), 4, _D2D,
                               ctypes.c_void_p(stream.cuda_stream))


def _read(buf):
    torch.cuda.synchronize()
    return float(buf.download_new((1,), np.float32)[0])


def test_a_scale_allocated_during_a_pass_keeps_what_the_pass_writes(late_clears):
    from types import SimpleNamespace

    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline

    value = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    pipe = SimpleNamespace(fp8_act_scales={})
    with torch.cuda.stream(stream):
        buf = Pi05Pipeline._fp8_scale_buf(pipe, "encoder_qkv_w_0")
        _write_on(stream, late_clears, buf, value)
    assert _read(buf) == 0.5


def test_scales_zeroed_for_a_sample_keep_what_its_pass_writes(late_clears):
    from types import SimpleNamespace

    from flash_rt.core.cuda_buffer import CudaBuffer
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    value = torch.tensor([0.25], dtype=torch.float32, device="cuda")
    stream = torch.cuda.Stream()
    buf = CudaBuffer.device_empty(1, np.float32)
    torch.cuda.synchronize()
    frontend = SimpleNamespace(pipeline=SimpleNamespace(fp8_act_scales={"a": buf}),
                               _cudart=late_clears._cudart)
    with torch.cuda.stream(stream):
        Pi05TorchFrontendRtx._zero_pipeline_scales(frontend)
        _write_on(stream, late_clears, buf, value)
    assert _read(buf) == 0.25
