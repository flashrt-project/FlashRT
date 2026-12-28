"""A CUDA stream reaches the runtime whole (π0, RTX).

The pipeline and its frontend pass streams as integers. Without a declared signature ctypes hands the C function the
lower 32 bits, which is a crash wherever the heap lies above 4 GB, as under a position-independent Python. CPU only.
"""

import ctypes
import importlib

import pytest

pytest.importorskip("torch")
pytest.importorskip("ml_dtypes")


@pytest.mark.parametrize("module", ["flash_rt.models.pi0.pipeline_rtx", "flash_rt.frontends.torch.pi0_rtx"])
def test_the_runtime_calls_that_take_a_stream_declare_it_a_pointer(module):
    try:
        runtime = importlib.import_module(module)._cudart
    except (ImportError, OSError) as exc:
        pytest.skip(f"the module does not import here: {exc}")
    assert runtime.cudaMemcpyAsync.argtypes[4] is ctypes.c_void_p
    assert runtime.cudaStreamSynchronize.argtypes == [ctypes.c_void_p]
