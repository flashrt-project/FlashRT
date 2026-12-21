"""The hybrid library's kernel tests (tests/test_hybrid_sm120_*.py: kernels against PyTorch / FP64 references and their
unfused forms) on Jetson AGX Thor against the sm_110a build (libflashrt_hybrid_sm110.so). The rows FP4 GEMM is SM 12
only; its operand quantizers are covered."""
import importlib

import pytest
import torch

from flash_rt.hardware.thor import hybrid_sm110

ON_THOR = torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0) and hybrid_sm110.available()
if ON_THOR:
    hybrid_sm110.bind()

_MODULES = ("test_hybrid_sm120_ops", "test_hybrid_sm120_rows_gemm", "test_hybrid_sm120_decode_fusions",
            "test_hybrid_sm120_prefill", "test_hybrid_sm120_dflash2", "test_hybrid_sm120_cert_head")
for _name in _MODULES:
    _mod = importlib.import_module(_name)
    for _k, _v in vars(_mod).items():
        if _k.startswith("test_") and callable(_v):
            globals()[f"{_k}__{_name[len('test_hybrid_sm120_'):]}"] = _v
        elif hasattr(_v, "_pytestfixturefunction") or type(_v).__name__ == "FixtureFunctionDefinition":
            globals()[_k] = _v

pytestmark = pytest.mark.skipif(not ON_THOR, reason="needs an SM 11.0 GPU and libflashrt_hybrid_sm110.so")


def test_rows_fp4_refuses_sm110():
    """The warp-level block-scaled MMA does not exist on SM 11.0: the rows FP4 GEMM returns 2 instead of launching."""
    import ctypes
    hy = hybrid_sm110.bind()
    a = hy.RowsFp4Args()
    a.R, a.N, a.K = 1, 16, 64
    assert hy.lib().frt_hy_rows_fp4(ctypes.byref(a), None) == 2
