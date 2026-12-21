"""Several episodes on one Ora model on Jetson AGX Thor (SM 11.0): the session tests of tests/test_ora_rtx_sessions.py
on the Thor program (OraThor). Needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER, an SM 11.0 GPU and
libflashrt_hybrid_sm110.so."""
import os

import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER) or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 11.0 GPU")

import test_ora_rtx_sessions as _shared  # noqa: E402

for _k, _v in vars(_shared).items():
    if _k.startswith("test_") and callable(_v):
        globals()[_k] = _v
    elif _k != "model" and (hasattr(_v, "_pytestfixturefunction") or type(_v).__name__ == "FixtureFunctionDefinition"):
        globals()[_k] = _v


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.pipeline_thor import OraThor
    m = OraThor(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)
    m.capture_all()
    return m
