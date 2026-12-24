"""Several episodes on one Ora model on SM 10.0 (B200): the session tests of tests/test_ora_rtx_sessions.py on the
SM 10.0 program (OraSm100). Needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER, an SM 10.0 GPU and
libflashrt_hybrid_sm100.so."""
import os

import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER) or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 10.0 GPU")

import test_ora_rtx_sessions as _shared  # noqa: E402

for _k, _v in vars(_shared).items():
    if _k.startswith("test_") and callable(_v):
        globals()[_k] = _v
    elif _k != "model" and (hasattr(_v, "_pytestfixturefunction") or type(_v).__name__ == "FixtureFunctionDefinition"):
        globals()[_k] = _v


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.pipeline_sm100 import OraSm100
    # the still episode: frames on which this program's actions repeat within the tests' turns, with the W4A4 rows
    # (the default) and with FRT_SM100_FP4_ROWS=0 (the repeat guard works in three turns of each)
    _shared.STILL_FRAMES = 3
    m = OraSm100(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)
    m.capture_all()
    return m
