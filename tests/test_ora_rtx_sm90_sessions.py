"""Several episodes on one Ora model on SM 9.0 (H100 / H200): the session tests of tests/test_ora_rtx_sessions.py on
the SM 9.0 program (OraRtxSm90). Needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 9.0 GPU."""
import os

import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER) or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 9.0 GPU")

import test_ora_rtx_sessions as _shared  # noqa: E402

for _k, _v in vars(_shared).items():
    if _k.startswith("test_") and callable(_v):
        globals()[_k] = _v
    elif _k != "model" and (hasattr(_v, "_pytestfixturefunction") or type(_v).__name__ == "FixtureFunctionDefinition"):
        globals()[_k] = _v


def test_units_cover_text_and_actions(solo):
    """The shared test without its last line, which needs the repeat guard to fire in the still episode: whether it
    does follows from the tokens this card's numerics sample (it fires with the exact long rows; with the INT8 ones
    it depends on the attention kernel's summation order). The guard itself is the kernel tests'
    (frt_hy_topk_sample_guard, frt_hy_route_guard), and the tests below compare its state across sessions bit for
    bit whether it fired or not."""
    kinds = [{r[0] for r in rec} for rec in solo]
    assert all({"action", "round", "text", "state"} <= k for k in kinds)
    assert len({tuple(rec) for rec in solo}) == _shared.N     # the episodes differ from each other


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.pipeline_rtx_sm90 import OraRtxSm90
    m = OraRtxSm90(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)
    m.capture_all()
    return m
