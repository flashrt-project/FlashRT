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


def test_units_cover_text_and_actions(solo):
    """The shared test, its last line (the repeat guard fires in the still episode) only on the numerics it was written
    on: whether the guard fires follows from the tokens sampled, and rows kernels that sum in another order sample
    others (FRT_SM100_UMMA_E4M3; the unquantized pair, whose verification rounds run on the cluster kernel). The guard
    itself is the kernel tests' (frt_hy_topk_sample_guard, frt_hy_route_guard), and the tests below compare its state
    across sessions bit for bit whether it fired or not."""
    from flash_rt.hardware.blackwell import hybrid_sm100
    from flash_rt.models.ora.pipeline_sm100 import OraSm100
    kinds = [{r[0] for r in rec} for rec in solo]
    assert all({"action", "round", "text", "state"} <= k for k in kinds)
    assert len({tuple(rec) for rec in solo}) == _shared.N     # the episodes differ from each other
    if not hybrid_sm100.UMMA_E4M3 and not OraSm100.unquantized(POLICY):
        assert any(r[0] == "action" and r[4] for r in solo[0])


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.pipeline_sm100 import OraSm100
    # the still episode: frames on which this program's actions repeat within the tests' turns, with the W4A4 rows
    # (the default) and with FRT_SM100_FP4_ROWS=0 (the repeat guard works in three turns of each)
    _shared.STILL_FRAMES = 3
    m = OraSm100(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)
    m.capture_all()
    return m
