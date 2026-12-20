"""Ora on SM 8.0 (A100 / A800) at model level, on the real checkpoint: FRT_TEST_ORA_POLICY (the Ora NVFP4 policy
directory) and FRT_TEST_ORA_DRAFTER (its DFlash 2 drafter).

- the shared program's properties (tests/test_ora_rtx_model.py) on the SM 8.0 program (OraRtxSm80): speculative text
  equals serial greedy decoding under the verify numerics; the action turn as a CUDA graph equals the eager turn; the
  fused sampler / verify kernels equal their PyTorch forms; reset; token_limit before the cache would overflow;
- the SM 8.0 paths are the ones taken: no quantized-activation entry is called, no rows FP4 copy is made, the long-row
  images exist at load, every kernel is launched without programmatic dependent launch.
"""
import os

import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER) or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 8.0 GPU")

from test_ora_rtx_model import (PROMPT, _action_turn, _frames, _opening, _state,  # noqa: E402,F401
                                test_action_graph_equals_eager, test_fused_paths_equal_torch_forms, test_reset,
                                test_observation_stops_at_capacity, test_speculative_equals_serial_greedy,
                                test_text_rows_stop_at_capacity, test_verify_rounds_stop_at_capacity)


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.pipeline_rtx_sm80 import OraRtxSm80
    return OraRtxSm80(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)


def test_sm80_paths_taken(model):
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    m = model
    o = m.opt
    assert hy.PDL == 0
    assert o.linear.fp4_rows == 0 and o.linear.fp8_long == "w8a16" and o.linear.nvfp4_long == "w4a16"
    assert not (o.norm_quant or o.mlp_fused_quant or o.fp4_fused_ops)
    for gm in m.dec.gemms:
        for lin in gm.values():
            for p in lin.parts:
                assert p.w.units is None                                   # no rows FP4 copy of the codes
                made = getattr(p.w, "s8_q", None) is not None or getattr(p.w, "bf16", None) is not None
                assert p.w.fmt == hy.BF16 or made                          # what the long rows read, made at load
    assert m.vision.fp8 is None
    _opening(m, 3)          # an observation and a text turn run without any quantized-activation entry
    m.think_spec()
