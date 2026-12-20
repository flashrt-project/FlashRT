"""Ora on SM 9.0 (H100 / H200) at model level, on the real checkpoint: FRT_TEST_ORA_POLICY (the Ora NVFP4 policy
directory) and FRT_TEST_ORA_DRAFTER (its DFlash 2 drafter).

- the shared program's properties (tests/test_ora_rtx_model.py) on the SM 9.0 program (OraRtxSm90): speculative text
  equals serial greedy decoding under the verify numerics; the action turn as a CUDA graph equals the eager turn; the
  fused sampler / verify kernels equal their PyTorch forms; reset; token_limit before the cache would overflow;
- the SM 9.0 paths are the ones taken: the sm_90a library, no quantized-activation entry, the long-row operands made
  at load, the long rows and the tower's linears on the SM90 GEMM.

Either checkpoint pair: the mixed NVFP4 / FP8 one or the FP8 one (Ora-FP8 and Ora-DFlash2-FP8).
"""
import os

import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER) or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 9.0 GPU")

from test_ora_rtx_model import (PROMPT, _action_turn, _frames, _opening, _state,  # noqa: E402,F401
                                test_action_graph_equals_eager, test_fused_paths_equal_torch_forms, test_reset,
                                test_observation_stops_at_capacity, test_speculative_equals_serial_greedy,
                                test_text_rows_stop_at_capacity, test_verify_rounds_stop_at_capacity)


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.pipeline_rtx_sm90 import OraRtxSm90
    return OraRtxSm90(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)


def test_sm90_paths_taken(model):
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    from flash_rt.hardware.rtx import hybrid_sm90
    from flash_rt.models.ora.vision_rtx_sm90 import VisionTowerRtxSm90
    m = model
    o = m.opt
    assert hy.bound_backend() == "sm90" and m.backend == "sm90"
    assert hy.PDL == hybrid_sm90.PDL and o.linear.gemm_pdl_rows == 0
    assert o.linear.fp4_rows == 0 and o.linear.fp8_long == "w8a16" and o.linear.nvfp4_long == "w4a16"
    assert not (o.norm_quant or o.mlp_fused_quant or o.fp4_fused_ops)
    for gm in m.dec.gemms:
        for lin in gm.values():
            assert isinstance(lin, hybrid_sm90.Linear)                     # long rows on the SM90 GEMM
            for p in lin.parts:
                assert p.w.units is None                                   # no rows FP4 copy of the codes
                made = getattr(p.w, "s8_q", None) is not None or getattr(p.w, "bf16", None) is not None
                own = hybrid_sm90.long_mode() == "fp8" and hybrid_sm90.fp8_rows_ok(p.w)   # its codes are the operand
                assert p.w.fmt == hy.BF16 or made or own                   # what the long rows read, made at load
    assert m.vision.fp8 is None and isinstance(m.vision, VisionTowerRtxSm90)
    _opening(m, 3)          # an observation and a text turn run without any quantized-activation entry
    m.think_spec()


def test_other_architectures_are_refused(model):
    """One architecture per process: with the SM 9.0 model here, the SM 8.0 and SM 12.0 programs raise before they
    change anything."""
    from flash_rt.hardware.blackwell import hybrid_sm120 as hy
    from flash_rt.hardware.rtx import hybrid_sm80
    lib = hy.lib()
    with pytest.raises(RuntimeError):
        hybrid_sm80.bind()
    with pytest.raises(RuntimeError):
        hy.claim("sm120")
    assert hy.lib() is lib and hy.bound_backend() == "sm90"
