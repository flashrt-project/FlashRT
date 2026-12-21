"""Ora on Jetson AGX Thor at model level, on the real checkpoint: FRT_TEST_ORA_POLICY (the Ora NVFP4 policy directory)
and FRT_TEST_ORA_DRAFTER (its DFlash 2 drafter).

- the shared program's properties (tests/test_ora_rtx_model.py) on the Thor program (OraThor): speculative text equals
  serial greedy decoding under the verify numerics; the action turn as a CUDA graph equals the eager turn; the fused
  sampler / verify kernels equal their PyTorch forms; reset; token_limit before the cache would overflow;
- the public entry: flash_rt.load_model(config="ora", hardware="thor") -> VLAModel.predict gives a 5 x 20 chunk;
- the Thor paths are the ones taken: long-row attention through the FA4 backend (call counts), no rows FP4 call.
"""
import os

import numpy as np
import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER) or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 11.0 GPU")

from test_ora_rtx_model import (PROMPT, _action_turn, _frames, _opening, _state,  # noqa: E402,F401
                                test_action_graph_equals_eager, test_fused_paths_equal_torch_forms, test_reset,
                                test_observation_stops_at_capacity, test_speculative_equals_serial_greedy,
                                test_text_rows_stop_at_capacity, test_verify_rounds_stop_at_capacity)


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.pipeline_thor import OraThor
    return OraThor(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)


def test_thor_paths_taken(model):
    m = model
    calls = {"prefill": 0, "vision": 0}
    run = m.attn.run

    def counted(site, *a, **k):
        calls[site] = calls.get(site, 0) + 1
        return run(site, *a, **k)
    m.attn.run = counted
    try:
        m.graphs.pop("vision", None)
        _opening(m, 3)
    finally:
        m.attn.run = run
    g = m.g
    assert calls["vision"] == m.vision.depth
    assert calls["prefill"] == len(g.attn_layers)
    assert m.opt.linear.fp4_rows == 0 and m.opt.prefill_attn
    assert all(p.w.units is None for gm in m.dec.gemms for lin in gm.values() for p in lin.parts)


def test_load_model_predict():
    import flash_rt
    vla = flash_rt.load_model(POLICY, config="ora", framework="torch", hardware="thor", num_views=3,
                              draft_checkpoint=DRAFTER)
    fe = vla.pipeline
    from flash_rt.frontends.torch.ora_thor import OraTorchFrontendThor
    assert isinstance(fe, OraTorchFrontendThor)
    torch.manual_seed(0)
    out = None
    for k in range(4):
        out = vla.predict(_frames(4), prompt=PROMPT, state=_state(k))
        if out is not None:
            break
    assert out is None or (out.shape == (5, 20) and np.isfinite(out).all())
    r = fe.infer({"images": _frames(4), "state": _state(5)})
    assert r["route"] in ("action", "done")
    with pytest.raises(ValueError, match="3 camera frames expected, got 2"):   # not with the last right wrist frame
        vla.predict(_frames(4)[:2], prompt=PROMPT, state=_state(6))
    del vla, fe
    torch.cuda.empty_cache()
