"""Ora on SM 10.0 (B200) at model level, on the real checkpoint: FRT_TEST_ORA_POLICY (the Ora NVFP4 policy directory)
and FRT_TEST_ORA_DRAFTER (its DFlash 2 drafter).

- the shared program's properties (tests/test_ora_rtx_model.py) on the SM 10.0 program (OraSm100): speculative text
  equals serial greedy decoding under the verify numerics; the action turn as a CUDA graph equals the eager turn; the
  fused sampler / verify kernels equal their PyTorch forms; reset; token_limit before the cache would overflow;
- the SM 10.0 paths are the ones taken: the sm_100a library, long-row attention through the FA4 backend, the
  value-changing row paths off unless their switches are set;
- the steady observation as a CUDA graph (the cache length read on the device) equals the eager launches bit for bit;
- the verify round with the kept rows' DeltaNet states folded on a second stream equals the round with the fold in
  line, launched and replayed.
"""
import os

import numpy as np
import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER) or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 10.0 GPU")

from test_ora_rtx_model import (PROMPT, _action_turn, _frames, _opening, _state,  # noqa: E402,F401
                                test_action_graph_equals_eager, test_fused_paths_equal_torch_forms, test_reset,
                                test_observation_stops_at_capacity, test_speculative_equals_serial_greedy,
                                test_text_rows_stop_at_capacity, test_verify_rounds_stop_at_capacity)


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.pipeline_sm100 import OraSm100
    return OraSm100(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)


def _same(x, y):
    if torch.is_tensor(x):
        return torch.equal(x, y)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(_same(p, q) for p, q in zip(x, y))
    return x == y


def test_sm100_paths_taken(model):
    from flash_rt.hardware.blackwell import hybrid_sm100, hybrid_sm120 as hy, jpeg_rgb
    from flash_rt.models.ora import pipeline_sm100
    m = model
    assert hy.bound_backend() == hybrid_sm100.BACKEND
    assert type(m.dec) is pipeline_sm100.HybridDecoderSm100 and m.dec.linear_cls is hybrid_sm100.Linear
    assert jpeg_rgb.available()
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
    assert calls["vision"] == m.vision.depth
    assert calls["prefill"] == len(m.g.attn_layers)
    o = m.opt.linear
    assert (o.fp4_rows, o.fp8_rows) == (pipeline_sm100.FP4_ROWS, pipeline_sm100.FP8_ROWS)
    if not pipeline_sm100.FP4_ROWS:      # the default: no W4A4 rows call, no units copy of a weight
        assert all(p.w.units is None for gm in m.dec.gemms for lin in gm.values() for p in lin.parts)


def test_steady_observation_graph_equals_eager(model):
    """The same episode with the observation's rows launched one by one and replayed from their graph: the routes
    and their scores, the reasoning text, the actions, the DeltaNet states and the K / V rows are the same bits."""
    m, d = model, model.dec
    if not d.dynamic_prefill:
        pytest.skip("the observation graph is switched off (FRT_SM100_PREFILL_GRAPH=0)")
    m.capture_all()
    keep = m._prefill_graphs

    def episode(graph: bool):
        d.dynamic_prefill = graph
        m._prefill_graphs = graph
        m.reset()
        torch.manual_seed(0)
        out = []
        m.observe(_frames(0), _state(0), prompt=PROMPT)
        out.append(("text", list(m.think_spec().tokens)))
        for k in range(10):
            route = m.observe(_frames(1 + k), _state(1 + k))
            out.append(("route", int(route), m.route_scores.clone()))
            if m.L.is_action(route):
                r = m.act()
                out.append(("action", list(r.tokens), torch.from_numpy(np.asarray(r.actions)).clone()))
            else:
                out.append(("text", list(m.think_spec().tokens)))
        torch.cuda.synchronize()
        n = int(d.kv_len.item())
        out.append(("state", d.rec_state.clone(), d.conv_state.clone(), d.k_cache[:, :n].clone(),
                    d.v_cache[:, :n].clone(), n))
        return out

    try:
        eager, graph, again = episode(False), episode(True), episode(True)
    finally:
        d.dynamic_prefill, m._prefill_graphs = True, keep
        m.reset()
    assert sum(e[0] == "action" for e in eager) >= 3 and len(m._prefill_g) >= 1
    assert _same(eager, graph) and _same(graph, again)


def test_verify_round_side_fold_equals_inline(model):
    """Reasoning turns with the kept rows' DeltaNet states folded in one launch on a second stream beside the
    drafter (the default here) and with the per-layer fold in line: the same text, the same DeltaNet states and
    K / V rows, launched kernel by kernel and replayed from the round's graph."""
    m, d = model, model.dec
    if m.spec_side is None:
        pytest.skip("the side fold is switched off (FRT_SM100_SIDE_FOLD=0)")
    side, graphs = m.spec_side, dict(m.graphs)

    def turns(use_side: bool, graph: bool):
        m.spec_side = side if use_side else None
        for k in ("spec", "spec_s"):
            m.graphs.pop(k, None)
        if graph:
            m.capture_spec()
        out, rounds = [], 0
        for ep in range(3):
            m.reset()
            torch.manual_seed(ep)
            m.observe(_frames(ep), _state(ep), prompt=PROMPT)
            tm = {}
            out.append(list(m.think_spec(timing=tm).tokens))
            rounds += tm["cycles"]
            torch.cuda.synchronize()
            n = int(d.kv_len.item())
            out.append((d.rec_state.clone(), d.conv_state.clone(), d.k_cache[:, :n].clone(), d.v_cache[:, :n].clone()))
        return out, rounds

    try:
        (inline, rounds), (eager, _), (graph, _) = turns(False, False), turns(True, False), turns(True, True)
    finally:
        m.spec_side = side
        m.graphs.clear()
        m.graphs.update(graphs)
        m.reset()
    assert rounds >= 12
    assert _same(inline, eager) and _same(inline, graph)
