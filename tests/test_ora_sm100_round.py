"""The verify round's and the reasoning turn's program options on SM 10.0 (models/ora/pipeline_sm100.py), on the real
checkpoint (FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER): each option alone and all together leave what the default program
leaves, bit for bit -- the text, the DeltaNet states, the K / V rows, the drafter's rings, the lengths and positions
the next turn starts from, and that turn's route or action."""
import dataclasses
import os

import numpy as np
import pytest
import torch

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
DRAFTER = os.environ.get("FRT_TEST_ORA_DRAFTER", "")
pytestmark = pytest.mark.skipif(
    not (POLICY and DRAFTER) or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="needs FRT_TEST_ORA_POLICY, FRT_TEST_ORA_DRAFTER and an SM 10.0 GPU")

from test_ora_rtx_model import PROMPT, _frames, _state  # noqa: E402

OPTIONS = ("attn", "cert", "cert_int", "context", "put", "ahead", "begin", "select", "ends", "end_ahead", "early")


@pytest.fixture(scope="module")
def model():
    from flash_rt.models.ora.pipeline_sm100 import OraSm100
    OraSm100.context_early = True                        # (the drafter's own long-row scratch; switched per arm below)
    m = OraSm100(POLICY, DRAFTER, max_seq=8192, camera_shapes=((450, 600),) * 3)
    m.capture_all()
    m.early_stream = m.ctx_early
    return m


def _set(m, on):
    """The program with the options `on` and no others; its text graphs captured again."""
    from flash_rt.hardware.blackwell import hybrid_sm100
    D, d = m.drafter, m.dec
    torch.cuda.synchronize()
    d.opt = dataclasses.replace(d.opt, attn_tma=int("attn" in on))
    D.ring_attn = hybrid_sm100.attn_rows_tma if "attn" in on else None
    m.cert.entry = ("frt_hy_cert_argmax_i8" if "cert_int" in on else "frt_hy_cert_argmax_tma" if "cert" in on
                    else "frt_hy_cert_argmax")
    m.spec_ctx = torch.cuda.Stream() if "context" in on else None
    m.ctx_early = m.early_stream if "early" in on else None
    m.spec_put_host = "put" in on
    m.spec_ahead = "put" in on and "ahead" in on
    D.block_begin = hybrid_sm100.drafter_block_begin(D, m.embed_map, m.embed_cache) if "begin" in on else None
    D.select_fn = "frt_hy_df_topk_v3" if "select" in on else "frt_hy_df_topk_v2"
    m.text_ends_graph, m.text_end_ahead = "ends" in on, "end_ahead" in on
    for k in list(m.graphs):
        if k in ("spec", "spec_s") or k.startswith(("begin", "close")):
            m.graphs.pop(k)
    m.capture_spec()
    m.capture_spec(sample=True)
    if m.text_ends_graph:
        m.capture_text_ends()


def _run(m, temperature=None):
    d, D = m.dec, m.drafter
    out = []
    for ep in range(2):
        m.reset()
        torch.manual_seed(ep)
        m.observe(_frames(ep), _state(ep), prompt=PROMPT)
        for turn in range(3):
            if turn:
                r = m.observe(_frames(ep + 7 * turn), _state(turn), reply="think" if turn == 1 else None,
                              text="what is on the table?" if turn == 1 else None)
                out.append(int(r))
                if m.L.is_action(r):
                    a = m.act()
                    out.append((list(a.tokens), torch.from_numpy(np.asarray(a.actions)).clone()))
                    continue
            out.append(list(m.think_spec(temperature=temperature).tokens))
            torch.cuda.synchronize()
            n = int(d.kv_len)
            assert (m.preserved_len, d.host_len, m.preserved_end) == (n, n, int(d.pos))
            out.append((n, int(d.pos), d.rec_state.clone(), d.conv_state.clone(), d.k_cache[:, :n].clone(),
                        d.v_cache[:, :n].clone(), int(D.anchor), int(D.anchor_pos), D.drafts.clone()))
            out.append([t[:n].clone() for t in list(D.ring_k) + list(D.ring_v)])
    return out


def _same(x, y):
    if torch.is_tensor(x):
        return torch.equal(x, y)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(_same(p, q) for p, q in zip(x, y))
    return x == y


@pytest.fixture(scope="module")
def default(model):
    _set(model, ())
    ref = _run(model)
    assert _same(ref, _run(model))                       # the default program repeats itself
    assert sum(isinstance(e, list) and len(e) > 8 and isinstance(e[0], int) for e in ref) >= 2    # texts of some rounds
    return ref


@pytest.mark.parametrize("on", [(o,) if o != "ahead" else ("put", o) for o in OPTIONS] + [OPTIONS], ids="+".join)
def test_option_equals_the_default_program(model, default, on):
    _set(model, on)
    assert _same(default, _run(model))


def test_sampled_text_with_every_option(model):
    """Text at a temperature takes the sampler's round (the graph "spec_s"): the same draws, the same text."""
    runs = []
    for on in ((), OPTIONS):
        _set(model, on)
        runs.append(_run(model, temperature=0.8))
    assert _same(*runs)
