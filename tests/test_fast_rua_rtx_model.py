"""Fast-RUA on RTX SM120, model level: the whole frontend on the real checkpoint. Needs FRT_TEST_HYBRID_CKPT = the
ModelOpt mixed-precision checkpoint, FRT_TEST_DFLASH2_DRAFTER = its DFlash 2 drafter, an SM 12.0 GPU and
libflashrt_hybrid_sm120; skipped otherwise. The camera pictures are drawn here (no recorded data).

- the decoder layer by layer against the PyTorch reference (reference_torch.py);
- the native vision tower against the transformers module in FP32 (and in BF16 as the control);
- speculative decoding against serial greedy decoding of the target, graph replay against eager cycles;
- the drafter kernels against the drafter's PyTorch reference;
- the resident-sequence primitives a prefix session builds on: reset, a capsule restored after another branch of
  the conversation, and the capture taken inside one prefill segment.

Exact where the computation is the same; where it differs by design (long-row activations are quantized with one
scale per prefill segment, so a split prefill and a single segment give different bits), against the same-size
control of neighbouring rows."""
from __future__ import annotations

import base64
import copy
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
CKPT = os.environ.get("FRT_TEST_HYBRID_CKPT", "")
DRAFTER = os.environ.get("FRT_TEST_DFLASH2_DRAFTER", "")
if not CKPT or not Path(CKPT).is_dir() or not DRAFTER or not Path(DRAFTER).is_dir():
    pytest.skip("set FRT_TEST_HYBRID_CKPT and FRT_TEST_DFLASH2_DRAFTER", allow_module_level=True)
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
    pytest.skip("needs an SM 12.0 GPU", allow_module_level=True)
from flash_rt.hardware.blackwell import hybrid_sm120 as hy  # noqa: E402

if not hy.available():
    pytest.skip("needs libflashrt_hybrid_sm120 (-DFLASHRT_ENABLE_HYBRID_SM120=ON)", allow_module_level=True)
from PIL import Image, ImageDraw  # noqa: E402

F = torch.nn.functional
N = 128            # decode budget per request
TIE = 1.0          # top-1 / top-2 logit margin below which two exact-to-rounding paths may pick differently
                   # (the accuracy gate's flip threshold)


def scene(seed: int, size=(512, 512)) -> str:
    """A table-top camera view as a PNG data URL: a gradient wall, a table and a few coloured objects."""
    rng = np.random.default_rng(seed)
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    wall = np.stack([120 + 60 * xx / w, 110 + 50 * yy / h, 100 + 40 * (xx + yy) / (w + h)], -1)
    img = Image.fromarray(wall.astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle([0, int(h * .6), w, h], fill=(139, 105, 70))
    for k in range(5):
        x, y = int(rng.integers(40, w - 80)), int(rng.integers(int(h * .45), h - 60))
        r = int(rng.integers(18, 40))
        col = tuple(int(c) for c in rng.integers(0, 255, 3))
        (d.ellipse if k % 2 else d.rectangle)([x, y, x + r, y + r], fill=col)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


TOOLS = [
    {"type": "function", "function": {
        "name": "move_to", "description": "Move the gripper above an object.",
        "parameters": {"type": "object", "properties": {"object": {"type": "string"}, "height_cm": {"type": "number"}},
                       "required": ["object"]}}},
    {"type": "function", "function": {"name": "grasp", "description": "Close the gripper.",
                                      "parameters": {"type": "object", "properties": {}}}},
]
SYSTEM = {"role": "system", "content": "You control a robot arm on a table. Look at the camera view, then act with "
                                       "one tool call."}


def user(text, url):
    return {"role": "user",
            "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}]}


def call(name, args):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


DESCRIBE = [SYSTEM, user("Describe everything you see on the table in detail, as a numbered list with colours, "
                         "shapes and positions.", scene(0))]
TURN1 = [SYSTEM, user("Task: put the red block in the bowl. Camera view:", scene(0))]
TURN2 = TURN1 + [call("move_to", {"object": "red block", "height_cm": 10}), {"role": "tool", "content": "ok"},
                 user("Camera view after the move:", scene(1))]
LOG = "nothing grasped; gripper log:\n" + "\n".join(
    f"t={0.05 * i:.2f} s width={0.08 - 0.0002 * i:.4f} m force={0.1 * (i % 17):.1f} N" for i in range(240))
# a branch longer than the drafter ring (4096 rows past the shared prefix): its rows wrap onto the ring slots of
# the shared prefix, which a restore must bring back
BRANCH = TURN1 + [call("grasp", {}), {"role": "tool", "content": LOG}, user("Camera view now:", scene(2))]
LONG = TURN2 + [call("grasp", {}), {"role": "tool", "content": "grasped"}, user("Camera view:", scene(3)),
                call("move_to", {"object": "bowl", "height_cm": 15}), {"role": "tool", "content": "ok"},
                user("Describe the scene now in detail.", scene(4))]


@pytest.fixture(scope="module")
def fe():
    from flash_rt.frontends.torch.fast_rua_rtx import FastRuaTorchFrontendRtx
    f = FastRuaTorchFrontendRtx(CKPT, DRAFTER, max_seq=8192)
    f.empty_ring_pos = f.drafter.ring_pos.clone()                # no drafter context yet
    f.reset()
    with torch.no_grad():
        f.first_reply = serve(f, f.prepare(DESCRIBE, None))   # the first request after construction
    return f


@torch.no_grad()
def serve(fe, prep, start=0, **kw):
    return fe.decode(fe.prefill(prep, start, **kw), N)


@torch.no_grad()
def serial_greedy(fe, prep, n):
    """Greedy decode of the target one row per step from a cold prefill: tokens and the top-1 / top-2 margin of the
    logits that chose each token after the first."""
    t = fe.target
    fe.reset()
    toks, margins = [fe.prefill(prep, 0)], []
    while len(toks) < n and toks[-1] not in fe.eos:
        logits = t.append(t.w.embed[torch.tensor([toks[-1]], device=fe.dev)].view(1, -1))
        top = torch.topk(logits.float(), 2).values
        margins.append((top[0] - top[1]).item())
        toks.append(int(logits.argmax()))
    return toks, margins


@torch.no_grad()
def margins_along(fe, prep, toks):
    """Top-1 / top-2 margins of the target's logits after each prefix of toks (cold prefill, then toks one row per
    step): margins[i] is the margin where toks[i + 1] was chosen."""
    t = fe.target
    fe.reset()
    fe.prefill(prep, 0)
    out = []
    for tok in toks[:-1]:
        top = torch.topk(t.append(t.w.embed[torch.tensor([tok], device=fe.dev)].view(1, -1)).float(), 2).values
        out.append((top[0] - top[1]).item())
    return out


def assert_same_up_to_a_tie(fe, prep, a, b):
    """a == b, or they part where the target's top two logits are within TIE."""
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if k is None:
        assert len(a) == len(b)
        return
    assert k >= 1, "different first tokens"
    m = margins_along(fe, prep, a[:k + 1])[k - 1]
    assert m < TIE, f"replies part at token {k} where the margin is {m:.3f}"


def state(fe):
    return {k: v.clone() for k, v in fe.state_regions()}


def fresh(fe):
    """reset(), and the drafter ring as constructed: no slots left from earlier requests, so rings compare bit for
    bit."""
    fe.reset()
    fe.drafter.ring_pos.copy_(fe.empty_ring_pos)


@torch.no_grad()
def run(fe, prep, start=0, **kw):
    """Prefill from `start` and decode: ((last-row logits, the live recurrent states) at the prompt end, reply). The
    states are read from the model itself, not through state_regions() (which the session tests check)."""
    first = fe.prefill(prep, start, **kw)
    t, d = fe.target, fe.drafter
    seen = prep.ids.numel() - d.window - d.B if d.window else 0   # rows the drafter still attends to from here
    end = (t.logits[0].clone(), {"deltanet_recurrent": t.rec_state.clone(), "deltanet_conv": t.conv_state.clone(),
                                 "drafter_ring_k": d.ring_k.clone(), "drafter_ring_v": d.ring_v.clone(),
                                 "drafter_ring_pos": d.ring_pos.clone()}, seen)
    return end, fe.decode(first, N)


def assert_same_end(a, b):
    """Bit for bit: the prompt end's logits, recurrent states and the drafter ring's slots of the rows inside its
    window (older rows are masked and may or may not have been written)."""
    (la, sa, seen), (lb, sb, _) = a, b
    assert torch.equal(la, lb), "logits at the prompt end"
    for k in ("deltanet_recurrent", "deltanet_conv"):
        assert torch.equal(sa[k], sb[k]), k
    pa, pb = sa["drafter_ring_pos"], sb["drafter_ring_pos"]
    used = (pa >= seen) | (pb >= seen)
    assert int(used.sum()) > 0 and torch.equal(pa[used], pb[used]), "drafter ring rows"
    for k in ("drafter_ring_k", "drafter_ring_v"):
        assert torch.equal(sa[k][:, used], sb[k][:, used]), k


def restore(fe, st, prep, row):
    for k, v in fe.state_regions():
        v.copy_(st[k])
    fe.rewind(row, fe.pos_at(prep, row))


def lcp(a, b):
    n = min(a.size, b.size)
    d = np.nonzero(a[:n] != b[:n])[0]
    return int(d[0]) if d.size else n


# ------------------------------------------------------------------------------------------------- decoder
@pytest.mark.parametrize("rows", [16, 40], ids=["rows-path", "long-rows"])
@torch.no_grad()
def test_decoder_matches_reference_layer_by_layer(fe, rows):
    """Prompt rows through the native decoder and the PyTorch reference (the checkpoint dequantized exactly, BF16
    activations). Up to 16 rows the rows GEMM does the reference's arithmetic (weight-only): close agreement. Longer
    runs go through cuBLASLt with the activations quantized per tensor to the weight's format: layer outputs about
    0.98 cosine on the RTX 5090, judged as a whole by the teacher-forcing gate; here the same top token and that
    error's size."""
    from flash_rt.models.qwen3_5.reference_torch import Qwen35Reference
    t = fe.target
    ids = fe.prepare([SYSTEM, {"role": "user", "content": "Pick up the red block and put it in the bowl."}],
                     TOOLS).ids[:rows].to(fe.dev)
    S = ids.numel()
    ref = Qwen35Reference(CKPT)
    outs = {}
    emb = ref.embed(ids)
    r = ref.forward(emb, torch.arange(S, device=fe.dev)[None].expand(3, -1), ref.new_state(),
                    hook=lambda i, name, x: outs.__setitem__(i, x.clone()) if name == "out" else None)
    fe.reset()
    t.h[:S].copy_(emb)
    worst = 1.0
    for i, layer in enumerate(t.rows(S, hy.COMMIT)):
        layer()
        worst = min(worst, F.cosine_similarity(t.h[:S].float().flatten(), outs[i].float().flatten(), dim=0).item())
    t.h[:1].copy_(t.h[S - 1:S])
    t.run(t.head_rows(1))
    native, want = t.logits[0].float(), r["logits"][-1].float()
    fe.reset()
    lc = F.cosine_similarity(native, want, dim=0).item()
    assert int(native.argmax()) == int(want.argmax())
    if rows <= 16:
        assert worst > 0.999 and lc > 0.9995, (worst, lc)
    else:
        assert worst > 0.97 and lc > 0.98, (worst, lc)


# ------------------------------------------------------------------------------------------------- vision
@pytest.mark.parametrize("size", [(512, 512), (500, 380)], ids=["on-device", "resized"])
@torch.no_grad()
def test_vision_native_closer_to_fp32_than_transformers_bf16(fe, size):
    prep = fe.prepare([SYSTEM, user("Camera view:", scene(5, size))], None)
    _, _, pix, grid, _ = prep.images[0]
    pix = pix().to(fe.dev)
    grid = grid.view(1, 3)
    native = fe._vision(pix, grid).float().clone()
    m = fe.vision
    bf16 = m(pix.to(torch.bfloat16), grid_thw=grid.to(fe.dev)).pooler_output.float()
    m32 = copy.deepcopy(m).float()
    ref = m32(pix.float(), grid_thw=grid.to(fe.dev)).pooler_output.float()
    del m32
    torch.cuda.empty_cache()
    err = lambda x: ((x - ref).norm() / ref.norm()).item()
    assert native.shape == ref.shape == (int(grid.prod()) // 4, ref.shape[1])
    assert err(native) < err(bf16), (err(native), err(bf16))
    assert F.cosine_similarity(native, ref, dim=-1).min().item() > 0.98


# ------------------------------------------------------------------------------------------------- decoding
@pytest.mark.parametrize("conv", ["describe", "turn2"])
@torch.no_grad()
def test_speculative_equals_serial_greedy(fe, conv):
    """Every emitted token is the target's greedy choice: the speculative reply equals greedy decoding of the target
    one row per step (up to a near-tie: the attention splits follow the live key count)."""
    prep = fe.prepare(DESCRIBE, None) if conv == "describe" else fe.prepare(TURN2, TOOLS)
    fe.reset()
    spec = serve(fe, prep)
    ser, margins = serial_greedy(fe, prep, len(spec))
    k = next((i for i, (x, y) in enumerate(zip(spec, ser)) if x != y), None)
    if k is None:
        assert spec == ser
    else:
        assert margins[k - 1] < TIE, f"part at token {k}, margin {margins[k - 1]:.3f}"
    if conv == "describe":
        assert len(spec) > 64 and fe.spec.B > 1


@torch.no_grad()
def test_graph_replay_equals_eager_cycles(fe):
    prep = fe.prepare(TURN2, TOOLS)
    fe.reset()
    graph = serve(fe, prep)
    fe.reset()
    eager = fe.decode(fe.prefill(prep, 0), N, use_graph=False)
    assert graph == eager


@torch.no_grad()
def test_drafter_kernels_match_reference(fe):
    """Drafts of the kernels and of the PyTorch reference over the cycles of a reply (drafts decide only how many
    tokens a cycle commits)."""
    d, sp = fe.drafter, fe.spec
    fe.reset()
    sp.start(fe.prefill(fe.prepare(DESCRIBE, None), 0))
    same = total = 0
    try:
        for _ in range(10):
            d.use_kernels = True
            k = d.draft().clone()
            d.use_kernels = False
            r = d.draft().clone()
            d.use_kernels = True
            same += int((k == r).sum())
            total += k.numel()
            sp._cycle()
    finally:
        d.use_kernels = True
        sp.flush()
    assert same >= 0.95 * total, f"{same}/{total}"


# ------------------------------------------------------------------------------------------------- session primitives
@torch.no_grad()
def test_reset_forgets_the_previous_conversation(fe):
    """After a longer conversation (its state, KV rows and drafter ring past the next prompt) and reset(), a request
    gets the reply it got as the first request after construction."""
    serve(fe, fe.prepare(LONG, TOOLS))
    fe.reset()
    assert serve(fe, fe.prepare(DESCRIBE, None)) == fe.first_reply


@torch.no_grad()
def test_capsule_restore_after_another_branch(fe):
    """A capsule (the state regions at row c, captured between two prefill segments) restored after another branch
    of the conversation ran from it: the same prompt end (logits, states) and reply as before, and the branch equals
    a cold prefill split at c. Rows below c stay in the KV caches (a restore only rewinds the length)."""
    p2, px = fe.prepare(TURN2, TOOLS), fe.prepare(BRANCH, TOOLS)
    c = lcp(p2.keys, px.keys)
    assert 0 < c < min(p2.ids.numel(), px.ids.numel())
    cap = {}
    fresh(fe)
    end2, t2 = run(fe, p2, cuts=[c], at_cut=lambda row: cap.update(state(fe)) if row == c else None)
    assert cap
    restore(fe, cap, px, c)
    endx, tx = run(fe, px, c)
    restore(fe, cap, p2, c)
    again, t2r = run(fe, p2, c)
    assert_same_end(again, end2)
    assert t2r == t2
    fresh(fe)
    cold, txc = run(fe, px, cuts=[c])
    assert_same_end(cold, endx)
    assert txc == tx


@torch.no_grad()
def test_capture_inside_one_segment(fe):
    """The capture taken inside one prefill segment (cut_sink) holds the state at row c: the drafter ring holds
    rows 0 .. c - 1 exactly as the split prefill's, its K / V and the DeltaNet states are close to the split
    prefill's at c and farther from a one-row shift (the control; the two prefills differ by their activation
    scales). Restored after another branch, it gives the prompt end (logits, states) and reply it gave right after
    the capture."""
    p2, px = fe.prepare(TURN2, TOOLS), fe.prepare(BRANCH, TOOLS)
    c = lcp(p2.keys, px.keys)

    class Sink:
        def __init__(self):
            self.views = {k: torch.empty_like(v) for k, v in fe.state_regions()}
            self.committed = False

        def commit(self):
            self.committed = True

    sink = Sink()
    fresh(fe)
    one = serve(fe, p2, cuts=[c], cut_sink=lambda row: sink if row == c else None)
    assert sink.committed
    split = {}
    for row in (c - 1, c, c + 1):
        fresh(fe)
        fe.prefill(p2, 0, cuts=[row], at_cut=lambda r, row=row: split.update({row: state(fe)}) if r == row else None)
    cos = lambda a, b: F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
    for name in ("deltanet_recurrent", "deltanet_conv"):
        at = cos(sink.views[name], split[c][name])
        near = max(cos(sink.views[name], split[r][name]) for r in (c - 1, c + 1))
        assert at > 0.98 and at > near + 0.01, (name, at, near)
    rp = sink.views["drafter_ring_pos"]
    assert torch.equal(rp, split[c]["drafter_ring_pos"])
    assert rp[:c].tolist() == list(range(c)) and torch.equal(rp[c:], fe.empty_ring_pos[c:])
    for name in ("drafter_ring_k", "drafter_ring_v"):
        a, b = sink.views[name][:, :c], split[c][name][:, :c]
        at, shifted = cos(a, b), cos(a[:, 1:], b[:, :-1])
        assert at > 0.95 and at > shifted + 0.1, (name, at, shifted)
    # restored after the other branch ran from it
    restore(fe, sink.views, p2, c)
    end, again = run(fe, p2, c)
    restore(fe, sink.views, px, c)
    run(fe, px, c)
    restore(fe, sink.views, p2, c)
    end2, again2 = run(fe, p2, c)
    assert_same_end(end2, end)
    assert again2 == again
    assert_same_up_to_a_tie(fe, p2, one, again)
