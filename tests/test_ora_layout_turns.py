"""The token layout of Ora's turns (flash_rt/models/ora/layout.py) against the checkpoint's own chat template, on the
CPU: FRT_TEST_ORA_POLICY (a policy directory: tokenizer.json, chat_template.jinja, configs).

The official streaming backend renders a turn as one user message through the template (camera names and images,
the state text, the task prompt on the opening turn, an operator's chat text) and opens the assistant turn bare for
robot turns and chat replies that reason, or with the empty reasoning block for a direct reply, whose last token it
forces as the route. OraLayout builds the same string; these tests render the template and compare token for token.
"""
import os
from pathlib import Path

import numpy as np
import pytest

POLICY = os.environ.get("FRT_TEST_ORA_POLICY", "")
jinja2 = pytest.importorskip("jinja2")
pytestmark = pytest.mark.skipif(not POLICY or not (Path(POLICY) / "chat_template.jinja").is_file(),
                                reason="needs FRT_TEST_ORA_POLICY with chat_template.jinja")

GRIDS = ((16, 21),) * 3
STATE = "State: " + " ".join(["000"] * 20) + ";"


@pytest.fixture(scope="module")
def L():
    from flash_rt.models.ora.layout import OraLayout
    return OraLayout(POLICY)


@pytest.fixture(scope="module")
def template():
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    return env.from_string((Path(POLICY) / "chat_template.jinja").read_text())


def _official(L, template, cameras, state, prompt, text, direct):
    """Token ids as the official backend prepares them (trt_backend.py: _observation_content, _prepare)."""
    content = []
    if cameras:
        for name in L.CAMERAS:
            content += [{"type": "text", "text": f"{name}: "}, {"type": "image"}]
    if state:
        content.append({"type": "text", "text": STATE})
    if prompt:
        content.append({"type": "text", "text": prompt})
    if text is not None:
        content.append({"type": "text", "text": f"\n{text}" if prompt else text})
    rendered = template.render(messages=[{"role": "user", "content": content}], add_generation_prompt=True,
                               enable_thinking=not direct, is_action_generation=not direct, add_vision_id=False)
    ids = L.tok.encode(rendered, add_special_tokens=False).ids
    forced = None
    if direct:
        suffix = L.tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False).ids
        assert ids[-len(suffix):] == suffix
        forced, ids = ids[-1], ids[:-1]
    out, cam = [], 0
    for t in ids:
        if t == L.image_pad:
            out += [t] * (GRIDS[cam][0] * GRIDS[cam][1])
            cam += 1
        else:
            out.append(t)
    return np.asarray(out, dtype=np.int64), forced


CASES = [
    # cameras, state, prompt, text, direct
    (True, True, None, None, False),                                   # the steady robot turn
    (True, True, "turn the mug right side up", None, False),          # the opening turn
    (True, False, None, None, False),                                  # proprioception off
    (True, False, "put exactly 1 object in the box", None, False),
    (True, True, None, "what do you see on the table?", False),       # operator chat on an observation
    (True, True, "turn the mug right side up", "State your plan; then stop.", False),   # ... on the opening turn
    (True, False, None, "Is the gripper open?", False),
    (False, False, None, "and the other arm?", False),                # chat text alone
    (False, False, None, "  spaces around  ", False),
    (True, True, None, "answer in one word: which colour?", True),    # a reply without reasoning
    (False, False, None, "ok, go on", True),
]


@pytest.mark.parametrize("cameras,state,prompt,text,direct", CASES)
def test_turn_is_the_templates(L, template, cameras, state, prompt, text, direct):
    tpl = L.turn(GRIDS if cameras else (), prompt, state, text, "direct" if direct else None)
    ids, forced = _official(L, template, cameras, state, prompt, text, direct)
    assert np.array_equal(tpl.ids, ids)
    assert tpl.forced == forced
    assert (tpl.state_digit_rows is not None) == state
    assert len(tpl.image_rows) == (3 if cameras else 0)
    # positions: text rows advance by one, an image by max(h, w)
    assert tpl.span == len(ids) - sum(n for _, n in tpl.image_rows) + sum(max(g) for g in GRIDS) * bool(cameras)


def test_state_digits_are_found_whatever_the_text(L):
    state = np.linspace(-1, 1, 20).astype(np.float32)
    digits = L.state_digit_ids(L.state_bins(state))
    for text in (None, "State: 000 000;", "the State of the gripper", ";State"):
        tpl = L.turn(GRIDS, "State the colour", True, text)
        assert np.array_equal(L.turn_ids(tpl, state)[tpl.state_digit_rows], digits)


def test_turns_without_cameras_refuse_a_state(L):
    with pytest.raises(ValueError):
        L.turn((), None, True, "hello")
