"""A new prompt of the same length reaches a graph captured before it (π0, RTX).

The captured graph copies the prompt from the address it saw, so the pipeline must keep the buffer. CPU only.
"""

import numpy as np
import pytest

pytest.importorskip("ml_dtypes")

try:
    from flash_rt.models.pi0 import pipeline_rtx as native
except (ImportError, OSError) as exc:
    pytest.skip(f"the pipeline does not import here: {exc}", allow_module_level=True)


class _Buffer:
    def __init__(self, arr):
        self.nbytes, self.content = arr.nbytes, arr.copy()

    from_numpy = classmethod(lambda cls, arr: cls(arr))

    def upload(self, arr):
        assert arr.nbytes == self.nbytes
        self.content = arr.copy()


def test_a_prompt_of_the_same_length_goes_into_the_buffer_there_is(monkeypatch):
    monkeypatch.setattr(native, "CudaBuffer", _Buffer)
    pipe = object.__new__(native.Pi0Pipeline)
    pipe.max_prompt_len = 16
    pipe._set_decoder_rope_for_prompt = pipe._copy_lang_embeds_to_encoder_x = lambda *a: None
    prompt = lambda length, value: np.full((length, native.ENC_D), value, np.uint16)  # noqa: E731

    pipe.set_language_embeds(prompt(12, 1))
    captured = pipe._lang_embeds_buf
    pipe.set_language_embeds(prompt(12, 2))
    assert pipe._lang_embeds_buf is captured and (captured.content == 2).all()
    pipe.set_language_embeds(prompt(9, 3))
    assert pipe._lang_embeds_buf.nbytes == 9 * native.ENC_D * 2 and (pipe._lang_embeds_buf.content == 3).all()
