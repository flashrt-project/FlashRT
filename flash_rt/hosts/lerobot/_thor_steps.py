"""Something behind every denoising step of a Thor frontend's captured decoder, for that capture alone.

The Thor frontends capture the encoder and the decoder in one native method, which calls the decoder by its module's
name; the decoder in turn calls ``_copy_rtc_prefix`` before and behind each step (a prefix of no rows: nothing to do).
:func:`capture_with_steps` runs that method as a copy of the function whose names lead to a decoder of its own, in
which that call is the host's. The native functions and their modules are only read, so what another frontend or
another thread computes in the meantime is what it always was.
"""

from __future__ import annotations

import itertools
import types

DECODERS = ("decoder_forward", "decoder_forward_fp4")
AROUND_A_STEP = "_copy_rtc_prefix"


def reading(function, **names):
    """A copy of ``function`` that reads these names instead of its module's."""
    unread = sorted(set(names) - set(function.__code__.co_names))
    if unread:
        raise RuntimeError(f"{function.__qualname__} no longer reads {unread}")
    copy = types.FunctionType(function.__code__, {**function.__globals__, **names}, function.__name__,
                              function.__defaults__, function.__closure__)
    copy.__kwdefaults__ = function.__kwdefaults__
    return copy


def capture_with_steps(capture, behind, steps: int) -> None:
    """Call the bound native method ``capture`` with ``behind(step)`` launched behind each of the ``steps`` denoising
    steps of every pass it makes."""
    calls = itertools.count()

    def around_a_step(bufs, dims, stream, prefix_len):
        call = next(calls) % (2 * steps)
        if call % 2:
            behind(call // 2)

    native = capture.__func__
    decoders = {name: reading(native.__globals__[name], **{AROUND_A_STEP: around_a_step})
                for name in DECODERS if name in native.__code__.co_names}
    reading(native, **decoders)(capture.__self__)
    made = next(calls)
    if not made or made % (2 * steps):
        raise RuntimeError(f"{native.__qualname__} went around {made / 2:g} denoising steps, expected {steps} a pass")
