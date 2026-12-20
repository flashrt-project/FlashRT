"""``flash_rt.hosts.lerobot._same_bits.SameBitsRunner``: a pipeline's GEMM call
runs the runner's entry at its own row count (the heuristic's algorithm,
the same bits in every process), with the stream given by position or by
name; the covered autotunes do nothing; other entries pass through; a call
with the wrong number of scale pointers is refused."""

from __future__ import annotations

import copy

import pytest

from flash_rt.hosts.lerobot._same_bits import SameBitsRunner, same_bits_runner


class _Runner:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append((name, a, k))


def test_products_run_at_their_own_rows():
    raw = _Runner()
    sb = SameBitsRunner(raw)
    sb.bf16_nn(1, 2, 3, 40, 5, 6, 9)
    sb.bf16_nn(1, 2, 3, 40, 5, 6, stream=9)
    sb.bf16_nn(1, 2, 3, 40, 5, 6)
    sb.fp8_nn_dev(1, 2, 3, 50, 5, 6, 7, 8, stream=9)
    sb.fp8_nt_dev(1, 2, 3, 50, 5, 6, 7, 8, 9)
    sb.fp16_nn_bias(1, 2, 3, 4, 50, 5, 6, 9)
    assert sb.autotune_bf16_nn(1, 2, 3, 40, 5, 6) is None and sb.autotune_fp8_nn_dev(1, 2, 3, 4, 5, 6, 7, 8) is None
    assert raw.calls == [("bf16_nn_at", (1, 2, 3, 40, 5, 6, 40, 9), {}),
                         ("bf16_nn_at", (1, 2, 3, 40, 5, 6, 40, 9), {}),
                         ("bf16_nn_at", (1, 2, 3, 40, 5, 6, 40, 0), {}),
                         ("fp8_nn_dev_at", (1, 2, 3, 50, 5, 6, 7, 8, 50, 9), {}),
                         ("fp8_nt_dev_at", (1, 2, 3, 50, 5, 6, 7, 8, 50, 9), {}),
                         ("fp16_nn_bias", (1, 2, 3, 4, 50, 5, 6, 9), {})]
    with pytest.raises(TypeError, match="scale"):
        sb.fp8_nn_dev(1, 2, 3, 50, 5, 6, 7, stream=9)


def test_wrapping_is_idempotent_and_copies():
    sb = SameBitsRunner(_Runner())
    assert same_bits_runner(sb) is sb
    assert copy.copy(sb).runner is sb.runner
    plain = object()
    assert same_bits_runner(plain) is plain          # a build without the row-count entries
