"""A GEMM runner whose products are the same bits in every process.

cuBLASLt picks a GEMM's algorithm by heuristic, the same pick in every
process on a given library and GPU. An autotune then replaces it by the
fastest candidate it times in this process; the timings, so the pick, and
with it the order an output's terms are summed in, differ between
processes. :class:`SameBitsRunner` keeps the heuristic's algorithm for every
shape and runs it by the fastest algorithm with the same output bits
(``GemmRunner.*_at`` at the call's own rows, matched at the first call
outside stream capture); its autotune entries for those products do
nothing.
"""

from __future__ import annotations

import logging

# product -> (the runner's entry at a given row count, how many device scales it takes)
_AT = {"bf16_nn": ("bf16_nn_at", 0), "fp16_nn": ("fp16_nn_at", 0), "fp8_nn_dev": ("fp8_nn_dev_at", 2),
       "fp8_nt_dev": ("fp8_nt_dev_at", 2), "fp8_descale_fp16": ("fp8_descale_fp16_at", 2),
       "fp8_nt_dev_fp16": ("fp8_nt_dev_fp16_at", 2)}
_TUNES = {"autotune_bf16_nn", "autotune_fp16_nn", "autotune_fp8_nn_dev", "autotune_fp8_nt_dev"}


def _untuned(*args, **kwargs):
    return None


class SameBitsRunner:
    """``runner`` with the products above as the same bits in every process
    (see the module docstring); everything else is the runner's."""

    def __init__(self, runner):
        self.runner = runner

    def __getattr__(self, name):
        if name == "runner":                      # not set yet (copy, unpickling)
            raise AttributeError(name)
        if name in _TUNES:
            return _untuned
        if name not in _AT:
            return getattr(self.runner, name)
        at, scales = _AT[name]
        entry = getattr(self.runner, at)

        def product(A, B, D, M, N, K, *rest, stream=None):
            rest = list(rest)
            if stream is None:
                stream = rest.pop() if len(rest) > scales else 0
            if len(rest) != scales:
                raise TypeError(f"{name} takes {scales} scale pointers, got {len(rest)}")
            entry(A, B, D, M, N, K, *rest, M, stream)
        return product


def same_bits_runner(runner):
    """``runner`` as a :class:`SameBitsRunner` where the build has the
    row-count entries, else as it is (with a warning: its GEMM algorithms,
    and so its bits, can then differ between processes)."""
    if isinstance(runner, SameBitsRunner):
        return runner
    if not hasattr(type(runner), "fp8_nn_dev_at"):
        logging.getLogger(__name__).warning(
            "FlashRT: this kernel build has no GemmRunner.fp8_nn_dev_at; the GEMMs keep timed algorithm "
            "picks, which can differ between processes (rebuild, or update the Kernel Hub packages)")
        return runner
    return SameBitsRunner(runner)
