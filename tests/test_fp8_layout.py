"""The FP8 weight layout of the RTX frontends (``flash_rt.frontends._fp8_layout``).

  * ``nk`` on SM89/SM90; on SM120 ``kn``, or ``nk`` where the loaded cuBLASLt
    has no FP8 kernels for ``[K, N]`` weights (asked once of the kernels); an
    explicit layout is kept;
  * a runner for ``[N, K]`` weights runs ``fp8_nt_dev_fp16`` where a pipeline
    calls ``fp8_descale_fp16``, with the same arguments, refuses the other
    ``[K, N]`` entries and passes everything else through;
  * an ``[N, K]`` weight is the ``[K, N]`` one's bytes transposed, and its
    output slices are the same columns.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from flash_rt.frontends import _fp8_layout as L  # noqa: E402


class _Kernels:
    def __init__(self, kn):
        self.asked = 0
        self._kn = kn

    def fp8_kn_available(self):
        self.asked += 1
        return self._kn


def test_the_selection():
    assert L.select_fp8_layout("rtx_sm89", None) == "nk"
    assert L.select_fp8_layout("rtx_sm90", None) == "nk"
    assert L.select_fp8_layout("rtx_sm120", None) == "kn"
    assert L.select_fp8_layout("rtx_sm120", None, kernels=_Kernels(True)) == "kn"
    assert L.select_fp8_layout("rtx_sm120", None, kernels=_Kernels(False)) == "nk"
    assert L.select_fp8_layout("rtx_sm89", None, kernels=_Kernels(True)) == "nk"
    assert L.select_fp8_layout("rtx_sm120", "kn", kernels=_Kernels(False)) == "kn"
    with pytest.raises(ValueError):
        L.select_fp8_layout("rtx_sm120", "nn")


def test_the_library_says_whether_it_has_kn_fp8_kernels():
    cu12, cu13 = _Kernels(False), _Kernels(True)
    assert not L.kn_available(cu12) and L.kn_available(cu13)
    L.kn_available(cu12)
    assert cu12.asked == 1                                       # asked once
    assert L.kn_available(object())                             # a build without the query


class _Runner:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a: self.calls.append((name, a))


def test_a_runner_for_nk_weights_runs_the_twin():
    raw = _Runner()
    nk = L.fp8_runner(raw, "nk")
    assert L.fp8_runner(raw, "kn") is raw and L.fp8_runner(nk, "nk") is nk
    nk.fp8_descale_fp16(1, 2, 3, 4, 5, 6, 7, 8, 9)
    nk.fp8_descale_fp16_at(1, 2, 3, 4, 5, 6, 7, 8, 64, 9)
    nk.fp8_nt_dev(1, 2, 3, 4, 5, 6, 7, 8, 9)
    nk.fp16_nn(1, 2, 3, 4, 5, 6, 9)
    nk.at_config("fp8_descale_fp16", 4, 5, 6, 64)
    nk.at_runs("bf16_nn", 4, 5, 6, 64)
    assert raw.calls == [("fp8_nt_dev_fp16", (1, 2, 3, 4, 5, 6, 7, 8, 9)),
                         ("fp8_nt_dev_fp16_at", (1, 2, 3, 4, 5, 6, 7, 8, 64, 9)),
                         ("fp8_nt_dev", (1, 2, 3, 4, 5, 6, 7, 8, 9)),
                         ("fp16_nn", (1, 2, 3, 4, 5, 6, 9)),
                         ("at_config", ("fp8_nt_dev_fp16", 4, 5, 6, 64)),
                         ("at_runs", ("bf16_nn", 4, 5, 6, 64))]
    for name in ("fp8_nn_dev", "fp8_nn_bias", "fp8_nn_dev_fp16", "autotune_fp8_nn_dev"):
        with pytest.raises(AttributeError, match=r"\[K, N\]"):
            getattr(nk, name)
    with pytest.raises(ValueError, match=r"\[K, N\]"):
        nk.at_config("fp8_nn_dev", 4, 5, 6, 64)


def test_a_runner_for_nk_weights_copies():
    import copy

    nk = L.fp8_runner(_Runner(), "nk")
    assert copy.copy(nk).runner is nk.runner


def test_an_nk_weight_is_the_kn_bytes_transposed():
    kn = torch.randint(0, 256, (64, 96), dtype=torch.uint8).view(torch.float8_e4m3fn)
    nk = L.to_nk(kn)
    assert nk.shape == (96, 64) and nk.is_contiguous()
    assert torch.equal(nk.view(torch.uint8), kn.view(torch.uint8).t())
    for lo, hi in ((0, 32), (32, 96)):
        assert torch.equal(L.out_slice(nk, "nk", lo, hi).view(torch.uint8),
                           L.out_slice(kn, "kn", lo, hi).view(torch.uint8).t())
    with pytest.raises(TypeError):
        L.to_nk(torch.zeros(4, 4, dtype=torch.float16))
