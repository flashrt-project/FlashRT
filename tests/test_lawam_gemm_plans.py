"""LaWAM's GEMM plans do not depend on the process: another prompt length or number of cameras takes a measured plan,
and only a product that was never measured is timed. CPU only."""

import pytest

pytest.importorskip("torch")

try:
    from flash_rt.models.lawam import pipeline_rtx as P
except (ImportError, OSError) as exc:
    pytest.skip(f"the pipeline does not import here: {exc}", allow_module_level=True)


def test_the_measured_shapes_keep_their_plans():
    for (rows, N, K, act, bias), plan in P.F16ACC_PLANS.items():
        for M in (64 * rows - 63, 64 * rows):
            assert P._plan_for(M, N, K, act, bias) == plan


@pytest.mark.parametrize("tokens", [40, 192, 257, 700])
@pytest.mark.parametrize("product", [(2048, 2048, 0, False), (4096, 2048, 0, False), (6144, 2048, "pswiglu", False)])
def test_another_prompt_length_takes_the_measured_plan(tokens, product):
    assert P._plan_for(tokens, *product) == P.F16ACC_PLANS[(4, *product)]


def test_another_number_of_cameras_takes_the_nearest_plan():
    vision = (1024, 4096, 0, False)                 # 256 rows a camera; measured with four and with eight times 64 rows
    assert P._plan_for(256 * 3, *vision) == P._plan_for(256 * 2, *vision) == P.F16ACC_PLANS[(8, *vision)]
    assert P._plan_for(256, *vision) == P.F16ACC_PLANS[(4, *vision)]


def test_what_was_not_measured_is_timed(monkeypatch):
    assert P._plan_for(256, 1000, 1000, 0, False) is None
    monkeypatch.setattr(P, "F16ACC_SPLIT", "timed")
    assert P._plan_for(256, 2048, 2048, 0, False) is None
