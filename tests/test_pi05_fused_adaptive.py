"""Independent checks for the optional SM120 fused adaptive policy."""

import functools
import itertools
import math
import os
from pathlib import Path

import numpy as np
import pytest

from flash_rt.models.pi05 import adaptive as A
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P

torch = pytest.importorskip("torch")
CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
GPU = pytest.mark.skipif(not CUDA or not A._LIBRARY.is_file(), reason="needs the SM120 adaptive library")
CHECKPOINT = os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT", "")


@pytest.mark.parametrize("state", [False, True])
def test_adaptive_grid(state):
    assert P.denoise_grid(None, "adaptive") == P.denoise_grid(10, "uniform")
    with pytest.raises(ValueError, match="omit num_steps"):
        P.denoise_grid(10, "adaptive")
    steps = [{"index": i, "dt": -0.1} for i in range(10)]
    src = {"steps": steps}
    assert A.schedules(state) == ("069" if state else "0479", "035789", "0123456789")
    assert A.schedules(state, 10) == ("069" if state else "0479", "0123456789")
    for code in A.schedules(state):
        plan = A._steps(src, code)["steps"]
        assert [s["index"] for s in plan] == list(map(int, code))
        ticks = [int(c) for c in code] + [10]
        assert [s["dt"] for s in plan] == [(i - j) / 10 for i, j in itertools.pairwise(ticks)]
        assert sum(s["dt"] for s in plan) == pytest.approx(-1)
        assert all(s["dt"] == -0.1 for s in src["steps"])
    assert A.BUFFER_BYTES == 4 * (320 + 4 + 70)


@pytest.mark.parametrize("lo,hi", [(0, 0), (1, -1), (math.nan, 1), (0, math.inf)])
def test_invalid_gripper_quantiles(lo, hi):
    with pytest.raises(ValueError, match="gripper"):
        A.Adaptive({"actions": {"q01": [lo] * 7, "q99": [hi] * 7}})


@pytest.mark.parametrize("window", [True, 0, 1, 4, 5.0, 6, 9, 11, "10"])
def test_invalid_window(window):
    with pytest.raises(ValueError, match="adaptive_window"):
        A.schedules(False, window)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((11, 0), (12, 0))
    or not A._LIBRARY.is_file(), reason="needs the SM110 or SM120 adaptive library",
)
@pytest.mark.parametrize("window", [5, 10])
def test_switch_boundaries_and_lifetime(window):
    from flash_rt.runtime.kernel_graph import KernelGraph

    # The chosen quantiles make the gripper transform nearly identity. Use
    # positive, negative and crossing patterns and vary the first risky index.
    routing = A.Adaptive({"actions": {"q01": [-1.0] * 7, "q99": [1.0 - 1e-6] * 7}}, window)
    x = torch.zeros(A.BUFFER_BYTES // 4, dtype=torch.float32, device="cuda")
    graph = KernelGraph()
    ptr = x.data_ptr()

    def fill(i, body):
        with pytest.raises(RuntimeError, match="parent"):
            body.build()
        body.add_external(functools.partial(routing._correction, ptr, float(i)))

    size = len(A.schedules(False, window))
    graph.add_switch(
        functools.partial(routing._decision, ptr), [functools.partial(fill, i) for i in range(size)]
    )
    graph.build()
    assert graph.nodes == 2 + size
    stream = torch.cuda.current_stream()
    rng = np.random.default_rng(6051)
    before = rng.standard_normal((10, 32), dtype=np.float32)
    for i in [9, 0, 4, 5, -1, 6, 1, 8, 2, 7, 3, -1]:
        for value in (-1.0, 0.0, 0.7999, 0.8001, 1.0, float("nan")):
            g = before[:, 6]
            g[:] = -1.0 if i == -1 else 1.0
            if i >= 0:
                g[i] = value
            physical = (g + 1) * 0.5 * (np.float32(1.0 - 1.0e-6) + 1 + np.float32(1.0e-6)) - 1

            def risky(v):
                return int((v.min() < 0 and v.max() > 0) or (abs(v) < 0.8).any() or not np.isfinite(v).all())

            expected = risky(physical) + (risky(physical[:5]) if window == 5 else 0)
            x[:320].copy_(torch.from_numpy(before).flatten())
            graph.launch(stream.cuda_stream)
            got = x.cpu().numpy()
            assert got[320] == expected
            np.testing.assert_array_equal(got[:320].reshape(10, 32), before)
            np.testing.assert_array_equal(got[324:].reshape(10, 7), before[:, :7])


@GPU
@pytest.mark.skipif(not CHECKPOINT, reason="needs a local FP32 Pi0.5 checkpoint")
@pytest.mark.parametrize("window", [5, 10])
@torch.no_grad()
def test_adaptive_matches_fixed_graphs_on_real_frames(window):
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import (
        _FusedFrontend,
    )

    obs_file = Path(__file__).resolve().parents[1] / "examples/thor/assets/pi05_libero.npz"
    with np.load(obs_file, allow_pickle=False) as z:
        obs = [
            {"image": z[f"img_{i}"], "wrist_image": z[f"wrist_{i}"], "state": z[f"state_{i}"]}
            for i in range(int(z["n"]))
        ]
    model = _FusedFrontend(CHECKPOINT, denoise_schedule="adaptive", adaptive_window=window)
    router = model._adaptive
    full = model._weights._expert["steps"]
    prompt = "pick up the black bowl and place it on the plate"
    lo, hi = (np.asarray(model.norm_stats["state"][k], np.float32)[:8] for k in ("q01", "q99"))

    def select(i, use_state):
        s = (obs[i]["state"].astype(np.float32) - lo) / (hi - lo + 1.0e-6) * 2 - 1 if use_state else None
        model.set_prompt(prompt, state=s)

    select(0, False)
    model.calibrate(obs)
    rng = np.random.default_rng(8372)
    noises = rng.standard_normal((32, 10, 32), dtype=np.float32)
    for state in (False, True):
        codes = A.schedules(state, window)

        def run(code, state=state):
            model._prompt_pipeline_cache.clear()
            model._adaptive = router if code is None else None
            model._arguments["expert"]["steps"] = (
                full if code is None else A._steps({"steps": full}, code)["steps"]
            )
            results = []
            for j, z in enumerate(noises):
                select(j % len(obs), state)
                results.append(model.infer(obs[j % len(obs)], noise=z.copy(), return_noise=True))
            return results

        refs = {code: run(code) for code in ("0", *codes)}
        candidates = run(None)
        for i, result in enumerate(candidates):
            first = refs["0"][i]["actions"]

            def risky(g):
                return int((g.min() < 0 and g.max() > 0) or (np.abs(g) < 0.8).any())

            index = (risky(first[:5, 6]) if window == 5 else 0) + risky(first[:, 6])
            code = codes[index]
            assert result["path"] == code and result["steps"] == len(code)
            np.testing.assert_array_equal(result["noise"], noises[i])
            target = refs[code][i]["actions"].copy()
            if index == 0:
                target[:, :6] += (0.15 if state else 0.1) * (target[:, :6] - first[:, :6])
                np.testing.assert_allclose(result["actions"], target, rtol=0, atol=1.5e-6)
                np.testing.assert_array_equal(result["actions"][:, 6], target[:, 6])
            else:
                np.testing.assert_array_equal(result["actions"], target)
    ids = model._tokens[: model.current_prompt_len].copy()
    model._set_tokens(ids, state=False)
    assert (len(ids), False) in model._prompt_pipeline_cache and (
        len(ids),
        True,
    ) in model._prompt_pipeline_cache
