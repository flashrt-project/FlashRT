"""CPU checks of the fused Pi0.5 Lite launch graph and every short-prefix geometry."""

from __future__ import annotations

import importlib.util
import itertools
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from flash_rt.models.pi05 import adaptive
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05 import pipeline_rtx_fused_lite as A
from flash_rt.runtime.kernel_graph import _Early
from flash_rt.runtime.kernel_launch import Kernel, parse_parameters

# Every tile count, both sides of the full-width Gate/Up discontinuity, both prompt modes.
LENGTHS = (1, 13, 16, *range(17, 200, 16), 149, 157, 200)


def _check_up(words, blocks, passes, t, tiles, channels):
    """Every (32-column group, 16-row tile) is covered once, including a possible full-width tail."""
    assert len(words) == 5 * blocks and 0 < blocks <= 170 and 0 < passes <= 4
    columns = [0] * (channels // 16)
    for b in range(blocks):
        row = words[5 * b:5 * b + 5]
        assert row[passes:4] == [0] * (4 - passes)
        for w in row[:passes]:
            strip, first, n = w & 4095, w >> 12 & 255, w >> 20
            assert 0 < n <= t and first + n <= tiles
            mask = ((1 << n) - 1) << first
            for group in range(strip * 6, strip * 6 + 6):
                assert not columns[group] & mask
                columns[group] |= mask
        if row[4] != 0xffffffff:
            group, tile = row[4] >> 12, row[4] & 4095
            assert channels == 16384 and tile < tiles and not columns[group] & (1 << tile)
            columns[group] |= 1 << tile
    assert set(columns) == {(1 << tiles) - 1}


def test_schedules_and_workspace_for_all_200_lengths():
    assert A.STAGES == {"a": (16128,) * 16 + (3072,), "body": (16128,) * 16 + (16384,), "rows": (16384,) * 17}
    assert A.BUFFERS["l_ffn_squares"] >= 48 * 128  # actual RowNorms::keep load
    assert A.BUFFERS["v_moved_operand"] == 16 * 9 * 1152
    assert A.BUFFERS["v_moved_squares"] == 256 * 8
    for name in ("a_qkv_operand", "a_output_operand", "a_up_operand", "a_down_operand"):
        assert A.BUFFERS[name] == P.EXPERT_OPERAND
    assert max(shared for _, _, shared in A.EXTRA_KERNELS.values()) <= 101376
    for tokens in range(1, 201):
        layout = A.Layout(tokens)
        rows, tiles, units = 256 + tokens, (256 + tokens + 15) // 16, (256 + tokens + 31) // 32
        assert (layout.full_rows, layout.full_tiles) == (512 + tokens, tiles + 16)
        assert (layout.rows, layout.tiles, layout.steps, layout.prefix_steps) == (rows, tiles, units, units)
        assert tiles * 16 * 4 <= A.BUFFERS["v_kept"]
        assert tiles * 16 * 512 <= A.BUFFERS["l_turns"]
        assert (tiles + 3) // 4 * 2 * (2 * 2304 + 32 * 256 + 64) <= layout.layer_records
        assert 18 * layout.layer_records == A.BUFFERS["l_records"] < P.BUFFERS["l_records"]
        assert 18 * units * 32 * 256 <= A.BUFFERS["a_keys"] == A.BUFFERS["a_values"]
        assert 18 * units * 32 * 4 <= A.BUFFERS["a_key_scale"] == A.BUFFERS["a_value_scale"]
        assert 8 * ((units + 1) * 320 + (units + 4) // 4 * 4 * 80) <= A.BUFFERS["a_weights"]
        assert (layout.qkv, layout.kv) == ("lite_qkv_4x4", "lite_qkv_4x2")
        assert layout.values == f"expert_attention_values_{units}" and layout.values in A.EXTRA_KERNELS
        assert layout.grids["prefix_words"] == ((tiles - 16) * 16, 1, 1)
        assert layout.grids["prefix_keys_values"] == (units, 1, 1)
        assert layout.grids["expert_attention_weights"] == ((units + 2) // 2, 8, 1)
        assert layout.grids["lite_attention"] == (8 * ((tiles + 1) // 2), 1, 1)
        for kernel, columns in ((layout.qkv, 80), (layout.kv, 16), (layout.output, 64)):
            tile, groups = map(int, kernel.split("_")[-1].split("x"))
            assert layout.grids[kernel] == (((tiles + tile - 1) // tile) * (columns // groups), 1, 1)
        _check_up(layout.up_plan(), 170, layout.passes, 17, tiles, 16384)
        for shape in set(layout.ffn):
            t, bands, passes = shape.up
            assert (bands - 1) * t < tiles <= bands * t
            _check_up(shape.plan(), shape.blocks, passes, t, tiles, shape.channels)
            t, bands = shape.down
            assert (bands - 1) * t < tiles <= bands * t
            assert layout.down == f"lite_ffn_down_{t}x{bands}"
            grid = A.EXTRA_KERNELS[layout.down][0]
            assert grid == (168, 1, 1) and shape.channels // 128 // 7 >= 3
            assert 7 * tiles * 64 * 512 <= A.BUFFERS["l_parts"]
            assert bands * 64 * 4 <= A.BUFFERS["l_counts"]
    for tokens, up, down in [(13, (9, 2, 2), (6, 3)), (17, (9, 2, 2), (6, 3)), (149, (9, 3, 3), (9, 3))]:
        first = A.Layout(tokens).ffn[0]
        assert (first.up, first.down, first.blocks) == (up, down, 168)
    for tokens in (-1, 0, 201):
        with pytest.raises(ValueError, match="1 to 200"):
            A.Layout(tokens)
    with pytest.raises(ValueError, match="stage"):
        A.Layout(13, "unknown")


@pytest.mark.parametrize("path", ["069", "0479", "035789", "0123456789"])
def test_fixed_routes_use_exact_adaptive_ticks(path):
    ticks = (*map(int, path), 10)
    expected = tuple((1 - i / 10, (i - j) / 10) for i, j in itertools.pairwise(ticks))
    assert A.denoise_grid(None, path) == P.denoise_grid(len(path), path) == expected
    assert math.fsum(step for _, step in expected) == -1
    assert A.denoise_grid(None, "0123456789") == P.denoise_grid(None, "uniform")
    with pytest.raises(ValueError, match="num_steps"):
        A.denoise_grid(len(path) + 1, path)


class _Trace:
    """CUDA graph recorder. Populate the real switch bodies without instantiating a CUDA driver or invoking native callbacks."""

    def __init__(self):
        self.nodes, self.cases = [], []

    def add(self, name, *, after=(), grid=None, **args):
        if name in A.KERNELS:
            default, threads, _ = A.KERNELS[name]
            assert (grid is None) == (default is not None)
            grid = grid or default
            assert all(n > 0 for n in grid) and threads % 32 == 0
        assert all(0 <= i < len(self.nodes) for i in after)
        self.nodes.append(SimpleNamespace(index=len(self.nodes), name=name, after=after, grid=grid, args=args))
        return len(self.nodes) - 1

    def add_switch(self, create, cases, *, after):
        assert all(type(i) is int for i in after)
        for case in cases:
            body = _Trace()
            case(body)
            self.cases.append(body)
        return self.add("switch", after=after)

    def add_external(self, create, *, after):
        assert all(type(i) is int for i in after)
        return self.add(create.func.__name__, after=after, code=create.args[-1])

    def find(self, name):
        return [node for node in self.nodes if node.name == name]

    def one(self, name):
        node, = self.find(name)
        return node


def _record(tokens, stage="a", path="0123456789", window=None, state=False):
    layout = A.Layout(tokens, stage)
    g = _Trace()
    b = {name: (i + 1) << 25 for i, name in enumerate(A.BUFFERS)}
    host = {"inputs": 128, "actions": 256, "done": 384}
    prompt = {"turns": 1024, "rope": 2048, "plan": 4096, **{f"plan_{i}": 8192 + i * 4096 for i in range(17)}}
    layer = {"qkv": {}, "attention": {}, "output": {}, "up": {"weight": 32768}, "down": {}, "scale": 0}
    style = dict(layer, up={})
    steps = [{"bias": i, "dt": dt, "scale": 0, "layers": [style] * 18} for i, (_, dt) in enumerate(P.denoise_grid(None, path))]
    weights = {"patches": {}, "vision": [layer] * 27, "vision_end": {}, "words": {}, "language": [layer] * 18, "key_gains": 0,
                   "expert": {"encode": {}, "layers": [layer] * 18, "steps": steps, "decode": 0},
                   "rows": {"directions": (160, 320), "bias": 0.125}}
    router = None
    if window:
        router = object.__new__(adaptive.Adaptive)
        router.paths = {s: adaptive.schedules(s, window) for s in (False, True)}
        router.heads = {}
    A.policy(g, {k: k for k in A.KERNELS}, b, weights, prompt, layout, host=host, adaptive=router, state=state)
    return g, layout, b


@pytest.mark.parametrize("stage", ["rows", "body", "a"])
@pytest.mark.parametrize("tokens", LENGTHS)
def test_prefix_dependencies_and_language_dispatch(stage, tokens):
    g, layout, b = _record(tokens, stage)
    assert len(g.nodes) == 1486
    assert all(isinstance(i, _Early) for node in g.nodes for i in node.after)
    assert all(len(g.find(f"vision_{part}")) == 54 for part in ("qkv", "attention", "attention_output", "ffn_up", "ffn_down"))
    scores = g.find("lite_row_scores_1152")
    assert len(scores) == 2
    for view, score in enumerate(scores):
        q = g.find("vision_qkv")[27 * view + 24]
        a = g.find("vision_attention")[27 * view + 24]
        assert score.after == q.after == [g.find("vision_ffn_down")[27 * view + 23].index]
        assert score.args["direction"] == (160, 320)[view] and score.args["first_tile"] == 16 * view
        assert score.args["squares"] == a.args["clear_sums_of"] == b["v_attention_squares"]
        assert a.after == [q.index, score.index]
    choice, turn, move, end = map(g.one, ("lite_row_choice", "lite_row_turns", "lite_operand_move", "lite_vision_end"))
    assert choice.after == [s.index for s in scores]
    assert (choice.args["keep_first"], choice.args["keep_second"], choice.args["words"]) == (96, 160, tokens)
    assert turn.after == [choice.index] and turn.args["turns"] == 1024
    assert (turn.args["all_tiles"], turn.args["output_tiles"]) == (layout.full_tiles, layout.tiles)
    assert move.after == [g.find("vision_ffn_down")[i].index for i in (26, 53)] + [turn.index]
    assert (move.args["all_tiles"], move.args["output_tiles"], move.args["stages"]) == (32, 16, 9)
    assert end.after == [move.index] and end.args["input"] == move.args["operand_out"] == b["v_moved_operand"]
    assert end.args["input_squares"] == move.args["squares_out"] == b["v_moved_squares"]
    assert g.one("prefix_words").args["first_tile"] == end.args["tiles"] == end.args["all_tiles"] == 16
    qs = g.find(layout.qkv) + [g.one(layout.kv)]
    assert qs[0].after == [end.index, g.one("prefix_words").index]
    assert [q.args["first_strip"] for q in qs] == [0] * 17 + [32]
    assert all(q.args["turns"] == turn.args["output"] == b["l_turns"] for q in qs)
    assert all(q.args["rope"] == 2048 for q in g.find("expert_qkv"))
    assert len(g.find(layout.output)) == len(g.find("lite_attention")) == len(g.find(layout.down)) == 17
    ups = [node for node in g.nodes if node.name.startswith(("prefix_ffn_up_", "lite_ffn_up_"))]
    assert len(ups) == 17
    for i, (up, down) in enumerate(zip(ups, g.find(layout.down))):
        width = A.STAGES[stage][i]
        assert down.args["stages"] * 128 == width
        assert down.args["counts"] == up.args["clear_counts"] == b["l_counts"]
        assert down.after == [up.index] and qs[i + 1].after == [down.index]
        if width == 16384:
            assert up.name == "prefix_ffn_up_17" and up.args["plan"] == 4096
            assert up.args["next_weight"] == (32768 if stage == "rows" and i < 16 else 0)
        else:
            shape = layout.ffn[i]
            assert up.name == f"lite_ffn_up_{shape.up[0]}" and up.args["passes"] == shape.up[2]
            assert up.grid == (shape.blocks, 1, 1) and up.args["plan"] == 8192 + i * 4096
            assert up.args["all_groups"] * 16 == width
    exports = g.find("prefix_keys_values")
    assert len(exports) == 18
    for i, kv in enumerate(exports):
        previous = g.find("lite_attention")[i] if i < 17 else qs[i]
        assert kv.after[-1] == previous.index
        assert kv.args["records"] == qs[i].args["records"] == b["l_records"] + i * layout.layer_records
        assert kv.grid == (layout.steps, 1, 1)
        for key, size in (("keys", 256), ("values", 256), ("key_scale", 4), ("value_scale", 4)):
            assert kv.args[key] == b[f"a_{key}"] + i * layout.steps * 32 * size
        for node in g.find("expert_attention_weights")[i::18]:
            assert node.args["prefix"] == 256 + tokens and node.args["key"] == kv.args["keys"]
            assert node.args["value_scale"] == kv.args["value_scale"] and node.args["key_scale"] == kv.args["key_scale"]
        assert [v.args["value"] for v in g.find(layout.values)[i::18]] == [kv.args["values"]] * 10


@pytest.mark.parametrize("state", [False, True])
@pytest.mark.parametrize("window", [5, 10])
def test_switch_reuses_first_expert_and_compact_prefix(state, window):
    for tokens in LENGTHS:
        g, layout, b = _record(tokens, window=window, state=state)
        codes = adaptive.schedules(state, window)
        assert len(g.cases) == len(codes)
        assert len(g.find(layout.values)) == 18
        first = g.one("expert_decode")
        assert first.args["dt"] == -1 and g.one("switch").after == [first.index]
        assert g.one("actions_to_host").after == [g.one("switch").index]
        for index, (code, case) in enumerate(zip(codes, g.cases)):
            assert case.one("expert_start").args["noise"] == b["inputs"] + P.NOISE_AT
            assert not case.find("prefix_keys_values")
            assert len(case.find("expert_encode")) == len(code) - 1
            assert len(case.find(layout.values)) == 18 * (len(code) - 1)
            assert [d.args["bias"] for d in case.find("expert_decode")] == list(map(int, code))
            assert [d.args["dt"] for d in case.find("expert_decode")] == [d for _, d in P.denoise_grid(None, code)]
            assert bool(case.find("_readout")) == (index == 0)
            if index == 0:
                assert case.one("_readout").args["code"] == code
            for i, value in enumerate(case.find(layout.values)):
                assert value.args["value"] == b["a_values"] + (i % 18) * layout.steps * 32 * 256


def test_every_new_kernel_has_its_cuda_signature():
    """Use the original source parser and realistic argument trees. Requires only CPU PyTorch."""
    spec = importlib.util.spec_from_file_location("fused_checks", Path(__file__).with_name("test_pi05_rtx_fused_nvfp4.py"))
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    kernels = {}
    for name, (parameters, _) in base._registered().items():
        if name not in A.KERNELS:                              # of the full pipeline, for other numbers of actions
            continue
        grid, block, shared = A.KERNELS[name]
        kernels[name] = Kernel(name, None, parse_parameters(parameters), grid or (1, 1, 1), block, shared)

    class Pack:
        def __init__(self):
            self.used = Counter()

        def add(self, kernel, *, after, grid, **arguments):
            if not self.used[kernel.name]:
                kernel.pack(arguments)
                if kernel.name == "lite_ffn_up_9":
                    # t=8 is an alternative tiling exercised by the numerical tests.
                    kernels["lite_ffn_up_8"].pack(arguments)
            self.used[kernel.name] += 1

    g = Pack()
    b = {name: (i + 1) << 25 for i, name in enumerate(A.BUFFERS)}
    _, w = base._addresses(3)
    w["rows"] = {"directions": (160, 320), "bias": 0.}
    prompt = {"turns": 128, "rope": 256, "plan": 512, **{f"plan_{i}": 1024 for i in range(17)}}
    for stage in A.STAGES:
        for tokens in LENGTHS:
            A.policy(g, kernels, b, w, prompt, A.Layout(tokens, stage), host={"inputs": 128, "actions": 256, "done": 384})
    with pytest.raises(ValueError, match="QKV"):
        A.Layout(13, qkv_tiles=3)
    A.policy(g, kernels, b, w, prompt, A.Layout(13, qkv_tiles=2), host={"inputs": 128, "actions": 256, "done": 384})
    assert A.EXTRA_KERNELS.keys() - g.used.keys() == {"lite_ffn_up_8"}
