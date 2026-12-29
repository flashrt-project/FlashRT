"""The fused NVFP4 Pi0.5 pipeline (``pipeline_rtx_fused_nvfp4``, ``Pi05TorchFrontendRtxFusedNvfp4``).

Without a GPU: the kernel sources and the launch table agree, and a built library has what the sources say; for a prompt of
every length the kernels chosen cover every row and column once; the graph of a call launches every kernel with exactly its
parameters, and no kernel starts to read before what it reads is written, or writes over what another still reads; sums of
squares are cleared before they are written; shapes the kernels are not made for are refused before anything is made; the
option selects the frontend.

On SM120 (built with -DGPU_ARCH=120 -DFLASHRT_ENABLE_PI05_FUSED_NVFP4=ON), with random weights made as they are read: the
keys and values of all layers and the actions against an FP32 implementation written from the checkpoint's names, and the
measures see what they should (a view that sees the other one, a causal mask, a position too few, another step's
constants); graph replays, launches one at a time, prompts of other lengths in between, another thread, the thread that
stays awake and other default types, autocast or inference mode give the same bits; a prompt that fails leaves the one
before in use; and with every buffer at the end of a mapping of its own no kernel goes past one.

With PI05_LIBERO_PYTORCH_CHECKPOINT: close to the same FP32 implementation on real frames, calibrated on one of them.
"""

import collections
import collections.abc
import ctypes
import importlib.util
import inspect
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
import weakref
import zlib
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P  # noqa: E402
from flash_rt.models.pi05 import pipeline_rtx_fused_lite as A  # noqa: E402
from flash_rt.runtime.kernel_graph import _Early  # noqa: E402
from flash_rt.runtime.kernel_launch import Kernel, parse_parameters  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKPOINT, FRAMES = os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT", ""), ROOT / "examples/thor/assets/pi05_libero.npz"
SOURCES = ROOT / "csrc/kernels/pi05/sm120"
STEPS = 2                                                  # denoising steps
EVERY_KERNEL = (1, 33, 64, 65, 97, 129, 161, 200)          # prompt lengths that between them take every kernel there is
HORIZONS = (P.HORIZON, 50)                                 # actions of a call: ten have kernels of their own
EVERY_ONE = {**A.KERNELS, **P.EXPERT_ROWS}                 # the kernels of all launch tables


def _sources():
    """The text of every source, with the macros that make a kernel for several shapes written out."""
    for path in [SOURCES.parent / "pi05_graph_io.cu", *sorted(SOURCES.glob("*.cu"))]:
        text = path.read_text()
        for name, names, body in re.findall(r"^#define (\w+)\(([\w, ]+)\)\s*\\\n((?:.*\\\n)*.*\n)", text, re.M):
            def written_out(use):
                out = body.replace("\\\n", "\n")
                for parameter, value in zip(names.split(", "), use.group(1).split(", ")):
                    out = re.sub(rf"(?:##)?\b{parameter}\b(?:##)?", value, out)
                return re.sub(r"^ {4}", "", out, flags=re.M)
            text = re.sub(rf"^{name}\(([\w, ]+)\).*$", written_out, text, flags=re.M)
        yield path.name, re.sub(r"^#define (?:.*\\\n)*.*\n", "", text, flags=re.M)


def _registered():
    """{name: (parameter list, threads per block as written)} from the sources."""
    found = {}
    for _, text in _sources():
        for name, threads, parameters in re.findall(r"^FUSED_KERNEL\((\w+), ([^,]+),\s*(.*?)\)\s*\{", text, re.S | re.M):
            assert name not in found, name
            found[name] = parameters, threads
    return found


# ── without a GPU ──

def test_the_launch_table_has_every_kernel():
    registered = _registered()
    assert A.KERNELS.keys() == P.KERNELS.keys() | A.EXTRA_KERNELS.keys() and registered.keys() == EVERY_ONE.keys()
    assert len(registered) == len(P.KERNELS) + len(A.EXTRA_KERNELS) + len(P.EXPERT_ROWS)
    for name, (_grid, block, _shared) in EVERY_ONE.items():
        threads = registered[name][1]
        assert "::" in threads or eval(threads) == block, name


def test_the_library_has_the_kernels_of_the_sources():
    fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
    if not hasattr(fvk, "pi05_fused_nvfp4_kernels"):
        pytest.skip("built without the fused kernels")
    got, want = fvk.pi05_fused_nvfp4_kernels(), _registered()
    assert got.keys() == want.keys()
    for name, (parameters, threads) in got.items():
        assert parse_parameters(parameters) == parse_parameters(want[name][0]), name
        assert threads == EVERY_ONE[name][1], name
    with pytest.raises(KeyError):
        fvk.pi05_fused_nvfp4_kernel_handle("no such kernel")


def test_a_library_without_the_kernels_is_refused(monkeypatch):
    import flash_rt
    library = types.SimpleNamespace()
    monkeypatch.setitem(vars(flash_rt), "flash_rt_kernels", library)
    monkeypatch.setitem(sys.modules, "flash_rt.flash_rt_kernels", library)        # also where there is none to stand in for
    with pytest.raises(RuntimeError, match="FLASHRT_ENABLE_PI05_FUSED_NVFP4=ON; this one has no actions_to_host, "):
        P.load_kernels()
    library.pi05_fused_nvfp4_kernels = lambda: {name: None for name in P.KERNELS if name != "copy"}
    with pytest.raises(RuntimeError, match="this one has no copy$"):
        P.load_kernels()
    library.pi05_fused_nvfp4_kernels = lambda: dict.fromkeys(P.KERNELS)            # made before there were those for other horizons
    with pytest.raises(RuntimeError, match="this one has no expert_rows_attention_output, "):
        P.load_kernels(50)


def _cover(blocks, size, whole):
    """All of it, and no block too many."""
    return (blocks - 1) * size < whole <= blocks * size


def test_the_blocks_cover_a_prompt_of_every_length():
    taken, columns = set(), P.L_WIDTH // 32                # of the language model's residual, in groups of 32
    for tokens in range(1, P.MAX_TOKENS + 1):
        layout = P.Layout(tokens)
        tiles, grids = layout.tiles, layout.grids
        assert layout.rows == 512 + tokens and _cover(tiles, 16, layout.rows) and _cover(layout.steps, 32, layout.rows)
        assert layout.steps == int(layout.values.split("_")[-1])
        assert grids["prefix_words"][0] == (tiles - 32) * 16
        for name, groups in (("prefix_qkv_6x4", 80), ("prefix_qkv_4x2", 16), (layout.output, columns)):
            t, g = map(int, re.search(r"(\d+)x(\d+)$", name).groups())      # the last layer only has 16 groups, keys and values
            assert grids[name][0] % (groups // g) == 0 and _cover(grids[name][0] // (groups // g), t, tiles), name
        assert grids["prefix_attention"][0] % P.HEADS == 0 and _cover(grids["prefix_attention"][0] // P.HEADS, 2, tiles)
        t, bands = map(int, re.search(r"(\d+)x(\d+)$", layout.down).groups())
        assert _cover(bands, t, tiles) and P.KERNELS[layout.down][0][0] % (bands * columns // 8) == 0
        across, heads, _ = grids["expert_attention_weights"]
        assert heads == P.HEADS and _cover(across, 2, layout.steps + 1)     # one more for the expert's own keys

        # FFN up: every tile of every group of 32 columns, once
        plan, seen = layout.up_plan(), collections.Counter()
        assert len(plan) == 170 * 5 and P.KERNELS[layout.up][0] == (170, 1, 1)
        for block in range(170):
            words = plan[5 * block:5 * block + 5]
            assert words[layout.passes:4] == [0] * (4 - layout.passes)
            assert sum(word >> 20 for word in words[:layout.passes]) == tiles      # as much work for every block
            for word in words[:layout.passes]:
                strip, first, count = word & 4095, word >> 12 & 255, word >> 20
                assert 0 < count <= layout.up_tiles
                seen.update((tile, 6 * strip + g) for tile in range(first, first + count) for g in range(6))
            if words[4] != 0xffffffff:
                seen[words[4] & 4095, words[4] >> 12] += 1
        seen.update((unit % tiles, 1020 + unit // tiles) for unit in range(170, 170 + layout.lone_units))
        assert seen.keys() == {(tile, group) for tile in range(tiles) for group in range(1024)} and set(seen.values()) == {1}
        if tokens in EVERY_KERNEL:
            taken |= {layout.up, layout.down, layout.output, layout.values}
            taken |= {"prefix_ffn_up_units"} if layout.lone_units else set()
        assert all(blocks > 0 for name, grid in grids.items() if name != "prefix_ffn_up_units" for blocks in grid)
    variants = re.compile(r"prefix_(ffn_up|ffn_down|attention_output)|expert_attention_values")
    assert taken == {name for name in P.KERNELS if variants.match(name)}
    for tokens in (0, -1, P.MAX_TOKENS + 1):
        with pytest.raises(ValueError, match="1 to 200 tokens"):
            P.Layout(tokens)


def test_the_blocks_cover_every_number_of_actions():
    for horizon in range(1, P.MAX_HORIZON + 1):
        if horizon == P.HORIZON:
            continue
        for tokens in range(1, P.MAX_TOKENS + 1):
            layout = P.Layout(tokens, horizon)
            same, table = P.Layout(tokens), _table(horizon)
            assert layout.expert == "expert_rows" and layout.values in table and int(layout.values.split("_")[-1]) == layout.steps
            assert (layout.up, layout.down, layout.output, layout.up_plan()) == (same.up, same.down, same.output, same.up_plan())
            assert _cover(layout.grids["expert_rows_attention_weights"][0], 2, layout.steps + 2)     # two for the actions' keys
            assert _cover(layout.grids["expert_rows_decode"][2], 16, horizon)
            assert all(name in layout.grids for name, (grid, _, _) in table.items() if grid is None and "expert" in name)
    assert P.buffers() == P.BUFFERS and P.buffers(1) == P.buffers(50) and P.buffers(50).keys() == P.BUFFERS.keys()
    for horizon in (0, -1, P.MAX_HORIZON + 1):
        with pytest.raises(ValueError, match="1 to 64 actions"):
            P.Layout(20, horizon)


def _table(horizon):
    """The launch table of a call with ``horizon`` actions, as ``load_kernels`` takes it."""
    with patch.object(P, "_load_kernels", lambda table: table):
        return P.load_kernels(horizon)


class _Recorder:
    """Stands in for the graph: keeps every node, and checks its arguments against the kernel's parameters."""

    def __init__(self, horizon):
        self.nodes, self.kernels, self.table, self.ten = [], {}, _table(horizon), horizon == P.HORIZON
        for name, (parameters, _threads) in _registered().items():
            if name not in self.table:
                continue
            grid, block, shared = self.table[name]
            self.kernels[name] = Kernel(name, None, parse_parameters(parameters), grid or (1, 1, 1), block, shared)

    def add(self, kernel, *, after=(), grid=None, **arguments):
        assert arguments.keys() == kernel.parameters.keys(), kernel.name
        for name, kind in kernel.parameters.items():
            assert isinstance(arguments[name], int) >= (kind != "float"), (kernel.name, name)
        of_size = kernel.name == "copy" and not self.ten           # it copies as much as there is
        assert (grid is None) == (self.table[kernel.name][0] is not None and not of_size), kernel.name
        assert all(isinstance(node, _Early) and node < len(self.nodes) for node in after), kernel.name
        self.nodes.append((kernel.name, [int(node) for node in after], arguments))
        return len(self.nodes) - 1


def _addresses(steps, schedule="uniform", horizon=P.HORIZON):
    """Made-up addresses: of the buffers with their sizes between them, of the weights far behind."""
    b, at = {}, 1 << 20
    for name, size in P.buffers(horizon).items():
        b[name] = at
        at += size + 4096
    count = iter(range(1 << 40, 1 << 50, 1 << 20))

    def some(*names, **more):
        return {**{name: next(count) for name in names}, **more}
    vision = [{"qkv": some("weight", "constants", query_gain=1., key_gain=1., value_gain=1.),
               "attention": {"scale": 1., "gain": 1.}, "output": some("weight", "bias", "scale", gain=1.),
               "up": some("weight", "constants", gain=1., output_gain=1.), "down": some("weight", "bias", "scale", gain=1.)}
              for _ in range(P.V_LAYERS)]
    language = [{"qkv": some("weight", alpha=1., query_gain=1., key_gain=1.), "attention": {"scale": 1., "gain": 1.},
                 "output": some("weight", "scale", gain=1.), "up": some("weight", alpha=1., alpha_up=1.),
                 "down": some("weight", "scale", gain=1.)} for _ in range(P.LAYERS - 1)]
    language.append({"qkv": some("weight", alpha=1., query_gain=1., key_gain=1.)})
    parts = "qkv", "output", "up", "down"
    grid = P.denoise_grid(steps, schedule)
    expert = {"layers": [{part: some("weight", "weight_scales") for part in parts} for _ in range(P.LAYERS)],
              "steps": [{"scale": next(count), "bias": next(count), "dt": dt, "layers": [
                  {"scale": next(count), "qkv": some("norm_shift", alpha=1.), "output": some("gain", "output_scale"),
                   "up": some("norm_shift", alpha=1.), "down": some("gain")} for _ in range(P.LAYERS)]} for _, dt in grid],
              "encode": some("weight", "bias"), "decode": next(count)}
    w = {"patches": some("weight", "column_scales", "table", "scale"), "vision": vision,
         "vision_end": some("weight", "constants", "scale", gain=1.), "words": some("table", "scale", factor=1.),
         "language": language, "key_gains": next(count), "expert": expert}
    return b, w


def _record(tokens=20, steps=3, schedule="uniform", horizon=P.HORIZON):
    g, (b, w) = _Recorder(horizon), _addresses(steps, schedule, horizon)
    prompt = {name: (1 << 39) + i for i, name in enumerate(("plan", "turns", "rope"))}
    host = {name: (1 << 38) + i * 4096 for i, name in enumerate(("inputs", "actions", "done"))}
    assert P.policy(g, g.kernels, b, w, prompt, P.Layout(tokens, horizon), host=host) is None
    return g.nodes, b, w, host


def test_six_step_tail_uses_the_ten_step_embeddings_and_covers_the_whole_interval():
    from flash_rt.frontends.torch._pi05_fused_nvfp4_weights import _timesteps
    grid = P.denoise_grid(None, "035789")
    full = P.denoise_grid(None, "uniform")
    assert full == tuple((1 - i / 10, -0.1) for i in range(10))
    assert grid == P.denoise_grid(6, "035789") != P.denoise_grid(6, "uniform")
    ends = {"time_mlp_in": (torch.eye(8, 1024), None), "time_mlp_out": (torch.eye(8), None)}
    baseline = _timesteps(ends, full, "cpu")
    short = _timesteps(ends, grid, "cpu")
    ticks = (0, 3, 5, 7, 8, 9)
    assert len(short) == len(ticks)
    for (t, _), embedding, i in zip(grid, short, ticks):
        assert t == full[i][0] and torch.equal(embedding, baseline[i])
    nodes, _, _, _ = _record(steps=6, schedule="035789")
    increments = [args["dt"] for name, _, args in nodes if name == "expert_decode"]
    assert increments == [-0.3, -0.2, -0.2, -0.1, -0.1, -0.1]
    assert math.fsum(increments) == -1
    assert len(_record(steps=10)[0]) - len(nodes) == 4 * (2 + 6 * P.LAYERS)


@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("steps", [1, 2, 10])
@pytest.mark.parametrize("tokens", EVERY_KERNEL)
def test_a_call_launches_every_part_once(tokens, steps, horizon):
    nodes, _, w, _ = _record(tokens, steps, horizon=horizon)
    got, layout = collections.Counter(name for name, _, _ in nodes), P.Layout(tokens, horizon)
    want = {name: 1 for name in ("copy", "vision_pictures", "vision_patches", "vision_end", "prefix_words", "prefix_qkv_4x2")}
    ends = ("expert_start", "actions_to_host") if horizon == P.HORIZON else ("copy", "expert_rows_to_host")
    for name in ends:
        want[name] = want.get(name, 0) + 1
    want.update({f"vision_{part}": 2 * 27 for part in ("qkv", "attention", "attention_output", "ffn_up", "ffn_down")})
    want.update({name: 17 for name in ("prefix_qkv_6x4", "prefix_attention", layout.output, layout.up, layout.down)})
    of_expert = {"qkv": 18, "attention_weights": 18, "attention_output": 18, "ffn_up": 18, "ffn_down": 17, "ffn_down_last": 1,
                 "encode": 1, "decode": 1}
    want.update({f"{layout.expert}_{part}": times * steps for part, times in of_expert.items()})
    want.update({"prefix_keys_values": 18, layout.values: 18 * steps})
    if layout.lone_units:
        want["prefix_ffn_up_units"] = 17
    assert got == want

    # every weight and constant goes to its launches: once, those of the expert once a step, by both pictures
    used = collections.Counter(value for _, _, arguments in nodes for name, value in arguments.items() if name != "next_weight")

    def leaves(tree):
        for x in tree.values() if isinstance(tree, dict) else tree if isinstance(tree, list) else ():
            yield from leaves(x) if isinstance(x, (dict, list)) else [x] * isinstance(x, int)
    for tree, times in ((w["vision"], 2), (w["patches"], 1), (w["vision_end"], 1), (w["expert"]["layers"], steps),
                        (w["expert"]["steps"], 1), (w["expert"]["encode"], steps)):
        found = [used[address] for address in leaves(tree)]
        assert len(found) > 1 and set(found) == {times}
    assert used[w["expert"]["decode"]] == steps
    for i, layer in enumerate(w["language"]):
        assert used[layer["qkv"]["weight"]] == 1
        if i < P.LAYERS - 1:
            assert [used[layer[part]["weight"]] for part in ("output", "up", "down")] == [1, 1 + bool(layout.lone_units), 1]


def _accesses():
    """{kernel: ({parameters it reads through}, {parameters it writes through})}."""
    out = {}
    for name, (parameters, _) in _registered().items():
        pointers = [p.strip() for p in parameters.replace("\n", " ").split(",") if "*" in p]
        reads = {re.search(r"\w+$", p).group() for p in pointers if p.startswith("const ")}
        out[name] = reads, {re.search(r"\w+$", p).group() for p in pointers} - reads
    return out


def test_every_kernel_waits_for_the_launch_in_front():
    """Every edge of the graph is an early start, so all of them have to, themselves or in a function they call."""
    shared = ROOT / "csrc/kernels/fused_sm120"
    text = "\n".join([*(text for _, text in _sources()), *(path.read_text() for path in sorted(shared.glob("*.cuh")))])
    bodies = re.findall(r"^(?:FUSED_FN [^\n(]*?\b|FUSED_KERNEL\()(\w+)[(,]([^\n]*\}$|.*?^\})", text, re.S | re.M)
    kernels, waiting = _registered().keys(), set()
    while True:
        calls = "|".join([r"\bwait_for_predecessor\(\);", r"\bp\.wait\(",
                          *(rf"\b{name}(?:<[^;(]*>)?\(" for name in waiting - kernels)])
        more = {name for name, _ in bodies} - {name for name, body in bodies if not re.search(calls, body)}
        if more == waiting:
            break
        waiting = more
    assert waiting >= kernels, kernels - waiting


@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("tokens", EVERY_KERNEL)
def test_nothing_is_read_before_it_is_written_or_written_while_it_is_read(tokens, horizon):
    """Two nodes that are not one behind the other share no address one of them writes, but where they have rows of their own."""
    nodes, b, _, host = _record(tokens, horizon=horizon)
    sizes, accesses, behind = P.buffers(horizon), _accesses(), []
    for name, after, _ in nodes:                           # all that has ended before a node reads
        behind.append(set(after).union(*(behind[node] for node in after)))
    assert behind[-1] == set(range(len(nodes) - 1))        # the actions leave behind everything
    ends, last = {address: name for name, address in b.items()}, {}
    memory = sorted(ends)

    def buffer(address):
        name = ends[max((base for base in memory if base <= address), default=memory[0])]
        return name if b[name] <= address < b[name] + sizes[name] else None

    def apart(one, other):
        names = {nodes[one][0], nodes[other][0]}
        if names <= {"prefix_ffn_up_17", "prefix_ffn_up_14", "prefix_ffn_up_16", "prefix_ffn_up_units"} and len(names) == 2:
            return True                                    # other columns, see the plan
        first = [nodes[i][2].get("first_tile", 0) for i in (one, other)]
        return first[0] != first[1]                        # the other picture's tiles, or the words'
    written_first, seen = set(), collections.Counter()
    for i, (name, _, arguments) in enumerate(nodes):
        reads, writes = accesses[name]
        for parameter in reads | writes:
            address = arguments[parameter]
            where = buffer(address)
            if where is None:                              # a weight, or the host's memory
                assert parameter in reads or address in (host["actions"], host["done"]), (name, parameter)
                continue
            for other, wrote in last.get(address, []):
                if parameter in writes or wrote:
                    assert other in behind[i] or apart(i, other), (nodes[other][0], name, parameter)
                    seen[other in behind[i]] += 1
            if parameter in reads and not any(wrote for _, wrote in last.get(address, [])):
                written_first.add(where)
        for parameter in reads | writes:
            if buffer(arguments[parameter]):
                last.setdefault(arguments[parameter], []).append((i, parameter in writes))
    # what a call reads before it has written it: the noise and the tokens, which came with one copy
    assert written_first == {"inputs"} and seen[True] > 1000 and seen[False] > 100


@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("tokens, following", [(20, 20), (200, 1), (1, 200)])
def test_sums_are_cleared_before_they_are_written_and_not_before_they_are_read(tokens, following, horizon):
    writers, readers = {"squares", "output_stats"}, {"input_squares", "input_stats"}
    clears = {"clear_sums_of", "clear_prefix_sums", "clear_stats", "clear_counts"}
    clean, written, cleared_in, first = set(), set(), collections.Counter(), True
    for prompt in (tokens, following, following):
        nodes, b, _, _ = _record(prompt, horizon=horizon)
        sums = [b[name] for name in P.BUFFERS if name.endswith(("squares", "stats"))]
        counters = {b["v_counts"], b["v_counts"] + P.V_COUNTS, b["l_counts"]}
        if first:                                          # the very first call finds zeros
            clean, first = {(address, view) for address in sums for view in (0, 1)} | {(c, 0) for c in counters}, False

        def slots(name, arguments, address):               # the two pictures have halves of the vision tower's
            if address not in (b["v_attention_squares"], b["v_ffn_squares"]):
                return {(address, 0)}
            return {(address, arguments["first_tile"] // 16)} if "first_tile" in arguments else {(address, 0), (address, 1)}
        for name, _, arguments in nodes:
            mine = {kind: set().union(*(slots(name, arguments, arguments[p]) for p in parameters & arguments.keys()))
                    for kind, parameters in (("read", readers), ("write", writers | {"counts"}), ("clear", clears))}
            assert mine["read"] <= written, name
            assert not mine["clear"] & (mine["read"] | mine["write"]), name
            together = name == "prefix_words"              # rows of its own beside the pictures'
            assert mine["write"] <= (clean | written if together or name == "vision_end" else clean), name
            clean = (clean | mine["clear"]) - mine["write"]
            written = (written - mine["clear"]) | mine["write"]
            cleared_in.update([name] * bool(mine["clear"]))
    expert = P.Layout(tokens, horizon).expert
    assert set(cleared_in) >= {"vision_pictures", "vision_qkv", "vision_attention", "vision_ffn_up", "prefix_qkv_6x4",
                               "prefix_attention", *(f"{expert}_{part}" for part in ("attention_output", "ffn_down", "encode"))}


@pytest.mark.parametrize("horizon", HORIZONS)
def test_the_expert_is_handed_the_layer_and_step_it_is_in(horizon):
    steps, own = 3, horizon == P.HORIZON
    nodes, b, w, _ = _record(20, steps, horizon=horizon)
    noise = b["inputs"] + P.NOISE_AT
    first, = (i for i, (_, _, arguments) in enumerate(nodes) if noise in arguments.values())
    assert nodes[first][0] == ("expert_start" if own else "copy") and nodes[first][2]["x" if own else "output"] == b["a_x"]
    launches = iter([(name, arguments) for name, _, arguments in nodes[first + 1:] if name.startswith("expert_")])
    rows = {} if own else {"rows": horizon}

    def expect(name, *sites, **arguments):
        got_name, got = next(launches)
        assert got_name == (name if own else name.replace("expert_", "expert_rows_"))
        for site in sites:
            arguments.update(site)
        assert {n: got[n] for n in arguments} == arguments, name
    for step in w["expert"]["steps"]:
        expect("expert_encode", w["expert"]["encode"], x=b["a_x"], output_scale=step["layers"][0]["scale"])
        for i, (layer, style) in enumerate(zip(w["expert"]["layers"], step["layers"])):
            keys, last = b["a_keys"] + i * 23 * 32 * 256, i == P.LAYERS - 1
            expect("expert_qkv", layer["qkv"], style["qkv"])
            expect("expert_attention_weights", rows, key=keys, key_scale=b["a_key_scale"] + i * 23 * 32 * 4, prefix=532,
                   scale=pytest.approx(math.log2(math.e) / 16))
            expect("expert_attention_values_17", value=b["a_values"] + i * 23 * 32 * 256)
            expect("expert_attention_output", layer["output"], style["output"])
            expect("expert_ffn_up", layer["up"], style["up"])
            expect("expert_ffn_down_last" if last else "expert_ffn_down", layer["down"], style["down"],
                   output_scale=step["scale"] if last else step["layers"][i + 1]["scale"])
        expect("expert_decode", rows, weight=w["expert"]["decode"], bias=step["bias"], x=b["a_x"], dt=pytest.approx(-1 / steps))
    assert [name for name, _ in launches] == ([] if own else ["expert_rows_to_host"])
    assert nodes[-1][2]["input"] == b["a_x"] and nodes[-1][2]["count"] * 4 == horizon * P.ACTION_VALUES


def test_the_quantizer_finds_what_can_be_said_exactly():
    from flash_rt.frontends.torch._pi05_fused_nvfp4_weights import _Largest, _scale_values, quantize_nvfp4
    g = torch.Generator().manual_seed(0)
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])

    def said(codes, scales, unit):
        return values[(codes & 7).long()] * (1 - 2 * (codes >> 3).float()) * _scale_values(scales).repeat_interleave(16, 1) * unit
    codes = torch.randint(0, 16, (64, 256), generator=g)
    codes[:, ::16] = 7                                     # every block has its largest value: 6
    scales = torch.randint(8, 0x7c, (64, 16), generator=g).to(torch.uint8)
    scales[0, 0] = 0x7e                                    # 448
    weight = said(codes, scales, 1 / 1024)
    got = quantize_nvfp4(weight)
    assert torch.equal(said(*got), weight) and got[2] == 1 / 1024
    x = torch.randn(64, 256, generator=g)
    error = [(said(*quantize_nvfp4(x, tries)) - x).square().sum(1) for tries in (2, 17)]
    assert (error[1] <= error[0] * (1 + 1e-6)).all() and error[1].sum() < 0.95 * error[0].sum()

    largest = _Largest()
    largest.see(a=torch.tensor([-3.0]), b=torch.tensor([512.0]), c=torch.zeros(1))
    largest.see(a=torch.tensor([2.0]))
    gains = largest.gains()
    assert gains["a"] == 128 and gains["b"] == 1 and math.isfinite(gains["c"])


def _frontend(**attributes):
    """A frontend that has loaded nothing."""
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4
    fe = object.__new__(Pi05TorchFrontendRtxFusedNvfp4)
    fe._lifecycle_lock, fe._reload_failed = threading.RLock(), False
    for name, value in {"calibrated": False, "current_prompt_len": 0, **attributes}.items():
        setattr(fe, name, value)
    return fe


@pytest.mark.parametrize("options", [{"num_views": 3}, {"chunk_size": 65}, {"chunk_size": 0}, {"vision_pool_factor": 2}, {"cache_frames": 2},
                                     {"vision_num_layers": 20}, {"vision_num_layers": 0}, {"state_prompt_mode": "fixed"},
                                     {"num_steps": 0}])
def test_other_shapes_are_refused_before_anything_is_made(options):
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4
    with pytest.raises(ValueError, match=next(iter(options))):
        Pi05TorchFrontendRtxFusedNvfp4("/nowhere", **options)


def test_the_other_way_with_prompt_lengths_is_refused_from_the_environment_too(monkeypatch):
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4
    monkeypatch.setenv("FLASHRT_PI05_STATE_PROMPT_MODE", "fixed")
    with pytest.raises(ValueError, match="state_prompt_mode='exact'"):
        Pi05TorchFrontendRtxFusedNvfp4("/nowhere")


@pytest.mark.parametrize("state", [None, np.zeros(8, np.float32)])
def test_a_long_prompt_is_not_cut_with_or_without_a_state(state):
    from flash_rt.frontends.torch import pi05_rtx_fused_nvfp4 as frontend
    fe = _frontend(_weights=types.SimpleNamespace(vocabulary=10))
    with patch.object(frontend, "_prompt_token_ids", lambda text, max_len, state: [1] * min(150, max_len)):
        fe.set_prompt("a long one", state=state)
    assert fe.current_prompt_len == 150 and fe._tokens.sum() == 150


def test_weights_from_a_mapping_are_copies():
    from flash_rt.frontends.torch._pi05_fused_nvfp4_weights import Checkpoint
    head, table = ("paligemma_with_expert.paligemma." + name for name in ("lm_head.weight", "model.language_model.embed_tokens.weight"))
    given = {"action_in_proj.bias": torch.ones(4, dtype=torch.float32), head: torch.ones(2, 4, dtype=torch.bfloat16)}
    checkpoint = Checkpoint(given, torch.device("cpu"))
    bias, words = checkpoint("action_in_proj.bias"), checkpoint.token_table()
    for tensor in given.values():
        tensor.zero_()
    assert (bias == 1).all() and (words == 1).all()
    # Where there are two tables, training has gone on with this one
    assert (Checkpoint({**given, table: torch.full((2, 4), 3.0)}, torch.device("cpu")).token_table() == 3).all()


def test_the_patch_embedding_is_exact():
    from flash_rt.frontends.torch._pi05_fused_nvfp4_weights import Weights
    g = torch.Generator().manual_seed(0)
    weight, bias = torch.randn(1152, 3, 14, 14, generator=g) * 0.04 + 0.02, torch.randn(1152, generator=g)
    position, patches = torch.randn(256, 1152, generator=g), torch.randint(0, 256, (512, 3, 14, 14), generator=g)
    made = object.__new__(Weights)
    made._kept = []
    made._patch_embedding(weight, bias, position)
    codes, scales, table = made._kept                      # back from the order the kernel reads them in
    high, low = codes.double().view(144, 21, 2, 8, 4, 2, 4).permute(2, 0, 3, 1, 5, 4, 6).reshape(2, 1152, 14 * 48)
    scales, table = scales.double().permute(0, 2, 1, 3).flatten(), table.double().permute(1, 4, 2, 0, 5, 3, 6).reshape(512, 1152)
    pixels = F.pad((patches - 128).permute(0, 2, 3, 1).flatten(2), (0, 6)).flatten(1).double()
    got = pixels @ (high * 256 + low).T * scales + table
    want = (patches.double() / 127.5 - 1).flatten(1) @ weight.double().flatten(1).T + bias + position.repeat(2, 1)
    assert float((got - want / 8).abs().max()) < 1e-3      # what rounding the table to FP16 leaves


def test_calls_out_of_order_are_refused():
    fe, picture = _frontend(), np.zeros((224, 224, 3), np.uint8)
    with pytest.raises(RuntimeError, match="not calibrated"):
        fe.infer({"image": picture, "wrist_image": picture})
    with pytest.raises(RuntimeError, match="set_prompt must be called before"):
        fe.calibrate([{"image": picture, "wrist_image": picture}])
    with pytest.raises(RuntimeError, match="not kept"):
        _frontend(current_prompt_len=5, _checkpoint=None).calibrate([{}])
    with pytest.raises(ValueError, match="at least one"):
        fe.warm_state_prompt_buckets("x", [])


@pytest.mark.parametrize("percentile", [99.0, 0.0, 101.0, math.nan, None])
def test_a_percentile_is_refused_not_passed_over(percentile):
    """The calibration takes the largest value. With 100, or no percentile at all, the next thing missing is the prompt."""
    from flash_rt.api import VLAModel
    fe, observations = _frontend(), [{}, {}]
    for calibrate in (fe.calibrate, VLAModel(fe, framework="torch").calibrate):
        with pytest.raises(ValueError, match="percentile must be 100.0"):
            calibrate(observations, percentile=percentile)
        for taken in ({}, {"percentile": 100}, {"percentile": 99.9}):
            with pytest.raises(RuntimeError, match="set_prompt must be called before"):
                calibrate(observations, **taken)
    with pytest.raises(ValueError, match="percentile must be 100.0"):           # also where there is nothing left to do
        _frontend(calibrated=True, current_prompt_len=5).calibrate(observations, percentile=percentile)


def test_the_option_selects_the_frontend(monkeypatch):
    from flash_rt import _extensions
    from flash_rt.api import load_model
    from flash_rt.frontends.torch import pi05_rtx, pi05_rtx_fp16, pi05_rtx_fused_nvfp4
    from flash_rt.frontends.torch._pi05_rtx_precision import resolve_precision
    built = []
    monkeypatch.setattr(_extensions, "require", lambda *a, **k: None)

    def stand_in(name, original):
        class Frontend:
            __signature__ = inspect.signature(original)

            def __init__(self, checkpoint_dir, **options):
                built.append((name, options))
        return Frontend

    def load(**options):
        with patch.object(pi05_rtx_fused_nvfp4, "Pi05TorchFrontendRtxFusedNvfp4",
                          stand_in("fused", pi05_rtx_fused_nvfp4.Pi05TorchFrontendRtxFusedNvfp4)), \
                patch.object(pi05_rtx, "Pi05TorchFrontendRtx", stand_in("tiers", pi05_rtx.Pi05TorchFrontendRtx)), \
                patch.object(pi05_rtx_fp16, "Pi05TorchFrontendRtxFP16",
                             stand_in("fp16", pi05_rtx_fp16.Pi05TorchFrontendRtxFP16)):
            load_model("x", config="pi05", framework="torch", hardware="rtx_sm120", num_views=2, **options)
        return built[-1]
    monkeypatch.delenv("FLASHRT_PI05_KERNEL_MODE", raising=False)
    assert load(use_fp4=True)[0] == "tiers"
    name, requested = load(pi05_lite="compact")
    assert name == "fused" and requested["pi05_lite"] == "compact"
    with pytest.raises(ValueError, match="pi05_lite"):
        load(pi05_lite="compact", use_fp16=True)
    with pytest.raises(ValueError, match="rtx_sm120"):
        load_model("x", config="pi05", hardware="rtx_sm89", pi05_lite="compact")
    with pytest.raises(ValueError, match="Pi0.5"):
        load_model("x", config="pi0", hardware="rtx_sm120", pi05_lite="compact")
    with pytest.raises(ValueError, match="torch"):
        load_model("x", framework="jax", hardware="rtx_sm120", pi05_lite="compact")
    with pytest.raises(ValueError, match="num_steps"):
        load(pi05_lite="compact", num_steps=10)
    monkeypatch.setenv("FLASHRT_PI05_KERNEL_MODE", "lite")
    name, requested = load(use_fp4=True)
    assert name == "fused" and requested["pi05_lite"] == os.path.join("x", "lite")
    assert load(pi05_lite="override")[1]["pi05_lite"] == "override"
    with pytest.raises(ValueError, match="num_steps"):
        load(use_fp4=True, num_steps=6)
    monkeypatch.setenv("FLASHRT_PI05_KERNEL_MODE", "fused")
    name, options = load(use_fp4=True)
    assert name == "fused" and options["num_views"] == 2 and "prefix_precision" not in options
    assert "pi05_lite" not in options
    assert load(use_fp4=True, num_steps=10)[1]["num_steps"] == 10
    assert load(use_fp4=True, use_fp16=True, use_fp8=False)[0] == "fp16"
    assert load(use_fp4=False)[0] == "tiers"               # which then says what is missing:
    with pytest.raises(ValueError, match="Pi05TorchFrontendRtxFusedNvfp4"):
        resolve_precision(None, None, None, os.environ)


def test_lite_has_one_public_policy(tmp_path):
    from flash_rt import load_model
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4, _FusedFrontend

    for entry in (load_model, Pi05TorchFrontendRtxFusedNvfp4):
        assert not {"lite_store", "plan_a", "plan_a_stage", "adaptive_readout", "adaptive_window",
                    "denoise_schedule"}.intersection(inspect.signature(entry).parameters)
        for steps in (3, 4, 6, 10):
            with pytest.raises(ValueError, match="num_steps"):
                entry("ck", pi05_lite=tmp_path, num_steps=steps)
    with pytest.raises(ValueError, match="on-disk"):
        Pi05TorchFrontendRtxFusedNvfp4("ck", pi05_lite=tmp_path, weights={})
    for path in (tmp_path / "lite.pt", tmp_path / "heads/manifest.json", tmp_path / "heads/readout.npz"):
        with pytest.raises(FileNotFoundError, match=path.name):
            Pi05TorchFrontendRtxFusedNvfp4("ck", pi05_lite=tmp_path)
        path.parent.mkdir(exist_ok=True)
        path.touch()
    with patch.object(_FusedFrontend, "__init__", return_value=None) as build:
        Pi05TorchFrontendRtxFusedNvfp4("ck", pi05_lite=tmp_path)
    options = build.call_args.kwargs
    assert options["denoise_schedule"] == "adaptive" and options["adaptive_window"] == 5
    assert options["adaptive_readout"] == tmp_path / "heads" and options["lite_store"] == tmp_path / "lite.pt"
    assert options["num_steps"] is None


def test_the_benchmark_has_the_pipeline():
    path = ROOT / "tools" / "bench_pi05_e2e.py"
    spec = importlib.util.spec_from_file_location("bench_pi05_e2e_fused", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    given = ["--checkpoint", "ckpt", "--observations", "frames.npz", "--output", "result.json"]
    args = bench.parse_args(given + ["--kernel-mode", "fused", "--every", "33", "--stay-awake"])
    assert bench.frontend_options(args) == {"num_views": 2} and args.every == 33
    args = bench.parse_args(given + ["--kernel-mode", "fused", "--chunk-size", "50"])
    assert bench.frontend_options(args) == {"num_views": 2, "chunk_size": 50}
    flags = given + ["--kernel-mode", "lite", "--lite-dir", "bundle"]
    lite = bench.parse_args(flags + ["--stay-awake"])
    assert lite.stay_awake and bench.frontend_options(lite) == {"num_views": 2, "pi05_lite": pathlib.Path("bundle")}
    assert not lite.no_state_prompt and not bench.parse_args(flags + ["--state-in-prompt"]).no_state_prompt
    assert bench.parse_args(flags + ["--no-state-prompt"]).no_state_prompt
    with pytest.raises(SystemExit):
        bench.parse_args(flags + ["--no-state-prompt", "--state-in-prompt"])
    for refused in (["--kernel-mode", "lite"], ["--lite-dir", "bundle"],
                    ["--kernel-mode", "fused", "--lite-dir", "bundle"], ["--decoder-kernel", "lite"],
                    ["--stay-awake"], ["--stay-awake", "--kernel-mode", "mega"],
                    ["--kernel-mode", "fused", "--profile", "skinny"],
                    ["--kernel-mode", "lite", "--lite-dir", "bundle", "--profile", "nvfp4"]):
        with pytest.raises(SystemExit):
            bench.parse_args(given + refused)


# ── on SM120, random weights ──

_VOCABULARY = 512
_MODEL, _EXPERT = "paligemma_with_expert.paligemma.", "paligemma_with_expert.gemma_expert.model."
_VISION, _LANGUAGE = _MODEL + "model.vision_tower.vision_model.", _MODEL + "model.language_model."


def _needs_sm120():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 required")
    if not hasattr(pytest.importorskip("flash_rt.flash_rt_kernels"), "pi05_fused_nvfp4_kernels"):
        pytest.skip("built without -DGPU_ARCH=120 -DFLASHRT_ENABLE_PI05_FUSED_NVFP4=ON")


def _checkpoint_shapes():
    out = {}

    def linear(name, n, k, bias=True):
        out[f"{name}.weight"] = (n, k)
        if bias:
            out[f"{name}.bias"] = (n,)
    out[_VISION + "embeddings.patch_embedding.weight"] = (1152, 3, 14, 14)
    out[_VISION + "embeddings.patch_embedding.bias"] = (1152,)
    out[_VISION + "embeddings.position_embedding.weight"] = (256, 1152)
    for name in [f"encoder.layers.{i}.layer_norm{n}" for i in range(27) for n in (1, 2)] + ["post_layernorm"]:
        out[f"{_VISION}{name}.weight"] = out[f"{_VISION}{name}.bias"] = (1152,)
    for i in range(27):
        layer = f"{_VISION}encoder.layers.{i}."
        for x in ("q_proj", "k_proj", "v_proj", "out_proj"):
            linear(f"{layer}self_attn.{x}", 1152, 1152)
        linear(layer + "mlp.fc1", 4304, 1152), linear(layer + "mlp.fc2", 1152, 4304)
    linear(_MODEL + "model.multi_modal_projector.linear", 2048, 1152)
    out[_MODEL + "lm_head.weight"] = (_VOCABULARY, 2048)
    for i in range(18):
        for model, width, ffn in ((_LANGUAGE, 2048, 16384), (_EXPERT, 1024, 4096)):
            layer = f"{model}layers.{i}."
            for x, n in (("q", 2048), ("k", 256), ("v", 256)):
                linear(f"{layer}self_attn.{x}_proj", n, width, False)
            linear(layer + "self_attn.o_proj", width, 2048, False), linear(layer + "mlp.down_proj", width, ffn, False)
            linear(layer + "mlp.gate_proj", ffn, width, False), linear(layer + "mlp.up_proj", ffn, width, False)
            for norm in ("input_layernorm", "post_attention_layernorm"):
                if model == _LANGUAGE:
                    out[f"{layer}{norm}.weight"] = (width,)
                else:
                    linear(f"{layer}{norm}.dense", 3 * width, width)
    linear(_EXPERT + "norm.dense", 3 * 1024, 1024)
    linear("action_in_proj", 1024, 32), linear("action_out_proj", 32, 1024)
    linear("time_mlp_in", 1024, 1024), linear("time_mlp_out", 1024, 1024)
    return out


class _Checkpoint(collections.abc.Mapping):
    """Random weights by the converted checkpoint's names and shapes, made whenever they are asked for."""

    def __init__(self, seed=0):
        self.shapes, self.seed = _checkpoint_shapes(), seed

    def __iter__(self):
        return iter(self.shapes)

    def __len__(self):
        return len(self.shapes)

    def __getitem__(self, name):
        shape = self.shapes[name]
        g = torch.Generator(device="cuda").manual_seed(zlib.crc32(name.encode()) + self.seed)
        x = torch.randn(shape, generator=g, device="cuda", dtype=torch.float32)
        if "lm_head" in name:
            return x / 45                                  # by sqrt(2048) in the model
        if len(shape) == 1:
            vision_norm = "layer_norm" in name or "post_layernorm" in name
            x = 1 + 0.2 * x if vision_norm and name.endswith("weight") else 0.1 * x
            if name.endswith("layernorm.dense.bias"):      # the expert's scales, shifts and gates: far from each other's
                apart = torch.tensor([0.3, 0.3, 1.0], dtype=torch.float32, device="cuda").repeat_interleave(1024)
                x += apart * (-1 if "post_attention" in name else 1)
            return x
        if "norm" in name:                                 # what gives the expert's scales, shifts and gates
            return x * 0.3 * shape[1] ** -0.5
        if name.startswith(_VISION) and any(part in name for part in ("embeddings", "out_proj", "fc2")):
            x += 0.1                                       # a mean over the residual's columns, which no LayerNorm sees
        if "q_proj" in name:                               # scores that differ
            x *= 3 if _EXPERT in name else 2
        if any(part in name for part in ("out_proj", "o_proj", "fc2", "down_proj")):       # a layer adds less than there is
            x *= 0.3
        return x * (1 if "position" in name else x[0].numel() ** -0.5)


def _rope(x, first=0):
    """x [.., rows, 256] turned by the positions from ``first`` on, as the checkpoint has the columns."""
    frequency = 1e4 ** -(torch.arange(0, 256, 2, device="cuda").double() / 256)
    angle = ((first + torch.arange(x.shape[-2], device="cuda").double())[:, None] * frequency).float()
    a, b = x.chunk(2, -1)
    return torch.cat([a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()], -1)


def _rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


class _Reference:
    """The model in FP32 from the checkpoint's tensors."""

    def __init__(self, get):
        self.get = get

    def w(self, name):
        return self.get[name].float()

    def linear(self, x, name, bias=True):
        return F.linear(x, self.w(f"{name}.weight"), self.w(f"{name}.bias") if bias else None)

    def gated(self, x, layer):
        return self.linear(F.gelu(self.linear(x, layer + "mlp.gate_proj", False), approximate="tanh")
                           * self.linear(x, layer + "mlp.up_proj", False), layer + "mlp.down_proj", False)

    @staticmethod
    def attend(q, k, v, **options):
        out = F.scaled_dot_product_attention(q, k, v, **options).transpose(-2, -3)
        return out.reshape(*out.shape[:-2], -1)

    def image_tokens(self, pictures, joined=False):
        def norm(x, name):
            return F.layer_norm(x, (1152,), self.w(f"{name}.weight"), self.w(f"{name}.bias"), 1e-6)
        x = (torch.from_numpy(np.stack(pictures)).cuda().float() / 127.5 - 1).permute(0, 3, 1, 2)
        patch = _VISION + "embeddings.patch_embedding."
        x = F.conv2d(x, self.w(patch + "weight"), self.w(patch + "bias"), stride=14).flatten(2).transpose(1, 2)
        x = x + self.w(_VISION + "embeddings.position_embedding.weight")
        for i in range(27):
            layer = f"{_VISION}encoder.layers.{i}."
            h = norm(x, layer + "layer_norm1")
            q, k, v = (self.linear(h, f"{layer}self_attn.{t}_proj").view(1 if joined else 2, -1, 16, 72).transpose(1, 2)
                       for t in "qkv")
            x = x + self.linear(self.attend(q, k, v).view(x.shape), layer + "self_attn.out_proj")
            up = F.gelu(self.linear(norm(x, layer + "layer_norm2"), layer + "mlp.fc1"), approximate="tanh")
            x = x + self.linear(up, layer + "mlp.fc2")
        return self.linear(norm(x, _VISION + "post_layernorm"), _MODEL + "model.multi_modal_projector.linear").view(512, 2048)

    def keys_values(self, pictures, ids, joined=False, causal=False, keys_at=0, queries_at=0):
        """[18, rows, 256] of both."""
        words = self.w(_MODEL + "lm_head.weight")[torch.from_numpy(ids).cuda()] * math.sqrt(2048)
        x, keys, values = torch.cat([self.image_tokens(pictures, joined), words]), [], []
        for i in range(18):
            layer = f"{_LANGUAGE}layers.{i}."
            h = _rms(x) * (1 + self.w(layer + "input_layernorm.weight"))
            q, k, v = (self.linear(h, f"{layer}self_attn.{t}_proj", False).view(len(x), -1, 256).transpose(0, 1) for t in "qkv")
            q, k = _rope(q, queries_at), _rope(k, keys_at)
            keys.append(k[0]), values.append(v[0])
            x = x + self.linear(self.attend(q, k.expand_as(q), v.expand_as(q), is_causal=causal), layer + "self_attn.o_proj", False)
            x = x + self.gated(_rms(x) * (1 + self.w(layer + "post_attention_layernorm.weight")), layer)
        return torch.stack(keys), torch.stack(values)

    def actions(self, keys, values, noise, steps=None, position=0, own=True, widths=None):
        """The denoising from the prefix's keys and values. ``steps``: the times they take, of :data:`STEPS`."""
        x, rows = torch.from_numpy(noise).cuda(), keys.shape[1]
        for j, step in enumerate(range(STEPS) if steps is None else steps):
            time_ = (1 - step / STEPS) * 2 * math.pi / (4e-3 * 1e3 ** torch.linspace(0, 1, 512, device="cuda").double())
            t = torch.cat([time_.sin(), time_.cos()]).float()
            t = F.silu(self.linear(F.silu(self.linear(t, "time_mlp_in")), "time_mlp_out"))
            h = self.linear(x, "action_in_proj")
            for i in range(18):
                layer = f"{_EXPERT}layers.{i}."
                scale, shift, gate = self.linear(t, layer + "input_layernorm.dense").chunk(3)
                n = _rms(h) * (1 + scale) + shift
                q, k, v = (self.linear(n, f"{layer}self_attn.{a}_proj", False).view(len(x), -1, 256).transpose(0, 1) for a in "qkv")
                q, k = _rope(q, rows + position), _rope(k, rows + position)
                k, v = (torch.cat([a, b[0]] if own else [a]).expand(8, -1, -1) for a, b in ((keys[i], k), (values[i], v)))
                h = h + gate * self.linear(self.attend(q, k, v), layer + "self_attn.o_proj", False)
                scale, shift, gate = self.linear(t, layer + "post_attention_layernorm.dense").chunk(3)
                h = h + gate * self.gated(_rms(h) * (1 + scale) + shift, layer)
            scale, shift, _ = self.linear(t, _EXPERT + "norm.dense").chunk(3)
            velocity = self.linear(_rms(h) * (1 + scale) + shift, "action_out_proj")
            x = x - (velocity if widths is None else velocity * widths[j]) / STEPS
        return x


class _Rounded(_Reference):
    """The same with the expert's weights and the operands of its products rounded to NVFP4: how far that alone takes the
    actions, on weights where nothing is redundant. The more actions see each other, the further."""

    def __init__(self, get):
        super().__init__(get)
        self.rounded = {}

    @staticmethod
    def operand(x):
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device="cuda")
        blocks = x.reshape(-1, 16)
        scale = blocks.abs().amax(1, keepdim=True).clamp_min(1e-20) / 6
        nearest = (blocks.abs()[..., None] / scale[..., None] - levels).abs().argmin(-1)
        return (levels[nearest] * scale * blocks.sign()).view(x.shape)

    def linear(self, x, name, bias=True):
        if not name.startswith(_EXPERT + "layers") or "layernorm" in name:
            return super().linear(x, name, bias)
        if name not in self.rounded:
            from flash_rt.frontends.torch._pi05_fused_nvfp4_weights import _scale_values, quantize_nvfp4
            codes, scales, unit = quantize_nvfp4(self.w(f"{name}.weight"))
            values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device="cuda")[(codes & 7).long()]
            self.rounded[name] = values * (1 - 2 * (codes >> 3).float()) * _scale_values(scales).repeat_interleave(16, 1) * unit
        return F.linear(self.operand(x), self.rounded[name])


def _frame(seed=0, tokens=20, horizon=P.HORIZON):
    g = np.random.default_rng(seed)
    pictures = [np.kron(g.integers(0, 256, (16, 16, 3), np.uint8), np.ones((14, 14, 1), np.uint8)) for _ in range(2)]
    return {"image": pictures[0], "wrist_image": pictures[1]}, g.integers(0, _VOCABULARY, tokens), \
        g.standard_normal((horizon, 32)).astype(np.float32)


def _statistics():
    """A folder with norm statistics that leave the actions' first seven values as they are."""
    folder = tempfile.TemporaryDirectory()
    limits = {"q01": [-1.0] * 32, "q99": [1.0] * 32, "mean": [0.0] * 32, "std": [1.0] * 32}
    (pathlib.Path(folder.name) / "norm_stats.json").write_text(json.dumps({"norm_stats": {"state": limits, "actions": limits}}))
    return folder


def _make(steps=STEPS, seed=0, schedule="uniform", horizon=P.HORIZON):
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import _FusedFrontend
    with _statistics() as folder:
        fe = _FusedFrontend(folder, chunk_size=horizon, num_steps=steps, weights=_Checkpoint(seed), denoise_schedule=schedule)
    observation, ids, _ = _frame()
    fe._set_tokens(ids)
    fe.calibrate([observation])
    return fe


@pytest.fixture(scope="module")
def policy():
    _needs_sm120()
    return _make()


@pytest.fixture(scope="module")
def of_fifty():
    _needs_sm120()
    return _make(horizon=50)


@pytest.fixture(params=["policy", "of_fifty"])
def either(request):
    return request.getfixturevalue(request.param)


def _actions(fe):
    """What the last call has left in the device's memory, before anything is un-normalised."""
    return fe._buffers["a_x"].view(torch.float32)[:32 * fe.chunk_size].view(-1, 32).clone()


def _call(fe, frame):
    """The raw actions."""
    observation, ids, noise = frame
    fe._set_tokens(ids)
    fe.infer(observation, noise=noise)
    return _actions(fe)


def _keys_values(fe, rows):
    """[18, rows, 256] of both as the expert has them, in the order the checkpoint has the columns."""
    b, steps = fe._buffers, -(-rows // 32)

    def codes(name):                                       # [..][8 words][4 bytes]: a word's place by its number
        x = b[name].view(torch.int8).view(18, P.MAX_STEPS * 32 * 256)[:, :steps * 32 * 256].float()
        return x.view(18, -1, 8, 4)
    # keys: [8 of them][32 columns][key][word: sixteen columns by its first bit, four of them by the rest]
    keys = codes("a_keys").view(18, steps * 4, 8, 8, 4, 2, 4).permute(0, 1, 3, 2, 5, 4, 6).reshape(18, steps * 32, 256)
    # values: [8 columns][32 keys][column][word: sixteen keys by its first bit, four of them by the rest]
    values = codes("a_values").view(18, 32, steps, 8, 4, 2, 4).permute(0, 2, 5, 4, 6, 1, 3).reshape(18, steps * 32, 256)
    scales = [b[name].view(torch.float32).view(18, -1)[:, :steps * 32, None] for name in ("a_key_scale", "a_value_scale")]
    keys, values = ((x * scale)[:, :rows] for x, scale in zip((keys, values), scales))
    return torch.cat([keys[..., 0::2], keys[..., 1::2]], -1), values


def _error(got, want):
    return (got - want).flatten(-2).norm(dim=-1) / want.flatten(-2).norm(dim=-1)


def _share(got, want, wrong):
    """How much of the way from ``want`` to ``wrong`` the kernels have gone: 0 for those that do as the reference does, 1 for
    those that make the mistake. Four bits a value are too few on Gaussian weights to tell by the error alone, but what they
    add points anywhere."""
    way = (wrong - want).flatten(-2)
    assert (way.norm(dim=-1) > 0.002 * want.flatten(-2).norm(dim=-1)).all()
    return ((got - want).flatten(-2) * way).sum(-1) / way.square().sum(-1)


@torch.no_grad()
def test_no_kernel_goes_past_a_buffer():
    """In a process of its own: a kernel that did would take the CUDA context with it. In front of the tests that share a
    frontend, which takes as much memory again."""
    _needs_sm120()
    run = subprocess.run([sys.executable, __file__], capture_output=True, text=True, timeout=600,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))})
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    assert "nothing went past" in run.stdout and "awake at exit: False" in run.stdout, run.stdout[-3000:]


def _call_at_the_edge():
    """Calls, launch by launch, with every buffer, weight and table at the end of a mapping of its own: behind it (up to the
    alignment of 256 bytes) and in front of the mapping there is no memory."""
    from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as weights
    from flash_rt.frontends.torch import pi05_rtx_fused_nvfp4 as frontend
    from flash_rt.runtime.kernel_launch import check, driver
    page, u64, size_t, count, kept = 2 << 20, ctypes.c_uint64, ctypes.c_size_t, 0, []
    weakref.finalize(weights, lambda: print("awake at exit:", kept[0]._host.awake))       # behind those made after it
    torch.cuda.init()
    torch.zeros(1).cuda()
    # CUmemAllocationProp (pinned, on device 0) and CUmemAccessDesc (device 0, read and write)
    kind, access = (ctypes.c_int * 8)(1, 0, 1, 0), (ctypes.c_int * 3)(1, 0, 3)

    def at_the_end(tensor):
        nonlocal count
        count += 1
        used = tensor.numel() * tensor.element_size()
        size, room, memory = -(-used // page) * page, u64(), u64()
        check(driver().cuMemAddressReserve(ctypes.byref(room), size_t(size + 2 * page), size_t(0), u64(0), u64(0)), "a")
        check(driver().cuMemCreate(ctypes.byref(memory), size_t(size), kind, u64(0)), "b")
        check(driver().cuMemMap(u64(room.value + page), size_t(size), size_t(0), memory, u64(0)), "c")
        check(driver().cuMemSetAccess(u64(room.value + page), size_t(size), access, size_t(1)), "d")
        start = room.value + page + (size - used) // 256 * 256
        storage = torch._C._construct_storage_from_data_pointer(start, torch.device("cuda:0"), used)
        placed = torch.empty(0, dtype=tensor.dtype, device="cuda").set_(storage, 0, tensor.shape)
        return placed.copy_(tensor)
    for name in ("_keep", "_scale"):
        keep = getattr(weights.Weights, name)
        setattr(weights.Weights, name, lambda self, tensor, keep=keep: keep(self, at_the_end(tensor.contiguous())))
    tables = weights.prompt_tables
    frontend.prompt_tables = lambda *a: {name: at_the_end(t.contiguous()) for name, t in tables(*a).items()}
    zeros = torch.zeros
    launch, launched = Kernel.launch, set()

    def launch_and_wait(self, stream, **arguments):
        launch(self, stream, **arguments)
        check(driver().cuStreamSynchronize(ctypes.c_void_p(stream)), self.name)
        launched.add(self.name)
    Kernel.launch = launch_and_wait

    def edged(*size, **options):
        made = zeros(*size, **options)
        return at_the_end(made) if options.get("dtype") is torch.uint8 else made
    with patch.object(frontend.torch, "zeros", edged):
        made = [_make(), _make(horizon=P.MAX_HORIZON)]
    for i, tokens in enumerate(EVERY_KERNEL):
        for fe in made:
            got = _call(fe, _frame(i, tokens, fe.chunk_size))
            _one_at_a_time(fe)
            assert torch.equal(_actions(fe), got), (tokens, fe.chunk_size)
    every = P.KERNELS.keys() | P.EXPERT_ROWS.keys()
    assert launched >= every, every - launched
    fe.stay_awake()
    kept.append(fe)                                        # and the process ends with its thread running
    print(f"{count} tensors, nothing went past one")


def _one_at_a_time(fe, launches=None):
    """The launches of the last call again, without a graph; or handed to ``launches``."""
    from flash_rt.runtime.kernel_graph import StreamLaunches
    layout, stream, host = P.Layout(fe.current_prompt_len, fe.chunk_size), fe._stream.cuda_stream, fe._host
    tables = {name: t.data_ptr() for name, t in fe._prompt_pipeline_cache[layout.rows - 512][1].items()}
    P.policy(launches or StreamLaunches(stream), fe._kernels, {name: t.data_ptr() for name, t in fe._buffers.items()},
             fe._arguments, tables, layout,
             host={"inputs": host.input_address(0), "actions": host.output_address, "done": host.done_address})
    torch.cuda.synchronize()


@torch.no_grad()
def test_keys_and_values_follow_the_reference(policy):
    reference = _Reference(_Checkpoint())
    for seed, tokens in ((0, 20), (1, 149), (2, 200)):     # the frame it was calibrated on; other pictures and prompts
        frame = observation, ids, _ = _frame(seed, tokens)
        _call(policy, frame)
        got, pictures = _keys_values(policy, 512 + tokens), list(observation.values())
        want = reference.keys_values(pictures, ids)
        for name, a, b in zip(("keys", "values"), got, want):
            of_words, of_pictures = _error(a[:, 512:], b[:, 512:]), _error(a[:, :512], b[:, :512])
            assert float(of_words[0]) < 0.17 and float(of_words.max()) < 0.32, (name, of_words)       # one product, and all
            assert float(of_pictures.max()) < 0.36, (name, of_pictures)
        for change in ({"joined": True}, {"causal": True}, {"keys_at": 1}, {"queries_at": 1}):
            wrong = reference.keys_values(pictures, ids, **change)
            for i, name in enumerate(("keys", "values")):
                first = 0 if "joined" in change or "keys_at" in change and name == "keys" else 1     # layer the mistake shows in
                share = _share(got[i][first:], want[i][first:], wrong[i][first:])
                assert float(share.abs().max()) < 0.35, (name, change, share)


@torch.no_grad()
def test_actions_follow_the_reference(either):
    reference, rounded = _Reference(_Checkpoint()), _Rounded(_Checkpoint())
    for seed, tokens in ((0, 20), (1, 149), (2, 200)):
        frame = _, _, noise = _frame(seed, tokens, either.chunk_size)
        got, prefix = _call(either, frame), _keys_values(either, 512 + tokens)
        want, start = reference.actions(*prefix, noise), torch.from_numpy(noise).cuda()
        nearest = rounded.actions(*prefix, noise)
        error, of_rounding = (float(_error(x - start, want - start)) for x in (got, nearest))
        assert error < 1.25 * of_rounding, (tokens, error, of_rounding)
        assert either.chunk_size > 10 or error < 0.32      # a scale, shift or gate of the other norm: over 0.43
        for change in ({"steps": (0, 0)}, {"steps": (1, 1)}, {"position": 1}, {"own": False}):
            wrong = reference.actions(*prefix, noise, **change)
            share, of_rounding = (float(_share(x, want, wrong)) for x in (got, nearest))
            assert abs(share - of_rounding) < 0.25, (change, share, of_rounding)          # of 320 values, or 1600


@torch.no_grad()
def test_every_action_sees_every_action_and_no_row_behind_them(of_fifty):
    fe = of_fifty
    rows, noise = fe._buffers["a_x"].view(torch.float32).view(P.MAX_HORIZON, 32), _frame(0, 20, 50)
    want = _call(fe, noise)
    assert not rows[50:].any()
    rows[50:] = torch.randn(P.MAX_HORIZON - 50, 32, device="cuda") * 100         # nobody clears them, and nobody reads them
    torch.cuda.synchronize()
    try:
        assert torch.equal(_call(fe, noise), want)
    finally:
        rows[50:] = 0
        torch.cuda.synchronize()
    for row in range(50):
        moved = noise[2].copy()
        moved[row] *= -1
        changed = (_call(fe, (*noise[:2], moved)) != want).any(1)
        assert changed.all(), (row, (~changed).nonzero().flatten().tolist())


@torch.no_grad()
def test_ten_actions_come_out_the_same_from_the_kernels_for_any_number(policy):
    with patch.object(P, "HORIZON", 0):                    # then ten is another number
        other = _make(horizon=10)
        assert "expert_rows_qkv" in other._kernels and "expert_qkv" not in other._kernels
        got = {tokens: _call(other, _frame(tokens, tokens, 10)) for tokens in EVERY_KERNEL}
    for tokens in EVERY_KERNEL:
        assert torch.equal(_call(policy, _frame(tokens, tokens)), got[tokens]), tokens


@torch.no_grad()
@pytest.mark.parametrize("horizon", [1, 16, 17, 64])
def test_any_number_of_actions(horizon):
    _needs_sm120()
    fe, frame = _make(horizon=horizon), _frame(1, 30, horizon)
    got, noise = _call(fe, frame), torch.from_numpy(frame[2]).cuda()
    assert got.shape == (horizon, 32) and torch.equal(_call(fe, frame), got)
    want, rounded = (kind(_Checkpoint()).actions(*_keys_values(fe, 542), frame[2]) for kind in (_Reference, _Rounded))
    assert float(_error(got - noise, want - noise)) < 1.25 * float(_error(rounded - noise, want - noise))


@torch.no_grad()
def test_every_row_of_the_prompt_is_seen_and_none_behind_it(either):
    """One of 700 keys is too little for an error to tell. Made a hundred times as large, it takes some of the 80 rows of
    probabilities for itself, or the kernel has not seen it."""
    b, stream = either._buffers, either._stream.cuda_stream
    scales = {name: b[f"a_{name}_scale"].view(torch.float32).view(18, -1)[17] for name in ("key", "value")}
    for tokens in EVERY_KERNEL:
        observation, ids, noise = _frame(0, tokens, either.chunk_size)
        rows, last = 512 + tokens, []
        _call(either, (observation, ids, noise))
        _one_at_a_time(either, types.SimpleNamespace(add=lambda kernel, after=(), grid=None, **arguments: last.append(
            (kernel, grid, arguments)) if re.match("expert_(rows_)?attention_(weights|values)", kernel.name) else None))

        def output(row=None, **larger):
            before = {name: scales[name][row].item() for name in larger}
            for name, by in larger.items():
                scales[name][row] *= by
            torch.cuda.synchronize()
            for kernel, grid, arguments in last[-2:]:              # of the last layer and step: what they read is still there
                kernel.launch(stream, grid=grid, **arguments)
            either._stream.synchronize()
            for name, scale in before.items():
                scales[name][row] = scale
            return b["a_output_operand"].clone()
        as_it_was = output()
        for row in {*range(0, rows, 61), 511, 512, rows - 2, rows - 1}:
            alone = output(row, key=100)
            assert not torch.equal(alone, as_it_was) and not torch.equal(output(row, key=100, value=2), alone), (tokens, row)
        for row in range(rows, -(-rows // 32) * 32):
            assert torch.equal(output(row, key=100, value=2), as_it_was), (tokens, row)

        keys = _keys_values(either, rows)[0]                       # and in the language model every row sees the last one
        ids[-1] = (ids[-1] + 1) % _VOCABULARY
        _call(either, (observation, ids, noise))
        assert not torch.equal(_keys_values(either, rows)[0][:, :-1], keys[:, :-1]), tokens


def test_what_infer_gives_is_what_the_graph_has_written(either):
    observation, ids, noise = _frame(3, 40, either.chunk_size)
    raw = _call(either, (observation, ids, noise)).cpu().numpy()
    from flash_rt.core.utils.actions import unnormalize_actions
    out = either.infer(observation, noise=noise, return_noise=True)
    assert out["actions"].shape == (either.chunk_size, 7) and out["actions"].dtype == np.float32
    assert (out["actions"] == unnormalize_actions(raw, either.norm_stats)[:, :7]).all() and (out["noise"] == noise).all()


def test_replays_and_launches_one_at_a_time_give_the_same_bits(either):
    frames = [_frame(i, 20, either.chunk_size) for i in range(2)]
    want = [_call(either, f) for f in frames]
    assert not torch.equal(*want)
    for i in range(150):
        assert torch.equal(_call(either, frames[i % 2]), want[i % 2]), i
    _call(either, frames[0])
    _one_at_a_time(either)
    assert torch.equal(_actions(either), want[0])


def test_prompts_of_other_lengths_in_between_change_nothing(either):
    """All lengths share the buffers, so a call may find what a longer or shorter one has left there."""
    lengths = [1, 200, 16, 17, 33, 64, 65, 97, 129, 149, 161, 176, 192, 193]
    frames = {tokens: _frame(tokens, tokens, either.chunk_size) for tokens in lengths}
    want = {tokens: _call(either, frame) for tokens, frame in frames.items()}
    assert all(x.isfinite().all() for x in want.values())
    order = np.random.default_rng(0).permutation(np.repeat(lengths, 12))
    for tokens in order:
        assert torch.equal(_call(either, frames[tokens]), want[tokens]), tokens
    # Nor does anything else, but in what is cleared behind its use and in what has parts no kernel ever writes
    zeros = re.compile("squares|stats|counts|records|v_queries|a_own_value|a_x")
    for name, buffer in either._buffers.items():
        if not zeros.search(name):
            buffer.random_(0, 256)
    torch.cuda.synchronize()                               # a call does not wait for what others do to its buffers
    for tokens in lengths:
        assert torch.equal(_call(either, frames[tokens]), want[tokens]), tokens


def test_calls_from_other_threads_and_with_the_core_kept_awake(policy):
    frame = observation, _, noise = _frame(0)
    _call(policy, frame)
    want = policy.infer(observation, noise=noise)["actions"]
    noises = [_frame(seed)[2] for seed in range(4)]        # each thread's own: none gets the answer to another's call
    alone, got = [policy.infer(observation, noise=x)["actions"] for x in noises], [[] for _ in noises]
    threads = [threading.Thread(target=lambda i=i: got[i].extend(
        policy.infer(observation, noise=noises[i])["actions"] for _ in range(20))) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert all(len(mine) == 20 and all((x == a).all() for x in mine) for mine, a in zip(got, alone))
    policy.stay_awake()
    try:
        with pytest.raises(RuntimeError, match="already awake"):
            policy.stay_awake()
        for i in range(40):
            assert (policy.infer(observation, noise=noise)["actions"] == want).all(), i
            if i % 10 == 0:
                time.sleep(0.02)
    finally:
        policy.sleep()
    policy.sleep()
    assert not policy._host.awake and (policy.infer(observation, noise=noise)["actions"] == want).all()
    for _ in range(50):                                    # ended by several threads at once
        policy.stay_awake()
        threads = [threading.Thread(target=policy.sleep) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not policy._host.awake


def test_the_core_kept_awake_is_the_caller_s_and_free_for_others(policy):
    def idle_threads():
        return [t for t in map(int, os.listdir("/proc/self/task")) if os.sched_getscheduler(t) == os.SCHED_IDLE]
    frame = observation, _, noise = _frame(0)
    _call(policy, frame)
    cores, before = os.sched_getaffinity(0), idle_threads()
    policy.stay_awake()
    try:
        thread, = set(idle_threads()) - set(before)
        for core in sorted(cores)[:3]:                     # the caller moves; the thread goes with its next call
            os.sched_setaffinity(0, {core})
            policy.infer(observation, noise=noise)
            end = time.monotonic() + 10                    # what else runs on the core goes first
            while os.sched_getaffinity(thread) != {core} and time.monotonic() < end:
                time.sleep(0.001)
            assert os.sched_getaffinity(thread) == {core}
    finally:
        os.sched_setaffinity(0, cores)
        policy.sleep()
    end = time.monotonic() + 10                            # /proc lists a thread a moment longer than it runs
    while thread in idle_threads() and time.monotonic() < end:
        time.sleep(0.001)
    assert thread not in idle_threads()


def test_the_kinds_of_arrays_pictures_and_noise_come_in(policy):
    observation, ids, noise = _frame(0)
    policy._set_tokens(ids)
    pictures, want = list(observation.values()), policy.infer(observation, noise=noise)["actions"]
    for given in ({"images": pictures}, {"images": [torch.from_numpy(p) for p in pictures]},
                  {"image": np.asfortranarray(pictures[0]), "wrist_image": pictures[1][::-1].copy()[::-1]}):
        assert (policy.infer(given, noise=noise)["actions"] == want).all()
    for given in (torch.from_numpy(noise), torch.from_numpy(noise).cuda(), noise.astype(np.float64), np.asfortranarray(noise)):
        assert (policy.infer(observation, noise=given)["actions"] == want).all()
    rounded = torch.from_numpy(noise).bfloat16()
    assert (policy.infer(observation, noise=rounded)["actions"] ==
            policy.infer(observation, noise=rounded.float().numpy())["actions"]).all()
    for device in ("cpu", "cuda"):
        got = [policy.infer(observation, generator=torch.Generator(device).manual_seed(s))["actions"] for s in (1, 1, 2)]
        assert (got[0] == got[1]).all() and (got[0] != got[2]).any()
    torch.manual_seed(5)
    first = policy.infer(observation, return_noise=True)
    torch.manual_seed(5)
    assert (policy.infer(observation)["actions"] == first["actions"]).all()
    assert (first["noise"] == torch.randn(10, 32, generator=torch.Generator().manual_seed(5)).numpy()).all()

    for bad, says in (({"images": pictures * 2}, "expected 2 pictures, got 4"),
                      ({"images": [p.astype(np.float32) for p in pictures]}, "uint8 pictures"),
                      ({"images": [p[:200] for p in pictures]}, r"\[224, 224, 3\], got uint8 \[200, 224, 3\]")):
        with pytest.raises(ValueError, match=says):
            policy.infer(bad, noise=noise)
    with pytest.raises(ValueError, match="noise must have shape"):
        policy.infer(observation, noise=noise[:5])
    with pytest.raises(ValueError, match="not both"):
        policy.infer(observation, noise=noise, generator=torch.Generator())
    for bad, says in (([_VOCABULARY], "0 to 511 expected"), ([-1], "0 to 511 expected"), ([], "1 to 200 tokens"),
                      (np.zeros(201, np.int64), "1 to 200 tokens")):
        with pytest.raises(ValueError, match=says):
            policy._set_tokens(bad)
    assert (policy.infer(observation, noise=noise)["actions"] == want).all()                 # what was refused left nothing


def test_infer_reads_nothing_back_from_the_device(policy):
    """What comes from host memory goes to the graph by way of page-locked memory, and the actions come back the same way."""
    from torch.utils._python_dispatch import TorchDispatchMode
    observation, ids, noise = _frame(0)
    policy._set_tokens(ids)
    seen = []

    class Operations(TorchDispatchMode):
        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            seen.append(str(function))
            return function(*args, **(kwargs or {}))
    with Operations(), patch.object(torch.cuda, "synchronize", side_effect=AssertionError("waits for the device")):
        policy.infer(observation, noise=noise)
    assert not seen


@torch.no_grad()
def test_calibration_sets_powers_of_two_and_holds_for_other_frames(policy):
    def every(tree):
        return [y for x in (tree.values() if isinstance(tree, dict) else tree) for y in every(x)] \
            if isinstance(tree, (dict, list)) else [tree]
    gains = every(policy.gains)
    assert policy._checkpoint is None                      # a model in memory is not kept alive
    assert len(gains) == 27 * 6 + 1 + 17 * 6 + 2 and all(math.log2(g).is_integer() for g in gains)
    policy.calibrate([_frame(7)[0]])                       # says that it has been done, and does nothing
    assert every(policy.gains) == gains

    other = _make()                                        # all of it again, in another place
    frame = _frame(5, 60)
    assert every(other.gains) == gains and torch.equal(_call(other, frame), _call(policy, frame))


@torch.no_grad()
def test_calibration_sees_what_the_model_computes():
    _needs_sm120()
    from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as weights
    observation, ids, _ = _frame(1, 30)
    pictures, seen, gains = list(observation.values()), [], weights._Largest.gains
    with patch.object(weights._Largest, "gains", lambda self: seen.append(dict(self)) or gains(self)):
        weights.measure(weights.Checkpoint(_Checkpoint(), torch.device("cuda")), [(np.stack(pictures), ids)])
    keys, _ = _Reference(_Checkpoint()).keys_values(pictures, ids)
    assert len(seen) == 27 + 1 + 18
    for largest, key in zip(seen[-18:], keys):             # behind all of the vision tower and the layers in front
        assert largest["k"] == pytest.approx(float(key.abs().max()), rel=1e-3)


def test_what_the_caller_has_pytorch_set_to_changes_nothing(policy):
    frame, seeded = _frame(5, 60), lambda: torch.Generator().manual_seed(1)
    want, own = _call(policy, frame), policy.infer(frame[0], generator=seeded())["actions"]
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
            other = _make()
            got = _call(other, frame).clone()
            assert (other.infer(frame[0], generator=seeded())["actions"] == own).all()
    finally:
        torch.set_default_dtype(before)
    assert other.gains == policy.gains and torch.equal(got, want) and torch.equal(_call(other, frame), want)
    assert all(map(torch.equal, other._weights._kept, policy._weights._kept))


def test_a_prompt_whose_graph_cannot_be_made_leaves_the_one_before(policy):
    from flash_rt.runtime.kernel_graph import KernelGraph
    observation, ids, noise = _frame(0)
    policy._set_tokens(ids)
    want, tokens = policy.infer(observation, noise=noise)["actions"], 77
    policy._prompt_pipeline_cache.pop(tokens, None)
    with patch.object(KernelGraph, "build", side_effect=RuntimeError("out of memory")), pytest.raises(RuntimeError):
        policy._set_tokens(np.ones(tokens, np.int64))
    assert policy.current_prompt_len == ids.size and tokens not in policy._prompt_pipeline_cache
    assert (policy.infer(observation, noise=noise)["actions"] == want).all()
    policy._set_tokens(np.ones(tokens, np.int64))
    assert (policy.infer(observation, noise=noise)["actions"] != want).any()


@torch.no_grad()
def test_six_step_tail_cuda_graph_matches_individual_launches_and_the_reference():
    _needs_sm120()
    fe = _make(None, schedule="035789")
    assert fe._num_steps == 6
    assert [s["dt"] for s in fe._arguments["expert"]["steps"]] == [-0.3, -0.2, -0.2, -0.1, -0.1, -0.1]
    reference = _Reference(_Checkpoint())
    for seed, tokens in ((0, 20), (1, 149)):
        frame = _frame(seed, tokens)
        got = _call(fe, frame)
        _one_at_a_time(fe)
        assert torch.equal(_actions(fe), got)
        assert torch.equal(_call(fe, frame), got)
        prefix, noise = _keys_values(fe, 512 + tokens), torch.from_numpy(frame[2]).cuda()
        with patch.dict(globals(), STEPS=10):
            want = reference.actions(*prefix, frame[2], steps=(0, 3, 5, 7, 8, 9), widths=(3, 2, 2, 1, 1, 1))
        assert float(_error(got - noise, want - noise)) < 0.32


@pytest.mark.parametrize("steps", [1, 5])
def test_any_number_of_denoising_steps(steps):
    _needs_sm120()
    import gc
    fe = _make(steps)
    frame = _frame(0)
    got = _call(fe, frame)
    assert torch.equal(_call(fe, frame), got)
    reference, prefix, noise = _Reference(_Checkpoint()), _keys_values(fe, 532), torch.from_numpy(frame[2]).cuda()
    with torch.no_grad(), patch.dict(globals(), STEPS=steps):
        assert float(_error(got - noise, reference.actions(*prefix, frame[2]) - noise)) < 0.32
    del fe
    gc.collect()
    torch.cuda.empty_cache()


# ── with a checkpoint ──

@pytest.mark.skipif(not os.path.isdir(CHECKPOINT), reason="needs PI05_LIBERO_PYTORCH_CHECKPOINT")
@pytest.mark.parametrize("schedule, horizon", [("uniform", 10), ("035789", 10), ("uniform", 50)])
@torch.no_grad()
def test_close_to_the_model_in_fp32_on_real_frames(schedule, horizon):
    """Calibrated on the first frame, without the state in the prompt and with it."""
    _needs_sm120()
    from safetensors import safe_open
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import _FusedFrontend
    with np.load(FRAMES, allow_pickle=False) as data:
        frames = [({"image": data[f"img_{i}"], "wrist_image": data[f"wrist_{i}"]}, data[f"state_{i}"])
                  for i in range(int(data["n"]))]
    with safe_open(os.path.join(CHECKPOINT, "model.safetensors"), "pt", device="cuda") as file:
        reference = _Reference({name: file.get_tensor(name) for name in file.keys()})
    fe = _FusedFrontend(CHECKPOINT, chunk_size=horizon, denoise_schedule=schedule)
    prompt = "pick up the black bowl and place it on the plate"
    fe.set_prompt(prompt)
    fe.calibrate(frames[0][0])
    noise = torch.randn(horizon, 32, generator=torch.Generator().manual_seed(2026)).numpy()
    low, high = (np.asarray(fe.norm_stats["state"][name], np.float32)[:8] for name in ("q01", "q99"))
    first = fe.infer(frames[0][0], noise=noise)["actions"]
    for with_state in (False, True):
        errors = []
        for observation, state in frames:
            fe.set_prompt(prompt, state=(state - low) / (high - low + 1e-6) * 2 - 1 if with_state else None)
            ids = fe._tokens[:fe.current_prompt_len].astype(np.int64)
            got = _call(fe, (observation, ids, noise))
            with patch.dict(globals(), STEPS=10):
                want = reference.actions(*reference.keys_values(list(observation.values()), ids), noise)
            errors.append(float((got - want)[:, :7].abs().mean()))
        print(with_state, len(ids), errors)
        assert np.mean(errors) < 0.03, (with_state, errors)
    fe.set_prompt(prompt)
    assert np.array_equal(fe.infer(frames[0][0], noise=noise)["actions"], first)


if __name__ == "__main__":
    _call_at_the_edge()
