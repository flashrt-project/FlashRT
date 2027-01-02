"""The fused GR00T N1.7 pipeline (``pipeline_rtx_fused``, ``GrootN17TorchFrontendRtxFused``).

Without a GPU: the kernel sources and the launch table agree, and a built library has what the sources say; the graph of
a call launches every kernel with exactly its parameters, clears a norm's statistics before they are written and leaves
them alone while they are read, and hands every launch of the vision tower the tile words of the one in front; the resize
table is the evaluation transform's; shapes the kernels are not made for are refused before anything is made; the option
selects the frontend.

On SM120 and SM121 (built with that GPU_ARCH and -DFLASHRT_ENABLE_GROOT_N17_FUSED=ON), with random weights made as they are read: the
backbone's features, the cross layers' keys and values and the actions against an FP32 implementation written from the
checkpoint's names, and the measures see what they should (a view that sees the other one, no causal mask, no DeepStack,
another step's constants, a key too few); the picture entry equals the ``pixel_values`` one bit for bit, as do graph
replays, launches one at a time and calls of the thread that stays awake; ``infer`` only copies and does not wait for the
device; token ids outside the vocabulary are not looked up, and those of another layout give no actions; values from host
memory become BF16 as PyTorch makes them; and with every buffer at the end of a mapping of its own no kernel goes past one.

With FLASHRT_GROOT_N17_CHECKPOINT and GROOT_N17_FRAMES (see test_groot_n17_image_embeds_from_pixels.py): close to the
NVFP4 frontend on real frames.
"""

import collections
import collections.abc
import ctypes
import inspect
import math
import os
import pathlib
import re
import subprocess
import sys
import time
import weakref
import zlib
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from flash_rt.models.groot_n17 import pipeline_rtx_fused as P  # noqa: E402
from flash_rt.runtime.kernel_graph import _Early, early  # noqa: E402
from flash_rt.runtime.kernel_launch import Kernel, Tensor, parse_parameters  # noqa: E402

CKPT, FRAMES = os.environ.get("FLASHRT_GROOT_N17_CHECKPOINT"), os.environ.get("GROOT_N17_FRAMES")
STEPS, TEXT = 2, (5, 3, 13)                               # denoising steps; text tokens around the two image runs
ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES, SHARED = ROOT / "csrc/kernels/groot_n17/sm120", ROOT / "csrc/kernels/fused_sm120"


def _registered():
    """{name: (parameter list, threads per block as written)} from the sources."""
    found = {}
    for path in sorted(SOURCES.glob("*.cu")):
        for name, threads, parameters in re.findall(r"^FUSED_KERNEL\((\w+), ([^,]+),\s*(.*?)\)\s*\{", path.read_text(),
                                                    re.S | re.M):
            assert name not in found, name
            found[name] = parameters, threads
    return found


def _parts():
    """{INT8 kernel: the blocks that divide the K of one of its tiles} from the sources."""
    found = {}
    for path in sorted(SOURCES.glob("*.cu")):
        text, parts = path.read_text(), {"Int8Defaults": 1}
        for shape, base, body in re.findall(r"^struct (\w+) : (\w+) \{(.*?)\};", text, re.S | re.M):
            own = re.search(r"\bPARTS = (\d+)", body)
            parts[shape] = int(own[1]) if own else parts.get(base, 1)
        found.update((name, parts[shape]) for name, shape in
                     re.findall(r"^FUSED_KERNEL\((\w+), Int8Product<(\w+)>::THREADS", text, re.M))
    return found


def _waiting_kernels():
    """The kernels that wait for the launch in front, themselves or in a function they call."""
    text = "\n".join(path.read_text() for path in (*sorted(SOURCES.glob("*.cu*")), *sorted(SHARED.glob("*.cuh"))))
    bodies = re.findall(r"^(?:FUSED_FN [^\n(]*?\b|FUSED_KERNEL\()(\w+)[(,]([^\n]*\}$|.*?^\})", text, re.S | re.M)
    kernels, waiting = _registered().keys(), set()
    while True:
        calls = "|".join([r"\bwait_for_predecessor\(\);", r"\bp\.wait\(",
                          *(rf"\b{name}(?:<[^;(]*>)?\(" for name in waiting - kernels)])
        more = {name for name, _ in bodies} - {name for name, body in bodies if not re.search(calls, body)}
        if more == waiting:
            return waiting & kernels
        waiting = more


# ── without a GPU ──

def test_the_launch_table_has_every_kernel():
    registered = _registered()
    assert registered.keys() == P.KERNELS.keys()
    for name, (_grid, block, _shared, tensors) in P.KERNELS.items():
        parameters, threads = registered[name]
        assert {n for n, kind in parse_parameters(parameters).items() if kind == "tensor"} == set(tensors), name
        assert not threads.isdigit() or int(threads) == block, name


def test_the_blocks_of_a_product_cover_its_outputs_and_rows():
    def cover(blocks, size, whole):                        # all of it, and no block too many
        return (blocks - 1) * size < whole <= blocks * size
    products, parts = 0, _parts()
    for name, (grid, _block, _shared, tensors) in P.KERNELS.items():
        if "weight" in tensors:                            # INT8: a block's box of the weight is its outputs, of the operand its rows
            launches = P.TAP_PIECES if name.startswith("tap_") else 1
            pictures = P.VIEWS if re.match("vit_(?!patch)|merger_", name) else 1
            assert grid[0] % parts[name] == 0, name
            assert cover(grid[0] // parts[name] * launches, tensors["weight"].box[1], tensors["weight"].rows), name
            assert cover(grid[1] * pictures, tensors["input"].box[1], tensors["input"].rows), name
            products += 1
    text = (SOURCES / "groot_n17_fused_action.cu").read_text()                          # NVFP4: the shapes in the source
    numbers = {"kActionWidth": P.A_WIDTH, "kActionHead": P.A_HEAD}
    for line in re.findall(r"^constexpr int (.*?);", text, re.M):
        for number, value in re.findall(r"(\w+) = ([\w *]+)(?:, |$)", line):
            numbers[number] = eval(value, {}, numbers)
    shapes = {shape: {n: eval(value, {}, numbers) for n, value in re.findall(r"\b([A-Z_]+) = ([\w *]+)[,;]", body)
                      if n in ("N", "TILE_M", "TILE_N", "WARPS", "ROWS")}
              for shape, body in re.findall(r"^struct (\w+) : ActionProduct \{(.*?)^\};", text, re.S | re.M)}
    kernels = dict(re.findall(r"^FUSED_KERNEL\((\w+), Nvfp4Product<(\w+)>::THREADS", text, re.M))
    kernels.update(dit_cross_attention_kv64="Query", dit_cross_attention_kv128="Query")
    for name, shape in kernels.items():
        (across, _, down), block, s = *P.KERNELS[name][:2], shapes[shape]
        assert cover(across, s["TILE_N"], s["N"]) and cover(down, s["TILE_M"], s["ROWS"]), name
        assert block == s["WARPS"] * 32, name
        products += 1
    assert products == 19 + 8


def test_blocks_that_wait_for_each_other_start_together():
    """Those that divide a tile's K."""
    divided = {name for name, parts in _parts().items() if parts > 1}
    assert divided == {"vit_ffn_down", "llm_ffn_down", "llm_ffn_down_deepstack", "vlsa_ffn_down", "vlsa_ffn_down_last"}
    for name in divided:
        assert P.KERNELS[name][0][2] == 1, name


def test_the_library_has_the_kernels_of_the_sources():
    fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
    if not hasattr(fvk, "groot_n17_fused_kernels"):
        pytest.skip("built without the fused kernels")
    got, want = fvk.groot_n17_fused_kernels(), _registered()
    assert got.keys() == want.keys()
    for name, (parameters, threads) in got.items():
        assert parse_parameters(parameters) == parse_parameters(want[name][0]), name
        assert threads == P.KERNELS[name][1], name
    with pytest.raises(KeyError):
        fvk.groot_n17_fused_kernel_handle("no such kernel")


def test_a_library_without_the_kernels_is_refused(monkeypatch):
    import types
    import flash_rt
    from flash_rt.runtime.kernel_launch import load_kernel
    library = types.SimpleNamespace()
    monkeypatch.setitem(vars(flash_rt), "flash_rt_kernels", library)
    with pytest.raises(RuntimeError, match="FLASHRT_ENABLE_GROOT_N17_FUSED=ON; this one has no action_decode_in, "):
        P.load_kernels()
    library.groot_n17_fused_kernels = lambda: {name: None for name in P.KERNELS if name != "copy"}
    with pytest.raises(RuntimeError, match="this one has no copy$"):
        P.load_kernels()
    with pytest.raises(ValueError, match="blocks of 256 threads, not 128"):
        load_kernel("copy", *_registered()["copy"][:1], 256, handle=None, grid=(1, 1, 1), block=128)


def test_parameter_lists():
    assert parse_parameters("TENSOR input, const float* bias, uint32_t rows,\n   float eps, char* output") == {
        "input": "tensor", "bias": "pointer", "rows": "uint32_t", "eps": "float", "output": "pointer"}
    with pytest.raises(ValueError, match="scale: no way to pass a 'double'"):
        parse_parameters("char* output, double scale")


class _Recorder:
    """Stands in for the graph: keeps every node, and checks its arguments against the kernel's parameters."""

    def __init__(self):
        self.nodes = []
        registered = _registered()
        self.kernels = {name: Kernel(name, None, parse_parameters(registered[name][0]), grid, block, shared, tensors)
                        for name, (grid, block, shared, tensors) in P.KERNELS.items()}

    def add(self, kernel, *, after=(), grid=None, **arguments):
        assert arguments.keys() == kernel.parameters.keys(), kernel.name
        for name, kind in kernel.parameters.items():
            assert isinstance(arguments[name], tuple) <= (kind == "tensor"), (kernel.name, name)
        return self._node(kernel.name, after, arguments)

    def add_captured(self, launch, *, stream, after=()):
        assert not any(isinstance(node, _Early) for node in after)
        return self._node(launch, after, {})

    def _node(self, name, after, arguments):
        assert all(node < len(self.nodes) for node in after)
        self.nodes.append((name, [(int(node), isinstance(node, _Early)) for node in after], arguments))
        return len(self.nodes) - 1


class _Addresses(dict):
    """A made-up address for every name asked for; lists and dicts of them where the pipeline indexes further."""

    def __init__(self, count, shape=None):
        self.count, self.shape = count, shape or {}

    def __missing__(self, key):
        make = self.shape.get(key, lambda: next(self.count))
        self[key] = value = make()
        return value


def _record(steps=4, text=21, source="host"):
    count = iter(range(1 << 24, 1 << 50, 1 << 24))

    def new():
        return next(count)

    def many(n, make=new):
        return lambda: [make() for _ in range(n)]
    pair, stats = (lambda: {"norm_c1": new(), "norm_c2": new()}), re.compile(r"_stats$")
    product = lambda *names: lambda: {n: new() for n in ("weight", "weight_scale", *names)}  # noqa: E731
    normed, plain = product("norm_c1", "norm_c2"), product("bias")
    site = lambda: {n: new() for n in ("weight", "weight_sf", "weight_gs", "bias")}  # noqa: E731

    def layer(qkv, up):
        return lambda: {"norm1": new(), "norm2": new(), "qkv": qkv(), "o": plain(), "ffn_up": up(), "ffn_down": plain()}
    norm = lambda: {"norm_weight": new(), "norm_bias": new()}  # noqa: E731
    w = _Addresses(count, {
        "vit": many(24, layer(normed, normed)), "llm": many(16, layer(product("head_norm_weight"), product())),
        "vlsa": many(4, layer(normed, normed)), "patch_embed": plain, "vlln": norm, "text_kv": site,
        "mergers": many(4, lambda: {"norm": norm(), "fc1": plain(), "fc2": plain()}),
        **{kind: many(n, site) for kind, n in (("qkv", 16), ("q", 16), ("o", 32), ("ff_up", 32), ("ff_down", 32))},
        "scale_msa": many(steps, many(32)), "attention_norm": many(steps, many(32, pair)), "ffn_norm": many(32, pair),
        "encode_in_bias": many(steps), "decode_in": many(steps), "decode_in_norm": many(steps, pair)})
    b = _Addresses(count, {
        **{f"{x}_{kind}": many(4) for x in "vt" for kind in ("codes", "scales")}, "injected": many(3),
        **{name: many(2) for name in ("v_qkv", "v_values", "v_qkv_scales")},
        "v_partials": many(2), "v_partial_flags": many(2),
        "mergers": many(4, lambda: {"codes": many(2)(), "scales": many(2)()})})
    dims = {"tokens": 128 + text, "text_tokens": text, "image_runs": [5, 72], "steps": steps, "t_rope": new(),
            "text_rows": new(), "image_rows": new(), "vocabulary": _VOCABULARY, "placeholder": 7}
    captured = {name: name for name in ("embed_tokens", "encode_state", "image_kv")}
    g = _Recorder()
    host = {name: new() for name in ("pictures", "state", "noise", "actions", "done")} if source == "host" else None
    end = P.policy(g, g.kernels, b, w, dims, captured, stream=0, host=host, frame=source == "device")
    assert end == len(g.nodes) - 1
    return g.nodes, b, w, {name: address for name, address in b.items() if stats.search(name)}


@pytest.mark.parametrize("steps", [1, 3, 4])
@pytest.mark.parametrize("source", ["host", "device", "again"])
def test_a_call_launches_every_part_once(steps, source):
    nodes, _, _, _ = _record(steps, source=source)
    got = collections.Counter(name for name, _, _ in nodes)
    assert got["vit_attention"] == 2 * 24 and got["vit_qkv"] == 2 * 23 and got["vit_qkv_first"] == 2      # two pictures
    assert got["tap_norm"] == 2 * 3 and got["tap_fc1"] == got["tap_fc2"] == P.TAP_PIECES * 3
    assert got["merger_norm"] == got["merger_fc1"] == got["merger_fc2"] == 2 and got["fetch_weights"] == 2 * 16 + 5
    assert got["llm_attention"] == 16 and got["vlsa_attention"] == 4 and got["llm_ffn_down_deepstack"] == 3
    assert got["dit_ffn_up"] == 32 * steps and got["dit_self_attention"] == 16 * steps
    assert got["dit_cross_attention_kv64"] == got["dit_cross_attention_kv128"] == 8 * steps
    assert got["cross_text_kv"] == 8 and got["copy"] == 3 * (source == "host")
    assert all(got[name] == 1 for name in ("embed_tokens", "encode_state", "image_kv", "clear_tile_words"))
    ends = {"host": {"copy", "pixels", "actions_to_host"}, "again": {"state_to_bf16", "actions_to_fp32"}}
    ends["device"] = ends["again"] | {"pixel_values", "check_token_ids"}
    assert set(P.KERNELS) - set(got) == set().union(*ends.values()) - ends[source]
    assert all(got[name] == 1 for name in ends[source] - {"copy"})


def _ancestors(nodes):
    """Per node the set of nodes that have finished before it may read: through a predecessor it waits for or whose
    output it awaits itself."""
    done = []
    for _, after, _ in nodes:
        done.append(set().union(*(done[node] | {node} for node, _ in after)) if after else set())
    return done


@pytest.mark.parametrize("source", ["host", "device", "again"])
def test_nothing_is_read_before_the_side_branches_have_written_it(source):
    nodes, b, _, _ = _record(source=source)
    done, by = _ancestors(nodes), collections.defaultdict(list)
    for i, (name, _, _) in enumerate(nodes):
        by[name].append(i)

    def behind(reader, *writers):
        assert set(writers) <= done[reader], nodes[reader][0]
    for view in range(2):                                  # a picture's rows of the prompt, behind its own chain
        norm, fc1, fc2 = (by[f"merger_{name}"][view] for name in ("norm", "fc1", "fc2"))
        behind(norm, by["vit_ffn_down"][-2 + view])
        behind(fc1, norm)
        behind(fc2, fc1, by["embed_tokens"][0])
        assert nodes[fc2][2]["row0"] == nodes[fc2][2]["row1"] == [5, 72][view]
        assert nodes[norm][2]["residual"] == b["v_residual"] + view * 256 * 1024 * 2
    behind(by["llm_first_norm"][0], *by["merger_fc2"])
    for t in range(3):
        norms, *products = (by[name][n * t:n * (t + 1)] for name, n in (("tap_norm", 2), ("tap_fc1", 4), ("tap_fc2", 4)))
        behind(by["llm_ffn_down_deepstack"][t], *norms, *products[0], *products[1])
        behind(products[0][0], *norms)
        behind(products[1][0], *products[0])
        for view in range(2):                              # the vision layer behind a tap writes the residual again
            again = by["vit_attention_output"][2 * (P.TAPS[t] + 1) + view]
            assert nodes[again][2]["residual"] == nodes[norms[view]][2]["residual"]
            behind(again, norms[view])
    assert len({nodes[i][2]["output"] for i in by["tap_norm"]}) == 6
    for view in range(2):
        behind(by["vit_qkv_first"][view], by["clear_tile_words"][0], by["vit_patch_embed"][0])
    if source == "host":
        behind(by["vit_patch_embed"][0], by["copy"][0], by["pixels"][0])
        behind(by["encode_state"][0], by["copy"][1])
        behind(by["action_encode_in"][0], by["copy"][2])
    else:
        behind(by["encode_state"][0], by["state_to_bf16"][0])
    if source == "device":
        behind(by["vit_patch_embed"][0], by["pixel_values"][0])
        behind(by["embed_tokens"][0], by["check_token_ids"][0])
    behind(by["action_encode_out"][0], by["encode_state"][0])
    for j in range(8):
        behind(by["dit_cross_attention_kv64"][j], by["cross_text_kv"][j])
        behind(by["dit_cross_attention_kv128"][j], by["image_kv"][0])
    # the actions leave behind everything but the weights on their way into the cache, which nothing waits for
    assert set(range(len(nodes) - 1)) - done[-1] == set(by["fetch_weights"])
    assert not set(by["fetch_weights"]) & set().union(*done)
    # a kernel that may start early waits itself before it reads
    starts_early = {name for name, after, _ in nodes if any(is_early for _, is_early in after)}
    assert len(starts_early) > 30 and starts_early <= _waiting_kernels()


def test_every_launch_of_the_tower_gets_the_words_of_the_one_in_front():
    nodes, b, _, _ = _record()
    chains, words = collections.defaultdict(list), set()
    for name, after, arguments in nodes:
        if "tiles_ready_out" in arguments:
            chains[(arguments["tiles_ready_out"] - b["v_tile_words"]) // P.TILE_WORDS % 2].append((name, after, arguments))
    layer = ["vit_attention", "vit_attention_output", "vit_ffn_up", "vit_ffn_down"]
    for view, chain in chains.items():
        assert [name for name, _, _ in chain] == ["vit_qkv_first", *layer, *["vit_qkv", *layer] * 23]
        assert "tiles_ready_in" not in chain[0][2]         # it waits for the whole launch in front
        for (_, _, front), (_, after, arguments) in zip(chain, chain[1:]):
            assert arguments["tiles_ready_in"] == front["tiles_ready_out"]
            assert nodes[after[0][0]][2] is front and after[0][1]
        words |= {arguments["tiles_ready_out"] for _, _, arguments in chain}
        # what they read and write is the picture's
        rows = {arguments["residual"] - b["v_residual"] for _, _, arguments in chain if "residual" in arguments}
        assert rows == {view * 256 * 1024 * 2}
        projections, attentions = chain[::5], chain[1::5]
        for i, ((_, _, qkv), (_, _, attention)) in enumerate(zip(projections, attentions)):
            assert [attention[n] for n in ("query", "key", "value", "input_scale")] \
                == [qkv[n] for n in ("output", "output", "values", "output_scale")]
            # two sets in turn: a block may be a layer ahead of another. Rows of 2048 codes, columns of values, scales of 16 rows
            assert [qkv["output"] - b["v_qkv"][i % 2], qkv["values"] - b["v_values"][i % 2],
                    qkv["output_scale"] - b["v_qkv_scales"][i % 2]] == [view * 256 * 2048, view * 256, view * 16 * 4]
        for name in ("partials", "partial_flags"):         # shared ones would let one picture's blocks take the other's
            assert {arguments[name] for _, _, arguments in chain if name in arguments} == {b[f"v_{name}"][view]}
    end = b["v_tile_words"] + next(a for name, _, a in nodes if name == "clear_tile_words")["count"] * 128
    assert words == set(range(b["v_tile_words"], end, P.TILE_WORDS)) and len(words) == 2 * 5 * 24


@pytest.mark.parametrize("steps", [1, 2, 3, 4, 7])
def test_statistics_are_cleared_before_written_and_left_alone_while_read(steps):
    nodes, b, _, bases = _record(steps)
    rows = {"v": P.VIEW_PATCHES, "t": P.TOKENS, "s": P.TOKENS, "a": P.ACTION_ROWS}      # vision: a picture's

    def slots(address, kernel=""):                         # (name, picture, number) of the norm; vision kernels outside the
        name = max((n for n, base in bases.items() if base <= address), key=bases.get)        # tower take both pictures'
        at = (address - bases[name]) // (rows[name[0]] * P.STATS_STRIDE)
        if name[0] != "v":
            return [(name, 0, 0 if "end" in name else at)]
        return [(name, view, at // 2) for view in ((0, 1) if kernel == "vit_patch_embed" else (at % 2,))]
    clean, written, last_read = {slot for n in bases for i in range(1 if "end" in n else 5 if n[0] == "a" else 4)
                                 for slot in slots(b[n] + i * rows[n[0]] * (1 + (n[0] == "v")) * P.STATS_STRIDE,
                                                   "vit_patch_embed")}, set(), {}
    for _ in range(2):                                     # a call, and the next one when it has ended
        last_read.clear()
        for name, _, arguments in nodes:
            for read in slots(arguments["input_stats"], name) if "input_stats" in arguments else ():
                assert read in written, name
                last_read[read[0][0], read[1]] = read
            out = slots(arguments["output_stats"], name) if "output_stats" in arguments else []
            for clear in [c for key in ("clear_stats", "clear_end_stats") if key in arguments
                          for c in slots(arguments[key], name)]:
                assert clear not in out and (clear not in written or clear != last_read.get((clear[0][0], clear[1]))), name
                clean.add(clear)
                written.discard(clear)
            assert clean.issuperset(out), name
            clean.difference_update(out)
            written.update(out)


def test_every_action_layer_gets_its_own_weights_constants_and_keys():
    nodes, b, w, _ = _record(3)
    launches = iter([(name, arguments) for name, _, arguments in nodes if name.startswith(("dit_", "action_"))])

    def expect(name, site=None, constants=None, **arguments):
        got_name, got = next(launches)
        assert got_name == name
        for more in (site, constants):
            arguments.update({n: v for n, v in (more or {}).items() if n in got})
        assert {n: got[n] for n in arguments} == arguments, name
    for step in range(3):
        scale = w["scale_msa"][step]
        expect("action_encode_in", input=b["actions"], weight=w["encode_in"], bias=w["encode_in_bias"][step])
        expect("action_encode_out", weight=w["encode_out"], state=b["state_features"], residual=b["a_residual"],
               output_scale=scale[0])
        for li in range(32):
            constants, j = w["attention_norm"][step][li], li // 2
            if li % 2 == 0:
                at = b["image_kv" if j % 2 else "text_kv"] + j // 2 * 2 * 1536 * 2
                expect("dit_cross_attention_kv128" if j % 2 else "dit_cross_attention_kv64", w["q"][j], constants,
                       key=at, value=at + 1536 * 2, kv_rows=128 if j % 2 else 21, kv_stride=16 * 1536)
            else:
                expect("dit_self_qkv", w["qkv"][j], constants)
                expect("dit_self_attention")
            expect("dit_attention_output", w["o"][li], residual=b["a_residual"], output_scale=b["zeros"])
            expect("dit_ffn_up", w["ff_up"][li], w["ffn_norm"][li])
            expect("dit_ffn_down" if li < 31 else "dit_ffn_down_last", w["ff_down"][li], residual=b["a_residual"],
                   **({"output_scale": scale[li + 1]} if li < 31 else {}))
        expect("action_decode_in", constants=w["decode_in_norm"][step], weight=w["decode_in"][step],
               input=b["a_residual"] + 2 * 1536)
        expect("action_decode_out", actions=b["actions"], dt=1 / 3)
    assert next(launches, None) is None
    # keys and values of the text layers: 3072 outputs each of one product, whose codes have half a byte, scales a 16th
    site, products = w["text_kv"], [arguments for name, _, arguments in nodes if name == "cross_text_kv"]
    for j, got in enumerate(products):
        assert got["output"] == b["text_kv"] + j * 3072 * 2 and got["bias"] == site["bias"] + j * 3072 * 2
        assert got["weight"] == site["weight"] + j * 3072 * 1024 and got["weight_gs"] == site["weight_gs"]
        assert got["weight_sf"] == site["weight_sf"] + j * 3072 * 128 and got["out_features"] == 8 * 3072
    assert len(products) == 8


def test_what_is_fetched_ahead_are_the_weights_the_next_launches_read():
    nodes, _, w, _ = _record(2)
    sizes = {"llm_attention_output": 2048 * 2048, "llm_ffn_up": 12288 * 2048, "llm_ffn_down": 2048 * 6144,
             "llm_ffn_down_deepstack": 2048 * 6144, "vlsa_ffn_up": 8192 * 2048}
    seen = collections.Counter()
    for i, (name, _, arguments) in enumerate(nodes):
        coming = [(kernel, got) for kernel, _, got in nodes[i + 1:i + 6]]
        if name == "fetch_weights":
            for what, size in (("whole", 2048), ("part", arguments["part_bytes"])):
                rows = arguments[f"{what}_rows"]
                if rows and arguments[what] == w["image_kv_weight"]:    # a part of the product behind the backbone
                    assert 0 < rows * 2048 < P.CROSS_VALUES * P.L_WIDTH // 2
                    assert {"vlsa_attention", "vlsa_ffn_down_last"} <= {kernel for kernel, _ in coming}
                    seen["image_kv"] += 1
                elif rows:                                 # all rows of a matrix that is read within the layer
                    reader = next(kernel for kernel, got in coming if got.get("weight") == arguments[what])
                    assert rows * 2048 == sizes[reader] and 0 < size <= 2048 and size % 128 == 0
                    seen[reader] += 1
        elif "ffn_weight" in arguments:
            assert next(got for kernel, got in coming if kernel == "dit_ffn_up")["weight"] == arguments["ffn_weight"]
            assert 0 < arguments["ffn_bytes"] <= 2304 and arguments["ffn_bytes"] % 64 == 0
            seen["dit_ffn_up"] += 1
    assert seen == {"llm_attention_output": 16 + 4, "llm_ffn_up": 16, "llm_ffn_down": 13, "llm_ffn_down_deepstack": 3,
                    "vlsa_ffn_up": 4, "image_kv": 1, "dit_ffn_up": 2 * 32}


def test_every_part_gets_its_own_epsilon_and_softmax_scale():
    nodes, *_ = _record()
    seen = set()
    for name, _, arguments in nodes:
        part = name.split("_")[0] if isinstance(name, str) else name
        if "eps" in arguments:
            seen.add((part, "eps"))
            want = {"vit": 1e-6, "tap": 1e-6, "merger": 1e-6, "llm": 1e-6, "vlln": 1e-5, "vlsa": 1e-5, "dit": 1e-5,
                    "action": 1e-5}[part]
            assert arguments["eps"] == want, name
        if "query_scale" in arguments:                     # softmax(q k / sqrt(head)), to base 2
            seen.add((part, "query_scale"))
            head = {"vit": 64, "llm": 128, "vlsa": 64, "dit": 48}[part]
            assert arguments["query_scale"] == pytest.approx(head ** -0.5 * math.log2(math.e), rel=1e-7), name
    assert {part for part, what in seen if what == "query_scale"} == {"vit", "llm", "vlsa", "dit"}
    assert {part for part, what in seen if what == "eps"} >= {"vit", "tap", "merger", "llm", "vlsa", "dit", "action"}


@pytest.mark.parametrize("shapes, says", [
    ({"views": [(1, 16, 16)]}, "2 views"), ({"views": [(1, 16, 16), (1, 18, 16)]}, "256 x 256"),
    ({"image_tokens": 192}, "128 image tokens"), ({"text_tokens": 33}, "1 to 32 text tokens"),
    ({"text_tokens": 0}, "1 to 32 text tokens"), ({"horizon": 16}, "40 actions")])
def test_other_shapes_are_refused(shapes, says):
    with pytest.raises(ValueError, match=says):
        P.check_shapes(**shapes)
    P.check_shapes(views=[(1, 16, 16)] * 2, image_tokens=128, text_tokens=32, horizon=40)


def _aux(text=TEXT, views=2, seed=0, device="cpu"):
    """A frame with random pictures and tokens, and rotary tables of plain positions."""
    g = torch.Generator().manual_seed(seed)
    image = torch.cat([torch.tensor([False] * text[0])] + [
        torch.tensor([True] * 64 + [False] * (text[1 + v] if 1 + v < len(text) else 0)) for v in range(views)])
    angles = torch.arange(len(image))[:, None] * 5e6 ** (-torch.arange(64) / 64)
    angles = torch.cat([angles, angles], -1)[None]
    pictures = torch.randint(0, 256, (views, 256, 256, 3), dtype=torch.uint8, generator=g)
    ids = torch.randint(0, _PLACEHOLDER, (1, len(image)), generator=g)
    return {"pictures": pictures.numpy(), "pixel_values": _pixel_values(pictures),
            "input_ids": ids.masked_fill(image, _PLACEHOLDER),
            "grid_thw": torch.tensor([[1, 16, 16]] * views), "visual_pos_masks": image[None],
            "rope_cos": angles.cos(), "rope_sin": angles.sin(), "state": torch.randn(1, 1, 132, generator=g),
            "noise": torch.randn(1, 40, 132, generator=g)}


def _pixel_values(pictures):
    """What the policy's image processor makes of pictures of the final size: patches in 2 x 2 groups."""
    v = len(pictures)
    x = ((pictures.float() / 255 - 0.5) / 0.5).permute(0, 3, 1, 2).reshape(v, 3, 8, 2, 16, 8, 2, 16)
    x = x.permute(0, 2, 5, 3, 6, 1, 4, 7).reshape(v * 256, 3, 1, 256)
    return x.expand(-1, -1, 2, -1).reshape(v * 256, 1536).contiguous()


def _frontend(**attributes):
    """A frontend that has loaded nothing."""
    from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused
    fe = object.__new__(GrootN17TorchFrontendRtxFused)
    for name, value in {"device": "cpu", **attributes}.items():
        setattr(fe, name, value)
    return fe


@pytest.mark.parametrize("frame, says", [
    ({"text": (5, 3, 40)}, "text tokens"), ({"text": (5, 3, 3), "views": 1}, "views"), ({"runs": 1}, "in one run"),
    ({"drop": "input_ids"}, "input_ids"), ({"input_ids": lambda t: t.repeat(1, 2)}, "input_ids of 149 tokens, got 298"),
    ({"input_ids": lambda t: t.roll(1, -1)}, "image positions"), ({"input_ids": lambda t: t + 9}, "vocabulary"),
    ({"rope_cos": lambda t: t[:, 1:]}, "rope_cos of"), ({"rope_sin": lambda t: t[..., 1:]}, "rope_sin of"),
    ({"pixel_values": lambda t: t[:256]}, "pixel_values of"),
    ({"visual_pos_masks": lambda t: t.repeat(2, 1)}, "one sample")])
def test_set_prompt_refuses_what_it_cannot_run_before_making_anything(frame, says):
    aux = _aux(frame.get("text", TEXT), frame.get("views", 2))
    if "runs" in frame:
        aux["visual_pos_masks"] = aux["visual_pos_masks"].roll(7, -1).sort(-1).values.roll(30, -1)
    aux.pop(frame.get("drop"), None)
    aux.update({name: change(aux[name]) for name, change in frame.items() if name in aux})
    fe = _frontend(_embed_tokens_w=torch.empty(_VOCABULARY, 1))
    before = set(vars(fe))
    with pytest.raises(ValueError, match=says):
        fe.set_prompt(aux=aux)
    assert set(vars(fe)) == before


def test_a_failed_preparation_is_not_picked_up_again():
    fe = _frontend(_embed_tokens_w=torch.empty(_VOCABULARY, 1))

    def fail(aux):
        raise MemoryError
    fe._layout = fail
    with pytest.raises(MemoryError):
        fe.set_prompt(aux=_aux())
    with pytest.raises(RuntimeError, match="new frontend"):
        fe.set_prompt(aux=_aux(), num_inference_timesteps=2)
    with pytest.raises(RuntimeError, match="set_prompt first"):
        fe.infer(torch.zeros(1, 1, 132))


def test_calls_refuse_another_horizon_and_number_of_steps():
    state = torch.zeros(1, 1, 132)
    for call in (lambda fe: fe.infer(state), lambda fe: fe.infer_pictures([], state), lambda fe: fe.backbone_features,
                 lambda fe: fe.set_token_ids([1]), lambda fe: fe.stay_awake(), lambda fe: fe.sleep()):
        with pytest.raises(RuntimeError, match="set_prompt first"):
            call(_frontend())
    with pytest.raises(NotImplementedError, match="backbone_features"):
        _frontend().run_backbone_graph({})
    fe = _frontend(_backbone_graph_contract={}, _k_nsteps=4)
    with pytest.raises(ValueError, match="40 actions"):
        fe.infer(state, action_horizon=16)
    with pytest.raises(ValueError, match="prepared for 4 denoising steps, got 2"):
        fe.infer(state, num_inference_timesteps=2)
    with pytest.raises(NotImplementedError, match="nothing to calibrate"):
        fe.calibrate([])


def test_a_launch_names_every_parameter():
    kernel = Kernel("k", None, parse_parameters(_registered()["action_encode_in"][0]), (24, 1, 3), 256)
    with pytest.raises(TypeError, match=r"missing arguments \['bias'\], unknown arguments \['offset'\]"):
        kernel.launch(0, rows=40, weight=1, input=1, output=1, offset=1)
    with pytest.raises(ValueError, match="tensor parameters"):
        Kernel("k", None, {"input": "tensor"}, (1, 1, 1), 32, 0, {"output": Tensor(1, 64, 64, 64, (64, 64))})


def test_tensor_maps_are_where_the_driver_wants_them(monkeypatch):
    from flash_rt.runtime import kernel_launch

    class Driver:
        def cuTensorMapEncodeTiled(self, out, *rest):
            out._obj[15] = 7
            return 0
    monkeypatch.setattr(kernel_launch, "driver", Driver)
    maps = [Tensor(1, 64, 64, 64, (64, 64)).map(1 << 20) for _ in range(50)]
    assert all(ctypes.addressof(m) % 64 == 0 and ctypes.sizeof(m) == 128 and list(m) == [0] * 15 + [7] for m in maps)


def test_the_option_selects_the_frontend(monkeypatch):
    from flash_rt import _extensions
    from flash_rt.api import load_model
    from flash_rt.frontends.torch import groot_n17_rtx_fp4, groot_n17_rtx_fused
    built = []
    monkeypatch.setattr(_extensions, "require", lambda *a, **k: None)

    def stand_in(name, original):
        class Frontend:
            __signature__ = inspect.signature(original)

            def __init__(self, checkpoint_path, **options):
                built.append((name, options))
        return Frontend

    def load(**options):
        with patch.object(groot_n17_rtx_fused, "GrootN17TorchFrontendRtxFused",
                          stand_in("fused", groot_n17_rtx_fused.GrootN17TorchFrontendRtxFused)), \
                patch.object(groot_n17_rtx_fp4, "GrootN17TorchFrontendRtxFP4",
                             stand_in("skinny", groot_n17_rtx_fp4.GrootN17TorchFrontendRtxFP4)):
            load_model("x", config="groot_n17", framework="torch", hardware="rtx_sm120", use_fp4=True, num_views=2,
                       embodiment_tag="libero_sim", **options)
        return built[-1]
    monkeypatch.delenv("FLASHRT_GROOT_N17_KERNEL_MODE", raising=False)
    assert load()[0] == "skinny"
    monkeypatch.setenv("FLASHRT_GROOT_N17_KERNEL_MODE", "fused")
    name, options = load()
    assert name == "fused" and options["embodiment_tag"] == "libero_sim" and options["num_views"] == 2
    monkeypatch.setenv("FLASHRT_GROOT_N17_KERNEL_MODE", "other")
    with pytest.raises(ValueError, match="skinny or fused"):
        load()


def test_the_patch_embedding_takes_pixels_as_they_are():
    from flash_rt.frontends.torch._groot_n17_fused_weights import _patch_embedding
    g = torch.Generator().manual_seed(0)
    kernel, bias = torch.randn(1024, 3, 2, 16, 16, generator=g) * 0.03, torch.randn(1024, generator=g)
    pictures = torch.randint(0, 256, (2, 256, 256, 3), dtype=torch.uint8, generator=g)
    values = _pixel_values(pictures).double()
    q = (values.view(512, 3, 2, 256)[:, :, 0].reshape(512, 768) * 127.5 - 0.5).round()
    product, scales = _patch_embedding(kernel, bias)
    operand = torch.cat([q, q], 1) * scales.double().T.repeat_interleave(64, 1)
    got = operand @ product["weight"].double().T * product["weight_scale"].double() + product["bias"].double()
    want = values @ kernel.double().flatten(1).T + bias.double()
    assert float((got - want).abs().max()) < 1e-3


def test_the_resize_table_is_the_evaluation_transform():
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    ramp = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    want = cv2.resize(ramp[6:249, 6:249], (256, 256), interpolation=cv2.INTER_AREA).astype(int)
    taps = np.array(P.pixel_taps())
    first, weight = taps & 0xFFFF, (taps >> 16) / 2048
    second = np.minimum(first + 1, 248)
    rows = ramp[:, first] * (1 - weight)[:, None] + ramp[:, second] * weight[:, None]
    got = rows[first] * (1 - weight)[:, None, None] + rows[second] * weight[:, None, None]
    assert abs(got - want).max() <= 1.01


# ── on SM120 and SM121, random weights ──

_VOCABULARY, _PLACEHOLDER = 512, 511                      # the placeholder: the token id at the image positions


def _fvk():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 or SM121 required")
    fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
    if not hasattr(fvk, "nvfp4_skinny_quantize_weight") or not hasattr(fvk, "groot_n17_fused_kernels"):
        pytest.skip("built without -DGPU_ARCH=120 (or 121) -DFLASHRT_ENABLE_GROOT_N17_FUSED=ON")
    return fvk


def _checkpoint_shapes():
    out = {}

    def linear(name, n, k, bias=True):
        out[f"{name}.weight"] = (n, k)
        if bias:
            out[f"{name}.bias"] = (n,)

    def norm(name, n, bias=True):
        out[f"{name}.weight"] = (n,)
        if bias:
            out[f"{name}.bias"] = (n,)
    vision, language = "backbone.model.model.visual.", "backbone.model.model.language_model."
    out[vision + "patch_embed.proj.weight"], out[vision + "patch_embed.proj.bias"] = (1024, 3, 2, 16, 16), (1024,)
    out[vision + "pos_embed.weight"] = (2304, 1024)
    out[language + "embed_tokens.weight"] = (_VOCABULARY, 2048)
    for i in range(24):
        block = f"{vision}blocks.{i}."
        norm(block + "norm1", 1024), norm(block + "norm2", 1024)
        linear(block + "attn.qkv", 3072, 1024), linear(block + "attn.proj", 1024, 1024)
        linear(block + "mlp.linear_fc1", 4096, 1024), linear(block + "mlp.linear_fc2", 1024, 4096)
    for name, width in [("merger", 1024)] + [(f"deepstack_merger_list.{t}", 4096) for t in range(3)]:
        norm(f"{vision}{name}.norm", width)
        linear(f"{vision}{name}.linear_fc1", 4096, 4096), linear(f"{vision}{name}.linear_fc2", 2048, 4096)
    for i in range(16):
        layer = f"{language}layers.{i}."
        norm(layer + "input_layernorm", 2048, False), norm(layer + "post_attention_layernorm", 2048, False)
        norm(layer + "self_attn.q_norm", 128, False), norm(layer + "self_attn.k_norm", 128, False)
        for x, n in (("q", 2048), ("k", 1024), ("v", 1024), ("o", 2048)):
            linear(f"{layer}self_attn.{x}_proj", n, 2048, False)
        linear(layer + "mlp.gate_proj", 6144, 2048, False), linear(layer + "mlp.up_proj", 6144, 2048, False)
        linear(layer + "mlp.down_proj", 2048, 6144, False)
    head = "action_head."
    norm(head + "vlln", 2048)
    for i in range(4):
        block = f"{head}vl_self_attention.transformer_blocks.{i}."
        norm(block + "norm1", 2048), norm(block + "norm3", 2048)
        for x in ("to_q", "to_k", "to_v", "to_out.0"):
            linear(f"{block}attn1.{x}", 2048, 2048)
        linear(block + "ff.net.0.proj", 8192, 2048), linear(block + "ff.net.2", 2048, 8192)
    for i in range(32):
        block, source = f"{head}model.transformer_blocks.{i}.", 1536 if i % 2 else 2048
        for x, k in (("to_q", 1536), ("to_k", source), ("to_v", source), ("to_out.0", 1536)):
            linear(f"{block}attn1.{x}", 1536, k)
        linear(block + "norm1.linear", 3072, 1536)
        linear(block + "ff.net.0.proj", 6144, 1536), linear(block + "ff.net.2", 1536, 6144)
    linear(head + "model.proj_out_1", 3072, 1536), linear(head + "model.proj_out_2", 1024, 1536)
    linear(head + "model.timestep_encoder.timestep_embedder.linear_1", 1536, 256)
    linear(head + "model.timestep_encoder.timestep_embedder.linear_2", 1536, 1536)
    out[head + "position_embedding.weight"] = (1024, 1536)
    for name, k, n in (("state_encoder.layer1", 132, 1024), ("state_encoder.layer2", 1024, 1536),
                       ("action_encoder.W1", 132, 1536), ("action_encoder.W2", 3072, 1536),
                       ("action_encoder.W3", 1536, 1536), ("action_decoder.layer1", 1024, 1024),
                       ("action_decoder.layer2", 1024, 132)):
        out[f"{head}{name}.W"], out[f"{head}{name}.b"] = (32, k, n), (32, n)
    return out


class _Checkpoint(collections.abc.Mapping):
    """Random BF16 weights by the released checkpoint's names and shapes, made whenever they are asked for."""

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
        if "embed" in name and len(shape) == 2 and "timestep" not in name:
            pass                                           # tables: unit rows
        elif name.endswith(".W"):
            x *= shape[1] ** -0.5
        elif len(shape) > 1:
            x *= x[0].numel() ** -0.5
        elif "norm" in name and name.endswith("weight") or name.endswith("vlln.weight"):
            x = 1 + 0.2 * x
        else:
            x *= 0.1
        return x.bfloat16()


def _heads(x, width):
    return x.view(*x.shape[:-1], -1, width).transpose(-2, -3)


def _attend(q, k, v, **options):
    out = F.scaled_dot_product_attention(q, k, v, **options).transpose(-2, -3)
    return out.reshape(*out.shape[:-2], -1)


def _rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


def _rms(x, weight):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * weight


def _reference_features(get, fe, frame, *, joined=False, causal=True, deepstack=True):
    """The backbone in FP32 from the checkpoint's tensors."""
    def w(name):
        return get[name].float()

    def linear(x, name, bias=True):
        x = x @ w(f"{name}.weight").T
        return x + w(f"{name}.bias") if bias else x

    def layer_norm(x, name, eps):
        return F.layer_norm(x, x.shape[-1:], w(f"{name}.weight"), w(f"{name}.bias"), eps)
    vision, language = "backbone.model.model.visual.", "backbone.model.model.language_model."
    layout = fe._layout(frame)
    cos, sin = layout["vit_cos"].float(), layout["vit_sin"].float()

    def merged(x, name):
        x = layer_norm(x, f"{name}.norm", 1e-6).view(128, 4096)
        return linear(F.gelu(linear(x, f"{name}.linear_fc1")), f"{name}.linear_fc2")
    x = frame["pixel_values"].cuda().float() @ w(vision + "patch_embed.proj.weight").flatten(1).T
    x = x + w(vision + "patch_embed.proj.bias") + layout["pe_pos"].float()
    taps = []
    for i in range(24):
        block = f"{vision}blocks.{i}."
        q, k, v = linear(layer_norm(x, block + "norm1", 1e-6), block + "attn.qkv").chunk(3, -1)
        q, k = (_rotate(t.view(512, 16, 64), cos[:, None], sin[:, None]) for t in (q, k))
        views = (t.reshape(1 if joined else 2, -1, 16, 64).transpose(1, 2) for t in (q, k, v))
        x = x + linear(_attend(*views).reshape(512, 1024), block + "attn.proj")
        up = F.gelu(linear(layer_norm(x, block + "norm2", 1e-6), block + "mlp.linear_fc1"), approximate="tanh")
        x = x + linear(up, block + "mlp.linear_fc2")
        if i in (5, 11, 17):
            taps.append(merged(x.view(128, 4096), f"{vision}deepstack_merger_list.{len(taps)}"))
    image = frame["visual_pos_masks"][0].cuda()
    y = w(language + "embed_tokens.weight")[frame["input_ids"][0].cuda()]
    y[image] = merged(x, vision + "merger")
    cos, sin = (frame[f"rope_{t}"][0].cuda().float() for t in ("cos", "sin"))
    for i in range(16):
        layer = f"{language}layers.{i}."
        h = _rms(y, w(layer + "input_layernorm.weight"))
        q, k, v = (_heads(linear(h, f"{layer}self_attn.{t}_proj", False), 128) for t in "qkv")
        q, k = (_rotate(_rms(t, w(f"{layer}self_attn.{n}_norm.weight")), cos, sin) for t, n in ((q, "q"), (k, "k")))
        k, v = (t.repeat_interleave(2, 0) for t in (k, v))
        y = y + linear(_attend(q, k, v, is_causal=causal), layer + "self_attn.o_proj", False)
        h = _rms(y, w(layer + "post_attention_layernorm.weight"))
        h = F.silu(linear(h, layer + "mlp.gate_proj", False)) * linear(h, layer + "mlp.up_proj", False)
        y = y + linear(h, layer + "mlp.down_proj", False)
        if i < 3 and deepstack:
            y[image] += taps[i]
    y = layer_norm(y, "action_head.vlln", 1e-5)
    for i in range(4):
        block = f"action_head.vl_self_attention.transformer_blocks.{i}."
        h = layer_norm(y, block + "norm1", 1e-5)
        o = _attend(*(_heads(linear(h, f"{block}attn1.to_{t}"), 64) for t in "qkv"))
        y = y + linear(o, block + "attn1.to_out.0")
        up = F.gelu(linear(layer_norm(y, block + "norm3", 1e-5), block + "ff.net.0.proj"), approximate="tanh")
        y = y + linear(up, block + "ff.net.2")
    return y


def _reference_actions(fe, frame, *, text_kv, image_kv, steps=None):
    """The denoising steps in FP32 on the quantized weights, from the cross layers' keys and values as they are."""
    from flash_rt.frontends.torch._groot_n17_fused_weights import unpack_nvfp4_weight
    held = {t.data_ptr(): t for t in fe._weights_held.tensors}
    m = {n: t.float() for n, t in fe._kw.items()}

    def product(x, kind, j, n):
        packed, sf, scale, bias = (held[fe._weights[kind][j][x]] for x in ("weight", "weight_sf", "weight_gs", "bias"))
        return x @ (unpack_nvfp4_weight(packed, sf, n, x.shape[-1]) * float(scale)).float().T + bias.float()

    def norm(x):
        return F.layer_norm(x, x.shape[-1:], eps=1e-5)
    actions = frame["noise"].cuda().bfloat16().float().view(40, 132)
    state = frame["state"].cuda().bfloat16().float().view(1, 132)
    state = (state @ m["st_l1"] + m["st_l1b"]).relu() @ m["st_l2"] + m["st_l2b"]
    for s in steps or range(STEPS):
        a = torch.cat([actions @ m["ae_W1"] + m["ae_b1"], fe._k_tau[s].float()], -1) @ m["ae_W2"] + m["ae_b2"]
        r = torch.cat([state, F.silu(a) @ m["ae_W3"] + m["ae_b3"] + fe._k_pos.float()])
        for li in range(32):
            x = norm(r) * (1 + fe._step_scales[s][li].float()) + fe._step_shifts[s][li].float()
            if li % 2:
                q, k, v = product(x, "qkv", li // 2, 3 * 1536).chunk(3, -1)
            else:
                q, kv = product(x, "q", li // 2, 1536), image_kv if li % 4 == 2 else text_kv
                k, v = kv[:, li // 4 * 3072:][:, :3072].float().chunk(2, -1)
            r = r + product(_attend(*(_heads(t, 48) for t in (q, k, v))), "o", li, 1536)
            r = r + product(F.gelu(product(norm(r), "ff_up", li, 6144), approximate="tanh"), "ff_down", li, 1536)
        x = norm(r) * (1 + fe._k_oproj_scale[s].float()) + fe._k_oproj_shift[s].float()
        x = ((x @ m["po2"] + m["po2b"])[1:] @ m["dec_l1"] + m["dec_l1b"]).relu()
        actions = actions + (x @ m["dec_l2"] + m["dec_l2b"]) / STEPS
    return actions


@pytest.fixture(scope="module")
def policy():
    """(random checkpoint, frontend prepared for a frame, the frame)."""
    _fvk()
    torch.cuda.init()
    from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused
    get, frame = _Checkpoint(), _aux()
    fe = GrootN17TorchFrontendRtxFused(None, weights=get, num_views=2, embodiment_tag="libero_sim")
    fe.set_prompt(aux=frame, num_inference_timesteps=STEPS)
    return get, fe, frame


def _error(got, want):
    return float((got.float() - want).norm() / want.norm())


def _call(fe, frame):
    return fe.infer(frame["state"], aux=frame, initial_noise=frame["noise"])


def _pictures(fe, frame, **more):
    return fe.infer_pictures(frame["pictures"], frame["state"], initial_noise=frame["noise"], **more)


@torch.no_grad()
def test_no_kernel_goes_past_a_buffer():
    """In a process of its own: a kernel that did would take the CUDA context with it. In front of the tests that share a
    frontend, which takes as much memory again."""
    _fvk()
    run = subprocess.run([sys.executable, __file__], capture_output=True, text=True, timeout=600,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))})
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    assert "nothing went past" in run.stdout and "awake at exit: False" in run.stdout, run.stdout[-3000:]


def _call_at_the_edge():
    """A call, launch by launch, with every buffer and the weights packed for the kernels at the end of a mapping of their
    own: behind it (up to the alignment of 256 bytes) and in front of the mapping there is no memory."""
    from flash_rt.frontends.torch import _groot_n17_fused_weights as weights
    from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused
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
    held, zeros = weights._Held.__call__, torch.zeros
    weights._Held.__call__ = lambda self, tensor: held(self, at_the_end(tensor.contiguous()))
    make = weights.FusedBuffers.__init__

    def buffers(self, device):
        with patch.object(torch, "zeros", lambda *shape, **options: at_the_end(zeros(*shape, **options))):
            make(self, device)
    weights.FusedBuffers.__init__ = buffers
    launch = Kernel.launch

    def launch_and_wait(self, stream, **arguments):
        launch(self, stream, **arguments)
        check(driver().cuStreamSynchronize(ctypes.c_void_p(stream)), self.name)
    Kernel.launch, frame = launch_and_wait, _aux((5, 3, 24))
    fe = GrootN17TorchFrontendRtxFused(None, weights=_Checkpoint(), num_views=2, embodiment_tag="libero_sim")
    fe.set_prompt(aux=frame, num_inference_timesteps=STEPS)
    _one_at_a_time(fe, frame)
    assert torch.equal(_call(fe, frame), fe._buffers["actions_out"])
    want = _pictures(fe, frame)
    fe.stay_awake()
    assert want.shape == (1, 40, 132) and (_pictures(fe, frame) == want).all()
    kept.append(fe)                                        # and the process ends with its thread running
    print(f"{count} tensors, nothing went past one")


def test_the_backbone_follows_the_reference(policy):
    get, fe, first = policy
    for seed in (0, 1):                                    # the prompt's frame; other pictures and tokens
        frame = _aux(seed=seed)
        _call(fe, frame)
        features = fe.backbone_features[0]
        error = _error(features, _reference_features(get, fe, frame))
        assert error < 0.06                                # INT8 on both sides of 100 products, Gaussian weights
        for change in ({"joined": True}, {"causal": False}, {"deepstack": False}):
            assert _error(features, _reference_features(get, fe, frame, **change)) > 1.6 * error, change


def test_the_attention_of_the_vision_tower_is_that_of_its_operands(policy):
    """The last layer's are still there behind a call."""
    _, fe, frame = policy
    _call(fe, frame)
    b = fe._buffers
    scales = b["v_qkv_scales1"].view(3, 16, 2, 16).permute(0, 2, 1, 3)                      # [q, k, v][picture][head][16 rows]
    order = torch.tensor([2 * j + i for j in range(4) for i in (0, 8, 1, 9)], device="cuda")          # of 16 rows of values
    codes = torch.empty(3, 512, 1024, dtype=torch.int8, device="cuda")
    codes[0], codes[1] = b["v_qkv1"].split(1024, 1)
    codes[2].view(32, 16, 1024)[:, order] = b["v_values1"].T.reshape(32, 16, 1024)
    codes = codes.view(3, 2, 256, 16, 64).transpose(2, 3).float()                            # [..][picture][head][row][64]
    assert (codes.unflatten(3, (16, 16)).abs().amax((4, 5)) == 127).all()                    # each scale is its group's own
    got = (b["v_codes1"].view(512, 16, 64) * b["v_scales1"].T[..., None]).view(2, 256, 16, 64).transpose(1, 2)

    def error(scales):
        q, k, v = codes * scales.repeat_interleave(16, 3)[..., None]
        return _error(got, torch.softmax(q @ k.transpose(2, 3) / 8, -1) @ v)
    own = error(scales)
    assert own < 0.01                                      # probabilities and results of 8 bits
    for i in range(3):                                     # a block has the scales of four groups: none stands for the others
        first = scales.clone()
        first[i] = scales[i, :, :, ::4].repeat_interleave(4, 2)
        assert own < error(first), "qkv"[i]


def _nvfp4(codes, scales):
    """fp32 [row, K] values of [row, K / 256, 128] bytes of codes and [row, K / 256, 16] of scales, a row's eight
    16-byte pieces exchanged by its number."""
    pieces = torch.arange(len(codes), device="cuda")[:, None] % 8 ^ torch.arange(8, device="cuda")
    codes = codes.unflatten(2, (8, 16)).gather(2, pieces[:, None, :, None].expand(-1, codes.shape[1], -1, 16))
    codes, scales = codes.flatten(1).long(), scales.flatten(1).int()
    size = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    size, exponent, mantissa = torch.cat([size, -size]), scales >> 3, (scales & 7) / 8
    scale = torch.where(exponent == 0, mantissa / 64, (1 + mantissa) * torch.exp2(exponent - 7.0))
    return torch.stack([size[codes & 15], size[codes >> 4]], -1).flatten(1) * scale.repeat_interleave(16, 1)


@torch.no_grad()
def test_the_last_ffn_of_the_actions_is_that_of_its_operand(policy):
    """Operand and result of its first product are still there behind a call."""
    get, fe, frame = policy
    _call(fe, frame)
    b, rows = fe._buffers, P.ACTION_ROWS
    copies = b["a_operand"].view(3, 6, 6912)               # [copy][256 columns]: scales [16 rows][128 columns], then codes
    assert (copies[:, :, 768:768 + 128 * rows] == copies[0, :, 768:768 + 128 * rows]).all()
    sheets = copies[0][[0, 2, 4, 1, 3, 5]]                 # both halves' first 256 lie together
    x = _nvfp4(sheets[:, 768:].view(6, 48, 128).transpose(0, 1),
               sheets[:, :768].view(6, 3, 2, 16, 8).permute(1, 3, 0, 2, 4).reshape(48, 6, 16))[:rows]
    units = b["a_ffn"].view(3, 3, 8, 2304).transpose(1, 2).flatten(1, 2)                     # [16 rows][256 columns]
    y = _nvfp4(units[..., :2048].reshape(3, 24, 16, 128).transpose(1, 2).flatten(0, 1),
               units[..., 2048:].reshape(3, 24, 2, 16, 8).permute(0, 3, 1, 2, 4).reshape(48, 24, 16))[:rows]
    up, up_bias, down, down_bias = (get[f"action_head.model.transformer_blocks.31.ff.net.{name}"].float()
                                    for name in ("0.proj.weight", "0.proj.bias", "2.weight", "2.bias"))
    want = F.gelu(F.layer_norm(x, (1536,), eps=1e-5) @ up.T + up_bias, approximate="tanh")
    assert _error(y, want) < 0.15                          # NVFP4 weights and results; a row not copied: 0.22
    assert _error(b["a_residual"], x + want @ down.T + down_bias) < 0.12


@torch.no_grad()
def test_keys_values_and_actions_follow_the_reference(policy):
    get, fe, frame = policy
    noise = frame["noise"][0].cuda()
    moved = _call(fe, frame)[0] - noise
    image, features = frame["visual_pos_masks"][0].cuda(), fe.backbone_features[0].float()
    kv = {"text": fe._buffers["text_kv"][:sum(TEXT)], "image": fe._buffers["image_kv"]}
    for name, rows, first in (("text", ~image, 0), ("image", image, 2)):
        weight, bias = (torch.cat([get[f"action_head.model.transformer_blocks.{4 * j + first}.attn1.to_{x}.{part}"]
                                   for j in range(8) for x in "kv"]).float() for part in ("weight", "bias"))
        want = features[rows] @ weight.T + bias
        error = _error(kv[name], want)
        assert error < 0.15                                # NVFP4 on both sides, Gaussian weights
        assert 0.98 < float((kv[name].float() * want).sum() / want.square().sum()) < 1          # and each its own scale
    kv = {f"{name}_kv": t for name, t in kv.items()}
    error = _error(moved, _reference_actions(fe, frame, **kv) - noise)
    assert error < 0.12                                    # NVFP4 activations
    for change in ({"steps": (0, 0)}, {"text_kv": kv["text_kv"].roll(1536, 1)},
                   {"image_kv": kv["image_kv"].roll(1536, 1)}):
        seen = _error(moved, _reference_actions(fe, frame, **{**kv, **change}) - noise)
        assert seen > 1.6 * error, list(change)


def test_pictures_and_pixel_values_give_the_same_bits(policy):
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    _, fe, frame = policy
    seen = np.stack([cv2.resize(p[6:249, 6:249].copy(), (256, 256), interpolation=cv2.INTER_AREA)
                     for p in frame["pictures"]])
    want = _call(fe, {**frame, "pixel_values": _pixel_values(torch.from_numpy(seen))})
    fe.set_token_ids(_aux(seed=1)["input_ids"])
    assert not np.array_equal(fe.infer_pictures(frame["pictures"], frame["state"], initial_noise=frame["noise"]),
                              want.cpu().numpy())
    got = fe.infer_pictures(frame["pictures"], frame["state"], initial_noise=frame["noise"],
                            input_ids=frame["input_ids"])
    assert got.shape == (1, 40, 132) and np.array_equal(got, want.cpu().numpy())
    assert np.isfinite(fe.infer_pictures(frame["pictures"], frame["state"][0, 0, :8])).all()      # noise of its own
    with pytest.raises(ValueError, match="uint8 pictures"):
        fe.infer_pictures([p[:224, :224] for p in frame["pictures"]], frame["state"])
    for ids, says in ((frame["input_ids"][:, 1:], "149 tokens, got 148"), (frame["input_ids"].roll(1), "positions")):
        with pytest.raises(ValueError, match=says):
            fe.set_token_ids(ids)


def test_token_ids_still_on_their_way_are_waited_for(policy):
    _, fe, frame = policy
    other = _aux(seed=1)["input_ids"]
    want = [_pictures(fe, frame, input_ids=ids) for ids in (frame["input_ids"], other)]
    assert not (want[0] == want[1]).all()
    ballast = torch.randn(8192, 8192, device="cuda")
    for i in range(6):
        ids = [frame["input_ids"], other][i % 2].cuda()
        torch.cuda.synchronize()
        for _ in range(4):                                 # some 50 ms on the caller's stream
            ballast = (ballast @ ballast).clamp_(-1, 1)
        ids = ids + (ballast[0, 0] > 2)                    # behind them, and with the same values
        assert (_pictures(fe, frame, input_ids=ids) == want[i % 2]).all(), i


def test_new_token_ids_do_not_reach_a_call_under_way(policy):
    _, fe, frame = policy
    frame, ids = _on_device(frame), _aux(seed=1)["input_ids"]
    want = [_call(fe, {**frame, "input_ids": i}).cpu() for i in (ids, frame["input_ids"])][1]
    assert torch.equal(fe.infer(frame["state"], initial_noise=frame["noise"]).cpu(), want)       # makes its graph
    ballast = torch.randn(8192, 8192, device="cuda")
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for _ in range(4):                                 # some 50 ms
            ballast = (ballast @ ballast).clamp_(-1, 1)
        got = fe.infer(frame["state"], initial_noise=frame["noise"])         # with the ids of the call before
        with torch.cuda.stream(torch.cuda.Stream()):
            fe.set_token_ids(ids)
        assert torch.equal(got.cpu(), want)


def test_calls_from_another_thread_and_with_the_core_kept_awake(policy):
    import threading
    _, fe, frame = policy
    want, got = _pictures(fe, frame, input_ids=frame["input_ids"]), []
    thread = threading.Thread(target=lambda: got.append(_pictures(fe, frame)))
    thread.start()
    thread.join()
    assert len(got) == 1 and (got[0] == want).all()

    other = _aux(seed=1)
    expected, values = _pictures(fe, other, input_ids=other["input_ids"]), _call(fe, other)
    fe.stay_awake()
    try:
        with pytest.raises(RuntimeError, match="already awake"):
            fe.stay_awake()
        for i in range(40):
            now = (frame, other)[i % 2]
            assert (_pictures(fe, now, input_ids=now["input_ids"]) == (want, expected)[i % 2]).all(), i
            assert torch.equal(_call(fe, other), values), i
            if i % 10 == 0:
                time.sleep(0.02)
    finally:
        fe.sleep()
    fe.sleep()
    assert not fe._host.awake and (_pictures(fe, frame, input_ids=frame["input_ids"]) == want).all()


def test_the_kinds_of_arrays_pictures_state_and_noise_come_in(policy):
    import numpy as np
    _, fe, frame = policy
    pictures, state, noise = frame["pictures"], frame["state"].flatten(), frame["noise"].bfloat16()
    want = _pictures(fe, frame, input_ids=frame["input_ids"])
    apart = [np.asfortranarray(p) for p in pictures]       # not one row behind the other
    for given in ((list(torch.from_numpy(pictures)), state.double().numpy(), noise),
                  (apart, state.bfloat16().view(11, 12).T.contiguous().T, noise.float().numpy()),
                  (pictures, state.tolist(), noise.cuda()), (tuple(pictures), state.requires_grad_(), noise.double())):
        assert (fe.infer_pictures(given[0], given[1], initial_noise=given[2]) == want).all()
    state = frame["state"].flatten()[:8]
    want = fe.infer_pictures(pictures, torch.cat([state, torch.zeros(124)]), initial_noise=noise)
    for short in (state, state.bfloat16(), state.numpy()):
        assert (fe.infer_pictures(pictures, short, initial_noise=noise) == want).all()
    for state, noise, says in ((np.zeros(133), noise, "132 state values, got 133"), (state, noise[:, 1:], "got 5148 values")):
        with pytest.raises(ValueError, match=says):
            fe.infer_pictures(pictures, state, initial_noise=noise)
    with pytest.raises(ValueError, match="expected 2 pictures, got 1"):
        fe.infer_pictures(pictures[:1], state)


def test_the_same_token_ids_are_not_sent_again(policy, monkeypatch):
    _, fe, frame = policy
    ids, other, sent = frame["input_ids"], _aux(seed=1), []
    want = _pictures(fe, frame, input_ids=ids)
    send = fe.set_token_ids
    monkeypatch.setattr(fe, "set_token_ids", lambda ids: (sent.append(1), send(ids)))
    for same in (ids, ids.numpy(), ids[0], ids.numpy().copy()):
        assert (_pictures(fe, frame, input_ids=same) == want).all()
    assert not sent
    assert not (_pictures(fe, frame, input_ids=other["input_ids"]) == want).all() and len(sent) == 1
    assert (_pictures(fe, frame, input_ids=ids) == want).all() and len(sent) == 2
    _call(fe, other)                                       # brings its own
    assert (_pictures(fe, frame, input_ids=ids) == want).all() and len(sent) == 3
    assert (_pictures(fe, frame, input_ids=ids.cuda()) == want).all() and len(sent) == 4          # not looked at


def test_values_from_host_memory_become_bf16_as_in_pytorch(policy):
    import numpy as np
    from flash_rt.runtime.kernel_graph import KernelGraph
    fvk, (_, fe, _) = _fvk(), policy
    count = 5280
    host = fvk.GraphHostCall([(count * 2, True), (48, False)], count)
    middle, more = torch.zeros(count, dtype=torch.bfloat16, device="cuda"), torch.ones(48, dtype=torch.uint8, device="cuda")
    refused = torch.zeros(1, dtype=torch.int32, device="cuda")
    graph, half = KernelGraph(), KernelGraph()
    for g in (graph, half):
        nodes = [P.copy_from_host(g, fe._kernels, host.input_address(0), middle.data_ptr(), count * 2),
                 P.copy_from_host(g, fe._kernels, host.input_address(1), more.data_ptr(), 48)]
        if g is graph:
            g.add(fe._kernels["actions_to_host"], after=nodes, count=count // 8, input=middle.data_ptr(),
                  output=host.output_address, refused=refused.data_ptr(), done=host.done_address)
    graph, half, stream = graph.build(), half.build(), torch.cuda.Stream()
    torch.cuda.synchronize()
    out, second = np.empty(count, np.float32), np.arange(48, dtype=np.uint8)

    def call(first, more=second, to=out, graph=graph):
        return host.call(graph.executable, stream.cuda_stream, (first, more), to)
    bits = np.random.default_rng(0).integers(0, 1 << 32, count, dtype=np.uint32)          # NaN and infinity among them
    bits[:2048] = bits[:2048] & 0xffff0000 | 0x8000        # half way between two
    bits[:4] = 0x7f7fffff, 0x7f800000, 0x00007fff, 0x80008001
    values = bits.view(np.float32)
    for given in (count, 8, 1, 0):                         # the rest becomes 0
        assert call(values[:given]) == 1
        want = torch.zeros(count)
        want[:given] = torch.from_numpy(values[:given].copy()).bfloat16().float()
        assert torch.equal(torch.from_numpy(out).isnan(), want.isnan())
        assert np.array_equal(np.nan_to_num(out), np.nan_to_num(want.numpy()))
        assert not np.signbit(out[given:]).any()
    assert more.tolist() == list(range(48))
    halves = np.arange(count, dtype=np.uint16) * 12        # BF16 as it is, bit for bit
    assert call(halves) == 1 and np.array_equal(out.view(np.uint32) >> 16, halves)
    refused.fill_(1)
    torch.cuda.synchronize()
    assert call(values) == 2

    # Wrong arguments launch nothing; a graph that ends without its word is no answer.
    before = out.copy()
    for wrong, says in (((np.zeros(count + 1, np.float32),), "input 0: expected 10560 bytes, or up to 5280 fp32"),
                        ((halves[1:],), "input 0"), ((halves, second[1:]), "input 1: expected 48 bytes$"),
                        ((halves, np.zeros(12, np.float32)), "input 1"), ((halves, second, out[1:]), "output of 5280"),
                        ((halves, second, np.zeros(count)), "output of 5280")):
        with pytest.raises(ValueError, match=says):
            call(*wrong)
    with pytest.raises((ValueError, BufferError)):
        call(np.zeros((count, 2), np.uint16)[:, 0])        # not contiguous
    with pytest.raises(ValueError, match="expected 2 inputs"):
        host.call(graph.executable, stream.cuda_stream, (halves,), out)
    assert np.array_equal(out.view(np.uint32), before.view(np.uint32))
    with pytest.raises(RuntimeError, match="without setting its word"):
        call(halves, graph=half)
    refused.zero_()
    torch.cuda.synchronize()
    assert call(halves) == 1


def test_a_frontend_made_under_other_settings_of_pytorch_works_outside(policy):
    from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused
    get, fe, frame = policy
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        other = GrootN17TorchFrontendRtxFused(None, weights=get, num_views=2, embodiment_tag="libero_sim")
        column = {name: t.clone() if torch.is_tensor(t) else t for name, t in frame.items()}
        column["input_ids"] = column["input_ids"].T        # their shape does not matter
        other.set_prompt(aux=column, num_inference_timesteps=STEPS)
        inside = _pictures(other, frame)
    assert (inside == _pictures(fe, frame, input_ids=frame["input_ids"])).all()
    assert (_pictures(other, frame, input_ids=frame["input_ids"]) == inside).all()
    assert torch.equal(_call(other, column), _call(fe, frame))

    # Dropped with a call under way, it lets go of its memory only when that is over.
    ballast, column, graphs = torch.randn(8192, 8192, device="cuda"), _on_device(column), other._stream
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for _ in range(4):                                 # some 50 ms
            ballast = (ballast @ ballast).clamp_(-1, 1)
        _call(other, column)
    assert not graphs.query()
    other.__del__()                                        # the weight spec keeps the last frontend it loaded alive
    assert graphs.query()


def test_another_default_type_changes_no_weight(policy):
    """But the position table: what interpolates it takes the default type, and rounds a few values the other way."""
    from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused
    get, fe, frame = policy
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        other = GrootN17TorchFrontendRtxFused(None, weights=get, num_views=2, embodiment_tag="libero_sim")
        other.set_prompt(aux=frame, num_inference_timesteps=STEPS)
    finally:
        torch.set_default_dtype(before)
    position = fe._weights["position"]
    for a, b in zip(fe._weights_held.tensors, other._weights_held.tensors, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert _error(b, a.float()) < 1e-3 if a.data_ptr() == position else torch.equal(a, b)


def test_replays_and_launches_one_at_a_time_give_the_same_bits(policy):
    _, fe, frame = policy
    frames = [frame, _aux(seed=1)]
    want = [_call(fe, f) for f in frames]
    assert not torch.equal(*want)
    for i in range(150):
        assert torch.equal(_call(fe, frames[i % 2]), want[i % 2]), i
    _one_at_a_time(fe, frame)
    assert torch.equal(fe._buffers["actions_out"], want[0])


def _one_at_a_time(fe, frame):
    from flash_rt.runtime.kernel_graph import StreamLaunches
    fe._stage(frame)
    fe._buffers["state_in"].copy_(frame["state"][0, 0])
    fe._buffers["actions"].copy_(frame["noise"][0])
    torch.cuda.synchronize()
    stream = fe._stream.cuda_stream
    P.policy(StreamLaunches(stream), fe._kernels, fe._buffers.pointers, fe._weights, fe._dims, fe._captured(),
             stream=stream, frame=True)
    torch.cuda.synchronize()


def _on_device(frame):
    """The frame as ``infer`` only copies it; the tensors of the layout are new ones every time."""
    kinds = {"state": torch.float32, "pixel_values": torch.float32, "input_ids": torch.int64, "noise": torch.bfloat16}
    return {name: t.to("cuda", kinds.get(name, t.dtype)) if torch.is_tensor(t) else t for name, t in frame.items()}


@pytest.mark.parametrize("callers", ("default", "own", "two"))
def test_infer_copies_and_does_not_wait(policy, monkeypatch, callers):
    """Two calls at once: behind work of the caller's stream (the default one waits for the others by itself, one of the
    caller's own does not), and from two streams, of which only the first has something to do."""
    from torch.utils._python_dispatch import TorchDispatchMode
    _, fe, frame = policy
    frames = [_on_device(f) for f in (frame, _aux(seed=1))]
    want = [_call(fe, f).cpu() for f in frames]
    seen = []

    class Operations(TorchDispatchMode):
        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            seen.append((function.overloadpacket.__name__, args))
            return function(*args, **(kwargs or {}))

    def waits(*args, **kwargs):
        raise AssertionError("infer() waits for the device")
    ballast = torch.randn(8192, 8192, device="cuda")
    torch.cuda.synchronize()
    first = torch.cuda.default_stream() if callers == "default" else torch.cuda.Stream()
    streams = first, torch.cuda.Stream() if callers == "two" else first
    with monkeypatch.context() as patched:
        for owner, name in ((torch.cuda, "synchronize"), (torch.cuda.Stream, "synchronize"),
                            (torch.cuda.Event, "synchronize")):
            patched.setattr(owner, name, waits)
        with torch.cuda.stream(first):
            for _ in range(8):                             # some 100 ms
                ballast = (ballast @ ballast).clamp_(-1, 1)
        got = []
        for stream, f in zip(streams, frames):
            with torch.cuda.stream(stream), Operations():
                got.append(_call(fe, f))
        assert not any(stream.query() for stream in streams)             # the calls are back before the device began
    for stream, actions, expected in zip(streams, got, want):
        with torch.cuda.stream(stream):
            assert torch.equal(actions.cpu(), expected)    # and one does not overwrite the other's
    views = {"view", "reshape", "_reshape_alias", "_unsafe_view", "slice", "detach", "alias"}
    assert {name for name, _ in seen} - views == {"copy_", "clone"}
    for name, (to, *rest) in seen:
        if name == "copy_":
            assert rest[0].is_cuda and rest[0].dtype == to.dtype and rest[0].is_contiguous() and to.is_contiguous()


def test_the_graph_takes_pixel_values_as_the_pixels_they_were(policy):
    _, fe, _ = policy
    every = torch.arange(256).repeat(3 * 1024).view(2, 256, 256, 6)[..., :3].to(torch.uint8)
    for frame in (_aux(), {**_aux(), "pixel_values": _pixel_values(every)}):
        values = frame["pixel_values"].view(512, 3, 2, 256)
        want = values[:, :, 0].reshape(512, 1, 768).mul(127.5).sub(0.5).round().expand(-1, 2, -1).to(torch.int8)
        for kind in (torch.float32, torch.bfloat16):
            _call(fe, {**frame, "pixel_values": frame["pixel_values"].to(kind)})
            assert torch.equal(fe._buffers["patches"].view(512, 2, 768).cpu(), want), kind


def test_a_layout_that_is_not_the_prompts_is_refused(policy):
    _, fe, frame = policy
    with pytest.raises(ValueError, match="expected rope_sin as in set_prompt, torch.float32"):
        _call(fe, {**frame, "rope_sin": frame["rope_sin"][:, 1:].cuda()})
    with pytest.raises(ValueError, match="rope_sin to match"):
        _call(fe, {**frame, "rope_sin": frame["rope_sin"] + 1})
    with torch.inference_mode(), pytest.raises(ValueError, match="expected rope_sin .* got other values"):
        _call(fe, {**frame, "rope_sin": frame["rope_sin"] + 1})


@pytest.mark.parametrize("change", ("shifted", "one more", "one less"))
def test_the_image_placeholder_has_to_be_where_the_prompt_had_it(policy, change):
    _, fe, frame = policy
    want, ids, image = _call(fe, frame), frame["input_ids"].clone(), frame["visual_pos_masks"].nonzero()[-1, 1]
    if change == "shifted":
        ids = ids.roll(1, -1)
    else:                                                  # the first text token, the last image token
        ids[0, 0 if change == "one more" else image] = ids[0, image] if change == "one more" else 11
    with pytest.raises(ValueError, match="image placeholder"):
        _call(fe, {**frame, "input_ids": ids})
    assert _call(fe, {**frame, "input_ids": ids.cuda()}).isnan().all()
    with pytest.raises(ValueError, match="without the image placeholder"):
        _pictures(fe, frame)
    assert torch.equal(_call(fe, _on_device(frame)), want)


def test_token_ids_outside_the_vocabulary_are_not_looked_up(policy):
    _, fe, frame = policy
    want = _call(fe, frame)
    for wrong in (-1, _VOCABULARY, 1 << 40, -(1 << 62)):
        ids = frame["input_ids"].clone()
        ids[0, 2] = wrong
        with pytest.raises(ValueError, match="within the vocabulary"):        # in host memory: refused at once
            _call(fe, {**frame, "input_ids": ids})
        assert torch.equal(_call(fe, frame), want)
        assert _call(fe, {**frame, "input_ids": ids.cuda()}).isnan().all(), wrong
        looked_up = fe._buffers["token_ids"][:ids.numel()].cpu()
        assert int(looked_up[2]) == 0 and torch.equal(looked_up[3:], ids[0, 3:])
        assert fe.infer(frame["state"], initial_noise=frame["noise"]).isnan().all()       # they are still in use
        with pytest.raises(ValueError, match="outside the vocabulary"):
            _pictures(fe, frame)
        fe.set_token_ids(frame["input_ids"])
        assert (fe.infer(frame["state"], initial_noise=frame["noise"]).cpu().numpy() == _pictures(fe, frame)).all()
    assert torch.equal(_call(fe, frame), want)


def test_a_graph_keeps_the_kinds_of_its_edges(policy):
    from flash_rt.runtime.kernel_graph import KernelGraph
    _, fe, _ = policy
    kernel, arguments = fe._kernels["clear_tile_words"], {"words": fe._buffers.pointers["v_tile_words"], "count": 1}
    graph = KernelGraph()
    a, b = graph.add(kernel, **arguments), graph.add(kernel, **arguments)
    graph.add(kernel, after=[early(a), b], **arguments)
    assert graph.build().edges() == {(1, 0, 1): 1, (0, 0, 0): 1}
    with pytest.raises(ValueError, match="wait for their predecessors"):
        KernelGraph().add_captured(lambda stream: None, stream=0, after=[early(a)])


# ── with a checkpoint and frames ──

@pytest.mark.skipif(not (CKPT and FRAMES), reason="needs FLASHRT_GROOT_N17_CHECKPOINT and GROOT_N17_FRAMES")
def test_close_to_the_nvfp4_frontend_on_real_frames():
    import gc
    _fvk()
    from flash_rt.frontends.torch.groot_n17_rtx_fp4 import GrootN17TorchFrontendRtxFP4
    from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused
    frames, out = torch.load(FRAMES, weights_only=False)[:4], []
    for cls, options in ((GrootN17TorchFrontendRtxFP4, {"image_embeds_from_pixels": True}),
                         (GrootN17TorchFrontendRtxFused, {})):
        fe = cls(CKPT, num_views=2, embodiment_tag=os.environ.get("GROOT_N17_EMBODIMENT", "libero_sim"), **options)
        fe.set_prompt(aux=frames[0])
        out.append([torch.as_tensor(_call(fe, f)).double().cpu().flatten() for f in frames])
        del fe
        gc.collect()
        torch.cuda.empty_cache()
    for a, b in zip(*out):
        assert float(a @ b / (a.norm() * b.norm())) > 0.999


if __name__ == "__main__":
    _call_at_the_edge()
