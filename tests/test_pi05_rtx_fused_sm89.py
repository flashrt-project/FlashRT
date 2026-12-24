"""The fused Pi0.5 pipeline for SM89 (``pipeline_rtx_fused_sm89``, ``Pi05TorchFrontendRtxFusedSm89``).

Without a GPU: the kernel sources and the launch table agree, and a built library has what the sources say; the graph of
a call launches every kernel with exactly its parameters, clears a norm's statistics before they are written and leaves
them alone while they are read, and marks what a launch leaves in a buffer otherwise than the launch before it, also
over the end of a call; shapes the kernels are not made for are refused; the option selects the frontend; no other
build compiles the kernels.

On SM89 (built with -DGPU_ARCH=89 -DFLASHRT_ENABLE_FUSED_SM89=ON), with random weights: the last layer's keys and the
actions against an FP32 implementation written from the checkpoint's names, for prompts of both layouts, and the
measures see what they should (a view that sees the other one, another token, another step's time, a layer's keys in
another layer's place); graph replays and launches one at a time give the same bits; and with every buffer at the end
of a mapping of its own no kernel goes past one.
"""

import collections
import collections.abc
import ctypes
import gc
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import types
import zlib
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

import numpy as np  # noqa: E402

from flash_rt.models.pi05 import pipeline_rtx_fused_sm89 as P  # noqa: E402
from flash_rt.runtime.kernel_launch import Kernel, parse_parameters  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = [*(ROOT / "csrc/kernels/groot_n17/sm89").glob("*.cu"), *(ROOT / "csrc/kernels/pi05/sm89").glob("*.cu")]
VOCABULARY, STEPS = 300, 3
GEMMA, EXPERT = "paligemma_with_expert.paligemma.", "paligemma_with_expert.gemma_expert.model."
VISION, LANGUAGE = GEMMA + "model.vision_tower.vision_model.", GEMMA + "model.language_model."


def registered():
    """{name: parameter list} of all kernels in the sources; those a macro makes for some numbers of rows by each."""
    found = {}
    for path in SOURCES:
        text = path.read_text().replace("\\\n", "\n")
        for name, parameters in re.findall(r"^\s*FUSED_KERNEL\(([\w#]+), [^,]+,\s*(.*?)\)\s*\{", text, re.S | re.M):
            for name in ([name] if "##R" not in name else [name.replace("##R", f"{rows}") for rows in (9, 11)]):
                assert name not in found, name
                found[name] = " ".join(parameters.split())
    return found


# ── without a GPU ──

def test_the_launch_table_agrees_with_the_sources():
    kernels = registered()
    assert P.KERNELS.keys() <= kernels.keys()
    own = "\n".join(path.read_text() for path in SOURCES if path.parts[-3] == "pi05")
    for name in kernels.keys() - P.KERNELS.keys():         # those are of the other model
        assert not re.search(rf"FUSED_KERNEL\({name},", own), name


def test_the_library_has_the_kernels_of_the_sources():
    fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
    if not hasattr(fvk, "fused_sm89_kernels"):
        pytest.skip("built without the fused kernels")
    got, want = fvk.fused_sm89_kernels(), registered()
    assert got.keys() == want.keys()
    for name, (parameters, threads) in got.items():
        assert parse_parameters(parameters) == parse_parameters(want[name]), name
        assert name not in P.KERNELS or threads == P.KERNELS[name][1], name
    with pytest.raises(KeyError):
        fvk.fused_sm89_kernel_handle("no such kernel")


def test_a_library_without_the_kernels_is_refused(monkeypatch):
    import flash_rt
    monkeypatch.setitem(vars(flash_rt), "flash_rt_kernels", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="FLASHRT_ENABLE_FUSED_SM89=ON; this one has no action_prepare, "):
        P.load_kernels()


def test_only_a_build_that_asks_for_them_compiles_the_kernels():
    cmake = (ROOT / "CMakeLists.txt").read_text()
    assert 'option(FLASHRT_ENABLE_FUSED_SM89 "Build the fused GR00T N1.7 and Pi0.5 kernels (SM89)" OFF)' in cmake
    blocks = re.findall(r"^if\(FLASHRT_ENABLE_FUSED_SM89\)\n(.*?)^(?:else|endif)\(\)", cmake, re.S | re.M)
    for path in SOURCES:
        name = str(path.relative_to(ROOT))
        assert cmake.count(name) == 1 and sum(name in block for block in blocks) == 1, name
    assert cmake.count("fused_sm89_obj") == sum(block.count("fused_sm89_obj") for block in blocks)
    bindings = (ROOT / "csrc/bindings.cpp").read_text()
    for part in re.split(r"#ifdef FLASHRT_HAVE_FUSED_SM89\n.*?\n#endif", bindings, flags=re.S):
        assert "fused_sm89" not in part


class Recorder:
    """Stands in for the graph: keeps every node, and checks its arguments against the kernel's parameters."""

    def __init__(self, table):
        kernels, self.nodes = registered(), []
        self.kernels = {name: Kernel(name, None, parse_parameters(kernels[name]), grid, block, shared)
                        for name, (grid, block, shared) in table.items()}

    def add(self, kernel, *, after=(), grid=None, **arguments):
        assert arguments.keys() == kernel.parameters.keys(), kernel.name
        assert all(isinstance(value, (int, float)) for value in arguments.values()), kernel.name
        assert all(node < len(self.nodes) for node in after)
        self.nodes.append((kernel.name, list(after), arguments))
        return len(self.nodes) - 1


class Addresses(dict):
    """A made-up address for every name asked for."""

    def __init__(self, count, **made):
        super().__init__(made)
        self.count = count

    def __missing__(self, key):
        self[key] = value = next(self.count)
        return value


def record(text_tokens=14, steps=10, host=True):
    count = iter(range(1 << 24, 1 << 50, 1 << 24))

    def product(*more):
        return {name: next(count) for name in ("weight", "weight_scale", *more)}
    normed, plain = ("norm_c1", "norm_c2"), ("bias",)
    w = {"vision": {
        "patch_embed": product("bias", "position", "input_scale"), "end_norm": next(count),
        "project": {**product(*normed), "lines": 5},
        "layers": [{"norm1": next(count), "norm2": next(count), "qkv": {**product(*normed), "lines": 1},
                    "o": {**product(*plain), "lines": 2}, "up": {**product(*normed), "lines": 3},
                    "down": {**product(*plain), "lines": 4}} for _ in range(27)]},
         "language": [{"norm1": next(count), "norm2": next(count), "o_weight": next(count), "qkv": product(),
                       "o": product(), "up": product(), "down": product()} for _ in range(18)],
         "action": {name: next(count) for name in ("weight", "constants", "first_norm_weight", "in_weight", "in_bias",
                                                   "out_weight", "out_bias")}, "rope": next(count)}
    g, b = Recorder(P.KERNELS), Addresses(count, key_bytes=1 << 18, value_bytes=1 << 18)
    host = {name: next(count) for name in ("pictures", "noise", "actions", "done")} if host else None
    assert P.policy(g, g.kernels, b, w, text_tokens=text_tokens, steps=steps, host=host) == len(g.nodes) - 1
    return g.nodes, b, w


@pytest.mark.parametrize("text_tokens, cells", [(1, 11), (16, 11), (17, 9), (64, 9)])
@pytest.mark.parametrize("host", [True, False])
def test_a_call_launches_every_part(text_tokens, cells, host):
    nodes, b, w = record(text_tokens, host=host)
    got = collections.Counter(name for name, _, _ in nodes)
    want = {"vision_patches": 1, "vision_patch_embed": 1, "vision_project": 1, "prefix_in": 1, "action_prepare": 1,
            "action_steps": 1, "language_attention_9": 17, f"language_qkv_{cells}": 18}
    want |= {f"vision_{name}": 27 for name in ("qkv", "attention", "attention_output", "ffn_up", "ffn_down")}
    want |= {f"language_{name}_{cells}": 17 for name in ("attention_output", "ffn_up", "ffn_down")}
    assert got == {**want, **({"copy": 2, "actions_to_host": 1} if host else {})}
    done = []                                              # what has finished before a node begins
    for _, after, _ in nodes:
        done.append(set().union(*(done[node] | {node} for node in after)))
    assert len(done[-1]) == len(nodes) - 1
    steps = next(i for i, (name, _, _) in enumerate(nodes) if name == "action_steps")
    assert len(done[steps]) == steps                       # the action expert waits for everything in front of it
    assert nodes[steps][2]["rows"] == 512 + text_tokens and nodes[steps][2]["key_rows"] % 16 == 0
    weights = [a["weight"] for name, _, a in nodes if name.startswith(("vision_", "language_")) and "weight" in a]
    assert len(set(weights)) == len(weights) == 1 + 27 * 4 + 1 + 17 * 4 + 1
    ahead = [(a["weight"], a["ahead"], a["ahead_lines"])
             for name, _, a in nodes if "ahead" in a and name != "vision_patch_embed"]
    for (_, sent, lines), then in zip(ahead, ahead[P.VISION_AHEAD:]):        # the weights sent for are read later
        assert sent == then[0] and lines > 0
    assert all(sent == lines == 0 for _, sent, lines in ahead[-P.VISION_AHEAD:])


def test_statistics_are_cleared_before_written_and_left_alone_while_read():
    nodes, b, _ = record()
    bases = {b["v_stats"]: (P.V_STATS_SLOTS, 512 * P.STATS_STRIDE),
             b["l_stats"]: (P.L_STATS_SLOTS, 528 * P.STATS_STRIDE)}

    def slot(address):
        base = max(x for x in bases if x <= address)
        slots, size = bases[base]
        at, rest = divmod(address - base, size)
        assert at < slots and rest == 0
        return base, at
    clean, written, last_read = {(base, i) for base, (slots, _) in bases.items() for i in range(slots)}, set(), {}
    for _ in range(3):                                     # calls behind each other
        for name, _, arguments in nodes:
            if "input_stats" in arguments:
                read = slot(arguments["input_stats"])
                assert read in written, name
                last_read[read[0]] = read
            out = slot(arguments["output_stats"]) if "output_stats" in arguments else None
            for key in ("clear_stats", "clear_more"):
                if key in arguments:
                    clear = slot(arguments[key])
                    assert clear != out, name
                    # the first launch of a call clears what the call before has read
                    assert name in ("vision_patch_embed", "prefix_in") or clear != last_read.get(clear[0]), name
                    clean.add(clear)
                    written.discard(clear)
            if out is not None:
                assert out in clean, name
                clean.discard(out)
                written.add(out)


def test_every_launch_marks_its_results_otherwise_than_the_one_before():
    nodes, *_ = record()
    marks = collections.defaultdict(list)
    for name, _, arguments in nodes:
        if "tag" in arguments:
            for buffer in ("tails", "partials"):
                if buffer in arguments:
                    marks[arguments[buffer]].append(arguments["tag"])
    assert len(marks) == 7
    for tags in marks.values():
        around = tags + tags[:1]                           # and the first one of the next call
        assert all(a != b for a, b in zip(around, around[1:])) and set(tags) <= {0, 1, 2}


@pytest.mark.parametrize("shapes, says", [({"views": 3}, "2 pictures, got 3"), ({"horizon": 50}, "10 actions, got 50"),
                                          ({"text_tokens": 0}, "1 to 64 tokens"),
                                          ({"text_tokens": 65}, "1 to 64 tokens")])
def test_other_shapes_are_refused(shapes, says):
    with pytest.raises(ValueError, match=says):
        P.check_shapes(**shapes)
    P.check_shapes(views=2, text_tokens=64, horizon=10)


def test_the_frontend_refuses_what_it_cannot_run():
    from flash_rt.frontends.torch.pi05_rtx_fused_sm89 import Pi05TorchFrontendRtxFusedSm89 as Frontend
    for options, says in (({"num_views": 3}, "2 pictures"), ({"chunk_size": 50}, "10 actions"),
                          ({"num_steps": 0}, "num_steps"), ({"max_prompt_len": 200}, "1 to 64 tokens")):
        with pytest.raises(ValueError, match=says):
            Frontend("no such directory", **options)
    fe = object.__new__(Frontend)
    fe.max_prompt_len, fe.current_prompt_len, fe._embedding = 64, 0, torch.zeros(VOCABULARY, 1)
    for ids, says in (([], "has 0"), ([1] * 65, "is longer"), ([1, VOCABULARY], "within the vocabulary"),
                      ([-1], "vocabulary")):
        with pytest.raises(ValueError, match=says):
            fe.set_prompt_tokens(ids)
    with pytest.raises(RuntimeError, match="set_prompt must be called"):
        fe.infer({})
    with pytest.raises(NotImplementedError, match="nothing to calibrate"):
        fe.calibrate([])
    fe.current_prompt_len, picture = 1, np.zeros((224, 224, 3), np.uint8)
    for images, says in (([picture], "2 pictures, got 1"), ([picture, picture[:200]], r"got uint8 \[200, 224, 3\]"),
                         ([picture, picture.astype(np.float32)], "got float32")):
        with pytest.raises(ValueError, match=says):
            fe.infer({"images": images})


OTHER_DEVICES = {"RTX 4080 SUPER": (8, 9, 80), "RTX 4090 D": (8, 9, 114), "L40S": (8, 9, 142),
                 "RTX 3090": (8, 6, 82), "RTX 5090": (12, 0, 170), "another with 128": (12, 0, 128)}


def pretend(monkeypatch, name, major, minor, multiprocessors):
    """The current device has these properties."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: types.SimpleNamespace(
        name=name, major=major, minor=minor, multi_processor_count=multiprocessors))


def refused_on_other_devices(monkeypatch, construct):
    """``construct`` fails with the device's name on all but SM89 with 128 multiprocessors, before it opens a file."""
    for name, has in OTHER_DEVICES.items():
        pretend(monkeypatch, name, *has)
        says = "128 multiprocessors .* only; {} is SM{}{} with {}[.]".format(name, *has)
        with pytest.raises(RuntimeError, match=says):
            construct()
    pretend(monkeypatch, "RTX 4090", 8, 9, 128)
    with pytest.raises(Exception) as past:                 # the next thing it asks for: the checkpoint, or the build
        construct()
    assert "multiprocessors" not in str(past.value)


def test_other_devices_are_refused(monkeypatch):
    from flash_rt import _extensions
    from flash_rt.api import load_model
    from flash_rt.frontends.torch.pi05_rtx_fused_sm89 import Pi05TorchFrontendRtxFusedSm89
    refused_on_other_devices(monkeypatch, lambda: Pi05TorchFrontendRtxFusedSm89("no such directory"))
    monkeypatch.setattr(_extensions, "require", lambda *a, **k: None)
    monkeypatch.setenv("FLASHRT_PI05_KERNEL_MODE", "fused")
    refused_on_other_devices(monkeypatch, lambda: load_model("no such directory", config="pi05", hardware="rtx_sm89"))


def test_the_option_selects_the_frontend(monkeypatch):
    from flash_rt import _extensions
    from flash_rt.api import load_model
    from flash_rt.frontends.torch import pi05_rtx, pi05_rtx_fused_sm89
    built = []
    monkeypatch.setattr(_extensions, "require", lambda *a, **k: None)

    class Fused:
        def __init__(self, checkpoint_dir, num_views=2, chunk_size=10, *, num_steps=10):
            built.append(("fused", num_views, num_steps))

    class Default:
        def __init__(self, checkpoint_dir, num_views=2):
            built.append(("default", num_views))
    monkeypatch.setattr(pi05_rtx_fused_sm89, "Pi05TorchFrontendRtxFusedSm89", Fused)
    monkeypatch.setattr(pi05_rtx, "Pi05TorchFrontendRtx", Default)
    monkeypatch.delenv("FLASHRT_PI05_KERNEL_MODE", raising=False)
    load_model("x", config="pi05", hardware="rtx_sm89")
    monkeypatch.setenv("FLASHRT_PI05_KERNEL_MODE", "fused")
    load_model("x", config="pi05", hardware="rtx_sm89", num_steps=5)
    assert built == [("default", 2), ("fused", 2, 5)]
    for options in ({"cache_frames": 2}, {"vision_pool_factor": 2}, {"vision_num_layers": 20},
                    {"state_prompt_mode": "fixed"}, {"use_fp8": False}):
        with pytest.raises(ValueError, match=next(iter(options))):
            load_model("x", config="pi05", hardware="rtx_sm89", **options)


def test_int4_weights_keep_their_values_and_places():
    from flash_rt.frontends.torch import _pi05_fused_weights_sm89 as W
    weight = torch.randn(1024, 4096, generator=torch.Generator().manual_seed(0)) * torch.linspace(0.1, 3, 1024)[:, None]
    codes, numbers, scale = W.quantize_int4(weight)
    assert int(codes.abs().max()) <= 7 and 1 <= int(numbers.min()) and int(numbers.max()) <= 17
    rounded = codes * numbers.repeat_interleave(32, 1) * scale[:, None]
    assert float((rounded - weight).norm() / weight.norm()) < 0.12
    order = W._slab_orders()[3]
    packed = W.pack_int4(codes, numbers, order).view(2, 64, 8, 2048 + 128)
    for slab, block, warp in ((0, 0, 0), (1, 63, 7), (1, 17, 3)):
        row, run = order[slab, block, warp].tolist()
        words = packed[slab, block, warp]
        # word [column / 8][column % 8][4 inputs of 16][32 inputs], byte: two codes, 16 inputs apart
        for column, k in ((0, 0), (31, 127), (13, 77)):
            byte = int(words[((column // 8 * 8 + column % 8) * 4 + k % 16 // 4) * 16 + k // 32 * 4 + k % 4])
            assert (byte >> k % 32 // 16 * 4 & 15) - 8 == int(codes[row * 32 + column, run * 128 + k])
            assert int(words[2048 + (column % 8 * 4 + column // 8) * 4 + k // 32]) == int(
                numbers[row * 32 + column, run * 4 + k // 32])


# ── on SM89, random weights ──

def _shapes():
    out = {VISION + "embeddings.patch_embedding.weight": (1152, 3, 14, 14),
           VISION + "embeddings.patch_embedding.bias": (1152,),
           VISION + "embeddings.position_embedding.weight": (256, 1152), GEMMA + "lm_head.weight": (VOCABULARY, 2048)}

    def linear(name, n, k, bias=True):
        out.update({name + ".weight": (n, k), **({name + ".bias": (n,)} if bias else {})})

    def norm(name, n):
        out.update({name + ".weight": (n,), name + ".bias": (n,)})
    for i in range(27):
        at = f"{VISION}encoder.layers.{i}."
        norm(at + "layer_norm1", 1152), norm(at + "layer_norm2", 1152)
        for x in ("q_proj", "k_proj", "v_proj", "out_proj"):
            linear(f"{at}self_attn.{x}", 1152, 1152)
        linear(at + "mlp.fc1", 4304, 1152), linear(at + "mlp.fc2", 1152, 4304)
    norm(VISION + "post_layernorm", 1152), linear(GEMMA + "model.multi_modal_projector.linear", 2048, 1152)
    for stack, width, ffn in ((LANGUAGE, 2048, 16384), (EXPERT, 1024, 4096)):
        for i in range(18):
            at = f"{stack}layers.{i}."
            for x, n, k in (("q", 2048, width), ("k", 256, width), ("v", 256, width), ("o", width, 2048)):
                linear(f"{at}self_attn.{x}_proj", n, k, False)
            for x, n, k in (("gate", ffn, width), ("up", ffn, width), ("down", width, ffn)):
                linear(f"{at}mlp.{x}_proj", n, k, False)
            for x in ("input_layernorm", "post_attention_layernorm"):
                if stack == LANGUAGE:
                    out[f"{at}{x}.weight"] = (width,)
                else:
                    linear(f"{at}{x}.dense", 3 * width, width)
    linear(EXPERT + "norm.dense", 3 * 1024, 1024)
    linear("time_mlp_in", 1024, 1024), linear("time_mlp_out", 1024, 1024)
    linear("action_in_proj", 1024, 32), linear("action_out_proj", 32, 1024)
    return out


class Checkpoint(collections.abc.Mapping):
    """Random FP32 weights by the checkpoint's names and shapes, made whenever they are asked for. ``rounded``: those of
    the products as the kernels' INT8 and INT4 have them."""

    def __init__(self, prefix="", rounded=False):
        self.shapes, self.prefix = {prefix + name: shape for name, shape in _shapes().items()}, prefix
        self.rounded = rounded

    def __iter__(self):
        return iter(self.shapes)

    def __len__(self):
        return len(self.shapes)

    def __getitem__(self, name):
        shape, name = self.shapes[name], name[len(self.prefix):]
        generator = torch.Generator(device="cuda").manual_seed(zlib.crc32(name.encode()))
        x = torch.randn(shape, generator=generator, device="cuda")
        if name.endswith("lm_head.weight"):
            return x / 2048 ** 0.5                         # times the root of the width when it is looked up
        if "position" in name:
            return x
        if len(shape) > 1:
            x = x * x[0].numel() ** -0.5
            return self._round(name, x) if self.rounded else x
        return 1 + 0.2 * x if name.startswith(VISION) and "norm" in name and name.endswith("weight") else 0.2 * x

    @staticmethod
    def _round(name, x):
        from flash_rt.frontends.torch import _pi05_fused_weights_sm89 as weights
        if name.startswith(EXPERT) and ("self_attn" in name or "mlp" in name):
            codes, numbers, scale = weights.quantize_int4(x)
            return codes * numbers.repeat_interleave(32, 1) * scale[:, None]
        if name.startswith((LANGUAGE, VISION + "encoder", GEMMA + "model.multi_modal")):
            codes, scale = weights.quantize_int8(x)
            return codes * scale[:, None]
        return x


def _frame(tokens, seed=0):
    """Random pictures, the second one dark: views that see each other then make a difference."""
    g = torch.Generator().manual_seed(seed)
    pictures = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8, generator=g)
    pictures[1] //= 8
    return {"images": list(pictures.numpy()), "ids": torch.randint(0, VOCABULARY, (tokens,), generator=g).tolist(),
            "noise": torch.randn(10, 32, generator=g).numpy()}


@torch.no_grad()
def _reference(get, frame, *, joined=False, ids=None, times=None, shift_keys=0):
    """(normalized actions, the prefix's keys in the last layer) in FP32 from the checkpoint's tensors."""
    def linear(x, name, bias=True):
        x = x @ get[name + ".weight"].T
        return x + get[name + ".bias"] if bias else x

    def layer_norm(x, name):
        return F.layer_norm(x, x.shape[-1:], get[name + ".weight"], get[name + ".bias"], 1e-6)

    def heads(x, n):
        return x.view(*x.shape[:-1], n, -1).transpose(-2, -3)

    def rms(x):
        return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()

    def rotate(x, first):
        rates = 1e4 ** (-torch.arange(128, device="cuda") / 128)
        angles = torch.arange(first, first + x.shape[-2], device="cuda")[:, None] * rates
        a, b = x.chunk(2, -1)
        return torch.cat([a * angles.cos() - b * angles.sin(), a * angles.sin() + b * angles.cos()], -1)

    def attend(q, k, v, *shape):
        return F.scaled_dot_product_attention(q, k, v).transpose(-2, -3).reshape(*shape)

    def ffn(x, at):
        x = F.gelu(linear(x, at + "mlp.gate_proj", False), approximate="tanh") * linear(x, at + "mlp.up_proj", False)
        return linear(x, at + "mlp.down_proj", False)
    pictures = torch.tensor(np.stack(frame["images"])).cuda().float() / 127.5 - 1
    x = F.conv2d(pictures.permute(0, 3, 1, 2), get[VISION + "embeddings.patch_embedding.weight"],
                 get[VISION + "embeddings.patch_embedding.bias"], stride=14).flatten(2).transpose(1, 2)
    x = x + get[VISION + "embeddings.position_embedding.weight"]
    for i in range(27):
        at = f"{VISION}encoder.layers.{i}."
        h = layer_norm(x, at + "layer_norm1").view(*((1, 512) if joined else (2, 256)), 1152)
        o = attend(*(heads(linear(h, f"{at}self_attn.{t}_proj"), 16) for t in "qkv"), 2, 256, 1152)
        x = x + linear(o, at + "self_attn.out_proj")
        h = F.gelu(linear(layer_norm(x, at + "layer_norm2"), at + "mlp.fc1"), approximate="tanh")
        x = x + linear(h, at + "mlp.fc2")
    x = linear(layer_norm(x, VISION + "post_layernorm"), GEMMA + "model.multi_modal_projector.linear").view(512, 2048)
    x = torch.cat([x, get[GEMMA + "lm_head.weight"][torch.tensor(ids or frame["ids"]).cuda()] * 2048 ** 0.5])
    keys = []
    for i in range(18):
        at = f"{LANGUAGE}layers.{i}."
        h = rms(x) * (1 + get[at + "input_layernorm.weight"])
        q, k, v = (heads(linear(h, f"{at}self_attn.{t}_proj", False), n) for t, n in (("q", 8), ("k", 1), ("v", 1)))
        q, k = rotate(q, 0), rotate(k, 0)
        keys.append((k, v))
        x = x + linear(attend(q, k.expand(8, -1, -1), v.expand(8, -1, -1), len(x), 2048), at + "self_attn.o_proj",
                       False)
        x = x + ffn(rms(x) * (1 + get[at + "post_attention_layernorm.weight"]), at)
    last = keys[-1][0][0]
    keys = keys[-shift_keys:] + keys[:-shift_keys] if shift_keys else keys
    actions = torch.tensor(frame["noise"]).cuda()
    for time in times or [1 - s / STEPS for s in range(STEPS)]:
        angles = time * 2 * math.pi / (4e-3 * 1e3 ** torch.linspace(0, 1, 512, dtype=torch.float64, device="cuda"))
        style = F.silu(linear(torch.cat([angles.sin(), angles.cos()]).float(), "time_mlp_in"))
        style = F.silu(linear(style, "time_mlp_out"))
        r = linear(actions, "action_in_proj")
        for i in range(18):
            at = f"{EXPERT}layers.{i}."
            scale, shift, gate = linear(style, at + "input_layernorm.dense").chunk(3)
            h = rms(r) * (1 + scale) + shift
            q, k, v = (heads(linear(h, f"{at}self_attn.{t}_proj", False), n) for t, n in (("q", 8), ("k", 1), ("v", 1)))
            k, v = torch.cat([keys[i][0], rotate(k, len(x))], 1), torch.cat([keys[i][1], v], 1)
            o = attend(rotate(q, len(x)), k.expand(8, -1, -1), v.expand(8, -1, -1), 10, 2048)
            r = r + linear(o, at + "self_attn.o_proj", False) * gate
            scale, shift, gate = linear(style, at + "post_attention_layernorm.dense").chunk(3)
            r = r + ffn(rms(r) * (1 + scale) + shift, at) * gate
        scale, shift, _ = linear(style, EXPERT + "norm.dense").chunk(3)
        actions = actions - linear(rms(r) * (1 + scale) + shift, "action_out_proj") / STEPS
    return actions.cpu().numpy(), last.cpu().numpy()


def needs_the_device():
    if torch.cuda.is_available():
        has = torch.cuda.get_device_properties(0)
        if (has.major, has.minor, has.multi_processor_count) == (8, 9, 128):
            return
    pytest.skip("SM89 with 128 multiprocessors required")


def _frontend(prefix=""):
    needs_the_device()
    fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
    if not hasattr(fvk, "fused_sm89_kernels"):
        pytest.skip("built without -DGPU_ARCH=89 -DFLASHRT_ENABLE_FUSED_SM89=ON")
    from flash_rt.frontends.torch.pi05_rtx_fused_sm89 import Pi05TorchFrontendRtxFusedSm89
    stats = {"q01": [-1.0] * 32, "q99": [1.0] * 32}
    with tempfile.TemporaryDirectory() as directory:
        (pathlib.Path(directory) / "norm_stats.json").write_text(json.dumps({"actions": stats, "state": stats}))
        return Pi05TorchFrontendRtxFusedSm89(directory, num_steps=STEPS, weights=Checkpoint(prefix))


@pytest.fixture(scope="module")
def frontend():
    return _frontend()


def _call(fe, frame):
    """The normalized actions."""
    fe.set_prompt_tokens(frame["ids"])
    fe.infer(frame, noise=frame["noise"])
    return fe._host.actions.copy()


def _last_keys(fe):
    """The prefix's keys in the last layer as the action expert reads them, FP32 [rows, 256]."""
    count = fe.current_prompt_len
    b, (cells, tiles) = fe._buffers.of(count), P.language_tiles(count)
    at, rows = {t.data_ptr(): t for t in fe._buffers.tensors}, cells * tiles * 16
    codes = at[b["key"]][17 * b["key_bytes"]:][:rows * 256].view(torch.int8).view(4, rows, 64).float()
    scales = at[b["key_scale"]].view(torch.float32).view(18, 4, P.SCALE_CELLS)[17, :, :cells * tiles]
    keys = (codes * scales.repeat_interleave(16, 1)[..., None]).transpose(0, 1).reshape(rows, 128, 2)
    return keys.transpose(1, 2).reshape(rows, 256)[:512 + count].cpu().numpy()    # two that turn together: neighbours


def test_no_kernel_goes_past_a_buffer():
    """In a process of its own: a kernel that did would take the CUDA context with it."""
    needs_the_device()
    gc.collect()
    torch.cuda.empty_cache()               # what other tests held; the process needs it
    run = subprocess.run([sys.executable, __file__], capture_output=True, text=True, timeout=600,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))})
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    assert "nothing went past" in run.stdout


def at_the_end_of_mappings(alignment=16):
    """(function: tensor -> its copy at the end of a mapping of its own, list of the sizes): behind the copy, up to the
    alignment, and in front of the mapping there is no memory."""
    from flash_rt.runtime.kernel_launch import check, driver
    page, u64, size_t, sizes = 2 << 20, ctypes.c_uint64, ctypes.c_size_t, []
    torch.zeros(1).cuda()
    # CUmemAllocationProp (pinned, on device 0) and CUmemAccessDesc (device 0, read and write)
    kind, access = (ctypes.c_int * 8)(1, 0, 1, 0), (ctypes.c_int * 3)(1, 0, 3)

    def place(tensor):
        used = tensor.numel() * tensor.element_size()
        size, room, memory = -(-used // page) * page, u64(), u64()
        check(driver().cuMemAddressReserve(ctypes.byref(room), size_t(size + 2 * page), size_t(0), u64(0), u64(0)), "a")
        check(driver().cuMemCreate(ctypes.byref(memory), size_t(size), kind, u64(0)), "b")
        check(driver().cuMemMap(u64(room.value + page), size_t(size), size_t(0), memory, u64(0)), "c")
        check(driver().cuMemSetAccess(u64(room.value + page), size_t(size), access, size_t(1)), "d")
        start = room.value + page + (size - used) // alignment * alignment
        storage = torch._C._construct_storage_from_data_pointer(start, torch.device("cuda:0"), used)
        sizes.append(used)
        return torch.empty(0, dtype=tensor.dtype, device="cuda").set_(storage, 0, tensor.shape).copy_(tensor)
    return place, sizes


def wait_after_every_launch():
    """Makes every launch wait for its end, so that an error names the kernel."""
    from flash_rt.runtime.kernel_launch import check, driver
    launch = Kernel.launch

    def launch_and_wait(self, stream, **arguments):
        launch(self, stream, **arguments)
        check(driver().cuStreamSynchronize(ctypes.c_void_p(stream)), self.name)
    Kernel.launch = launch_and_wait


def _one_at_a_time(fe, frame):
    """The same call without a graph."""
    from flash_rt.runtime.kernel_graph import StreamLaunches
    fe.set_prompt_tokens(frame["ids"])
    for view, picture in enumerate(frame["images"]):
        fe._host.pictures[view] = picture
    fe._host.noise.copy_(torch.from_numpy(frame["noise"]))
    count = len(frame["ids"])
    P.policy(StreamLaunches(fe._stream.cuda_stream), fe._kernels, fe._buffers.of(count), fe._weights, text_tokens=count,
             steps=STEPS, host=fe._host.pointers)
    fe._stream.synchronize()
    return fe._host.actions.copy()


def _call_at_the_edge():
    from flash_rt.frontends.torch import _pi05_fused_weights_sm89 as weights
    torch.cuda.init()
    place, sizes = at_the_end_of_mappings()
    held, zeros, make = weights.Held.__call__, torch.zeros, weights.FusedBuffers._new
    weights.Held.__call__ = lambda self, tensor: held(self, place(tensor.contiguous()))
    prefixes = weights.FusedBuffers.of

    def guarded(function):
        def call(self, *arguments):
            with patch.object(torch, "zeros", lambda *shape, **options: place(zeros(*shape, **options))):
                return function(self, *arguments)
        return call
    weights.FusedBuffers._new, weights.FusedBuffers.of = guarded(make), guarded(prefixes)
    wait_after_every_launch()
    fe = _frontend()
    for tokens in (1, 16, 17, 64):                         # the ends of both layouts
        frame = _frame(tokens)
        assert np.array_equal(_one_at_a_time(fe, frame), _call(fe, frame)), tokens
    print(f"{len(sizes)} tensors, nothing went past one")


def _error(got, want):
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


@pytest.mark.parametrize("tokens", [7, 41])
def test_keys_and_actions_follow_the_reference(frontend, tokens):
    frame = _frame(tokens)
    moved, keys = _call(frontend, frame) - frame["noise"], _last_keys(frontend)
    weights = Checkpoint(rounded=True)                     # what is left are the operands' INT8

    def errors(get=weights, **change):
        actions, last = _reference(get, frame, **change)
        return _error(moved, actions - frame["noise"]), _error(keys[:512], last[:512]), _error(keys[512:], last[512:])
    actions, image, text = errors()
    print(f"{tokens} tokens: actions {actions:.4f}, keys {image:.4f}, {text:.4f}")
    assert actions < 0.04 and image < 0.06 and text < 0.06                      # 27 and 17 layers of them in the keys
    assert errors(Checkpoint())[0] < 0.15                  # INT4 on Gaussian weights
    ids = frame["ids"][:-1] + [(frame["ids"][-1] + 1) % VOCABULARY]
    for change, of in (({"joined": True}, 1), ({"ids": ids}, 2), ({"times": [1.0, 0.5, 0.5]}, 0),
                       ({"shift_keys": 1}, 0)):
        seen = errors(**change)
        print(list(change), "%.4f %.4f %.4f" % seen)
        assert seen[of] > 1.6 * (actions, image, text)[of], change


def test_replays_launches_one_at_a_time_and_lerobots_names_give_the_same_bits(frontend):
    frames = [_frame(7), _frame(41, 1), _frame(16, 2)]
    want = [_call(frontend, frame) for frame in frames]
    for i in range(60):
        assert np.array_equal(_call(frontend, frames[i % 3]), want[i % 3]), i
    for frame, expected in zip(frames, want):
        for _ in range(30):
            frontend.infer(frame) if frontend.current_prompt_len == len(frame["ids"]) else None
        assert np.array_equal(_one_at_a_time(frontend, frame), expected)
        assert np.array_equal(_call(frontend, frame), expected)
    other = _frontend("model.")
    assert np.array_equal(_call(other, frames[0]), want[0])


def test_what_a_call_returns(frontend):
    frame = _frame(7)
    raw = _call(frontend, frame)
    first = frontend.infer({"image": frame["images"][0], "wrist_image": frame["images"][1]}, noise=frame["noise"])
    assert first["actions"].shape == (10, 7) and np.allclose(first["actions"], raw[:, :7], atol=1e-5)
    kept = first["actions"].copy()
    drawn = frontend.infer(frame, generator=torch.Generator().manual_seed(1), return_noise=True)
    assert np.array_equal(first["actions"], kept)          # the next call does not write over it
    assert np.array_equal(drawn["noise"], torch.randn(10, 32, generator=torch.Generator().manual_seed(1)).numpy())
    again = frontend.infer(frame, noise=drawn["noise"])["actions"]
    assert np.array_equal(drawn["actions"], again) and not np.array_equal(again, kept)
    assert frontend.get_latency_stats()["count"] == len(frontend.latency_records) > 0


def test_a_call_after_an_interrupt(frontend):
    frame = _frame(7)
    want = _call(frontend, frame)

    def interrupted():
        raise KeyboardInterrupt
    frontend._await_done = interrupted
    try:
        with pytest.raises(KeyboardInterrupt):
            frontend.infer(_frame(7, 5))
        assert frontend._stream.query()                    # nothing is left running
    finally:
        del frontend._await_done
    assert np.array_equal(_call(frontend, frame), want)


def test_a_prompt_that_fails_leaves_the_one_before(frontend, monkeypatch):
    frame = _frame(7)
    want = _call(frontend, frame)

    def fails(text_tokens):
        raise MemoryError
    with monkeypatch.context() as patch:
        patch.setattr(frontend, "_graph", fails)
        with pytest.raises(MemoryError):
            frontend.set_prompt_tokens(_frame(9, 3)["ids"])
    frontend.infer(frame, noise=frame["noise"])
    assert np.array_equal(frontend._host.actions, want)


if __name__ == "__main__":
    _call_at_the_edge()
