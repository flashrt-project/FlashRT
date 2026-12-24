"""The fused GR00T N1.7 pipeline for SM89 (``pipeline_rtx_fused_sm89``, ``GrootN17TorchFrontendRtxFusedSm89``).

Without a GPU: the launch table agrees with the kernel sources; the graph of a call launches every kernel with exactly
its parameters, clears a norm's statistics before they are written and leaves them alone while they are read, and marks
the partial sums of a launch otherwise than those of the launch before it; packed weights keep their values and places;
the option selects the frontend.

On SM89 (built with -DGPU_ARCH=89 -DFLASHRT_ENABLE_FUSED_SM89=ON), with random weights: the backbone's features, the
cross layers' keys and values and the actions against an FP32 implementation written from the checkpoint's names, and
the measures see what they should; the picture entry equals the ``pixel_values`` one bit for bit, as do graph replays
and launches one at a time; token ids of another layout give no actions; and with every buffer at the end of a mapping
of its own no kernel goes past one.
"""

import collections
import gc
import math
import os
import subprocess
import sys
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

import numpy as np  # noqa: E402

import test_groot_n17_rtx_fused as sm120  # noqa: E402  (the random checkpoint, its frames and the FP32 backbone)
import test_pi05_rtx_fused_sm89 as shared  # noqa: E402
from flash_rt.models.groot_n17 import pipeline_rtx_fused_sm89 as P  # noqa: E402

STEPS, TEXT = sm120.STEPS, sm120.TEXT


# ── without a GPU ──

def test_the_launch_table_agrees_with_the_sources():
    from flash_rt.models.pi05 import pipeline_rtx_fused_sm89 as pi05
    assert P.KERNELS.keys() | pi05.KERNELS.keys() == shared.registered().keys()
    assert P.KERNELS.keys() & pi05.KERNELS.keys() == {"copy", "actions_to_host"}


def test_the_library_has_blocks_of_the_table():
    fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
    if not hasattr(fvk, "fused_sm89_kernels"):
        pytest.skip("built without the fused kernels")
    got = fvk.fused_sm89_kernels()
    assert {name: got[name][1] for name in P.KERNELS} == {name: block for name, (_, block, _) in P.KERNELS.items()}


def record(steps=4, text=21, source="host"):
    count = iter(range(1 << 24, 1 << 50, 1 << 24))

    def new():
        return next(count)

    def many(n, make=new):
        return [make() for _ in range(n)]

    def product(*more):
        return lambda: {name: new() for name in ("weight", "weight_scale", "ahead", "ahead_lines", *more)}
    normed, plain, pair = product("norm_c1", "norm_c2"), product("bias"), lambda: {"norm_c1": new(), "norm_c2": new()}
    norm = lambda: {"norm_weight": new(), "norm_bias": new()}  # noqa: E731

    def layer(qkv, o, up, down):
        return lambda: {"norm1": new(), "norm2": new(), "qkv": qkv(), "o": o(), "ffn_up": up(), "ffn_down": down()}
    w = shared.Addresses(
        count, vit=many(24, layer(normed, plain, normed, plain)), patch_embed=plain(), vlln=norm(), text_kv=plain(),
        image_kv=plain(), llm=many(16, layer(product("head_norm_weight"), plain, product(), plain)),
        vlsa=many(4, layer(normed, plain, normed, plain)),
        mergers=many(4, lambda: {"norm": norm(), "fc1": plain(), "fc2": plain()}), constants=many(steps),
        first_norm=many(steps), encode_in_bias=many(steps), decode_in=many(steps), decode_in_norm=many(steps, pair))
    b = shared.Addresses(
        count, v_codes=many(4), v_scales=many(4), t_codes=many(4), t_scales=many(4), v_partials=many(2),
        injected=many(3), mergers=many(4, lambda: {"codes": many(2), "scales": many(2)}))
    dims = {"tokens": 128 + text, "text_tokens": text, "image_runs": [5, 72], "steps": steps, "t_rope": new(),
            "text_rows": new(), "image_rows": new(), "vocabulary": 512, "placeholder": 7}
    g = shared.Recorder(P.KERNELS)
    host = {name: new() for name in ("pictures", "state", "noise", "actions", "done")} if source == "host" else None
    assert P.policy(g, g.kernels, b, w, dims, host=host, frame=source == "device") == len(g.nodes) - 1
    return g.nodes, b, w


@pytest.mark.parametrize("steps", [1, 4])
@pytest.mark.parametrize("source", ["host", "device", "again"])
def test_a_call_launches_every_part(steps, source):
    nodes, b, w = record(steps, source=source)
    got = collections.Counter(name for name, _, _ in nodes)
    assert got["vit_qkv"] == got["vit_attention"] == got["vit_ffn_up"] == 2 * 24                 # a chain per picture
    assert got["llm_attention"] == 16 and got["vlsa_attention"] == 4 and got["llm_ffn_down_deepstack"] == 3
    assert got["merger_fc1"] == got["merger_fc2"] == 4 and got["tap_norm"] == 6 and got["merger_norm"] == 2
    assert got["action_step"] == got["action_encode_in"] == got["action_decode_out"] == steps
    ends = {"host": {"copy", "pixels", "actions_to_host"}, "again": {"actions_out"},
            "device": {"actions_out", "pixel_values", "check_token_ids"}}
    assert set(P.KERNELS) - set(got) == set().union(*ends.values()) - ends[source]
    done, by = [], collections.defaultdict(list)           # what has finished before a node begins
    for i, (name, after, _) in enumerate(nodes):
        done.append(set().union(*(done[node] | {node} for node in after)) if after else set())
        by[name].append(i)
    assert len(done[-1]) == len(nodes) - 1
    for fc2 in by["merger_fc2"]:                           # the image's rows are written over the embedded ones
        assert nodes[fc2][2]["output"] != b["t_residual"] or by["embed_tokens"][0] in done[fc2]
    for view, tap in enumerate(by["tap_norm"][:2]):        # the next layer writes the residual the merger reads
        first = nodes[tap][2]["residual"]
        layers = [i for i in by["vit_attention_output"] if nodes[i][2]["residual"] == first]
        assert len(layers) == 24 and tap in done[layers[P.TAPS[0] + 1]]
    for step, node in enumerate(by["action_step"]):
        assert {by["state_encode_out"][0], by["cross_text_kv"][0], by["cross_image_kv"][0]} <= done[node]
        assert nodes[node][2]["constants"] == w["constants"][step]


def test_statistics_are_cleared_before_written_and_left_alone_while_read():
    nodes, b, _ = record()
    rows = {"v_stats": 256, "t_stats": P.TOKENS, "s_stats": P.TOKENS, "v_end_stats": 256, "t_end_stats": P.TOKENS}

    def slot(address):
        name = max((n for n in rows if b[n] <= address), key=lambda n: b[n])
        at, rest = divmod(address - b[name], rows[name] * P.STATS_STRIDE)
        assert rest == 0
        return name, at
    clean = {(name, i) for name in rows for i in range(8)}
    written, last_read = set(), {}
    for _ in range(3):                                     # calls behind each other
        last_read.clear()
        for name, _, arguments in nodes:
            both = name == "vit_patch_embed"               # a launch for both pictures: two pictures' rows in a row

            def slots(key):
                buffer, at = slot(arguments[key])
                return {(buffer, at), (buffer, at + 1)} if both else {(buffer, at)}
            if "input_stats" in arguments:
                read = slots("input_stats")
                assert read <= written, name
                last_read.update({(buffer, at % 2 if buffer[0] == "v" else 0): (buffer, at) for buffer, at in read})
            out = slots("output_stats") if "output_stats" in arguments else set()
            for key in ("clear_stats", "clear_end_stats"):
                if key in arguments:
                    cleared = slots(key)
                    assert not cleared & out and not cleared & written & set(last_read.values()), name
                    clean |= cleared
                    written -= cleared
            assert out <= clean, name
            clean -= out
            written |= out


def test_partial_sums_are_marked_in_turns():
    marks = collections.defaultdict(list)
    for name, _, arguments in record()[0]:
        if "partials" in arguments:
            marks[arguments["partials"]].append(arguments["bit"])
    assert len(marks) == 3
    for bits in marks.values():                            # also over the end of a call
        assert len(bits) % 2 == 0 and all(a != b for a, b in zip(bits, bits[1:] + bits[:1]))


def test_int4_weights_keep_their_values_and_places():
    from flash_rt.frontends.torch import _groot_n17_fused_weights_sm89 as W
    g = torch.Generator().manual_seed(0)
    for n, k, part in ((1536, 1536, 192), (1536, 6144, 768)):
        weight = torch.randn(n, k, generator=g) * torch.linspace(0.1, 3, n)[:, None]
        codes, numbers, scales = W.quantize_int4(weight, part)
        assert int(codes.abs().max()) <= 7 and 1 <= int(numbers.min()) and int(numbers.max()) <= 17
        assert scales.shape == (n, k // part)
        assert float((W.dequantize_int4(codes, numbers, scales) - weight).norm() / weight.norm()) < 0.12
        packed = W.pack_int4(codes, numbers, scales)
        assert packed.numel() % 128 == 0 and packed.numel() >= n * k // 2 + n * k // 32 + scales.numel() * 4
        beside = packed[n * k // 2:][:n // 8 * (k // 192) * 64].view(n // 8, k // 192, 8, 8)
        assert torch.equal(beside[..., :6].transpose(1, 2).reshape(n, k // 32), numbers)


def test_balanced_weights_are_the_same_model():
    """The norm's scale times the matrix, column by column, is what it was."""
    from flash_rt.frontends.torch import _groot_n17_fused_weights_sm89 as W
    g, tensors = torch.Generator().manual_seed(0), {}

    def get(name):
        if name not in tensors:
            shape = sm120._checkpoint_shapes()[name]
            tensors[name] = torch.randn(shape, generator=g)
        return tensors[name]
    with patch.object(P, "V_LAYERS", 1), patch.object(P, "L_LAYERS", 1):
        new = W.balanced(get)
        for scale, matrix in (("backbone.model.model.visual.blocks.0.norm1.weight",
                               "backbone.model.model.visual.blocks.0.attn.qkv.weight"),
                              ("backbone.model.model.language_model.layers.0.input_layernorm.weight",
                               "backbone.model.model.language_model.layers.0.self_attn.k_proj.weight")):
            assert not torch.allclose(new(matrix), get(matrix))
            assert torch.allclose(new(matrix) * new(scale), get(matrix) * get(scale), rtol=1e-4, atol=1e-5)
        layer = "backbone.model.model.language_model.layers.0."
        up, down = layer + "mlp.up_proj.weight", layer + "mlp.down_proj.weight"
        norm = layer + "post_attention_layernorm.weight"
        x = torch.randn(3, 2048, generator=g)
        want = ((x * get(norm)) @ get(up).T) @ get(down).T
        assert torch.allclose(((x * new(norm)) @ new(up).T) @ new(down).T, want, rtol=1e-3, atol=2e-1)


def test_other_devices_are_refused(monkeypatch):
    from flash_rt import _extensions
    from flash_rt.api import load_model
    from flash_rt.frontends.torch.groot_n17_rtx_fused_sm89 import GrootN17TorchFrontendRtxFusedSm89
    shared.refused_on_other_devices(monkeypatch, lambda: GrootN17TorchFrontendRtxFusedSm89("no such directory"))
    monkeypatch.setattr(_extensions, "require", lambda *a, **k: None)
    monkeypatch.setenv("FLASHRT_GROOT_N17_KERNEL_MODE", "fused")
    shared.refused_on_other_devices(monkeypatch, lambda: load_model(
        "no such directory", config="groot_n17", hardware="rtx_sm89", embodiment_tag="libero_sim"))


def test_the_option_selects_the_frontend(monkeypatch):
    from flash_rt import _extensions
    from flash_rt.api import load_model
    from flash_rt.frontends.torch import groot_n17_rtx_fused_sm89, groot_n17_rtx_sm89
    built = []
    monkeypatch.setattr(_extensions, "require", lambda *a, **k: None)

    def stand_in(kind):
        class Frontend:
            def __init__(self, checkpoint_path, *, num_views=2, embodiment_tag="", device="cuda:0"):
                built.append((kind, num_views, embodiment_tag))
        return Frontend
    default = next(name for name in vars(groot_n17_rtx_sm89) if name.startswith("GrootN17TorchFrontendRtxSm89"))
    monkeypatch.setattr(groot_n17_rtx_sm89, default, stand_in("default"))
    monkeypatch.setattr(groot_n17_rtx_fused_sm89, "GrootN17TorchFrontendRtxFusedSm89", stand_in("fused"))
    monkeypatch.delenv("FLASHRT_GROOT_N17_KERNEL_MODE", raising=False)
    options = {"config": "groot_n17", "hardware": "rtx_sm89", "embodiment_tag": "libero_sim"}
    load_model("x", **options)
    monkeypatch.setenv("FLASHRT_GROOT_N17_KERNEL_MODE", "fused")
    load_model("x", **options)
    load_model("x", **options, use_fp4=True)               # as on SM120
    assert built == [("default", 2, "libero_sim")] + [("fused", 2, "libero_sim")] * 2
    monkeypatch.setenv("FLASHRT_GROOT_N17_KERNEL_MODE", "fuse")
    with pytest.raises(ValueError, match="must be skinny or fused"):
        load_model("x", **options)


# ── on SM89, random weights ──

@torch.no_grad()
def _reference_actions(get, frame, *, text_kv, image_kv, times=None):
    """The denoising steps in FP32 from the checkpoint's tensors (``get``), and the cross layers' keys and values."""
    slot, head = 2, "action_head."                         # of the embodiment

    def linear(x, name):
        return x @ get(name + ".weight").float().T + get(name + ".bias").float()

    def mlp(x, name):
        return x @ get(f"{head}{name}.W")[slot].float() + get(f"{head}{name}.b")[slot].float()

    def norm(x):
        return F.layer_norm(x, x.shape[-1:], eps=1e-5)
    actions, state = frame["noise"].cuda().float().view(40, 132), frame["state"].cuda().float().view(1, 132)
    state = mlp(mlp(state, "state_encoder.layer1").relu(), "state_encoder.layer2")
    for time in times or [int(s / STEPS * 1000) for s in range(STEPS)]:
        half = torch.arange(768, device="cuda")
        tau = (time * torch.exp(-half * (math.log(10000.0) / 768))).expand(40, -1)
        a = torch.cat([mlp(actions, "action_encoder.W1"), tau.sin(), tau.cos()], -1)
        a = mlp(F.silu(mlp(a, "action_encoder.W2")), "action_encoder.W3")
        r = torch.cat([state, a + get(head + "position_embedding.weight")[:40].float()])
        angles = time * torch.exp(-math.log(10000.0) * torch.arange(128, device="cuda") / 127)
        name = head + "model.timestep_encoder.timestep_embedder.linear_"
        style = F.silu(linear(F.silu(linear(torch.cat([angles.cos(), angles.sin()]), name + "1")), name + "2"))
        for li in range(32):
            block = f"{head}model.transformer_blocks.{li}."
            scale, shift = linear(style, block + "norm1.linear").chunk(2)
            x = norm(r) * (1 + scale) + shift
            q = linear(x, block + "attn1.to_q")
            if li % 2:
                k, v = linear(x, block + "attn1.to_k"), linear(x, block + "attn1.to_v")
            else:
                k, v = (image_kv if li % 4 else text_kv)[:, li // 4 * 3072:][:, :3072].float().chunk(2, -1)
            r = r + linear(sm120._attend(*(sm120._heads(t, 48) for t in (q, k, v))), block + "attn1.to_out.0")
            r = r + linear(F.gelu(linear(norm(r), block + "ff.net.0.proj"), approximate="tanh"), block + "ff.net.2")
        shift, scale = linear(style, head + "model.proj_out_1").chunk(2)
        x = linear(norm(r) * (1 + scale) + shift, head + "model.proj_out_2")[1:]
        actions = actions + mlp(mlp(x, "action_decoder.layer1").relu(), "action_decoder.layer2") / STEPS
    return actions


def _frontend():
    shared.needs_the_device()
    fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
    if not hasattr(fvk, "fused_sm89_kernels"):
        pytest.skip("built without -DGPU_ARCH=89 -DFLASHRT_ENABLE_FUSED_SM89=ON")
    from flash_rt.frontends.torch.groot_n17_rtx_fused_sm89 import GrootN17TorchFrontendRtxFusedSm89
    torch.cuda.init()
    return GrootN17TorchFrontendRtxFusedSm89(None, weights=sm120._Checkpoint(), embodiment_tag="libero_sim")


@pytest.fixture(scope="module")
def policy():
    """(random checkpoint, frontend prepared for a frame, the frame)."""
    fe, frame = _frontend(), sm120._aux()
    fe.set_prompt(aux=frame, num_inference_timesteps=STEPS)
    return sm120._Checkpoint(), fe, frame


def test_no_kernel_goes_past_a_buffer():
    """In a process of its own: a kernel that did would take the CUDA context with it."""
    shared.needs_the_device()
    gc.collect()
    torch.cuda.empty_cache()               # what other tests held; the process needs it
    run = subprocess.run([sys.executable, __file__], capture_output=True, text=True, timeout=600,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))})
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    assert "nothing went past" in run.stdout


def at_the_end_of_mappings(alignment=16):
    return shared.at_the_end_of_mappings(alignment)


def _call_at_the_edge():
    from flash_rt.frontends.torch import _groot_n17_fused_weights as weights
    from flash_rt.frontends.torch import _groot_n17_fused_weights_sm89 as weights_sm89
    torch.cuda.init()
    place, sizes = at_the_end_of_mappings()
    held, zeros, make = weights._Held.__call__, torch.zeros, weights_sm89.FusedBuffers.__init__
    weights._Held.__call__ = lambda self, tensor: held(self, place(tensor.contiguous()))

    def buffers(self, device):
        with patch.object(torch, "zeros", lambda *shape, **options: place(zeros(*shape, **options))):
            make(self, device)
    weights_sm89.FusedBuffers.__init__ = buffers
    shared.wait_after_every_launch()
    for text in ((5, 3, 24), (1, 1, 1)):
        fe, frame = _frontend(), sm120._aux(text)
        fe.set_prompt(aux=frame, num_inference_timesteps=STEPS)
        got = sm120._call(fe, frame)
        _one_at_a_time(fe, frame)
        assert torch.equal(got, fe._buffers["actions_out"])
        assert sm120._pictures(fe, frame).shape == (1, 40, 132)
    print(f"{len(sizes)} tensors, nothing went past one")


def _one_at_a_time(fe, frame):
    """The same call without a graph."""
    from flash_rt.runtime.kernel_graph import StreamLaunches
    fe._stage(frame)
    fe._buffers["state_in"].copy_(frame["state"][0, 0])
    fe._buffers["actions"].copy_(frame["noise"][0])
    torch.cuda.synchronize()
    P.policy(StreamLaunches(fe._stream.cuda_stream), fe._kernels, fe._buffers.pointers, fe._weights, fe._dims,
             frame=True)
    torch.cuda.synchronize()


@torch.no_grad()
def test_the_backbone_follows_the_reference(policy):
    get, fe, _ = policy
    for seed in (0, 1):                                    # the prompt's frame; other pictures and tokens
        frame = sm120._aux(seed=seed)
        sm120._call(fe, frame)
        features = fe.backbone_features[0]
        error = sm120._error(features, sm120._reference_features(get, fe, frame))
        print(f"features {error:.4f}")
        assert error < 0.06                                # INT8 on both sides of 100 products, Gaussian weights
        for change in ({"joined": True}, {"causal": False}, {"deepstack": False}):
            assert sm120._error(features, sm120._reference_features(get, fe, frame, **change)) > 1.6 * error, change


@torch.no_grad()
def test_keys_values_and_actions_follow_the_reference(policy):
    from flash_rt.frontends.torch import _groot_n17_fused_weights_sm89 as W
    get, fe, frame = policy
    noise = frame["noise"][0].cuda()
    moved = sm120._call(fe, frame)[0] - noise
    image, features = frame["visual_pos_masks"][0].cuda(), fe.backbone_features[0].float()
    kv = {"text": fe._buffers["text_kv"][:sum(TEXT)], "image": fe._buffers["image_kv"]}
    for name, rows, first in (("text", ~image, 0), ("image", image, 2)):
        weight, bias = (torch.cat([get[f"action_head.model.transformer_blocks.{4 * j + first}.attn1.to_{x}.{part}"]
                                   for j in range(8) for x in "kv"]).float() for part in ("weight", "bias"))
        error = sm120._error(kv[name], features[rows] @ weight.T + bias)
        print(f"{name} keys and values {error:.4f}")
        assert error < 0.02                                # INT8 on both sides
    kv = {f"{name}_kv": t for name, t in kv.items()}

    def rounded(name):                                     # the products' weights as the kernels' INT4 has them
        x = get[name]
        if "transformer_blocks" not in name or not name.endswith("weight") or "norm" in name:
            return x
        layer = int(name.split("transformer_blocks.")[1].split(".")[0])
        which = 1 if "to_out" in name else 2 if "net.0" in name else 3 if "net.2" in name else 0
        return W.dequantize_int4(*W.quantize_int4(x, P.A_PARTS[layer % 2][which])).float()

    def error(weights=rounded, **change):
        return sm120._error(moved, _reference_actions(weights, frame, **{**kv, **change}) - noise)
    measured, plain = error(), error(get.__getitem__)
    print(f"actions {measured:.4f}, against weights that are not rounded {plain:.4f}")
    assert measured < 0.05 and plain < 0.2
    for change in ({"times": [0, 0]}, {"text_kv": kv["text_kv"].roll(1536, 1)},
                   {"image_kv": kv["image_kv"].roll(1536, 1)}):
        seen = error(**change)
        print(list(change), f"{seen:.4f}")
        assert seen > 1.6 * measured, list(change)


def test_pictures_and_pixel_values_give_the_same_bits(policy):
    cv2 = pytest.importorskip("cv2")
    _, fe, frame = policy
    seen = np.stack([cv2.resize(p[6:249, 6:249].copy(), (256, 256), interpolation=cv2.INTER_AREA)
                     for p in frame["pictures"]])
    want = sm120._call(fe, {**frame, "pixel_values": sm120._pixel_values(torch.from_numpy(seen))}).cpu().numpy()
    got = sm120._pictures(fe, frame, input_ids=frame["input_ids"])
    kept = got.copy()
    assert got.shape == (1, 40, 132) and np.array_equal(got, want)
    other = sm120._pictures(fe, sm120._aux(seed=1), input_ids=sm120._aux(seed=1)["input_ids"])
    assert np.array_equal(got, kept) and not np.array_equal(got, other)      # the next call does not write over it
    assert np.array_equal(sm120._pictures(fe, frame, input_ids=frame["input_ids"]), want)


def test_replays_and_launches_one_at_a_time_give_the_same_bits(policy):
    _, fe, _ = policy
    frames = [sm120._aux(seed=seed) for seed in range(2)]
    want = [sm120._call(fe, f) for f in frames]
    assert not torch.equal(*want)
    for i in range(100):
        assert torch.equal(sm120._call(fe, frames[i % 2]), want[i % 2]), i
    _one_at_a_time(fe, frames[0])
    assert torch.equal(fe._buffers["actions_out"], want[0])
    again = fe.infer(frames[0]["state"], initial_noise=frames[0]["noise"])   # its pictures and token ids once more
    assert torch.equal(again, want[0])


def test_token_ids_of_another_layout_give_no_actions(policy):
    _, fe, frame = policy
    want = sm120._call(fe, frame)
    own = frame["input_ids"]
    for ids in (own.roll(1, -1), own.masked_fill(own == own[0, 2], -1)):
        with pytest.raises(ValueError, match="input_ids must"):                # in host memory: refused at once
            sm120._call(fe, {**frame, "input_ids": ids})
        assert sm120._call(fe, {**frame, "input_ids": ids.cuda()}).isnan().all()
        with pytest.raises(ValueError, match="were refused"):
            sm120._pictures(fe, frame)
        assert torch.equal(sm120._call(fe, frame), want)


if __name__ == "__main__":
    _call_at_the_edge()
