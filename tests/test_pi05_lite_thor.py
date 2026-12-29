"""SM110 Lite contracts, with opt-in real-checkpoint GPU checks."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

try:
    import torch
except ImportError:
    pytest.skip("torch is required", allow_module_level=True)

import flash_rt
from flash_rt.frontends.torch import _pi05_fused_lite_weights as lite
from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as fused
from flash_rt.frontends.torch import _pi05_thor_lite_weights as weights
from flash_rt.models.pi05 import adaptive
from flash_rt.models.pi05 import pipeline_thor_lite as T

ROOT = Path(__file__).resolve().parents[1]
CK = os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT")
STORE = os.environ.get("PI05_LITE_DIR")
GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0), reason="needs Thor"
)


def _decode(pairs, sf):
    n, k = len(pairs), pairs.shape[1] * 2
    s = sf.reshape(-1, k // 64, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(-1, k // 16)
    return lite._decode(pairs, s[:n])


@pytest.mark.parametrize("gate_up", [False, True])
def test_repack_preserves_codes_and_scale_bytes(gate_up):
    x = torch.randn(256, 128, generator=torch.Generator().manual_seed(238))
    w = fused._in_turns(*x.chunk(2)) if gate_up else x
    packed = fused.wide_weight(w)
    product = weights.repack(packed, *w.shape, "cpu", gate_up=gate_up)
    if gate_up:
        x = torch.stack(x.chunk(2), dim=1).flatten(0, 1)
    codes, sf, unit = fused.quantize_nvfp4(x)
    assert product.unit == unit
    assert torch.equal(product.pairs, codes[:, ::2] | (codes[:, 1::2] << 4))
    # Check every atom by the independent CUTLASS coordinate formula.
    i, j = torch.meshgrid(torch.arange(len(x)), torch.arange(x.shape[1] // 16), indexing="ij")
    offset = (i // 128 * (x.shape[1] // 64) + j // 4) * 512 + (i % 32) * 16 + (i // 32 % 4) * 4 + j % 4
    assert torch.equal(product.scales.flatten()[offset], sf)


def test_build_and_registry_are_opt_in():
    cmake = (ROOT / "CMakeLists.txt").read_text()
    assert 'option(FLASHRT_ENABLE_PI05_THOR_LITE "Build Pi0.5 Lite with native SM110 NVFP4 GEMMs" OFF)' in cmake
    assert 'NOT GPU_ARCH STREQUAL "110" OR NOT FLASHRT_ENABLE_PI05_THOR' in cmake
    assert "FLASHRT_HAVE_PI05_THOR_LITE=1" in cmake
    assert "pi05_thor_lite_obj" in cmake
    assert "pi05_lite.cu" in cmake


@pytest.mark.parametrize("images", [256, 512])
def test_buffers_cover_odd_and_max_lengths(images):
    buffers = T._buffers(images)
    for tokens in range(1, 201):
        layout = T.Layout(tokens, images)
        m = layout.rows
        assert layout.full_rows == 512 + tokens
        assert buffers["logits"] >= m * 8 * (m + m % 2) * 2
        assert buffers["product"] >= max(m * 2560, 512 * 4352, 10 * 8192) * 2
        assert buffers["hidden"] >= m * 16384 // 2
        assert buffers["kept"] >= ((m + 15) // 16) * 16 * 4
        assert buffers["keys"] == buffers["values"] >= 18 * (m + 10) * 256 * 2
        assert buffers["hidden_sf"] >= ((m + 127) // 128) * 128 * 16384 // 16
        parts = (m + 10 + 63) // 64
        assert buffers["logits"] >= parts * 80 * 256 * 4
        assert buffers["stats"] >= parts * 80 * 2 * 4
        assert buffers["a_residual"] == 10 * 1024 * 4
        assert buffers["a_end_stats"] == 10 * 128


@pytest.mark.parametrize(
    "arguments",
    [
        {"state_prompt_mode": "fixed"},
        {"state_prompt_fixed_max_len": 112},
        {"action_dim": 6},
        {"num_steps": 10},
        {"action_horizon": 8},
        {"framework": "jax"},
        {"use_fp16": True},
        {"fp4_layers": [0, 1]},
        {"use_awq": True},
        {"awq_alpha": 0.8},
        {"use_fp4_siglip_ffn": False},
        {"encoder_down_variant": 8},
        {"use_fp4_encoder_attn": False},
    ],
)
def test_public_api_rejects_incompatible_options(arguments):
    with pytest.raises(ValueError, match="Pi0.5"):
        flash_rt.load_model("ck", config="pi05", hardware="thor", pi05_lite="compact", **arguments)


@pytest.fixture(scope="module")
def kernels():
    torch.cuda.init()
    fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
    if not hasattr(fvk, "pi05_thor_lite_kernels"):
        pytest.skip("build the Thor Lite kernels")
    return T.load_kernels()


@GPU
@pytest.mark.parametrize(
    "m,n,k,variant",
    [
        (10, 2560, 1024, 28),
        (10, 1024, 2048, 28),
        (10, 8192, 1024, 28),
        (10, 1024, 4096, 28),
        (257, 256, 3072, 4),
        (272, 128, 16128, 6),
    ],
)
def test_native_gemm_with_fitted_layout(kernels, m, n, k, variant):
    from flash_rt import flash_rt_pi05_thor as ops

    torch.manual_seed(983)
    stream = torch.cuda.current_stream().cuda_stream
    x = torch.randn(m, k, device="cuda", dtype=torch.half)
    w = torch.randn(n, k, device="cuda") * 0.02
    a = torch.empty(m, k // 2, dtype=torch.uint8, device="cuda")
    sf = torch.zeros((m + 127) // 128 * 128 * k // 16, dtype=torch.uint8, device="cuda")
    kernels["thor_quant"].launch(
        stream, grid=(m, 1, 1), input=x.data_ptr(), output=a.data_ptr(), sf=sf.data_ptr(), k=k, gain=16.0
    )
    fitted = weights.repack(fused.wide_weight(w), n, k, "cuda")
    fast = weights.quantize(w, kernels["thor_weight"])
    for p in (fast, fitted):
        y = torch.empty(m, n, device="cuda", dtype=torch.half)
        rc = ops.pi05_cutlass_fp4_gemm_variant(
            variant,
            a.data_ptr(),
            sf.data_ptr(),
            p.pairs.data_ptr(),
            p.scales.data_ptr(),
            y.data_ptr(),
            m,
            n,
            k,
            p.unit / 16,
            0.0,
            stream,
        )
        assert rc == 0
        if m == 10:
            expert = torch.empty_like(y)
            rc = ops.pi05_lite_expert_gemm(
                a.data_ptr(), sf.data_ptr(), p.pairs.data_ptr(), p.scales.data_ptr(),
                expert.data_ptr(), n, k, p.unit / 16.0, stream,
            )
            assert rc == 0 and torch.equal(expert, y)
        ref = (_decode(a, sf) / 16) @ (_decode(p.pairs, p.scales) * p.unit).T
        assert (y.float() - ref).norm() / ref.norm() < 0.001
    assert fast.unit == fitted.unit
    assert (fast.pairs != fitted.pairs).float().mean() < 1.0e-4
    assert (fast.scales.flatten() != fitted.scales.flatten()).float().mean() < 1.0e-4


@GPU
def test_gpu_selector_and_original_positions(kernels):
    device = "cuda"
    stream = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(407)
    x = torch.randn(512, 1152, device=device).half()
    inv = fused._rms_scale(x.float()).flatten()
    directions = torch.randn(2, 1152, device=device)
    scores = torch.empty(512, device=device)
    kept = torch.empty(464, dtype=torch.int32, device=device)
    kernels["thor_scores"].launch(
        stream,
        grid=(512, 1, 1),
        residual=x.data_ptr(),
        directions=directions.data_ptr(),
        inv=inv.data_ptr(),
        scores=scores.data_ptr(),
    )
    expected = (x.float().reshape(2, 256, 1152) * directions[:, None, :]).sum(-1).flatten() * inv
    torch.testing.assert_close(scores, expected, rtol=1.0e-5, atol=4.0e-5)
    scores[::17] = torch.nan
    scores[::3] = 20
    kernels["lite_row_choice"].launch(
        stream, scores=scores.data_ptr(), kept=kept.data_ptr(), keep_first=96, keep_second=160, bias=0.25, words=199
    )
    ids = lite.select_rows(scores, 0.25)
    assert torch.equal(kept[:256], ids)
    assert torch.equal(kept[256:455], torch.arange(512, 711, device=device))
    assert (kept[455:] == -1).all()
    layout = T.Layout(199, 256)
    rope = weights.prompt_tables(layout, device)["rope"]
    k = torch.empty(455, 256, dtype=torch.half, device=device)
    v = torch.empty_like(k)
    q = torch.empty(455, 2048, dtype=torch.half, device=device)
    qkv = torch.randn(455, 2560, device=device).half()
    norms = torch.ones(455, device=device)
    kernels["thor_qkv"].launch(
        stream,
        grid=(455, 1, 1),
        input=qkv.data_ptr(),
        inv=norms.data_ptr(),
        shift=0,
        rope=rope.data_ptr(),
        kept=kept.data_ptr(),
        query=q.data_ptr(),
        key=k.data_ptr(),
        value=v.data_ptr(),
        kv_only=0,
    )
    actual = kept[:455].long()
    cos, sin = fused.rope(721, 0, device)
    assert torch.equal(k, fused._turn(qkv[:, 2048:2304].float(), (cos[actual], sin[actual])).half())
    assert torch.equal(v, qkv[:, 2304:])
    assert torch.equal(rope[711:], torch.stack(fused.rope(10, 711, device), -1))
    kv = qkv[:, 2048:].contiguous()
    last_k, last_v = torch.empty_like(k), torch.empty_like(v)
    kernels["thor_qkv"].launch(
        stream,
        grid=(455, 1, 1),
        input=kv.data_ptr(),
        inv=norms.data_ptr(),
        shift=0,
        rope=rope.data_ptr(),
        kept=kept.data_ptr(),
        query=0,
        key=last_k.data_ptr(),
        value=last_v.data_ptr(),
        kv_only=1,
    )
    assert torch.equal(k, last_k) and torch.equal(v, last_v)


@GPU
def test_last_projection_preserves_joint_weight_scale(kernels):
    w = torch.randn(2560, 2048, device="cuda")
    w[0] *= 2  # Q sets the shared scale.
    qkv = weights.quantize(w, kernels["thor_weight"])
    kv = weights.quantize(w, kernels["thor_weight"], skip_rows=2048)
    assert kv.shape == (512, 2048) and kv.unit == qkv.unit
    assert torch.equal(kv.pairs, qkv.pairs[2048:])
    assert torch.equal(kv.scales, qkv.scales[2048 * 128 :])


@pytest.fixture(scope="module", params=[False, True], ids=["fmha", "fa4"])
def policy(kernels, request):
    if not CK or not STORE:
        pytest.skip("set PI05_LIBERO_PYTORCH_CHECKPOINT and PI05_LITE_DIR")
    if request.param:
        from flash_rt.hardware.thor import fa4_backend

        if not fa4_backend.is_available():
            pytest.skip("optional FA4 runtime is unavailable")
    with np.load(ROOT / "examples/thor/assets/pi05_libero.npz", allow_pickle=False) as z:
        obs = [{"image": z[f"img_{i}"], "wrist_image": z[f"wrist_{i}"]} for i in range(int(z["n"]))]
        raw = z["state_0"].astype(np.float32)
    model = flash_rt.load_model(CK, config="pi05", pi05_lite=STORE, use_fa4=request.param)
    fe = model.pipeline
    assert isinstance(fe._pipeline, T.Pipeline)
    assert fe._pipeline.use_fa4 == request.param
    assert fe._weights.language[-1]["qkv"].shape == (512, 2048)
    text = "pick up the black bowl and place it on the plate"
    model.set_prompt(text)
    model.calibrate(obs)
    return model, obs, text, raw


@GPU
def test_public_policy_and_reuse(policy):
    """Exercise both prompt modes, CUDA switch reuse and nonmonotone odd lengths."""
    model, obs, text, raw = policy
    fe = model.pipeline
    lo, hi = [np.asarray(fe.norm_stats["state"][k][:8], np.float32) for k in ("q01", "q99")]
    normalized = 2 * (raw - lo) / (hi - lo + 1.0e-6) - 1
    lengths = model.warm_state_prompt_buckets(obs[0], text, [normalized, normalized])
    assert lengths == [fe.current_prompt_len]
    warmed = fe._prompt_pipeline_cache[lengths[0], True][0]
    for state in (None, normalized, None):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(338)
            actions = model.predict(obs[0], prompt=text, state=state)
            torch.random.default_generator.manual_seed(338)
            r = fe.infer(obs[0])
        assert r["path"] in adaptive.schedules(state is not None)
        assert r["steps"] == len(r["path"])
        assert actions.shape == (10, 7) and actions.dtype == np.float32 and np.isfinite(actions).all()
        np.testing.assert_array_equal(actions, r["actions"])
    assert fe._prompt_pipeline_cache[lengths[0], True][0] is warmed
    noise = np.random.default_rng(38).standard_normal((10, 32), dtype=np.float32)
    saved = {}
    for n, state in [(1, False), (200, False), (17, True), (17, False), (1, False), (17, True)]:
        fe._set_tokens(np.arange(n) + 1, state=state)
        r = fe.infer(obs[0], noise=noise)
        assert np.isfinite(r["actions"]).all() and r["path"] in adaptive.schedules(state)
        np.testing.assert_array_equal(r["actions"], saved.setdefault((n, state), r["actions"]))
    assert (17, False) in fe._prompt_pipeline_cache and (17, True) in fe._prompt_pipeline_cache


@GPU
@torch.no_grad()
def test_graph_respects_workspace_boundaries(policy):
    """Compare two placements of the same scratch buffers at the extreme prompt lengths."""
    model, observations, _, _ = policy
    fe = model.pipeline
    noise = np.random.default_rng(634).standard_normal((10, 32), dtype=np.float32)
    cases = [(1, False), (55, True), (200, True), (199, False), (1, False)]

    def run(n, state):
        fe._set_tokens(np.arange(n) + 1, state=state)
        result = fe.infer(observations[n % len(observations)], noise=noise)
        return result["actions"], result["path"]

    baseline = [run(*case) for case in cases]
    original, cache = fe._buffers, fe._prompt_pipeline_cache
    # Keep native alignment and make any write past the requested size visible
    # even when PyTorch would serve both allocations from the same larger slab.
    pad = 256
    storage = {
        name: torch.full((buf.numel() + 2 * pad,), 0xA5, device=buf.device, dtype=buf.dtype)
        for name, buf in original.items()
    }
    try:
        fe._buffers = {name: buf[pad:-pad].zero_() for name, buf in storage.items()}
        fe._prompt_pipeline_cache = {}
        for case, (expected, path) in zip(cases, baseline):
            got, route = run(*case)
            assert route == path
            np.testing.assert_array_equal(got, expected)
            for name, buf in storage.items():
                assert (buf[:pad] == 0xA5).all() and (buf[-pad:] == 0xA5).all(), (case, name)
    finally:
        fe._stream.synchronize()
        fe._prompt_pipeline_cache = cache
        fe._buffers = original


@GPU
@pytest.mark.parametrize("in_place", [False, True])
def test_decode_matches_bf16_projection(kernels, in_place):
    """The first update uses the input noise. Later ones update x in place."""
    torch.manual_seed(572)
    residual = torch.randn(10, 1024, device="cuda")
    norm = 1 + 0.1 * torch.randn(1024, device="cuda")
    inv = (residual.square().mean(1) + 1.0e-6).rsqrt()
    weight = (torch.randn(32, 1024, device="cuda") * 0.02).bfloat16()
    bias = torch.randn(32, device="cuda")
    base = torch.randn(10, 32, device="cuda")
    x = base if in_place else torch.full_like(base, torch.nan)
    dt = -0.1 if in_place else -1.0
    # Do the contraction in double on the CPU after the model's BF16 rounding.
    hidden = (residual * norm).bfloat16().cpu().double()
    velocity = (hidden @ weight.cpu().double().T) * inv.cpu().double()[:, None] + bias.cpu()
    expected = base.cpu().double() + dt * velocity
    kernels["thor_decode"].launch(
        torch.cuda.current_stream().cuda_stream,
        grid=(4, 10, 1),
        base=base.data_ptr(),
        x=x.data_ptr(),
        residual=residual.data_ptr(),
        inv=inv.data_ptr(),
        norm=norm.data_ptr(),
        weight=weight.data_ptr(),
        bias=bias.data_ptr(),
        dt=dt,
    )
    torch.testing.assert_close(x.cpu(), expected.float(), rtol=1.0e-6, atol=1.0e-6)


@GPU
@pytest.mark.parametrize("length", [267, 320, 413, 466, 521, 712, 722])
def test_expert_attention_matches_dense(kernels, length):
    """Include both ragged and whole final splits, with no dummy keys."""
    torch.manual_seed(length)
    stream = torch.cuda.current_stream().cuda_stream
    q, k, v = [torch.randn(n, 256, device="cuda").half() for n in (80, length, length)]
    parts = (length + 63) // 64
    partial = torch.empty(parts, 80, 256, device="cuda")
    stats = torch.empty(parts, 80, 2, device="cuda")
    a = torch.empty(10, 1024, dtype=torch.uint8, device="cuda")
    sf = torch.zeros(128 * 128, dtype=torch.uint8, device="cuda")
    kernels["thor_attention"].launch(
        stream,
        grid=(parts, 5, 1),
        query=q.data_ptr(),
        key=k.data_ptr(),
        value=v.data_ptr(),
        length=length,
        partial=partial.data_ptr(),
        stats=stats.data_ptr(),
    )
    kernels["thor_merge"].launch(
        stream,
        grid=(80, 1, 1),
        partial=partial.data_ptr(),
        stats=stats.data_ptr(),
        parts=parts,
        gain=16.0,
        output=a.data_ptr(),
        sf=sf.data_ptr(),
    )
    w = torch.exp2(stats[:, :, 0] - stats[:, :, 0].amax(0))
    out = (partial * w[:, :, None]).sum(0) / ((stats[:, :, 1] * w).sum(0)[:, None])
    ref = torch.softmax(q.float() @ k.float().T / 16, 1) @ v.float()
    assert (out - ref).norm() / ref.norm() < 0.001
    decoded = _decode(a, sf).view(80, 256) / 16
    assert (decoded - ref).norm() / ref.norm() < 0.11


@GPU
def test_expert_gemm_rejects_invalid_matrices(kernels):
    from flash_rt import flash_rt_pi05_thor as ops

    dummy = torch.ones(1, device="cuda")
    args = [dummy.data_ptr()] * 5 + [2560, 1024, 1.0, 0]
    for index, value in [(0, 0), (4, 0), (5, 2561), (6, 4096), (7, 0.0), (7, float("nan"))]:
        invalid = args.copy()
        invalid[index] = value
        with pytest.raises(ValueError, match="pi05_lite_expert_gemm"):
            ops.pi05_lite_expert_gemm(*invalid)


@GPU
def test_fused_geglu_rejects_invalid_shapes_and_scalars(kernels):
    from flash_rt import flash_rt_pi05_thor as ops

    dummy = torch.ones(1, device="cuda")
    ptr = dummy.data_ptr()
    args = [ptr] * 7 + [257, 6144, 2048, 0.25, ptr, 8.0, 0]
    for index, value in [
        (0, 0),
        (11, 0),
        (7, 256),
        (7, 713),
        (8, 6143),
        (9, 1032),
        (10, float("nan")),
        (12, float("inf")),
        (12, 0.0),
    ]:
        bad = args.copy()
        bad[index] = value
        with pytest.raises(ValueError, match="pi05_lite_geglu"):
            ops.pi05_lite_geglu(*bad)


@GPU
@pytest.mark.parametrize("m,width", [(257, 3072), (272, 16128), (525, 16384)])
def test_fused_geglu_row_norm_and_gain(kernels, m, width):
    from flash_rt import flash_rt_pi05_thor as ops
    import torch.nn.functional as F

    stream = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(682)
    x = torch.randn(m, 2048, device="cuda").half()
    inv = torch.linspace(0.25, 1.0, m, device="cuda")
    a = torch.empty(m, 1024, dtype=torch.uint8, device="cuda")
    sf = torch.zeros((m + 127) // 128 * 128 * 128, dtype=torch.uint8, device="cuda")
    kernels["thor_quant"].launch(
        stream, grid=(m, 1, 1), input=x.data_ptr(), output=a.data_ptr(), sf=sf.data_ptr(), k=2048, gain=16.0
    )
    product = weights.quantize(torch.randn(2 * width, 2048, device="cuda") * 0.02, kernels["thor_weight"])
    output = torch.empty(m, width // 2, device="cuda", dtype=torch.uint8)
    scales = torch.zeros((m + 127) // 128 * 128 * width // 16, device="cuda", dtype=torch.uint8)
    dummy = torch.empty(width, device="cuda", dtype=torch.uint8)
    rc = ops.pi05_lite_geglu(
        a.data_ptr(),
        sf.data_ptr(),
        product.pairs.data_ptr(),
        product.scales.data_ptr(),
        dummy.data_ptr(),
        output.data_ptr(),
        scales.data_ptr(),
        m,
        width * 2,
        2048,
        product.unit / 16.0,
        inv.data_ptr(),
        32.0,
        stream,
    )
    assert rc == 0
    # Use columns from the beginning and end so a truncated last tile cannot pass.
    dense = _decode(product.pairs, product.scales) * product.unit
    y = (_decode(a, sf) / 16.0) @ dense.T
    g, u = (y * inv[:, None]).view(m, width, 2).unbind(-1)
    expected = F.gelu(g, approximate="tanh") * u
    got = _decode(output, scales) / 32.0
    for sl in (slice(None), slice(-16, None), slice(0, 16)):
        diff = got[:, sl] - expected[:, sl]
        assert diff.norm() / expected[:, sl].norm() < 0.12


@GPU
@pytest.mark.parametrize("state", [False, True])
@torch.no_grad()
def test_every_tail_matches_fixed_euler_replay(policy, state):
    """Force all three switch exits by changing only the test predicate."""
    from flash_rt.core.utils.actions import unnormalize_actions

    model, observations, text, raw_state = policy
    fe = model.pipeline
    obs = observations[0]
    noise = np.random.default_rng(113).standard_normal((10, 32), dtype=np.float32)
    lo, hi = [np.asarray(fe.norm_stats["state"][k][:8], np.float32) for k in ("q01", "q99")]
    fe.set_prompt(text, state=2 * (raw_state - lo) / (hi - lo + 1.0e-6) - 1 if state else None)
    short = adaptive.schedules(state)[0]
    router = fe._adaptive
    n = fe.current_prompt_len
    stream = fe._pipeline.capture
    t = fe._prompt_pipeline_cache[n, state][1]
    buf = fe._buffers
    chain = T._Chain(
        fe._pipeline,
        fe._kernels,
        {k: x.data_ptr() for k, x in buf.items()},
        fe._arguments,
        {k: x.data_ptr() for k, x in t.items()},
        fe._pipeline.Layout(n),
    )

    def raw():
        return buf["a_x"].view(torch.float32)[:320].reshape(10, 32).cpu().numpy().copy()

    def fixed(code):
        # Eager launches, no CUDA graph, switch or readout. Apply the
        # Euler step indices directly to the original ten style tables.
        fe._stream.synchronize()
        with torch.cuda.stream(stream):
            chain.vision()
            chain.language()
            ticks = list(map(int, code)) + [10]
            for i, j in zip(ticks, ticks[1:]):
                chain.expert(i)
                chain.decode(i, (i - j) / 10.0)
        stream.synchronize()
        return raw()

    # A middle-risk example needs the first five gripper values on
    # the same side of zero. Pick a later value outside their range.
    for obs in observations:
        fe.infer(obs, noise=noise)
        first = fixed("0")[:, :7]
        g = first[:, 6].astype("d")
        gaps = np.maximum(g[:5].min() - g[5:], g[5:] - g[:5].max())
        if gaps.max() > 1.0e-4:
            break
    else:
        pytest.fail("no separable gripper window")
    slope = 2 / gaps.max()
    lo = -(1.0 + g[5 + gaps.argmax()]) * slope
    original = router.lo, router.hi
    try:
        for router.lo, router.hi, code in [
            (1.0, 1.001, short),
            (lo, lo + 2 * slope - 1.0e-6, "035789"),
            (-0.001, 0.001, "0123456789"),
        ]:
            fe._prompt_pipeline_cache.clear()
            result = fe.infer(obs, noise=noise)
            assert result["path"] == code and result["steps"] == len(code)
            actual = raw()
            saved = buf["a_x"].view(torch.float32)[324:].reshape(10, 7)
            np.testing.assert_array_equal(saved.cpu().numpy(), first)
            expected = fixed(code)
            start = 6 if code == short else 0  # Only the short arm has a readout.
            np.testing.assert_array_equal(actual[:, start:], expected[:, start:])
            np.testing.assert_array_equal(result["actions"], unnormalize_actions(actual, fe.norm_stats)[:, :7])
    finally:
        router.lo, router.hi = original
        fe._prompt_pipeline_cache.clear()
