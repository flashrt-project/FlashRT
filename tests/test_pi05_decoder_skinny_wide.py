"""The skinny decoder family for up to 64 rows a CTA against the skinny kernels it extends.

  * gemm: the partial sums are the skinny gemm's bit for bit, for every
    configuration, both activation kinds (FP8, BF16 quantized on load) and
    row counts inside one tile, across tiles and across CTAs (1 to 130);
  * attn: with at most 16 rows a sample it is the skinny attn bit for bit;
    with more, each 16-row tile is the skinny attn run on that tile's rows
    alone (the same keys, the same split), bit for bit, also when the last
    CTA takes fewer tiles and for several samples at a key stride past the
    key count; and it is close to a float64 reference of the attention (a
    self-check that the comparison sees a wrong answer: one key past the
    valid count changes it).

  * routing: where the frontend asks for it (decoder_wide_rows), a chunk past
    one tile takes the wide kernels, a batch of short chunks keeps the one-tile
    kernels and their table whatever its rows; without it every chunk keeps the
    one-tile kernels;
  * the pipeline at chunk 50 with decoder_wide_rows: rows past one tile go to
    the wide GEMMs, which at the one-tile configurations give today's decoder
    bit for bit; both decoders (FP8, NVFP4) take the wide attention with their
    tiles a CTA, which change no bit, and stay with the FlashAttention-2 pair;
    the wide decoder (GEMMs and attention) replays bit for bit and stays with the
    one-tile skinny decoder (loose bounds against gross errors; the comparison
    on real frames is the acceptance criterion).

GPU only (sm_120a, a build with FLASHRT_ENABLE_PI05_SKINNY); the pipeline tests
need the pi05_libero checkpoint (PI05_LIBERO_PYTORCH_CHECKPOINT).
"""

import math

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
if not (hasattr(fvk, "pi05_dec_skinny_wide_gemm") and fvk.pi05_dec_skinny_available()):
    pytest.skip("built without the skinny decoder family for wide rows", allow_module_level=True)

SHAPES = [(2560, 1024), (1024, 2048), (8192, 1024), (1024, 4096)]   # decoder (N, K)


def _fp8(rows, cols, gen):
    return (torch.randn(rows, cols, generator=gen, device="cuda") * 0.5).to(torch.float8_e4m3fn)


@pytest.mark.parametrize("M", [1, 10, 16, 17, 50, 64, 100, 130])
@pytest.mark.parametrize("bf16_act", [False, True])
@pytest.mark.parametrize("tiles", [1, 2, 4])
def test_wide_gemm_partials_are_the_skinny_gemms(M, bf16_act, tiles):
    gen = torch.Generator(device="cuda").manual_seed(M)
    scale = torch.tensor([0.02], device="cuda")
    for N, K in SHAPES:
        W = _fp8(N, K, gen)
        A = (torch.randn(M, K, generator=gen, device="cuda") * 3).to(torch.bfloat16) if bf16_act else _fp8(M, K, gen)
        for cfg in range(fvk.pi05_dec_skinny_config_count()):
            if not fvk.pi05_dec_skinny_config_supports(cfg, N, K):
                continue
            splits = K // fvk.pi05_dec_skinny_config_k_chunk(cfg)
            ref = torch.full((splits, M, N), float("nan"), device="cuda")
            got = torch.full_like(ref, float("nan"))
            if bf16_act:
                rc = fvk.pi05_dec_skinny_gemm_bf16_act(A.data_ptr(), scale.data_ptr(), W.data_ptr(), ref.data_ptr(),
                                                       M, N, K, cfg, False, 0)
                rc2 = fvk.pi05_dec_skinny_wide_gemm_bf16_act(A.data_ptr(), scale.data_ptr(), W.data_ptr(),
                                                             got.data_ptr(), M, N, K, cfg, tiles, False, 0)
            else:
                rc = fvk.pi05_dec_skinny_gemm(A.data_ptr(), W.data_ptr(), ref.data_ptr(), M, N, K, cfg, False, 0)
                rc2 = fvk.pi05_dec_skinny_wide_gemm(A.data_ptr(), W.data_ptr(), got.data_ptr(), M, N, K, cfg, tiles,
                                                    False, 0)
            torch.cuda.synchronize()
            assert rc == 0 and rc2 == 0
            assert torch.equal(ref.view(torch.int32), got.view(torch.int32)), (N, K, cfg, M)


HEADS, HD = 8, 256


def _attn_inputs(rows, samples, kv_len, gen):
    q = (torch.randn(samples * rows, HEADS * HD, generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    k = (torch.randn(samples, kv_len, HD, generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    v = torch.randn(samples, kv_len, HD, generator=gen, device="cuda").to(torch.bfloat16)
    return q, k, v


def _wide(q, k, v, rows, samples, kv_len, valid, tiles=4):
    """Keys and values are [samples, stride, HD] with the first kv_len of each sample's stride in use."""
    out = torch.zeros_like(q)
    splits = fvk.pi05_dec_skinny_wide_attn_splits(kv_len)
    scratch = torch.empty(fvk.pi05_dec_skinny_wide_attn_scratch_floats(splits, samples, HEADS), device="cuda")
    seq = torch.tensor([valid], dtype=torch.int32, device="cuda")
    rc = fvk.pi05_dec_skinny_wide_attn(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), rows, samples, HEADS,
                                       HEADS * HD, kv_len, seq.data_ptr(), k.shape[1], 1.0 / math.sqrt(HD),
                                       scratch.data_ptr(), tiles, False, 0)
    torch.cuda.synchronize()
    assert rc == 0
    return out


def _skinny(q, k, v, rows, samples, kv_len, valid):
    out = torch.zeros_like(q)
    splits = fvk.pi05_dec_skinny_attn_splits(kv_len)
    scratch = torch.empty(fvk.pi05_dec_skinny_attn_scratch_floats(splits, samples, HEADS), device="cuda")
    counters = torch.zeros(samples * HEADS, dtype=torch.int32, device="cuda")
    seq = torch.tensor([valid], dtype=torch.int32, device="cuda")
    rc = fvk.pi05_dec_skinny_attn(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), rows, samples, HEADS,
                                  HEADS * HD, kv_len, seq.data_ptr(), kv_len, 1.0 / math.sqrt(HD), scratch.data_ptr(),
                                  counters.data_ptr(), False, 0)
    torch.cuda.synchronize()
    assert rc == 0
    return out


@pytest.mark.parametrize("rows, samples", [(1, 1), (10, 1), (10, 3), (16, 2)])
def test_wide_attn_up_to_16_rows_is_the_skinny_attn(rows, samples):
    gen = torch.Generator(device="cuda").manual_seed(rows * 10 + samples)
    kv_len, valid = 762, 590
    q, k, v = _attn_inputs(rows, samples, kv_len, gen)
    assert torch.equal(_wide(q, k, v, rows, samples, kv_len, valid).view(torch.int16),
                       _skinny(q, k, v, rows, samples, kv_len, valid).view(torch.int16))


@pytest.mark.parametrize("rows", [17, 33, 48, 50, 64])
@pytest.mark.parametrize("tiles", [1, 2, 4])
def test_wide_attn_tiles_are_the_skinny_attn_on_each_tiles_rows(rows, tiles):
    gen = torch.Generator(device="cuda").manual_seed(rows)
    kv_len, valid = 762, 612
    q, k, v = _attn_inputs(rows, 1, kv_len, gen)
    got = _wide(q, k, v, rows, 1, kv_len, valid, tiles)
    for r0 in range(0, rows, 16):
        n = min(16, rows - r0)
        part = _skinny(q[r0:r0 + n].contiguous(), k, v, n, 1, kv_len, valid)
        assert torch.equal(got[r0:r0 + n].view(torch.int16), part.view(torch.int16)), r0


@pytest.mark.parametrize("tiles", [1, 2, 4])
def test_wide_attn_samples_at_a_key_stride_are_each_samples_skinny_attn(tiles):
    """Three samples whose keys sit at a stride past the key count, fewer valid keys than the count: each sample's
    16-row tiles are the skinny attn on that sample's keys and rows alone."""
    gen = torch.Generator(device="cuda").manual_seed(11)
    rows, samples, kv_len, valid, stride = 50, 3, 700, 612, 764
    q, k, v = _attn_inputs(rows, samples, stride, gen)
    got = _wide(q, k, v, rows, samples, kv_len, valid, tiles)
    for b in range(samples):
        kb, vb = k[b:b + 1, :kv_len].contiguous(), v[b:b + 1, :kv_len].contiguous()
        for r0 in range(0, rows, 16):
            n = min(16, rows - r0)
            qt = q[b * rows + r0:b * rows + r0 + n].contiguous()
            part = _skinny(qt, kb, vb, n, 1, kv_len, valid)
            assert torch.equal(got[b * rows + r0:b * rows + r0 + n].view(torch.int16), part.view(torch.int16)), (b, r0)


def _reference(q, k, v, rows, valid):
    qd = q.double().view(rows, HEADS, HD).transpose(0, 1)          # heads, rows, hd
    kd, vd = k[0, :valid].double(), v[0, :valid].double()
    p = torch.softmax(qd @ kd.T / math.sqrt(HD), dim=-1)
    return (p @ vd).transpose(0, 1).reshape(rows, HEADS * HD)


def test_wide_attn_is_close_to_the_attention_and_sees_a_wrong_key_count():
    gen = torch.Generator(device="cuda").manual_seed(5)
    rows, kv_len, valid = 50, 762, 612
    q, k, v = _attn_inputs(rows, 1, kv_len, gen)
    ref = _reference(q, k, v, rows, valid)
    err = (_wide(q, k, v, rows, 1, kv_len, valid).double() - ref).abs().max().item()
    wrong = (_wide(q, k, v, rows, 1, kv_len, valid + 1).double() - ref).abs().max().item()
    assert err < 2e-2, err
    assert wrong > 4 * err, (err, wrong)


# ── routing ───────────────────────────────────────────────────────────

def _routed(chunk, monkeypatch, wide_rows=True):
    """The skinny decoder set up for a chunk, without weights (the routing reads only the chunk, the frontend's
    decoder_wide_rows and the build)."""
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline
    monkeypatch.delenv("FLASHRT_PI05_SKINNY_WIDE", raising=False)
    monkeypatch.delenv("FLASHRT_PI05_SKINNY_ATTN", raising=False)
    pipe = object.__new__(Pi05Pipeline)
    pipe.use_fp8 = pipe.use_fp8_decoder = True
    pipe.fvk = fvk
    pipe.weights = {"fp8": {"decoder_attn_qkv_w_0__nk": None}, "decoder_wide_rows": wide_rows}
    pipe.fp8_layout = "kn"
    pipe.chunk_size = chunk
    pipe.encoder_seq_len = 968
    pipe._attn_ptrs = {"dec_O": 1}
    assert pipe._init_skinny_decoder("skinny")
    return pipe


@pytest.mark.parametrize("chunk", [1, 10, 16, 17, 50, 64])
def test_the_routing_goes_by_the_chunk_not_by_the_rows_of_a_batch(chunk, monkeypatch):
    pipe = _routed(chunk, monkeypatch)
    pipe._skinny_ensure_partials(8 * chunk)              # what a batch of 8 sizes, before its capture
    wide = chunk > 16
    assert pipe._skinny_wide == wide and pipe._skinny_attn_wide == wide
    assert pipe._skinny_attn
    gemm, gemm_bf16_act = pipe._skinny_gemms()
    assert (gemm is fvk.pi05_dec_skinny_gemm) != wide
    assert (gemm_bf16_act is fvk.pi05_dec_skinny_gemm_bf16_act) != wide
    for nk in SHAPES:
        assert pipe._skinny_shape(*nk)[0] == (pipe._skinny_cfg_wide[nk][0] if wide else pipe._skinny_cfg[nk])


@pytest.mark.parametrize("chunk", [10, 17, 50, 64])
def test_without_decoder_wide_rows_every_chunk_keeps_the_one_tile_kernels(chunk, monkeypatch):
    pipe = _routed(chunk, monkeypatch, wide_rows=False)
    assert not pipe._skinny_wide and not pipe._skinny_attn_wide
    gemm, gemm_bf16_act = pipe._skinny_gemms()
    assert gemm is fvk.pi05_dec_skinny_gemm and gemm_bf16_act is fvk.pi05_dec_skinny_gemm_bf16_act
    for nk in SHAPES:
        assert pipe._skinny_shape(*nk)[0] == pipe._skinny_cfg[nk]


# ── the pipeline at chunk 50 (checkpoint) ─────────────────────────────

import os  # noqa: E402

import numpy as np  # noqa: E402

CKPT_PI05 = os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT", "<ckpts>/pi05_libero_pytorch")
requires_ckpt = pytest.mark.skipif(not os.path.isdir(CKPT_PI05), reason=f"needs the pi05 ckpt at {CKPT_PI05}")


def _sample(seed):
    """A task prompt with its state, and two smooth views as uint8 frames (random tokens and uniform-noise pixels
    make inputs whose actions move with any change of FP8 summation order, which this test would not tell apart)."""
    rng = np.random.default_rng(seed)
    task = ["put the black bowl on the plate", "open the middle drawer of the cabinet",
            "pick up the alphabet soup and place it in the basket"][seed % 3]
    state = rng.uniform(-0.9, 0.9, 8).astype(np.float32)
    yy, xx = np.mgrid[0:224, 0:224] / 224.0
    views = np.zeros((2, 224, 224, 3), np.float32)
    for v in range(2):
        for c in range(3):
            fx, fy, ph = rng.uniform(0.5, 3.0, 3)
            views[v, ..., c] = 0.7 * np.sin(2 * np.pi * (fx * xx + fy * yy) + ph)
    frames = [np.clip((v + 1.0) * 127.5, 0, 255).astype(np.uint8) for v in views]
    return task, state, {"images": frames}


def _np_cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(a @ b / (a.norm() * b.norm()))


def _chunk_50_frontend(kernel, samples, precision="fp8", wide=True):
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
    fe = Pi05TorchFrontendRtx(CKPT_PI05, num_views=2, chunk_size=50, use_fp8=True, state_prompt_mode="fixed",
                              prefix_precision=precision, decoder_precision=precision, decoder_kernel=kernel,
                              decoder_wide_rows=wide)
    task, state, _ = samples[0]
    fe.set_prompt(task, state)
    torch.manual_seed(0)                    # the calibration's decoder pass draws its noise from the global RNG
    fe.calibrate([obs for _, _, obs in samples])
    return fe


def _run(fe, sample, noise):
    """The sample's actions (normalised, BF16) through the captured graph."""
    task, state, obs = sample
    fe.set_prompt(task, state)
    fe.infer(obs, noise=noise)
    return fe._noise_out.clone()


def _eager_decoder(fe, noise):
    """The denoising steps run eagerly over the prefix the last call left, from `noise`; the final state."""
    import ctypes
    pipe = fe.pipeline
    buf = pipe.bufs["diffusion_noise"].ptr.value
    start = noise.to(torch.bfloat16).contiguous()
    pipe._cudart.cudaMemcpy(ctypes.c_void_p(buf), ctypes.c_void_p(start.data_ptr()), start.numel() * 2, 3)
    torch.cuda.synchronize()
    with torch.cuda.stream(fe._graph_torch_stream):
        pipe.transformer_decoder(fe._graph_torch_stream.cuda_stream)
    fe._graph_torch_stream.synchronize()
    out = torch.empty_like(start)
    pipe._cudart.cudaMemcpy(ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(buf), out.numel() * 2, 3)
    torch.cuda.synchronize()
    return out


@requires_ckpt
def test_chunk_50_rows_past_one_tile_take_the_wide_gemms_with_the_one_tile_partials():
    """At the one-tile configurations the wide GEMMs give the one-tile partials, so the decoder over 50 rows is
    today's bit for bit (attention on FlashAttention-2 in both): the rows, shapes and splits are routed right."""
    samples = [_sample(s) for s in range(2)]
    fe = _chunk_50_frontend("skinny", samples)
    pipe = fe.pipeline
    assert pipe._skinny and pipe._skinny_wide and pipe._skinny_attn_wide
    noise = torch.randn(50, 32, generator=torch.Generator().manual_seed(4)).cuda()
    pipe._skinny_attn = pipe._skinny_attn_wide = False                  # FlashAttention-2 in both runs
    try:
        for sample in samples:
            _run(fe, sample, noise)
            pipe._skinny_wide = False
            one_tile = _eager_decoder(fe, noise)
            pipe._skinny_wide = True
            kept = dict(pipe._skinny_cfg_wide)
            for tiles in (1, 2, 4):
                pipe._skinny_cfg_wide.update({nk: (cfg, tiles) for nk, cfg in pipe._skinny_cfg.items()})
                assert torch.equal(_eager_decoder(fe, noise).view(torch.int16), one_tile.view(torch.int16)), tiles
            pipe._skinny_cfg_wide.update(kept)
    finally:
        del fe
        torch.cuda.empty_cache()


# The decoder on the wide attention against the FlashAttention-2 pair, everything else the same. Measured on these
# inputs: 0.99998 (FP8) and 0.99987 (NVFP4); attending past the valid keys gives 0.995-0.998, one query row short
# 0.976-0.988.
WIDE_VS_FA2_COS = {"fp8": 0.9998, "nvfp4": 0.9994}


@requires_ckpt
@pytest.mark.parametrize("precision, tiles", [("fp8", 4), ("nvfp4", 2)])
def test_chunk_50_wide_attention_in_each_decoder(precision, tiles):
    """Both decoders take the wide attention at chunk 50 with their tiles a CTA. The tiles a CTA change no bit (each
    tile is computed alone); against the FlashAttention-2 pair, everything else the same, the decoder stays close,
    and the bound sees the wiring wrong (the valid key count left out)."""
    samples = [_sample(s) for s in range(2)]
    fe = _chunk_50_frontend("skinny", samples, precision)
    pipe = fe.pipeline
    assert pipe._skinny_attn and pipe._skinny_attn_wide and pipe._skinny_attn_tiles == tiles
    noise = torch.randn(50, 32, generator=torch.Generator().manual_seed(6)).cuda()
    try:
        for sample in samples:
            _run(fe, sample, noise)
            wide = _eager_decoder(fe, noise)
            for t in (1, 2, 4):
                pipe._skinny_attn_tiles = t
                assert torch.equal(_eager_decoder(fe, noise).view(torch.int16), wide.view(torch.int16)), t
            pipe._skinny_attn_tiles = tiles
            pipe._skinny_attn = False
            fa2 = _eager_decoder(fe, noise)
            pipe._skinny_attn = True
            assert _np_cos(wide, fa2) > WIDE_VS_FA2_COS[precision], _np_cos(wide, fa2)
            attention = pipe._skinny_attention
            pipe._skinny_attention = lambda *a: attention(*a[:7], 0, *a[8:])     # no valid key count
            try:
                wrong = _eager_decoder(fe, noise)
            finally:
                del pipe._skinny_attention
            assert _np_cos(wrong, fa2) < WIDE_VS_FA2_COS[precision], _np_cos(wrong, fa2)
    finally:
        del fe
        torch.cuda.empty_cache()


@requires_ckpt
def test_chunk_50_on_the_wide_kernels_replays_bit_identical_and_tracks_the_one_tile_decoder():
    """The chunk-50 decoder with decoder_wide_rows (wide GEMMs and attention) replays bit for bit and stays with the
    one-tile skinny decoder (its GEMMs' partials are the same; the attention differs). The bound is loose on purpose:
    it catches wrong rows or offsets, which take an action chunk far below it. (The library decoder is not the
    reference here: its algorithms are timed per process.)"""
    samples = [_sample(s) for s in range(3)]
    noise = torch.randn(50, 32, generator=torch.Generator().manual_seed(3)).cuda()
    outs = {}
    for wide in (False, True):
        fe = _chunk_50_frontend("skinny", samples, wide=wide)
        assert fe.pipeline._skinny and fe.pipeline._skinny_wide == wide and fe.pipeline._skinny_attn_wide == wide
        outs[wide] = [_run(fe, sample, noise).float() for sample in samples]
        if wide:
            first = _run(fe, samples[0], noise)
            for _ in range(50):
                assert torch.equal(_run(fe, samples[0], noise), first)
        del fe
        torch.cuda.empty_cache()
    for a, b in zip(outs[True], outs[False]):
        assert _np_cos(a, b) > 0.99, _np_cos(a, b)
