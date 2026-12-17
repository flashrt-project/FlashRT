"""Device-side prompt embedding on the Pi0.5 RTX frontend.

Once a prompt length has a captured graph, ``set_prompt()`` embeds the next
prompt on the device, straight into the language buffer that graph reads, and
queues the work on the graph's replay stream. The rows must equal the host
path's (``F.embedding(ids, table) * sqrt(dim)`` moved through NumPy) bit for
bit. The CUDA tests check ``Pi05Pipeline.set_language_tokens`` against torch:
every normal bf16 value, changing ids, ids reused right after the call,
ordering on a busy replay stream, and fixed-shape buffers (padding, RoPE slice
and valid length). The checkpoint tests (RTX GPU, pi05_libero PyTorch
checkpoint, set ``PI05_LIBERO_PYTORCH_CHECKPOINT`` to override) compare
fixed-noise actions with the host path over state prompts of several lengths,
switched task texts, fixed-shape prompts and ``infer()`` without a new prompt.

Run::

    python -m pytest tests/test_pi05_rtx_prompt_embedding.py -v
"""

import ctypes
import os
import pathlib
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

CKPT_PI05 = os.environ.get(
    "PI05_LIBERO_PYTORCH_CHECKPOINT",
    "<ckpts>/pi05_libero_pytorch")
FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "examples/thor/assets/pi05_libero.npz"
PROMPTS = ("pick up the black bowl and place it on the plate",
           "pick up the red mug and place it on the plate",
           "open the top drawer and put the bowl inside")

_GPU_AVAILABLE = torch.cuda.is_available()
requires_gpu = pytest.mark.skipif(not _GPU_AVAILABLE, reason="needs CUDA")
requires_gpu_ckpt = pytest.mark.skipif(
    not (_GPU_AVAILABLE and os.path.isdir(CKPT_PI05) and FIXTURE.is_file()),
    reason=f"needs CUDA, the pi05 ckpt at {CKPT_PI05} and {FIXTURE.name}")

DIM = 2048
SCALE = float(DIM ** 0.5)
VISION = 512


def _bits(t: torch.Tensor) -> np.ndarray:
    return t.detach().contiguous().view(torch.int16).cpu().numpy()


def _reference(ids, table) -> np.ndarray:
    """The host path's arithmetic."""
    return _bits(F.embedding(torch.as_tensor(np.asarray(ids), device="cuda"), table) * SCALE)


def _table(vocab: int = 512, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(vocab, DIM, device="cuda", generator=g) * 0.05).to(torch.bfloat16)


def _pipeline(rows: int, fixed_shape: bool = False):
    """A pipeline shell with just the language buffer and a replay stream."""
    from flash_rt.core.cuda_buffer import CudaBuffer, _cudart
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline
    try:
        from flash_rt import flash_rt_kernels as fvk
    except ImportError as exc:
        pytest.skip(f"flash_rt_kernels not built: {exc}")

    pipe = object.__new__(Pi05Pipeline)
    pipe.fvk, pipe._cudart = fvk, _cudart
    pipe._fixed_shape, pipe.max_prompt_len, pipe.vision_seq_enc = fixed_shape, rows, VISION
    pipe._lang_ids_buf = pipe._lang_text_rows = None
    pipe._lang_embeds_buf = CudaBuffer.device_zeros(rows * DIM, np.uint16)
    pipe._current_prompt_len = rows
    pipe.replay = torch.cuda.Stream()
    pipe._graph, pipe._graph_stream = object(), ctypes.c_void_p(pipe.replay.cuda_stream)
    pipe.valid, pipe.rope, pipe.calls = [], [], []
    pipe.attn = types.SimpleNamespace(
        set_fixed_valid_len=lambda n, *, stream: (pipe.valid.append(n), pipe.calls.append("valid")))
    pipe._set_decoder_rope_for_prompt = lambda n, *, stream: (pipe.rope.append(n), pipe.calls.append("rope"))
    return pipe


def _rows(pipe) -> np.ndarray:
    torch.cuda.synchronize()
    return pipe._lang_embeds_buf.download_new((pipe.max_prompt_len, DIM), np.uint16).view(np.int16)


def test_unsupported_pipelines_fall_back_before_prompt_preparation():
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    # A fallback should not need the device table or call the tokenizer.
    frontend = object.__new__(Pi05TorchFrontendRtx)
    frontend.use_cuda_graph = False
    assert not frontend._set_prompt_on_device("task", np.zeros(8), 200)
    frontend.use_cuda_graph = True
    frontend._pipeline_cls = type("SpecializedPipeline", (frontend._pipeline_cls,), {})
    assert not frontend._set_prompt_on_device("task", None, 48)


@requires_gpu
def test_rows_equal_torch_for_every_normal_value():
    bits = np.arange(65536, dtype=np.uint16)
    exponent = (bits >> 7) & 0xFF
    values = bits[((exponent > 0) & (exponent < 255)) | ((bits & 0x7FFF) == 0)]   # normal, +-0
    table = torch.zeros(32 * DIM, dtype=torch.int16, device="cuda")
    table[:values.size] = torch.as_tensor(values.view(np.int16).copy(), device="cuda")
    table = table.view(torch.bfloat16).view(32, DIM)
    pipe = _pipeline(32)
    ids = np.arange(32, dtype=np.int64)
    pipe.set_language_tokens(ids, table.data_ptr(), SCALE)
    assert np.array_equal(_rows(pipe), _reference(ids, table))


@requires_gpu
def test_new_prompts_of_one_length_rewrite_only_the_rows():
    table, pipe = _table(), _pipeline(147)
    rng = np.random.default_rng(1)
    for _ in range(5):
        ids = rng.integers(0, table.shape[0], 147)
        pipe.set_language_tokens(ids, table.data_ptr(), SCALE)
        assert np.array_equal(_rows(pipe), _reference(ids, table))
    assert pipe.rope == [] and pipe.valid == []    # this length's RoPE slice never changes


@requires_gpu
def test_ids_may_be_reused_and_the_host_does_not_wait_for_a_busy_stream():
    table, pipe = _table(), _pipeline(147)
    pipe.set_language_tokens(np.zeros(147, dtype=np.int64), table.data_ptr(), SCALE)  # allocate
    torch.cuda.synchronize()
    ids = np.random.default_rng(2).integers(1, table.shape[0], 147)
    expected = _reference(ids, table)
    with torch.cuda.stream(pipe.replay):
        torch.cuda._sleep(200_000_000)
    pipe.set_language_tokens(ids, table.data_ptr(), SCALE)
    assert not pipe.replay.query()                  # returned while the stream was still busy
    ids[:] = 0                                      # ... and the ids are no longer needed
    assert np.array_equal(_rows(pipe), expected)


@requires_gpu
def test_work_queued_on_the_replay_stream_reads_the_new_rows():
    from flash_rt.core.cuda_buffer import _cudart
    table, pipe = _table(), _pipeline(147)
    ids = np.random.default_rng(3).integers(0, table.shape[0], 147)
    # Allocate before making the stream busy.
    pipe.set_language_tokens(np.zeros_like(ids), table.data_ptr(), SCALE)
    seen = torch.zeros(147, DIM, dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()
    with torch.cuda.stream(pipe.replay):
        torch.cuda._sleep(50_000_000)
    pipe.set_language_tokens(ids, table.data_ptr(), SCALE)
    # What the graph does first: copy the rows on the replay stream.
    _cudart.cudaMemcpyAsync(ctypes.c_void_p(seen.data_ptr()), pipe._lang_embeds_buf.ptr,
                            pipe._lang_embeds_buf.nbytes, 3, pipe._graph_stream)
    torch.cuda.synchronize()
    assert np.array_equal(_bits(seen), _reference(ids, table))


@requires_gpu
def test_fixed_shape_buffer_keeps_zero_padding():
    table, pipe = _table(), _pipeline(200, fixed_shape=True)
    rng = np.random.default_rng(4)
    prev, changes = 200, []
    for n in (150, 120, 149, 149, 10, 200, 3):
        ids = rng.integers(0, table.shape[0], n)
        pipe.set_language_tokens(ids, table.data_ptr(), SCALE)
        expected = np.zeros((200, DIM), dtype=np.int16)
        expected[:n] = _reference(ids, table)
        assert np.array_equal(_rows(pipe), expected), n
        assert pipe.valid[-1] == VISION + n and pipe._current_prompt_len == n
        changes += [n] if n != prev else []
        prev = n
    assert pipe.rope == changes                     # the RoPE slice follows the length ...
    for i, call in enumerate(pipe.calls):           # ... and precedes the valid-length update
        assert call != "rope" or pipe.calls[i + 1] == "valid"


@requires_gpu
def test_fixed_shape_prompt_replays_without_waiting_for_unrelated_stream():
    from flash_rt.hardware.rtx.attn_backend import RtxFlashAttnBackend

    rows, chunk = 200, 4
    table, pipe = _table(), _pipeline(rows, fixed_shape=True)
    # Use the real length and RoPE updates with a graph that reads their buffers.
    del pipe._set_decoder_rope_for_prompt
    pipe.chunk_size = chunk
    pipe.encoder_seq_len = VISION + rows
    pipe.bufs = {}
    pipe._build_rope_table()
    pipe.attn = object.__new__(RtxFlashAttnBackend)
    pipe.attn._chunk_size = chunk
    pipe.attn.enc_seqused = torch.zeros(1, dtype=torch.int32, device="cuda")
    pipe.attn.dec_seqused = torch.zeros_like(pipe.attn.enc_seqused)
    pipe.attn.dec_devpos = torch.zeros_like(pipe.attn.enc_seqused)
    pipe.set_language_tokens(np.zeros(rows, dtype=np.int64), table.data_ptr(), SCALE)

    seen_rope = torch.empty((chunk, 256), dtype=torch.int16, device="cuda")
    seen_lang = torch.empty((rows, DIM), dtype=torch.int16, device="cuda")
    seen_lengths = torch.empty(3, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=pipe.replay):
        for out, buf in ((seen_rope, pipe.bufs["decoder_rope_weights"]),
                         (seen_lang, pipe._lang_embeds_buf)):
            rc = pipe._cudart.cudaMemcpyAsync(
                ctypes.c_void_p(out.data_ptr()), buf.ptr, buf.nbytes, 3, pipe._graph_stream)
            assert rc == 0
        seen_lengths[:1].copy_(pipe.attn.enc_seqused)
        seen_lengths[1:2].copy_(pipe.attn.dec_seqused)
        seen_lengths[2:].copy_(pipe.attn.dec_devpos)
    pipe._graph = graph

    unrelated = torch.cuda.Stream()
    rng = np.random.default_rng(5)
    for n in (150, 120, 180):
        ids = rng.integers(1, table.shape[0], n)
        expected_lang = np.zeros((rows, DIM), dtype=np.int16)
        expected_lang[:n] = _reference(ids, table)
        expected_rope = pipe._rope_table_np[VISION + n:VISION + n + chunk].view(np.int16)
        done = torch.cuda.Event()
        with torch.cuda.stream(unrelated):
            torch.cuda._sleep(200_000_000)
            done.record()
        try:
            assert not done.query()
            pipe.set_language_tokens(ids, table.data_ptr(), SCALE)
            assert not done.query(), "prompt update waited for an unrelated CUDA stream"
            ids[:] = 0
            with torch.cuda.stream(pipe.replay):
                graph.replay()
            pipe.replay.synchronize()
            assert seen_lengths.tolist() == [VISION + n, VISION + n + chunk, VISION + n]
            np.testing.assert_array_equal(seen_rope.cpu().numpy(), expected_rope)
            np.testing.assert_array_equal(seen_lang.cpu().numpy(), expected_lang)
        finally:
            unrelated.synchronize()


@requires_gpu
def test_other_lengths_and_dtypes_are_rejected():
    table, pipe = _table(), _pipeline(147)
    for ids in (np.zeros(146, dtype=np.int64), np.zeros(148, dtype=np.int64), np.zeros(147, dtype=np.int32)):
        with pytest.raises(ValueError, match="expected 147 int64"):
            pipe.set_language_tokens(ids, table.data_ptr(), SCALE)
    pipe._graph = None
    with pytest.raises(RuntimeError, match="captured graph"):
        pipe.set_language_tokens(np.zeros(147, dtype=np.int64), table.data_ptr(), SCALE)
    with pytest.raises(ValueError, match="expected 200 int64"):
        _pipeline(200, fixed_shape=True).set_language_tokens(
            np.zeros(0, dtype=np.int64), table.data_ptr(), SCALE)


def _libero(**kwargs):
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    with np.load(FIXTURE, allow_pickle=False) as data:
        obs = [{"image": data[f"img_{i}"].copy(), "wrist_image": data[f"wrist_{i}"].copy(),
                "state": data[f"state_{i}"].copy()} for i in range(int(data["n"]))]
    model = Pi05TorchFrontendRtx(CKPT_PI05, num_views=2, **kwargs)
    stats = model.norm_stats["state"]
    states = []
    for o in obs:
        state = np.asarray(o["state"], dtype=np.float32)
        q01 = np.asarray(stats["q01"], dtype=np.float32)[:state.size]
        q99 = np.asarray(stats["q99"], dtype=np.float32)[:state.size]
        states.append((state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0)
    return model, obs, states


def _compare_paths(model, obs, prompts):
    """Every prompt on the device and the host path of the same captured graphs."""
    noise = torch.randn(model.chunk_size, 32, generator=torch.Generator().manual_seed(7))
    device_path = model._set_prompt_on_device
    used = []

    def run(text, state, i, on_device):
        model._set_prompt_on_device = (
            (lambda *a: used.append(device_path(*a)) or used[-1]) if on_device else (lambda *a: False))
        model.set_prompt(text, state=state)
        torch.cuda.synchronize()
        buf = model.pipeline._lang_embeds_buf
        rows = buf.download_new((buf.nbytes // 2,), np.uint16)
        # The second call replays the graph without a new prompt.
        actions = [np.asarray(model.infer(obs[i], noise=noise)["actions"]) for _ in range(2)]
        return rows, actions

    for _ in range(2):
        for text, state, i in prompts:
            rows_dev, act_dev = run(text, state, i, True)
            rows_host, act_host = run(text, state, i, False)
            assert np.array_equal(rows_dev, rows_host)
            assert all(np.array_equal(a, b) for a, b in zip(act_dev, act_host))
    assert used and all(used)                       # no prompt fell back to the host path


@requires_gpu_ckpt
def test_actions_match_the_host_path_for_every_prompt_length():
    model, obs, states = _libero()
    prompts = [(PROMPTS[0], s, i) for i, s in enumerate(states)]
    prompts += [(PROMPTS[1], states[0], 0), (PROMPTS[2], states[3], 3)]
    prompts += [(text, None, i) for i, text in enumerate(PROMPTS)]   # task-only: cached rows
    for text, state, i in prompts:                  # one pipeline and graph per length
        model.set_prompt(text, state=state)
        if not model.calibrated:
            model.calibrate(obs)
    assert len(model._prompt_pipeline_cache) > 2
    _compare_paths(model, obs, prompts)


@requires_gpu_ckpt
def test_actions_match_the_host_path_with_fixed_shape_prompts():
    model, obs, states = _libero(state_prompt_mode="fixed")
    prompts = [(PROMPTS[0], s, i) for i, s in enumerate(states)] + [(PROMPTS[2], states[3], 3)]
    model.set_prompt(PROMPTS[0], state=states[0])
    model.calibrate(obs)
    assert model.pipeline is model._fixed_pipeline
    _compare_paths(model, obs, prompts)
