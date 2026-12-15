"""Device-side image staging on the Pi0.5 RTX frontend.

``uint8`` frames are uploaded as bytes and mapped on the device through the
256-entry table of the host normalization (``pixel / 127.5 - 1`` in FP32,
rounded to BF16), so the staged BF16 inputs must equal the host path's bit
for bit. The host-only test checks the table; the CUDA tests check
``_fill_img_buf`` against the host arithmetic (every byte value, the LIBERO
fixture frames, strided frames, repeated calls, 2 and 3 views), the inputs
that keep the host path, and that the active graph's replay stream waits for
device-staged frames. The checkpoint test (RTX GPU, pi05_libero PyTorch
checkpoint, set ``PI05_LIBERO_PYTORCH_CHECKPOINT`` to override) checks that
fixed-noise actions match the host path over several state-prompt lengths,
each with its own pipeline and capture stream.

Run::

    python -m pytest tests/test_pi05_rtx_image_staging.py -v
"""

import ctypes
import os
import pathlib
import types

import numpy as np
import pytest
import torch

CKPT_PI05 = os.environ.get(
    "PI05_LIBERO_PYTORCH_CHECKPOINT",
    "<ckpts>/pi05_libero_pytorch")
FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "examples/thor/assets/pi05_libero.npz"
PROMPT = "pick up the black bowl and place it on the plate"

_GPU_AVAILABLE = torch.cuda.is_available()
requires_gpu = pytest.mark.skipif(not _GPU_AVAILABLE, reason="needs CUDA")
requires_gpu_ckpt = pytest.mark.skipif(
    not (_GPU_AVAILABLE and os.path.isdir(CKPT_PI05) and FIXTURE.is_file()),
    reason=f"needs CUDA, the pi05 ckpt at {CKPT_PI05} and {FIXTURE.name}")

HW = 224


def _host_reference(frames) -> torch.Tensor:
    """The host path's arithmetic, written out independently of the frontend."""
    return torch.stack([
        torch.from_numpy(f.astype(np.float32) / 127.5 - 1.0).to(torch.bfloat16)
        for f in frames])


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(torch.int16).cpu()


def _frontend(num_views: int):
    """A frontend shell with just the image buffer (no checkpoint)."""
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    fe = object.__new__(Pi05TorchFrontendRtx)
    fe.num_views = num_views
    fe._img_buf = torch.empty(num_views, HW, HW, 3, dtype=torch.bfloat16, device="cuda")
    return fe


def _every_byte(num_views: int) -> list:
    """Frames holding every byte value at every channel and many positions."""
    n = num_views * HW * HW * 3
    ramp = ((np.arange(n, dtype=np.int64) * 7) % 256).astype(np.uint8)
    return list(ramp.reshape(num_views, HW, HW, 3))


def _fixture_frames() -> list:
    if not FIXTURE.is_file():
        return []
    with np.load(FIXTURE, allow_pickle=False) as data:
        return [[data[f"img_{i}"].copy(), data[f"wrist_{i}"].copy()] for i in range(int(data["n"]))]


def test_table_matches_the_host_arithmetic_and_the_fused_frontend():
    from flash_rt.frontends.torch.pi05_rtx import _host_image_bf16

    pixels = np.arange(256, dtype=np.uint8)
    table = _host_image_bf16(pixels)
    assert table.dtype == torch.bfloat16 and table.shape == (256,)
    assert torch.equal(_bits(table), _bits(_host_reference([pixels])[0]))
    try:
        from flash_rt.frontends.torch.pi05_rtx_fused import frame_value_table
    except ImportError:
        return
    assert torch.equal(_bits(table), _bits(frame_value_table("deploy")))


@requires_gpu
@pytest.mark.parametrize("num_views", [2, 3])
def test_uint8_frames_are_staged_bit_identically(num_views):
    fe = _frontend(num_views)
    rng = np.random.default_rng(0)
    cases = [_every_byte(num_views),
             [rng.integers(0, 256, (HW, HW, 3), dtype=np.uint8) for _ in range(num_views)]]
    for frames in _fixture_frames():
        cases.append((frames + frames)[:num_views])
    cases.append([f[::-1, :, ::-1] for f in cases[1]])  # strided (flipped, BGR) views
    keys = ["image", "wrist_image", "wrist_image_right"]
    for i, frames in enumerate(cases):
        obs = ({"images": frames} if i % 2 else
               {k: f for k, f in zip(keys, frames)})
        assert fe._fill_img_buf(obs) is True
        torch.cuda.synchronize()
        assert torch.equal(_bits(fe._img_buf), _bits(_host_reference(frames))), f"case {i}"


@requires_gpu
def test_back_to_back_calls_do_not_overwrite_a_pending_upload():
    fe = _frontend(2)
    rng = np.random.default_rng(1)
    a = [rng.integers(0, 256, (HW, HW, 3), dtype=np.uint8) for _ in range(2)]
    b = [rng.integers(0, 256, (HW, HW, 3), dtype=np.uint8) for _ in range(2)]
    fe._fill_img_buf({"images": a})          # allocate the staging buffers
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(20_000_000)        # keep a's upload queued
        fe._fill_img_buf({"images": a})
        snapshot = fe._img_buf.clone()
        fe._fill_img_buf({"images": b})      # rewrites the pinned bytes
    torch.cuda.synchronize()
    assert torch.equal(_bits(snapshot), _bits(_host_reference(a)))
    assert torch.equal(_bits(fe._img_buf), _bits(_host_reference(b)))


def _old_fill(buf, frames):
    """``_fill_img_buf`` before device staging."""
    for v, im in enumerate(frames):
        norm = torch.from_numpy(im.astype(np.float32) / 127.5 - 1.0)
        buf[v].copy_(norm.to(torch.bfloat16))


@requires_gpu
def test_other_inputs_keep_the_host_path():
    rng = np.random.default_rng(2)
    u8 = [rng.integers(0, 256, (HW, HW, 3), dtype=np.uint8) for _ in range(2)]
    cases = {
        "float32": [f.astype(np.float32) for f in u8],
        "int16": [f.astype(np.int16) for f in u8],
        "mixed": [u8[0], u8[1].astype(np.float32)],
        "one_frame_for_two_views": [u8[0]],
        "broadcast_channel": [f[..., :1].copy() for f in u8],
    }
    for name, frames in cases.items():
        fe = _frontend(2)
        sentinel = torch.full_like(fe._img_buf, 0.25)
        fe._img_buf.copy_(sentinel)
        expected = sentinel.clone()
        _old_fill(expected, frames)
        assert fe._fill_img_buf({"images": frames}) is False, name
        torch.cuda.synchronize()
        assert torch.equal(_bits(fe._img_buf), _bits(expected)), name
        assert getattr(fe, "_uint8_staging", None) is None, name
    fe = _frontend(2)
    with pytest.raises(RuntimeError, match="must match the size"):
        fe._fill_img_buf({"images": [np.zeros((HW, HW, 4), np.uint8)] * 2})


@requires_gpu
def test_replay_on_another_stream_waits_for_staged_frames():
    fe = _frontend(2)
    fe._fill_img_buf({"images": _every_byte(2)})   # allocate the staging buffers
    frames = [np.random.default_rng(3).integers(0, 256, (HW, HW, 3), dtype=np.uint8)
              for _ in range(2)]
    staging, replay = torch.cuda.Stream(), torch.cuda.Stream()
    fe.pipeline = types.SimpleNamespace(
        _graph=object(), _graph_stream=ctypes.c_void_p(replay.cuda_stream))
    fe._img_buf.zero_()
    torch.cuda.synchronize()
    with torch.cuda.stream(staging):
        torch.cuda._sleep(50_000_000)        # the staging stream is still busy ...
        assert fe._fill_img_buf({"images": frames}) is True
        fe._order_before_replay(staging)
    with torch.cuda.stream(replay):
        seen = fe._img_buf.clone()           # ... when the "replay" reads its input
    torch.cuda.synchronize()
    assert torch.equal(_bits(seen), _bits(_host_reference(frames)))

    # Same stream, or no captured graph: nothing to order.
    for pipe in (types.SimpleNamespace(_graph=object(),
                                       _graph_stream=ctypes.c_void_p(staging.cuda_stream)),
                 types.SimpleNamespace(_graph=None, _graph_stream=None)):
        fe.pipeline = pipe
        with torch.cuda.stream(staging):
            fe._order_before_replay(staging)
    torch.cuda.synchronize()


@requires_gpu_ckpt
def test_fixed_noise_actions_match_the_host_path_across_prompt_lengths():
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    with np.load(FIXTURE, allow_pickle=False) as data:
        obs = [{"image": data[f"img_{i}"].copy(), "wrist_image": data[f"wrist_{i}"].copy(),
                "state": data[f"state_{i}"].copy()} for i in range(int(data["n"]))]
    model = Pi05TorchFrontendRtx(CKPT_PI05, num_views=2)
    stats = model.norm_stats["state"]

    def set_prompt(o):
        state = np.asarray(o["state"], dtype=np.float32)
        q01 = np.asarray(stats["q01"], dtype=np.float32)[:state.size]
        q99 = np.asarray(stats["q99"], dtype=np.float32)[:state.size]
        model.set_prompt(PROMPT, state=(state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0)

    lengths = set()
    for o in obs:  # one pipeline, graph and capture stream per prompt length
        set_prompt(o)
        if not model.calibrated:
            model.calibrate(obs)
        lengths.add(model.current_prompt_len)
    if len(lengths) < 2:
        pytest.skip("the fixture states give a single prompt length")
    replay_streams = {int(p._graph_stream.value) for p in model._prompt_pipeline_cache.values()}
    assert len(replay_streams) == len(lengths)  # most frames replay off the frontend's stream
    noise = torch.randn(model.chunk_size, 32, generator=torch.Generator().manual_seed(7))
    for _ in range(2):  # repeated inference
        for o in obs:
            set_prompt(o)
            device = model.infer(o, noise=noise)["actions"]
            host = model.infer({**o, "image": o["image"].astype(np.int16),
                                "wrist_image": o["wrist_image"].astype(np.int16)},
                               noise=noise)["actions"]
            assert np.array_equal(device, host)
    assert getattr(model, "_uint8_staging", None) is not None
