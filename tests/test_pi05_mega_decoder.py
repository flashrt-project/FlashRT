"""The Pi0.5 NVFP4 decoder as one persistent kernel (sm_120a builds).

Runs on SM120 with a build that has GPU_ARCH=120, FLASHRT_ENABLE_PI05_SKINNY=ON and
FLASHRT_ENABLE_PI05_NVFP4=ON. The GPU tests are skipped when the GPU, the kernel or the pi05_libero
PyTorch checkpoint is unavailable. Set ``PI05_LIBERO_PYTORCH_CHECKPOINT`` to override the checkpoint
directory.

Invariants covered:
  - on one pipeline, the kernel returns the same bytes as the skinny kernels it replaces,
    for several chunk sizes and many noise seeds;
  - the frontend's captured graph, which holds the kernel, returns the same bytes as the
    skinny kernels on the same pipeline, and the same actions as a frontend on "skinny"
    calibrated from the same seed;
  - a run that reports an error returns NaN, ``infer`` raises for it, and the next run is
    correct again;
  - runs the kernel does not implement keep the skinny kernels.

Run::

    python -m pytest tests/test_pi05_mega_decoder.py -v
"""

import ctypes
import os

import numpy as np
import pytest
torch = pytest.importorskip("torch")

CKPT_PI05 = os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT", "")
PROMPT = "pick up the black bowl and place it on the plate"

_GPU_AVAILABLE = torch.cuda.is_available()
_CKPT_AVAILABLE = os.path.isdir(CKPT_PI05)


def _kernel_available():
    if not _GPU_AVAILABLE:
        return False
    try:
        from flash_rt import flash_rt_kernels as fvk
    except ImportError:
        return False
    return hasattr(fvk, "pi05_mega_create") and fvk.pi05_dec_skinny_available()


requires_kernel = pytest.mark.skipif(
    not (_kernel_available() and _CKPT_AVAILABLE),
    reason="needs a GPU_ARCH=120 build on Blackwell and the pi05_libero checkpoint")


def _make_obs(seed):
    rng = np.random.default_rng(seed)
    return {
        "image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "state": rng.uniform(-1.0, 1.0, 8).astype(np.float32),
    }


def _frontend(kernel, chunk=10):
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
    # Calibration draws noise: frontends only agree when it is the same noise.
    torch.manual_seed(2026)
    rt = Pi05TorchFrontendRtx(CKPT_PI05, num_views=2, chunk_size=chunk, kernel_mode=kernel,
                              prefix_precision="nvfp4", decoder_precision="nvfp4")
    obs = [_make_obs(s) for s in range(3)]
    rt.set_prompt(PROMPT)
    rt.calibrate(obs)
    rt.infer(obs[0])
    if kernel == "mega" and chunk <= 16:
        # A smaller SM120 GPU can legitimately fit the build but not the grid.
        reason = getattr(rt.pipeline, "_mega_unavailable", "")
        if "resident CTAs" in reason:
            pytest.skip(reason)
        assert rt.pipeline._mega is not None, reason or "unexpected skinny fallback"
    return rt, obs


def _noise(seed, chunk):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((chunk, 32), generator=g).to(torch.bfloat16).view(torch.uint16).numpy()


class _Runs:
    """Both decoders on one pipeline, outside any graph, on its capture stream."""

    def __init__(self, pipe):
        self.pipe = pipe
        s = pipe._graph_stream
        self.stream = s
        self.stream_int = s.value if hasattr(s, "value") else int(s)
        self.shape = (pipe.chunk_size, 32)

    def _output(self):
        self.pipe._cudart.cudaStreamSynchronize(self.stream)
        return self.pipe.input_noise_buf.download_new(self.shape, np.uint16).copy()

    def skinny(self, x):
        self.pipe.input_noise_buf.upload(x)
        requested = self.pipe._mega_requested
        self.pipe._mega_requested = False
        try:
            self.pipe.transformer_decoder(stream=self.stream_int)
        finally:
            self.pipe._mega_requested = requested
        return self._output()

    def mega(self, x):
        self.pipe.input_noise_buf.upload(x)
        self.pipe._mega.launch(self.stream_int)
        return self._output()


@requires_kernel
@pytest.mark.parametrize("chunk", [5, 8, 10, 16])
def test_same_bytes_as_the_skinny_kernels(chunk):
    rt, _ = _frontend("mega", chunk)
    pipe = rt.pipeline
    assert pipe._mega is not None, "the kernel should have been created during graph warmup"
    runs = _Runs(pipe)
    for seed in range(40):
        x = _noise(seed, chunk)
        a, b = runs.skinny(x), runs.mega(x)
        assert (a == b).all(), f"chunk {chunk} seed {seed}: {(a != b).sum()} of {a.size} values differ"
    assert pipe._mega.check() == 0


@requires_kernel
def test_captured_graph_returns_the_same_bytes_as_the_skinny_kernels():
    rt, obs = _frontend("mega")
    pipe = rt.pipeline
    runs = _Runs(pipe)
    g = torch.Generator(device="cuda")
    for seed, o in enumerate(obs * 3):
        g.manual_seed(seed)
        noise = torch.randn(10, 32, generator=g, device="cuda", dtype=torch.bfloat16)
        rt.infer(o, noise=noise)
        through_graph = rt._noise_out.view(torch.uint16).cpu().numpy().copy()
        # The K/V cache of this prefix is still in place: only the decoder runs here.
        direct = runs.skinny(noise.view(torch.uint16).cpu().numpy())
        assert np.array_equal(through_graph, direct), f"seed {seed}"


@requires_kernel
def test_frontend_returns_the_same_actions_as_skinny():
    ref, obs = _frontend("skinny")
    g = torch.Generator(device="cuda")
    g.manual_seed(7)
    noise = torch.randn(10, 32, generator=g, device="cuda", dtype=torch.bfloat16)
    ref_actions = [ref.infer(o, noise=noise)["actions"] for o in obs]
    del ref
    torch.cuda.empty_cache()

    rt, obs = _frontend("mega")
    assert rt.pipeline._mega is not None
    for o, ra in zip(obs, ref_actions):
        a = rt.infer(o, noise=noise)["actions"]
        assert np.array_equal(a, ra)


@requires_kernel
def test_reported_error_returns_nan_raises_and_recovers():
    """The error word a timed-out wait counts up, set by hand: every CTA runs and no wait times out."""
    rt, obs = _frontend("mega")
    pipe = rt.pipeline
    runs = _Runs(pipe)
    x = _noise(11, 10)
    good = runs.mega(x)
    word = ctypes.c_void_p(rt.fvk.pi05_mega_error_ptr(pipe._mega._handle))

    def report_error():
        one = ctypes.c_uint32(1)
        assert pipe._cudart.cudaMemcpy(word, ctypes.byref(one), ctypes.c_size_t(4), 1) == 0
        assert pipe._cudart.cudaDeviceSynchronize() == 0

    report_error()
    # 0x7FC0 is a BF16 NaN: a failed run must not look like a result, until someone has looked.
    assert (runs.mega(x) == 0x7FC0).all()
    assert (runs.mega(x) == 0x7FC0).all()
    assert pipe._mega.check() == 1
    assert pipe._mega.check() == 0
    assert np.array_equal(runs.mega(x), good)

    # Through the frontend: the graph holds the kernel, and infer must not return NaN.
    report_error()
    with pytest.raises(RuntimeError, match="timed out"):
        rt.infer(obs[0])
    assert np.isfinite(rt.infer(obs[0])["actions"]).all()


@requires_kernel
def test_runs_it_does_not_implement_keep_the_skinny_kernels():
    rt, obs = _frontend("mega", chunk=20)
    assert rt.pipeline._mega is None
    assert np.isfinite(rt.infer(obs[0])["actions"]).all()


# ── No GPU ───────────────────────────────────────────────────────────────────

def _covered_pipeline(**changes):
    Pi05Pipeline = pytest.importorskip("flash_rt.models.pi05.pipeline_rtx").Pi05Pipeline
    pipe = object.__new__(Pi05Pipeline)
    vars(pipe).update(dict(
        use_fp8_decoder=True, fp8_calibrated=True, _skinny=True, _dec_fp4=True, _skinny_attn=True,
        _dec_fp4_cfg=dict(Pi05Pipeline._DEC_FP4_CFG_SMALL_ROWS), sde=False, denoise_trace=False,
        chunk_size=10, encoder_seq_len=659, num_steps=10, _mega_requested=True), **changes)
    return pipe


@pytest.mark.parametrize("changes", [
    dict(fp8_calibrated=False), dict(_dec_fp4=False), dict(_skinny_attn=False), dict(sde=True),
    dict(denoise_trace=True), dict(chunk_size=0), dict(chunk_size=17), dict(_dec_fp4_cfg={}),
    dict(num_steps=0), dict(num_steps=57)])
def test_unsupported_configurations_are_not_eligible(changes):
    from flash_rt.models.pi05 import mega_decoder
    assert mega_decoder.eligible(_covered_pipeline())
    assert not mega_decoder.eligible(_covered_pipeline(), rtc_prefix_len=3)
    assert not mega_decoder.eligible(_covered_pipeline(**changes))


def test_derived_pipelines_are_not_eligible():
    from flash_rt.models.pi05 import mega_decoder
    pipe = _covered_pipeline()
    pipe.__class__ = type("Derived", (type(pipe),), {})
    assert not mega_decoder.eligible(pipe)


def test_scale_table_boundary():
    from flash_rt.models.pi05 import mega_decoder
    # One entry per layer per step, 18 layers and 1024 slots.
    assert mega_decoder.eligible(_covered_pipeline(num_steps=56))


def test_capture_query_error_does_not_fall_back():
    from types import SimpleNamespace
    pipe = _covered_pipeline(_cudart=SimpleNamespace(cudaStreamIsCapturing=lambda *_: 99))
    with pytest.raises(RuntimeError, match="cudaError 99"):
        pipe._decoder_one_kernel(0, 7)


def test_unsupported_gpu_falls_back_but_setup_errors_propagate(monkeypatch):
    from types import SimpleNamespace
    from flash_rt.models.pi05 import mega_decoder
    pipe = _covered_pipeline(_cudart=SimpleNamespace(cudaStreamIsCapturing=lambda *_: 0))

    def fail(_):
        raise RuntimeError("setup failed")

    def unsupported(_):
        raise mega_decoder.MegaDecoderUnavailable("insufficient resident CTAs")

    monkeypatch.setattr(mega_decoder, "MegaDecoder", fail)
    with pytest.raises(RuntimeError, match="setup failed"):
        pipe._decoder_one_kernel(0, 7)
    monkeypatch.setattr(mega_decoder, "MegaDecoder", unsupported)
    assert not pipe._decoder_one_kernel(0, 7)
    assert not pipe._mega_requested


def test_nonfinite_output_without_timeout_is_rejected():
    from types import SimpleNamespace
    pipe = _covered_pipeline(_mega=SimpleNamespace(check=lambda: 0))
    with pytest.raises(RuntimeError, match="non-finite"):
        pipe.check_decoder_run(np.array([np.nan]))


def test_mega_graph_requires_python_error_handling():
    pipe = _covered_pipeline(_graph=object(), _mega=object())
    with pytest.raises(RuntimeError, match="kernel_mode='skinny'"):
        pipe.export_runtime()


def test_one_launch_replaces_the_loop_only_when_requested():
    from types import SimpleNamespace
    pipe, launched, steps = _covered_pipeline(), [], []
    pipe._mega = SimpleNamespace(launch=launched.append)
    pipe._decoder_begin = lambda *a: steps.append("loop")
    pipe._decoder_step_in = lambda *a: lambda i: False
    pipe._decoder_layer = pipe._decoder_step_out = pipe._copy_rtc_prefix = lambda *a: None
    pipe.transformer_decoder(stream=7)
    assert (launched, steps) == ([7], [])
    pipe.transformer_decoder(stream=7, rtc_prefix_len=4)
    pipe._mega_requested = False
    pipe.transformer_decoder(stream=7)
    assert (launched, steps) == ([7], ["loop", "loop"])


def test_frontend_does_not_quietly_run_something_else():
    rtx = pytest.importorskip("flash_rt.frontends.torch.pi05_rtx")
    for selector in ("kernel_mode", "decoder_kernel"):
        for option in ("prefix_precision", "decoder_precision"):
            with pytest.raises(ValueError, match="nvfp4-full"):
                rtx.Pi05TorchFrontendRtx("unused", **{selector: "mega", option: "fp8"})


def test_rejects_unknown_kernel_names():
    Pi05Pipeline = pytest.importorskip("flash_rt.models.pi05.pipeline_rtx").Pi05Pipeline
    with pytest.raises(ValueError, match="mega"):
        Pi05Pipeline._init_skinny_decoder(object.__new__(Pi05Pipeline), "no-such-kernel")
