"""Calibrating on a frame leaves that frame's encoder input in place.

The encoder updates its residual in place, in the calibration pass and in the
warmup before a graph capture. What runs next on the same frame, the encoder
AWQ pass and the inference that triggered the calibration, reads the encoder
input again. Kernels, calibration passes and graph capture are replaced by
stand-ins that overwrite it, so no GPU, native extension or checkpoint is
needed.
"""
import ctypes
import importlib
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

SE, DE, LAYERS = 3, 8, 3
FRONTENDS = {
    "torch-pi05": ("flash_rt.frontends.torch.pi05_thor", "Pi05TorchFrontendThor"),
    "torch-pi05-nvfp4": ("flash_rt.frontends.torch.pi05_thor_fp4", "Pi05TorchFrontendThorFP4"),
    "torch-pi05-nvfp4-optimized": ("flash_rt.frontends.torch.pi05_thor_fp4", "Pi05TorchFrontendThorFP4Optimized"),
    "torch-pi0": ("flash_rt.frontends.torch.pi0_thor", "Pi0TorchFrontendThor"),
    "jax-pi05": ("flash_rt.frontends.jax.pi05_thor", "Pi05JaxFrontendThor"),
    "jax-pi05-nvfp4": ("flash_rt.frontends.jax.pi05_thor_fp4", "Pi05JaxFrontendThorFP4"),
    "jax-pi0": ("flash_rt.frontends.jax.pi0_thor", "Pi0JaxFrontendThor"),
}


class HostBuffer:
    """``CudaBuffer`` on host memory."""

    def __init__(self, count, dtype):
        self.array = np.zeros(count, dtype)
        self.ptr = ctypes.c_void_p(self.array.ctypes.data)

    @classmethod
    def zeros(cls, count, dtype, managed=True):
        return cls(count, dtype)

    empty = device_empty = device_zeros = zeros

    @classmethod
    def from_numpy(cls, array):
        buffer = cls(array.size, array.dtype)
        buffer.array[:] = array.ravel()
        return buffer

    def zero_(self, stream=None):
        self.array[:] = 0

    def upload(self, array):
        self.array[:array.size] = array.ravel()

    def download_new(self, shape, dtype):
        return self.array[:int(np.prod(shape))].astype(dtype).reshape(shape)


class Kernels:
    """Every kernel is a no-op; the first one of an encoder pass keeps the
    input it was given, and the residual updates overwrite theirs."""

    def __init__(self):
        self.pass_inputs = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: 0

    def rms_norm_fp8_noweight_fp16(self, x, *rest):
        self.pass_inputs.append(residual(x).clone())
        residual(x).add_(1)

    def residual_add_rms_norm_fp8_noweight_fp16(self, x, *rest):
        residual(x).add_(1)

    residual_add_rms_norm_noweight_fp16 = residual_add_rms_norm_fp8_noweight_fp16


def residual(address):
    raw = (ctypes.c_char * (SE * DE * 2)).from_address(address)
    return torch.frombuffer(raw, dtype=torch.float16)


@pytest.fixture
def host(monkeypatch):
    """Import frontends on this machine, with stand-ins for what it lacks, and
    run their tensors on the CPU."""
    before, stubbed = set(sys.modules), []

    def load(name):
        for missing in ("flash_rt.flash_rt_kernels", "flash_rt.flash_rt_fp4", "jax", "jax.numpy"):
            try:
                importlib.import_module(missing)
            except ImportError:
                stub = types.ModuleType(missing)
                stub.has_nvfp4 = lambda: True
                monkeypatch.setitem(sys.modules, missing, stub)
                stubbed.append(missing)
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError) as error:
            pytest.skip(f"{name} does not import here: {error}")
        monkeypatch.setattr("flash_rt.core.cuda_buffer.CudaBuffer", HostBuffer)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        for function in ("empty", "zeros", "ones"):
            real = getattr(torch, function)
            monkeypatch.setattr(torch, function, lambda *shape, real=real, **options: real(
                *shape, **{**options, "device": "cpu"}))
        return module

    yield load
    if stubbed:
        for name in set(sys.modules) - before:
            if name.startswith("flash_rt."):
                del sys.modules[name]


@pytest.mark.parametrize("frontend", FRONTENDS)
def test_recalibration_puts_the_encoder_input_back(monkeypatch, host, frontend):
    module_name, class_name = FRONTENDS[frontend]
    module = host(module_name)
    cls, jax = getattr(module, class_name), frontend.startswith("jax")
    kernels, spare = Kernels(), torch.zeros(LAYERS * 40)

    class Frontend(cls):
        """Attributes the test does not name are spare memory."""

        def __init__(self):
            pass

        def __getattr__(self, name):
            if name.startswith("__") or name in ("_awq_calibrated", "_sig_awq_calibrated"):
                raise AttributeError(name)
            return spare_buffer if jax else spare

        def _capture_enc_ae_graph(self):  # the warmup
            residual(address).add_(1)

    def calibrate(gemm, fvk, buffers, *args, **kwargs):
        residual(buffers["x"]).add_(1)

    spare_buffer = HostBuffer(LAYERS * 40, np.float32)
    owners = [sys.modules[c.__module__] for c in cls.__mro__ if c.__module__.startswith("flash_rt.")]
    for owner in owners:
        for name in ("fvk", "fvk_fp4", "fvk_optimized", "fp4_optimized"):
            monkeypatch.setattr(owner, name, kernels, raising=False)
        if hasattr(owner, "encoder_forward_calibrate"):
            monkeypatch.setattr(owner, "encoder_forward_calibrate", calibrate)
        for name in ("decoder_forward_calibrate", "decoder_forward_calibrate_pi0"):
            if hasattr(owner, name):
                monkeypatch.setattr(owner, name, lambda *args, **kwargs: None)
        if hasattr(owner, "_gpu_copy"):
            monkeypatch.setattr(owner, "_gpu_copy", lambda to, source, size, stream=0: ctypes.memmove(to, source, size))

    fe = Frontend()
    vars(fe).update(Se=SE, De=DE, He=8, Le=LAYERS, La=1, Sa=2, Da=4, Ha=4, S_dec=3, NHe=1, HDe=8, steps=1,
                    total_keys=5, _attn=None, _fixed_shape_active=False)
    seen = torch.arange(SE * DE, dtype=torch.float16)
    if jax:
        fe.enc_x = HostBuffer.from_numpy(seen.numpy())
        address = fe.enc_x.ptr.value
        vars(fe).update(_CudaBuffer=HostBuffer, _fvk=kernels, _stream=ctypes.c_void_p(), ew=[spare_buffer] * 8,
                        enc_buf=[spare_buffer] * 12, _cudart=types.SimpleNamespace(cudaStreamSynchronize=lambda s: None),
                        _build_ae_dicts=lambda stream: ({}, {}, {}),
                        use_awq=True, _fp4_layers={0, 1}, _awq_calibrated=False, enc_alpha_host=[1.0] * LAYERS * 4,
                        _requant_fp4_weights_with_awq_jax=lambda gate_up, down: None)
    else:
        fe._enc_x = seen.view(SE, DE).clone()
        address = fe._enc_x.data_ptr()
        vars(fe).update(use_fp4_siglip_ffn=False, use_awq=True, _fp4_layers={0, 1},
                        _attn=types.SimpleNamespace(dec_devpos=spare, run=lambda *args, **kwargs: None),
                        _requant_fp4_weights_with_awq=lambda gate_up, down: None)

    fe._recalibrate_with_real_data()

    assert torch.equal(residual(address), seen)
    if "nvfp4" in frontend:
        assert fe._awq_calibrated
        assert torch.equal(kernels.pass_inputs[0], seen), "the AWQ pass did not start from the encoder input"


def test_a_longer_prompt_gets_longer_awq_snapshots(monkeypatch, host):
    module = host("flash_rt.frontends.jax.pi05_thor_fp4")
    monkeypatch.setattr(module, "_gpu_copy", lambda *args: None, raising=False)
    fe = object.__new__(module.Pi05JaxFrontendThorFP4)
    buffer = HostBuffer(LAYERS * 40, np.float32)
    address = buffer.ptr.value
    buffers = dict.fromkeys(("x_fp8", "qkv", "logits", "attn_out", "o_fp8", "gate", "hid_fp8", "fg"), address)
    weights = dict(dict.fromkeys(("rope", "Kc", "Vc", "act_scales"), address), alpha_host=[1.0] * LAYERS * 4,
                   **{name: [address] * LAYERS for name in ("qkv_w", "o_w", "gate_w", "down_w")})
    silent = type("Silent", (), {"__getattr__": lambda self, name: lambda *args: None})()
    monkeypatch.setattr(module, "fvk_fp4", silent)
    vars(fe).update(De=DE, He=8, Le=LAYERS, NHe=1, HDe=8, total_keys=5, _fp4_layers={0, 1}, _fvk=silent, _attn=None,
                    _ctx=None, _stream=ctypes.c_void_p(), _cudart=types.SimpleNamespace(cudaStreamSynchronize=lambda s: None),
                    enc_x=buffer, Kc=buffer, Vc=buffer, _build_enc_dicts=lambda stream: (buffers, weights, {}))

    for rows in (SE, SE + 2):
        fe.Se = rows
        gate_up, down = fe._collect_awq_activation_amax_jax()
        assert {amax.shape for amax in gate_up.values()} == {(DE,)} and set(down) == {0, 1}


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_pi0fast_answers_the_calibration_frame_from_its_own_input(monkeypatch, host, framework):
    module = host(f"flash_rt.frontends.{framework}.pi0fast")
    cls = module.Pi0FastTorchFrontend if framework == "torch" else module.Pi0FastJaxFrontend
    seen = torch.arange(SE * DE, dtype=torch.float16).view(SE, DE)

    class Prefilled(Exception):
        pass

    def prefill():
        raise Prefilled

    fe = object.__new__(cls)
    vars(fe).update(num_views=2, max_decode_steps=1, decode_cuda_graph=False, Se=SE, De=DE, He=8, Le=LAYERS,
                    NHe=1, HDe=8, _real_data_calibrated=False, _enc_x=seen.clone(),
                    _img_buf=HostBuffer(2 * 4 * 4 * 3, np.float16),
                    _siglip_graph=types.SimpleNamespace(replay=lambda *args: None),
                    _prefill_graph=types.SimpleNamespace(replay=lambda *args: prefill()),
                    _calibrate=lambda *args, **kwargs: fe._enc_x.add_(1),
                    _capture_prefill_graph=lambda: fe._enc_x.add_(1))

    with pytest.raises(Prefilled):
        fe.infer({"images": [np.zeros((4, 4, 3), np.uint8)] * 2})

    assert fe._real_data_calibrated
    assert torch.equal(fe._enc_x, seen)
