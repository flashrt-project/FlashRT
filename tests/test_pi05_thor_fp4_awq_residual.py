"""AWQ calibration of the Pi0.5 Thor NVFP4 encoder updates each residual once.

A selected layer needs two views of its FFN input: the FP16 snapshot the AWQ
statistics come from and the FP8 activation the calibration pass runs on. Each
of the two kernels adds the attention output into the residual it is given, so
running both on the same buffer adds it twice.

The calibration pass of every frontend runs here layer by layer. The reference
applies the same two kernels to separate copies of the residual. GEMMs and
attention are replaced: the ones that produce a residual update return a
prepared one. The ``host`` runs compute the two kernels with torch on the CPU
and need neither a GPU nor the native extensions; the ``device`` runs use the
real kernels.
"""
import ctypes
import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

SE, DE, HE, LAYERS = 4, 2048, 32, 4  # the last layer has no FFN
SELECTED = {0, 2}
TORCH = "flash_rt.frontends.torch.pi05_thor_fp4"
JAX = "flash_rt.frontends.jax.pi05_thor_fp4"
FRONTENDS = [
    (TORCH, "Pi05TorchFrontendThorFP4"),
    (TORCH, "Pi05TorchFrontendThorFP4Optimized"),
    (JAX, "Pi05JaxFrontendThorFP4"),
]


def _at(address, count, dtype):
    size = count * torch.empty(0, dtype=dtype).element_size()
    return torch.frombuffer((ctypes.c_char * size).from_address(address), dtype=dtype)


class HostPair:
    """The two residual kernels in torch: one FP32 sum feeds the stored
    residual, the RMS and the output."""

    @staticmethod
    def _add(x, fg, rows, width):
        residual = _at(x, rows * width, torch.float16).view(rows, width)
        total = residual.float() + _at(fg, rows * width, torch.float16).view(rows, width).float()
        residual.copy_(total)
        return total * torch.rsqrt(total.pow(2).mean(dim=1, keepdim=True) + 1e-6)

    def fp16(self, x, fg, out, rows, width, stream):
        _at(out, rows * width, torch.float16).copy_(self._add(x, fg, rows, width).flatten())

    def fp8(self, x, fg, out, rows, width, scale, stream):
        normed = self._add(x, fg, rows, width) / _at(scale, 1, torch.float32).clamp(min=1e-12)
        quantized = normed.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        _at(out, rows * width, torch.uint8).copy_(quantized.view(torch.uint8).flatten())


class DevicePair:
    """The kernels of the extension the frontend uses."""

    def __init__(self, optimized):
        if not torch.cuda.is_available():
            pytest.skip("needs a GPU")
        if optimized:
            pytest.importorskip("flash_rt.flash_rt_pi05_thor")
            from flash_rt.models.pi05.thor_kernels import fp4, kernels
        else:
            fp4 = pytest.importorskip("flash_rt.flash_rt_fp4")
            kernels = pytest.importorskip("flash_rt.flash_rt_kernels")
        if not hasattr(fp4, "residual_add_rms_norm_noweight_fp16"):
            pytest.skip("this build has no NVFP4 encoder kernels")
        self.fp16 = fp4.residual_add_rms_norm_noweight_fp16
        self.fp8 = kernels.residual_add_rms_norm_fp8_noweight_fp16


class Kernels:
    """What the calibration pass calls. Kernels that touch neither the residual
    nor its two normalized forms do nothing."""

    def __init__(self, pair, copy, device, updates):
        self.pair, self.copy, self.device, self.updates = pair, copy, device, updates
        self.snapshots, self.ffn_inputs, self.residuals = [], [], []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None

    def residual_add_rms_norm_noweight_fp16(self, x, fg, out, *rest):
        self.pair.fp16(x, fg, out, *rest)
        self.snapshots.append(self.read(out, torch.float16))

    def residual_add_rms_norm_fp8_noweight_fp16(self, x, *rest):
        self.pair.fp8(x, *rest)
        self.residuals.append(self.read(x, torch.float16))

    def read(self, address, dtype):
        out = torch.empty(SE * DE, dtype=dtype, device=self.device)
        self.copy(out.data_ptr(), address, out.numel() * out.element_size())
        return out

    def _gemm(self, activation, weight, out, *rest):
        update = self.updates.get(weight)
        if update is not None:
            self.copy(out, update.data_ptr(), update.numel() * 2)

    cutlass_fp8_sq = cutlass_fp8_wide = _gemm  # O and Down

    def cutlass_fp8_t1(self, activation, *rest):  # Gate+Up
        self.ffn_inputs.append(self.read(activation, torch.uint8))


class HostBuffer:
    """``CudaBuffer`` on host memory."""

    def __init__(self, count, dtype):
        self.data = torch.zeros(count * dtype().itemsize, dtype=torch.uint8)
        self.ptr = ctypes.c_void_p(self.data.data_ptr())

    @classmethod
    def empty(cls, count, dtype):
        return cls(count, dtype)

    device_empty = empty

    def download_new(self, shape, dtype):
        return self.data.numpy().view(dtype).reshape(shape).copy()


@pytest.fixture
def frontend_module(monkeypatch):
    """Import a frontend, with stand-ins for whatever this machine lacks, and
    forget it afterwards if it was imported on stand-ins."""
    before = set(sys.modules)
    stubbed = []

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
            return importlib.import_module(name)
        except (ImportError, OSError) as error:
            pytest.skip(f"{name} does not import here: {error}")

    yield load
    if stubbed:
        for name in set(sys.modules) - before:
            if name.startswith("flash_rt."):
                del sys.modules[name]


def _pointer(value):
    return types.SimpleNamespace(ptr=ctypes.c_void_p(value.data_ptr()))


def _build(cls, kernels, state, weights):
    """The attributes the calibration pass reads, without a checkpoint."""
    fe = object.__new__(cls)
    fe.Se, fe.De, fe.He, fe.Le, fe.NHe, fe.HDe, fe.total_keys = SE, DE, HE, LAYERS, 8, 256, SE
    fe._fp4_layers, fe._attn, fe._ctx = set(SELECTED), None, None
    alpha = [1.0] * (LAYERS * 4)
    if hasattr(cls, "_collect_awq_activation_amax"):
        fe._enc_x, fe._enc_x_fp8, fe._enc_fg = state["x"], state["x_fp8"], state["fg"]
        for name in ("qkv_buf", "attn", "o_fp8", "gate", "hid_fp8", "logits", "rope"):
            setattr(fe, f"_enc_{name}", state["unused"])
        fe._Kc = fe._Vc = state["unused"].clone()
        fe._enc_calib_scales, fe._enc_alpha_host = state["scales"], alpha
        fe._enc_qkv_w = fe._enc_gu_w = [state["unused"]] * LAYERS
        fe._enc_o_w, fe._enc_d_w = weights["o"], weights["down"]
        return fe, fe._collect_awq_activation_amax
    unused = state["unused"].data_ptr()
    buffers = dict.fromkeys(("qkv", "logits", "attn_out", "o_fp8", "gate", "hid_fp8"), unused)
    buffers.update(x_fp8=state["x_fp8"].data_ptr(), fg=state["fg"].data_ptr())
    held = {"rope": unused, "Kc": unused, "Vc": unused, "act_scales": state["scales"].data_ptr(),
            "alpha_host": alpha, "qkv_w": [unused] * LAYERS, "gate_w": [unused] * LAYERS,
            "o_w": [w.data_ptr() for w in weights["o"]], "down_w": [w.data_ptr() for w in weights["down"]]}
    fe._build_enc_dicts = lambda stream: (buffers, held, {})
    fe.enc_x, fe._fvk, fe._stream = _pointer(state["x"]), kernels, ctypes.c_void_p()
    fe.Kc = fe.Vc = types.SimpleNamespace(zero_=lambda stream: None)
    fe._cudart = types.SimpleNamespace(cudaStreamSynchronize=lambda stream: torch.cuda.synchronize())
    return fe, fe._collect_awq_activation_amax_jax


@pytest.mark.parametrize("where", ["host", "device"])
@pytest.mark.parametrize("attention", ["updates", "zero"])
@pytest.mark.parametrize("module_name, class_name", FRONTENDS, ids=[name for _, name in FRONTENDS])
def test_calibration_updates_each_residual_once(
        monkeypatch, frontend_module, module_name, class_name, attention, where):
    pair = HostPair() if where == "host" else DevicePair(class_name.endswith("Optimized"))
    device = "cpu" if where == "host" else "cuda"
    module = frontend_module(module_name)
    from flash_rt.hardware.thor import shared_primitives, shared_primitives_fp4

    copy = shared_primitives._gpu_copy
    if where == "host":
        def copy(target, source, size, stream=0):
            ctypes.memmove(target, source, size)

        for owner in (shared_primitives_fp4, module):
            monkeypatch.setattr(owner, "_gpu_copy", copy, raising=False)
        monkeypatch.setattr("flash_rt.core.cuda_buffer.CudaBuffer", HostBuffer)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        for name in ("empty", "zeros"):
            real = getattr(torch, name)
            monkeypatch.setattr(torch, name, lambda *shape, real=real, **options: real(
                *shape, **{**options, "device": "cpu"}))

    generator = torch.Generator().manual_seed(7)

    def random(scale):
        return (torch.randn(SE, DE, generator=generator) * scale).to(device, torch.float16)

    start = random(3.0)
    attn = [random(2.0) * (attention == "updates") for _ in range(LAYERS)]
    ffn = [random(1.5) for _ in range(LAYERS)]
    scales = torch.linspace(0.02, 0.05, LAYERS * 4).to(device)

    # The reference: each kernel on its own copy of the layer's residual.
    residual, expected = start.clone(), []
    for layer in range(LAYERS - 1):
        own = residual.clone()
        snapshot = torch.empty(SE, DE, dtype=torch.float16, device=device)
        fp8 = torch.empty(SE, DE, dtype=torch.uint8, device=device)
        pair.fp16(own.data_ptr(), attn[layer].data_ptr(), snapshot.data_ptr(), SE, DE, 0)
        pair.fp8(residual.data_ptr(), attn[layer].data_ptr(), fp8.data_ptr(), SE, DE, scales[layer * 4 + 2:].data_ptr(), 0)
        torch.cuda.synchronize()
        assert torch.equal(own, residual)
        after = [residual.flatten().clone()]
        spare = torch.empty_like(fp8)
        pair.fp8(residual.data_ptr(), ffn[layer].data_ptr(), spare.data_ptr(), SE, DE, scales[layer * 4 + 4:].data_ptr(), 0)
        torch.cuda.synchronize()
        expected.append((snapshot.flatten(), fp8.flatten(), after + [residual.flatten().clone()]))

    weights = {name: [torch.zeros(1, device=device) for _ in range(LAYERS)] for name in ("o", "down")}
    updates = {w.data_ptr(): u for name, given in (("o", attn), ("down", ffn))
               for w, u in zip(weights[name], given)}
    state = {"x": start.clone(), "x_fp8": torch.zeros(SE, DE, dtype=torch.uint8, device=device),
             "fg": torch.zeros(SE, DE, dtype=torch.float16, device=device), "scales": scales,
             "unused": torch.zeros(16, device=device)}
    kernels = Kernels(pair, copy, device, updates)
    for name in ("fvk", "fvk_fp4", "fvk_optimized", "fp4_optimized"):
        monkeypatch.setattr(module, name, kernels, raising=False)

    fe, collect = _build(getattr(module, class_name), kernels, state, weights)
    act_gu, act_dn = collect()
    torch.cuda.synchronize()

    assert set(act_gu) == set(act_dn) == SELECTED
    assert len(kernels.ffn_inputs) == LAYERS - 1
    assert len(kernels.residuals) == 2 * (LAYERS - 1)
    for layer, (snapshot, fp8, after) in enumerate(expected):
        assert torch.equal(kernels.ffn_inputs[layer], fp8), f"layer {layer}: FP8 Gate+Up input"
        for part, got, want in zip(("attention", "FFN"), kernels.residuals[2 * layer:], after):
            assert torch.equal(got, want), f"layer {layer}: residual after the {part}"
    assert len(kernels.snapshots) == len(SELECTED)
    for layer, snapshot in zip(sorted(SELECTED), kernels.snapshots):
        assert torch.equal(snapshot, expected[layer][0]), f"layer {layer}: FP16 snapshot"
        amax = expected[layer][0].view(SE, DE).abs().float().amax(dim=0)
        assert torch.equal(torch.as_tensor(act_gu[layer]).to(device), amax)
