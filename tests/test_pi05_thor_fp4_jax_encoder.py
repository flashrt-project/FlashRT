"""The JAX Pi0.5 Thor NVFP4 frontend hands the encoder everything it reads.

``encoder_forward_with_fp4_subset`` takes its buffers from a scratch dict each
frontend builds. The encoder runs here on that dict with stand-in kernels, for
both Gate+Up paths. No GPU, native extension, JAX or checkpoint is needed.
"""
import importlib
import itertools
import sys
import types
from collections import defaultdict

import pytest

pytest.importorskip("torch")

LAYERS = 3  # the last layer has no FFN
addresses = itertools.count(1 << 20, 1 << 12)


class Buffer:
    """Stands for ``CudaBuffer`` and the two NVFP4 buffer classes."""

    def __init__(self, *shape):
        self.ptr = types.SimpleNamespace(value=next(addresses))
        self.packed = self.sfa = types.SimpleNamespace(data_ptr=lambda: self.ptr.value)
        self.packed_ptr = self.sfa_ptr = self.ptr.value

    @classmethod
    def device_empty(cls, *shape):
        return cls()


class Kernels:
    def __init__(self):
        self.called = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: self.called.append(name) or 0


@pytest.fixture
def frontend(monkeypatch):
    before, stubbed = set(sys.modules), False
    for name in ("flash_rt.flash_rt_kernels", "flash_rt.flash_rt_fp4", "jax", "jax.numpy"):
        try:
            importlib.import_module(name)
        except ImportError:
            stub = types.ModuleType(name)
            stub.has_nvfp4 = lambda: True
            monkeypatch.setitem(sys.modules, name, stub)
            stubbed = True
    try:
        module = importlib.import_module("flash_rt.frontends.jax.pi05_thor_fp4")
    except (ImportError, OSError) as error:
        pytest.skip(f"the frontend does not import here: {error}")
    monkeypatch.setattr("flash_rt.core.cuda_buffer.CudaBuffer", Buffer)
    monkeypatch.setattr(module, "FP4ActScratchCB", Buffer)
    monkeypatch.setattr(module, "FP4BufferCB", Buffer)
    yield module.Pi05JaxFrontendThorFP4
    if stubbed:
        for name in set(sys.modules) - before:
            if name.startswith("flash_rt."):
                del sys.modules[name]


@pytest.mark.parametrize("split", [True, False], ids=["split-gate-up", "merged-gate-up"])
@pytest.mark.parametrize("awq", [True, False], ids=["awq", "plain"])
def test_the_encoder_runs_on_the_frontend_scratch(frontend, split, awq):
    from flash_rt.hardware.thor.shared_primitives_fp4 import encoder_forward_with_fp4_subset

    layers = range(LAYERS - 1)
    fe = object.__new__(frontend)
    vars(fe).update(Se_max=16, De=64, He=32, _fp4_layers=set(layers), _fp4_variant_gu=9, _fp4_variant_dn=6,
                    use_p1_split_gu=split, use_awq=awq,
                    _awq_inv_s_gu=defaultdict(Buffer), _awq_inv_s_dn=defaultdict(Buffer))
    fe._build_fp4_scratch()

    quantized = {"packed": Buffer().packed, "sfb": Buffer().sfa, "N": 64, "K": 64}
    names = ("gate_up", "down") + (("gate", "up") if split else ())
    kernels = Kernels()
    encoder_forward_with_fp4_subset(
        kernels, kernels, kernels, defaultdict(int),
        defaultdict(lambda: [0] * LAYERS, act_scales=0, alpha_host=[1.0] * LAYERS * 4, rope=0, Kc=0, Vc=0),
        {"Se": 16, "D": 64, "H": 32, "NH": 8, "HD": 8, "L": LAYERS, "total_keys": 16},
        fp4_layers=set(layers), fp4_weights={layer: dict.fromkeys(names, quantized) for layer in layers},
        fp4_scratch=fe._fp4_scratch, use_p1_split_gu=split)

    assert kernels.called.count("cutlass_fp4_gemm_fp4out") == (2 * len(layers) if split else 0)
    # The combiner load_model() picks for this tier in the PyTorch frontend.
    assert kernels.called.count("geglu_two_mul_fp4_to_fp4_lut_native") == (len(layers) if split and awq else 0)
