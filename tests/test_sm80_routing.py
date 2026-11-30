"""Pi0.5 on SM80 (A100 / A800): detection, routing and the binding's surface.

CPU only: the capability is patched and no checkpoint is read. The binding
is the fused BF16 lowerings' (``pi05_rtx_fused``) named for SM80; the
kernels and the train_isomorphic arithmetic are checked on the device by
``tests/test_shared_arith.py`` and ``tests/test_pi05_decoder_fused_bf16.py``.
"""

from __future__ import annotations

import importlib

import pytest

SM80_KEY = ("pi05", "torch", "rtx_sm80")
SM80_TARGET = ("flash_rt.frontends.torch.pi05_rtx_sm80", "Pi05TorchFrontendRtxSm80")
BINDING_ENV = (
    "FVK_PI05_RTX_FORCE_INT8", "FVK_PI05_RTX_INT8_ENCODER_ONLY",
    "FVK_PI05_RTX_INT8_VISION", "FLASHRT_PI05_STRICT_VISUAL",
    "FLASHRT_PI05_PREFIX_PRECISION", "FLASHRT_PI05_DECODER_PRECISION",
    "FLASHRT_PI05_DECODER_KERNEL", "FVK_RTX_FA2", "FVK_RTX_FA2_SITES",
    "FLASHRT_PI05_SM90_GEMM_TIMING",
)


@pytest.fixture(autouse=True)
def _clean_binding_env(monkeypatch):
    for name in BINDING_ENV:
        monkeypatch.delenv(name, raising=False)


def _patch_cuda(monkeypatch, capability):
    torch = pytest.importorskip("torch")
    try:
        import torch_npu  # noqa: F401
        pytest.skip("torch_npu present: the Ascend probe routes first")
    except ImportError:
        pass
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)


def _binding():
    pytest.importorskip("torch")
    pytest.importorskip("ml_dtypes")
    return importlib.import_module(SM80_TARGET[0])


def _overridden(cls):
    return {name for name, value in vars(cls).items()
            if (callable(value) and not isinstance(value, type))
            or isinstance(value, (property, staticmethod, classmethod))}


def test_detect_arch_maps_datacenter_ampere(monkeypatch):
    from flash_rt.hardware import detect_arch

    _patch_cuda(monkeypatch, (8, 0))
    assert detect_arch() == "rtx_sm80"


def test_pipeline_map_has_the_pi05_torch_entry_only():
    from flash_rt.hardware import _PIPELINE_MAP, _SM80_ALLOWED

    assert _PIPELINE_MAP[SM80_KEY] == SM80_TARGET
    assert {key for key in _PIPELINE_MAP if key[2] == "rtx_sm80"} == {SM80_KEY}
    assert _SM80_ALLOWED == {SM80_KEY}


@pytest.mark.parametrize("config, framework", [
    ("groot", "torch"), ("pi0", "torch"), ("pi05", "jax"),
])
def test_sm80_refuses_configs_without_a_validated_pipeline(config, framework):
    from flash_rt.hardware import resolve_pipeline_class

    with pytest.raises(RuntimeError, match=r"SM80 \(A100 / A800\) supports"):
        resolve_pipeline_class(config, framework, "rtx_sm80")


def test_sm80_resolves_to_a_target_binding_of_the_fused_lowerings():
    _binding()
    from flash_rt.frontends.torch.pi05_rtx_fused import Pi05TorchFrontendRtxFused
    from flash_rt.hardware import resolve_pipeline_class
    from flash_rt.models.pi05.pipeline_rtx_fused import Pi05PipelineFused

    cls = resolve_pipeline_class(*SM80_KEY)
    assert cls.__name__ == "Pi05TorchFrontendRtxSm80"
    assert issubclass(cls, Pi05TorchFrontendRtxFused)
    assert _overridden(cls) == set()
    assert (cls.HARDWARE, cls.TARGET_NAME) == ("rtx_sm80", "SM80 (A100 / A800)")
    assert issubclass(cls._pipeline_cls, Pi05PipelineFused) and _overridden(cls._pipeline_cls) == set()


def test_the_base_is_not_a_target(tmp_path):
    _binding()
    from flash_rt.frontends.torch.pi05_rtx_fused import Pi05TorchFrontendRtxFused

    with pytest.raises(TypeError, match="a base"):
        Pi05TorchFrontendRtxFused(tmp_path)


@pytest.mark.parametrize("options, message", [
    (dict(use_fp8=True), r"Pi0\.5 on SM80 \(A100 / A800\) runs the BF16 pipeline only"),
    (dict(hardware="rtx_sm90"), r"Pi05TorchFrontendRtxSm80 is the 'rtx_sm80' binding"),
    (dict(decoder_kernel="skinny"), r"not available on SM80 \(A100 / A800\)"),
    (dict(prefix_precision="nvfp4"), r"not available on SM80 \(A100 / A800\)"),
])
def test_sm80_refuses_other_tiers_by_name(options, message):
    check = _binding().check_sm80_options
    with pytest.raises(ValueError, match=message):
        check(environ={}, **options)


def test_sm80_takes_the_arithmetic_option():
    check = _binding().check_sm80_options
    check(environ={}, arithmetic="deploy")
    check(environ={}, arithmetic="train_isomorphic")
    with pytest.raises(ValueError, match="arithmetic must be one of"):
        check(environ={}, arithmetic="fast")
