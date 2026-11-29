"""SM90 (H100) routing: detection, the dispatch table, the BF16 binding.

What this file protects:

  * ``detect_arch()`` maps compute capability 9.0 to ``"rtx_sm90"`` and
    leaves every other branch where it was;
  * the one SM90 registration: Pi0.5 torch on the binding class that fixes
    the RTX frontend to its BF16 pipeline;
  * the allowlist: Hopper passes every "SM >= 89" FP8 probe, so a config
    without an SM90-validated pipeline must be refused at resolution;
  * the binding refuses FP8, NVFP4, the skinny decoder family, the Orin
    INT8 switches and the external flash-attn switches before a checkpoint
    is opened, hands everything else to the shared frontend unchanged, and
    ``load_model`` raises on FP4 / FP16 / FA4 while turning ``use_fp8`` off;
  * the build: ``GPU_ARCH=90`` enables the vendored FA2 attention module and
    gives it a gencode in both FA2 build modes; the fused action-expert
    kernels are off by default;
  * the target's lowerings: device frame staging through the table of the
    host arithmetic, library-default GEMM algorithms unless the timing is
    asked for, and the action-expert passes, taken only when the build has
    them.

No GPU, checkpoint or kernel build is needed.
"""

from __future__ import annotations

import inspect
import logging
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SM90_KEY = ("pi05", "torch", "rtx_sm90")
SM90_TARGET = ("flash_rt.frontends.torch.pi05_rtx_sm90", "Pi05TorchFrontendRtxSm90")
# Every environment variable the binding reads; cleared so that the host's
# own settings cannot decide a test.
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


# ── detection ────────────────────────────────────────────────────────


@pytest.mark.parametrize("capability, arch", [
    ((9, 0), "rtx_sm90"),
    ((8, 7), "rtx_sm87"),
    ((8, 9), "rtx_sm89"),
    ((11, 0), "thor"),
    ((12, 0), "rtx_sm120"),
    ((12, 1), "rtx_sm120"),
])
def test_detect_arch_maps_hopper_and_keeps_the_rest(monkeypatch, capability, arch):
    from flash_rt.hardware import detect_arch

    _patch_cuda(monkeypatch, capability)
    assert detect_arch() == arch


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (10, 0)])
def test_detect_arch_still_refuses_unlisted_capabilities(monkeypatch, capability):
    """9.0 must not have opened the door for its neighbours."""
    from flash_rt.hardware import detect_arch

    _patch_cuda(monkeypatch, capability)
    major, minor = capability
    with pytest.raises(RuntimeError, match=rf"unsupported GPU SM {major}\.{minor}\."):
        detect_arch()


def test_sm90_is_a_documented_arch_string():
    from flash_rt.hardware import detect_arch

    assert "rtx_sm90" in (detect_arch.__doc__ or "")


# ── dispatch table ───────────────────────────────────────────────────


def test_pipeline_map_has_exactly_the_pi05_torch_entry():
    from flash_rt.hardware import _PIPELINE_MAP, _SM90_ALLOWED

    assert _PIPELINE_MAP[SM90_KEY] == SM90_TARGET
    assert {key for key in _PIPELINE_MAP if key[2] == "rtx_sm90"} == {SM90_KEY}
    assert _SM90_ALLOWED == {SM90_KEY}


def test_other_rtx_targets_keep_the_shared_frontend():
    from flash_rt.hardware import _PIPELINE_MAP

    shared = ("flash_rt.frontends.torch.pi05_rtx", "Pi05TorchFrontendRtx")
    for arch in ("rtx_sm87", "rtx_sm89", "rtx_sm120"):
        assert _PIPELINE_MAP[("pi05", "torch", arch)] == shared


@pytest.mark.parametrize("config, framework", [
    ("groot", "torch"), ("pi0", "torch"), ("groot_n17", "torch"),
    ("qwen3_vl", "torch"), ("pi05", "jax"),
])
def test_sm90_refuses_configs_without_a_validated_pipeline(config, framework):
    from flash_rt.hardware import resolve_pipeline_class

    with pytest.raises(RuntimeError, match=r"SM90 \(H100\) supports"):
        resolve_pipeline_class(config, framework, "rtx_sm90")


def test_sm90_refusal_names_what_is_supported():
    from flash_rt.hardware import resolve_pipeline_class

    with pytest.raises(RuntimeError) as excinfo:
        resolve_pipeline_class("groot", "torch", "rtx_sm90")
    assert "['pi05']" in str(excinfo.value)
    assert "config='groot' is not supported yet" in str(excinfo.value)


# ── the binding class ────────────────────────────────────────────────


def _binding():
    """The binding module, or a clean skip where the RTX Pi0.5 pipeline's
    Python dependencies are not installed. Anything else that keeps the
    module from importing is a failure, not a skip."""
    pytest.importorskip("torch")
    pytest.importorskip("ml_dtypes")
    import importlib
    return importlib.import_module(SM90_TARGET[0])


def test_sm90_resolves_to_a_binding_of_the_shared_frontend():
    _binding()
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
    from flash_rt.hardware import resolve_pipeline_class

    cls = resolve_pipeline_class(*SM90_KEY)
    assert cls.__name__ == "Pi05TorchFrontendRtxSm90"
    assert issubclass(cls, Pi05TorchFrontendRtx)
    # A binding, not a second model: construction is all it overrides.
    overridden = {name for name, value in vars(cls).items()
                  if (callable(value) and not isinstance(value, type))
                  or isinstance(value, (property, staticmethod, classmethod))}
    assert overridden == {"__init__", "_fill_img_buf", "_merged_gate_up",
                          "_build_pipeline_weights", "reload_weights"}


def test_binding_hands_every_option_to_the_shared_frontend(monkeypatch, tmp_path):
    """BF16 and the hardware tag are fixed; the rest passes through as given."""
    Pi05TorchFrontendRtxSm90 = _binding().Pi05TorchFrontendRtxSm90
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    seen = {}

    def record(self, checkpoint_dir, **kwargs):
        seen.update(kwargs, checkpoint_dir=checkpoint_dir)

    monkeypatch.setattr(Pi05TorchFrontendRtx, "__init__", record)
    given = dict(num_views=3, chunk_size=50, max_prompt_len=64, num_steps=5,
                 vision_pool_factor=2, vision_num_layers=20, cache_frames=2,
                 fp8_layout="nk", state_prompt_mode="fixed", use_cuda_graph=False,
                 denoise_trace=True, prefix_features=True, decoder_kernel="cublaslt",
                 prefix_precision="fp8", sde=True, decoder_precision="fp8")
    Pi05TorchFrontendRtxSm90(tmp_path, **given)
    names = set(inspect.signature(Pi05TorchFrontendRtxSm90).parameters)
    assert set(seen) == names
    assert seen == dict(given, checkpoint_dir=tmp_path, use_fp8=False, hardware="rtx_sm90")


def test_frame_table_is_the_host_staging_arithmetic():
    """The device staging maps bytes through this table; every entry must be
    what the shared frontend computes for that pixel on the host."""
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    table = _binding().frame_value_table()
    assert table.dtype == torch.bfloat16 and tuple(table.shape) == (256,)
    for value in range(256):
        pixel = np.full((1, 1, 3), value, dtype=np.uint8)
        host = torch.from_numpy(pixel.astype(np.float32) / 127.5 - 1.0).to(torch.bfloat16)
        assert table[value].view(torch.int16) == host.view(torch.int16)[0, 0, 0]
    assert table[0] == -1.0 and table[255] == 1.0


def test_binding_signature_tracks_the_shared_frontend():
    """load_model forwards options by signature; a parameter the shared
    frontend gains must not silently disappear on SM90."""
    Pi05TorchFrontendRtxSm90 = _binding().Pi05TorchFrontendRtxSm90
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    base = inspect.signature(Pi05TorchFrontendRtx).parameters
    bound = inspect.signature(Pi05TorchFrontendRtxSm90).parameters
    assert list(bound) == list(base)
    for name, parameter in base.items():
        if name == "use_fp8":
            assert parameter.default is True and bound[name].default is False
        else:
            assert bound[name].default == parameter.default, name


def test_default_options_pass_the_check():
    check_sm90_options = _binding().check_sm90_options

    check_sm90_options(environ={})
    check_sm90_options(hardware="rtx_sm90", decoder_kernel="cublaslt", environ={})
    check_sm90_options(environ={
        "FVK_PI05_RTX_FORCE_INT8": "0",
        "FLASHRT_PI05_PREFIX_PRECISION": "fp8",
        "FLASHRT_PI05_DECODER_KERNEL": "cublaslt",
        "FVK_PI05_RTX_FORCE_BF16": "1",
        "FVK_RTX_FA2": "1",
        "FVK_RTX_FA2_SITES": "decoder, siglip,encoder",
    })
    # An explicit argument wins over the environment, as in the shared frontend.
    check_sm90_options(prefix_precision="fp8", decoder_kernel="cublaslt", environ={
        "FLASHRT_PI05_PREFIX_PRECISION": "nvfp4",
        "FLASHRT_PI05_DECODER_KERNEL": "skinny",
    })


@pytest.mark.parametrize("options, message", [
    ({"use_fp8": True}, "BF16 pipeline only"),
    ({"prefix_precision": "nvfp4"}, "prefix_precision='nvfp4' is not available on SM90"),
    ({"decoder_precision": "nvfp4"}, "decoder_precision='nvfp4' is not available on SM90"),
    ({"decoder_kernel": "skinny"}, "decoder_kernel='skinny' is not available on SM90"),
    ({"hardware": "rtx_sm89"}, "is the 'rtx_sm90' binding"),
])
def test_unsupported_options_are_refused(options, message):
    check_sm90_options = _binding().check_sm90_options

    with pytest.raises(ValueError, match=re.escape(message)):
        check_sm90_options(environ={}, **options)


@pytest.mark.parametrize("name, value", [
    ("FVK_PI05_RTX_FORCE_INT8", "1"),
    ("FVK_PI05_RTX_INT8_ENCODER_ONLY", "1"),
    ("FVK_PI05_RTX_INT8_VISION", "1"),
    ("FLASHRT_PI05_STRICT_VISUAL", "1"),
    ("FLASHRT_PI05_PREFIX_PRECISION", "nvfp4"),
    ("FLASHRT_PI05_DECODER_PRECISION", "nvfp4"),
    ("FLASHRT_PI05_DECODER_KERNEL", "skinny"),
    ("FVK_RTX_FA2", "0"),
    ("FVK_RTX_FA2_SITES", "siglip,encoder"),
])
def test_unsupported_environment_switches_are_refused(name, value):
    check_sm90_options = _binding().check_sm90_options

    with pytest.raises(ValueError, match=r"not (available|validated) on SM90") as excinfo:
        check_sm90_options(environ={name: value})
    assert f"{name}={value!r}" in str(excinfo.value)


@pytest.mark.parametrize("options, message", [
    ({"use_fp8": True}, "BF16 pipeline only"),
    ({"decoder_precision": "nvfp4"}, "not available on SM90"),
])
def test_constructor_refuses_before_the_checkpoint_is_opened(tmp_path, options, message):
    """A directory that does not exist: reaching the loader would raise
    something else, so the refusal has to come first."""
    Pi05TorchFrontendRtxSm90 = _binding().Pi05TorchFrontendRtxSm90

    with pytest.raises(ValueError, match=message):
        Pi05TorchFrontendRtxSm90(tmp_path / "no-such-checkpoint", **options)


def test_constructor_reads_the_environment(tmp_path, monkeypatch):
    Pi05TorchFrontendRtxSm90 = _binding().Pi05TorchFrontendRtxSm90

    monkeypatch.setenv("FVK_PI05_RTX_FORCE_INT8", "1")
    with pytest.raises(ValueError, match="FVK_PI05_RTX_FORCE_INT8='1'"):
        Pi05TorchFrontendRtxSm90(tmp_path / "no-such-checkpoint")


# ── the SM90 lowering of the action expert ───────────────────────────


def _kernels(drop=None):
    """A stand-in for the extension module."""
    Pi05PipelineSm90 = _binding().Pi05PipelineSm90
    return types.SimpleNamespace(**{
        name: (lambda *a, **k: 0)
        for name in Pi05PipelineSm90.DECODER_KERNELS if name != drop})


def test_passes_are_taken_only_when_the_build_has_them():
    selected = _binding().decoder_passes_selected

    assert selected(None, kernels=_kernels(), environ={}) is True
    assert selected("auto", kernels=_kernels(), environ={}) is True
    assert selected(None, kernels=_kernels(drop="pi05_dec_fused_residual_ada_norm"),
                    environ={}) is False
    assert selected(None, kernels=types.SimpleNamespace(), environ={}) is False


def test_cublaslt_keeps_the_shared_kernels():
    selected = _binding().decoder_passes_selected

    assert selected("cublaslt", kernels=_kernels(), environ={}) is False
    assert selected(None, kernels=_kernels(),
                    environ={"FLASHRT_PI05_DECODER_KERNEL": "cublaslt"}) is False
    # The argument wins over the environment, as in the shared frontend.
    assert selected("auto", kernels=_kernels(),
                    environ={"FLASHRT_PI05_DECODER_KERNEL": "cublaslt"}) is True


def test_sm90_pipeline_is_the_shared_pipeline_with_one_stage_lowered():
    module = _binding()
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline

    cls = module.Pi05PipelineSm90
    assert module.Pi05TorchFrontendRtxSm90._pipeline_cls is cls
    assert issubclass(cls, Pi05Pipeline)
    overridden = {name for name, value in vars(cls).items()
                  if (callable(value) and not isinstance(value, type))
                  or isinstance(value, (property, staticmethod, classmethod))}
    assert overridden == {"__init__", "_init_decoder_fused", "autotune_gemms",
                          "transformer_decoder", "_check"}


def test_other_rtx_targets_keep_the_shared_pipeline_class():
    _binding()
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline

    assert Pi05TorchFrontendRtx._pipeline_cls is Pi05Pipeline


def test_gemm_timing_is_off_unless_asked_for(monkeypatch):
    """Process-stable arithmetic is the default: no per-process timing."""
    module = _binding()
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline

    calls = []
    monkeypatch.setattr(Pi05Pipeline, "autotune_gemms", lambda self: calls.append("timed"))
    pipeline = object.__new__(module.Pi05PipelineSm90)
    pipeline._gemms_autotuned = False
    pipeline._dec_fused = False
    pipeline.autotune_gemms()
    assert calls == [] and pipeline._gemms_autotuned is True

    monkeypatch.setenv("FLASHRT_PI05_SM90_GEMM_TIMING", "1")
    pipeline._gemms_autotuned = False
    pipeline.autotune_gemms()
    assert calls == ["timed"]


def test_action_expert_bindings_share_the_build_gate():
    """Every kernel the lowering requires is bound under its gate, and the
    gate is off by default."""
    module = _binding()
    bindings = (ROOT / "csrc/bindings.cpp").read_text()
    start = bindings.index("#ifdef FLASHRT_PI05_DECODER_FUSED_BF16\n    //")
    block = bindings[start:bindings.index("#endif  // FLASHRT_PI05_DECODER_FUSED_BF16")]
    for name in module.Pi05PipelineSm90.DECODER_KERNELS:
        assert f'm.def("{name}"' in block
        assert bindings.count(f'm.def("{name}"') == 1
    cmake = (ROOT / "CMakeLists.txt").read_text()
    assert ('option(FLASHRT_ENABLE_PI05_FUSED_BF16 '
            '"Build the fused BF16 Pi0.5 action-expert kernels" OFF)') in cmake
    assert "FLASHRT_PI05_DECODER_FUSED_BF16=1" in cmake
    assert "csrc/kernels/pi05/pi05_decoder_fused_bf16.cu" in cmake


# ── load_model ───────────────────────────────────────────────────────


@pytest.mark.parametrize("options", [
    {"use_fp4": True},
    {"use_fp16": True, "use_fp8": False},
    {"use_fa4": True},
])
def test_load_model_refuses_requested_tiers(options):
    pytest.importorskip("torch")
    from flash_rt.api import load_model

    with pytest.raises(ValueError, match=r"SM90 \(H100\) supports BF16 only"):
        load_model("unused", config="pi05", hardware="rtx_sm90", **options)


def _fake_binding(monkeypatch):
    """Stand in for the binding module so load_model runs without a build."""
    from flash_rt import _extensions

    seen = {}

    class Recorder:
        def __init__(self, checkpoint, num_views=2, use_fp8=False, hardware=None,
                     num_steps=10, state_prompt_mode="exact"):
            seen.update(checkpoint=checkpoint, num_views=num_views, use_fp8=use_fp8,
                        hardware=hardware, num_steps=num_steps,
                        state_prompt_mode=state_prompt_mode)

    module = types.ModuleType(SM90_TARGET[0])
    setattr(module, SM90_TARGET[1], Recorder)
    monkeypatch.setitem(sys.modules, SM90_TARGET[0], module)
    monkeypatch.setattr(_extensions, "require", lambda *a, **k: None)
    return seen, Recorder


@pytest.mark.parametrize("options", [{}, {"use_fp8": False}])
def test_load_model_builds_the_binding_on_bf16(monkeypatch, caplog, options):
    pytest.importorskip("torch")
    from flash_rt.api import load_model

    seen, recorder = _fake_binding(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="flash_rt.api"):
        model = load_model("ckpt", config="pi05", hardware="rtx_sm90",
                           num_views=3, num_steps=5, **options)
    assert isinstance(model.pipeline, recorder)
    assert seen == {"checkpoint": "ckpt", "num_views": 3, "use_fp8": False,
                    "hardware": "rtx_sm90", "num_steps": 5,
                    "state_prompt_mode": "exact"}
    warned = any("turning use_fp8" in r.getMessage() for r in caplog.records)
    assert warned == ("use_fp8" not in options)


@pytest.mark.parametrize("options", [
    {"config": "groot"}, {"config": "pi05", "framework": "jax"},
    {"config": "groot", "use_fp4": True},
])
def test_load_model_refuses_other_configs_on_sm90(monkeypatch, caplog, options):
    """The resolver's refusal comes first: no tier message, no warning."""
    pytest.importorskip("torch")
    from flash_rt.api import load_model

    _fake_binding(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="flash_rt.api"):
        with pytest.raises(RuntimeError, match=r"SM90 \(H100\) supports"):
            load_model("unused", hardware="rtx_sm90", **options)
    assert not any("use_fp8" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("precision", ["bf16", "int8", "fp8"])
def test_load_model_keeps_named_tiers_unavailable(precision):
    pytest.importorskip("torch")
    from flash_rt.api import load_model

    with pytest.raises(ValueError, match="is unavailable"):
        load_model("unused", config="pi05", hardware="rtx_sm90", precision=precision)


# ── build ────────────────────────────────────────────────────────────


def _cmake_condition(text: str, status: str) -> str:
    """The ``if(...)`` condition whose branch prints ``status``."""
    head = text[:text.index(status)]
    return head[head.rindex("\nif("):]


def test_cmake_enables_fa2_for_sm90():
    cmake = (ROOT / "CMakeLists.txt").read_text()
    condition = _cmake_condition(cmake, 'message(STATUS "FA2 in-SO attention: ENABLED')
    assert 'GPU_ARCH STREQUAL "90"' in condition
    # The gates beside it are untouched: Thor still needs its own flag.
    assert '(GPU_ARCH STREQUAL "110" AND FLASHRT_ENABLE_THOR_FA2)' in condition
    assert 'GPU_ARCH STREQUAL "100"' not in condition


def test_cmake_gives_sm90_a_gencode_in_both_fa2_modes():
    cmake = (ROOT / "CMakeLists.txt").read_text()
    for status in ('"FA2 vendor arch: sm_90a AOT only (FA2_ARCH_NATIVE_ONLY=ON)"',
                   '"FA2 vendor arch: sm_90a AOT (Hopper)"'):
        head = cmake[:cmake.index(status)]
        branch = head[head.rindex("elseif("):]
        assert branch.startswith('elseif(GPU_ARCH STREQUAL "90")')
        assert "$<$<COMPILE_LANGUAGE:CUDA>:${GPU_GENCODE}>" in branch


def test_cmake_gencode_for_sm90_is_the_accelerated_variant():
    cmake = (ROOT / "CMakeLists.txt").read_text()
    condition = _cmake_condition(
        cmake, 'set(GPU_GENCODE "-gencode=arch=compute_${GPU_ARCH}a,code=sm_${GPU_ARCH}a")')
    assert 'GPU_ARCH STREQUAL "90"' in condition
