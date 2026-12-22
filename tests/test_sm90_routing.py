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
    them;
  * the arithmetic mode: ``deploy`` is the default and launches what it
    launched before the mode existed; ``train_isomorphic`` launches the
    prefix norms with their FP32 weight vectors, the action expert's down
    projection on the unsplit GEMM entry and SigLIP's norms with the model's
    epsilon, and raises where a piece of it is missing or an option selects
    another arithmetic.

No GPU, checkpoint or kernel build is needed.
"""

from __future__ import annotations

import collections
import inspect
import logging
import re
import sys
import threading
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


@pytest.mark.parametrize("capability", [(8, 6), (10, 0)])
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


def test_pipeline_map_has_exactly_the_validated_sm90_entries():
    from flash_rt.hardware import _PIPELINE_MAP, _SM90_ALLOWED

    openwam_key = ("openwam", "torch", "rtx_sm90")
    openwam_target = ("flash_rt.frontends.torch.openwam_sm90",
                      "OpenwamTorchFrontendRtxSm90")
    rdt2_key = ("rdt2", "torch", "rtx_sm90")
    rdt2_target = ("flash_rt.frontends.torch.rdt2_sm90",
                   "Rdt2TorchFrontendRtxSm90")
    assert _PIPELINE_MAP[SM90_KEY] == SM90_TARGET
    assert _PIPELINE_MAP[openwam_key] == openwam_target
    assert _PIPELINE_MAP[rdt2_key] == rdt2_target
    assert {key for key in _PIPELINE_MAP if key[2] == "rtx_sm90"} == {
        SM90_KEY, openwam_key, rdt2_key}
    assert _SM90_ALLOWED == {SM90_KEY, openwam_key, rdt2_key}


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
    assert "['openwam', 'pi05', 'rdt2']" in str(excinfo.value)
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


def _overridden(cls):
    return {name for name, value in vars(cls).items()
            if (callable(value) and not isinstance(value, type))
            or isinstance(value, (property, staticmethod, classmethod))}


def test_sm90_resolves_to_a_binding_of_the_shared_frontend():
    _binding()
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
    from flash_rt.hardware import resolve_pipeline_class

    from flash_rt.frontends.torch.pi05_rtx_fused import Pi05TorchFrontendRtxFused

    cls = resolve_pipeline_class(*SM90_KEY)
    assert cls.__name__ == "Pi05TorchFrontendRtxSm90"
    assert issubclass(cls, Pi05TorchFrontendRtxFused) and issubclass(cls, Pi05TorchFrontendRtx)
    # The target binding names the target; the fused lowerings are its base's.
    assert _overridden(cls) == set()
    assert (cls.HARDWARE, cls.TARGET_NAME) == ("rtx_sm90", "SM90 (H100)")
    # A binding, not a second model: construction is all the base overrides.
    overridden = _overridden(Pi05TorchFrontendRtxFused)
    assert overridden == {"__init__", "_fill_img_buf", "_merged_gate_up",
                          "_build_pipeline_weights", "_refresh_derived_weights",
                          # the arithmetic mode
                          "_unfold_prefix", "_isomorphic_ends", "_pipeline_precision_kwargs",
                          "set_batched_mode", "set_rl_mode", "infer", "raw_actions",
                          # the mode's sampler
                          "set_sampler_schedule", "_sampler_timesteps", "_fill_sde", "_fill_noise",
                          # the prompt's uploads finished before a replay
                          "set_prompt",
                          # the action expert's weights alone
                          "reload_action_expert",
                          # several observations a replay, in a training engine's prefix layout
                          "infer_isomorphic_batch", "set_isomorphic_batch_size", "_frame_value_table_device",
                          "isomorphic_batch_prefix"}


def test_sm90_pipeline_lowers_the_shared_decoder_loop():
    """The denoising loop is the shared pipeline's: the SM90 pipeline lowers
    its pieces (a step's input and output, a decoder layer) and runs no loop
    of its own."""
    _binding()
    import importlib
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline
    from flash_rt.models.pi05.pipeline_rtx_fused import Pi05PipelineFused
    Pi05PipelineSm90 = importlib.import_module("flash_rt.models.pi05.pipeline_rtx_sm90").Pi05PipelineSm90

    assert issubclass(Pi05PipelineSm90, Pi05PipelineFused) and issubclass(Pi05PipelineFused, Pi05Pipeline)
    for cls in (Pi05PipelineSm90, Pi05PipelineFused):
        assert "transformer_decoder" not in vars(cls)
    decoder = {name for name in vars(Pi05PipelineFused) if name.startswith("_decoder")}
    assert decoder == {"_decoder_begin", "_decoder_step_in", "_decoder_layer", "_decoder_step_out"}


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
                 prefix_precision="fp8", sde=True, decoder_precision="fp8",
                 weights={"name": None}, decoder_wide_rows=True)
    Pi05TorchFrontendRtxSm90(tmp_path, **given)
    # (the arithmetic mode and its trainer's prefix rows are the binding's own options)
    names = set(inspect.signature(Pi05TorchFrontendRtxSm90).parameters) - {"arithmetic", "isomorphic_prefix_rows"}
    # The BF16 binding accepts decoder_kernel and forwards it as kernel_mode.
    assert "decoder_kernel" in names and "kernel_mode" not in names
    assert "kernel_mode" in seen and "decoder_kernel" not in seen
    seen["decoder_kernel"] = seen.pop("kernel_mode")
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
    # The binding's options of its own come last: the arithmetic (deploy by default), the trainer's prefix rows.
    # SmoothQuant is an Orin-only INT8 option.
    orin_only = {"smoothquant_stats_path", "smoothquant_alpha", "smoothquant_preprocessing_id"}
    # Compare the shared decoder_kernel parameter directly. Only the parent exposes both names.
    assert "decoder_kernel" in base and "kernel_mode" in base
    assert base["kernel_mode"].default is base["decoder_kernel"].default is None
    assert "decoder_kernel" in bound and "kernel_mode" not in bound
    shared = [name for name in base if name not in orin_only and name != "kernel_mode"]
    assert list(bound) == shared + ["arithmetic", "isomorphic_prefix_rows"]
    assert bound["arithmetic"].default == "deploy" and bound["isomorphic_prefix_rows"].default is None
    for name in shared:
        parameter = base[name]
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


def test_sm90_pipeline_is_the_shared_pipeline_with_its_layers_lowered():
    module = _binding()
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline

    from flash_rt.models.pi05.pipeline_rtx_fused import Pi05PipelineFused

    cls = module.Pi05PipelineSm90
    assert module.Pi05TorchFrontendRtxSm90._pipeline_cls is cls
    assert issubclass(cls, Pi05PipelineFused) and issubclass(Pi05PipelineFused, Pi05Pipeline)
    assert _overridden(cls) == set()     # the SM90 pipeline is the fused lowerings as they are
    overridden = _overridden(Pi05PipelineFused)
    assert overridden == {"__init__", "_init_decoder_fused", "autotune_gemms",
                          "_vision_layer", "_encoder_layer", "_decoder_step_in",
                          "_decoder_layer", "_decoder_step_out", "_ran", "_check",
                          "_check_isomorphic",
                          # train_isomorphic's state and modulation, its rotary table
                          "_decoder_begin", "_iso_modulation", "_iso_ada_norm", "_build_rope_table"}


def test_other_rtx_targets_keep_the_shared_pipeline_class():
    _binding()
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline

    assert Pi05TorchFrontendRtx._pipeline_cls is Pi05Pipeline


def _guards_at(text: str, needle: str) -> tuple:
    """The preprocessor conditions enclosing the first line that holds ``needle``."""
    stack = []
    for line in text.splitlines():
        if needle in line:
            return tuple(stack)
        stripped = line.strip()
        if stripped.startswith(("#if ", "#ifdef ", "#ifndef ")):
            stack.append(stripped)
        elif stripped.startswith("#endif"):
            stack.pop()
    raise AssertionError(f"missing {needle}")


def test_fused_vision_kernels_are_bound_in_every_build():
    """The vision lowering uses shared kernels; they must not sit behind a
    model or architecture gate that an sm_90 build does not set."""
    module = _binding()
    bindings = (ROOT / "csrc/bindings.cpp").read_text()
    for name in module.Pi05PipelineSm90.VISION_KERNELS:
        assert _guards_at(bindings, f'm.def("{name}"') == ()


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
    cls = module.Pi05PipelineSm90
    for name in cls.DECODER_KERNELS + cls.PREFIX_PASSES + cls.VISION_PASSES + cls.ISOMORPHIC_PASSES:
        assert f'm.def("{name}"' in block
        assert bindings.count(f'm.def("{name}"') == 1
    # The unsplit GEMM entry is the runner's, in every build.
    assert _guards_at(bindings, '.def("bf16_nn_unsplit"') == _guards_at(bindings, '.def("bf16_nn"')
    cmake = (ROOT / "CMakeLists.txt").read_text()
    assert 'option(FLASHRT_ENABLE_PI05_FUSED_BF16 "Build the fused BF16 Pi0.5 passes" OFF)' in cmake
    assert "FLASHRT_PI05_DECODER_FUSED_BF16=1" in cmake
    assert "csrc/kernels/pi05/pi05_decoder_fused_bf16.cu" in cmake


def test_cluster_attention_has_its_own_build_gate():
    """The one-launch attention uses thread-block clusters: bound under a
    gate that is off by default and refused for any other architecture."""
    module = _binding()
    cls = module.Pi05PipelineSm90
    bindings = (ROOT / "csrc/bindings.cpp").read_text()
    start = bindings.index("#ifdef FLASHRT_PI05_SM90\n    //")
    block = bindings[start:bindings.index("#endif  // FLASHRT_PI05_SM90")]
    for name in cls.ATTENTION_KERNELS:
        assert f'm.def("{name}"' in block
        assert bindings.count(f'm.def("{name}"') == 1
    cmake = (ROOT / "CMakeLists.txt").read_text()
    assert ('option(FLASHRT_ENABLE_PI05_SM90 '
            '"Build the SM90 Pi0.5 action-row attention" OFF)') in cmake
    gate = cmake[cmake.index("if(FLASHRT_ENABLE_PI05_SM90)"):]
    gate = gate[:gate.index("\nelse()")]
    assert 'if(NOT GPU_ARCH STREQUAL "90")\n    message(FATAL_ERROR' in gate
    assert "csrc/kernels/pi05/pi05_decoder_attn_cluster_bf16.cu" in gate
    assert "FLASHRT_PI05_SM90=1" in cmake


def _bare_pipeline(module, kernels, attn_ptrs=None):
    pipeline = object.__new__(module.Pi05PipelineSm90)
    pipeline.fvk = kernels
    pipeline._attn_ptrs = {"dec_O": 0x1000} if attn_ptrs is None else attn_ptrs
    pipeline.weights = {"dec_gate_up": [1]}
    pipeline.use_fp8 = pipeline.use_fp8_decoder = pipeline.use_int8_decoder = False
    pipeline.chunk_size, pipeline.encoder_seq_len = 50, 781
    return pipeline


def test_attention_stays_on_the_backend_without_the_sm90_kernels():
    module = _binding()
    pipeline = _bare_pipeline(module, _kernels())
    assert pipeline._init_decoder_fused() is True
    assert pipeline._dec_attn_scratch is None


def test_attention_stays_on_the_backend_past_the_kernel_s_key_count():
    module = _binding()
    kernels = _kernels()
    asked = []
    for name in module.Pi05PipelineSm90.ATTENTION_KERNELS:
        setattr(kernels, name, lambda *a, **k: 0)
    kernels.pi05_dec_attn_cluster_scratch_floats = lambda rows, heads, kv: asked.append((rows, heads, kv)) or 0
    pipeline = _bare_pipeline(module, kernels)
    assert pipeline._init_decoder_fused() is True
    assert asked == [(50, 8, 831)]
    assert pipeline._dec_attn_scratch is None


def test_attention_stays_on_the_backend_without_its_output_buffer():
    """The kernel writes the backend's decoder output buffer; a backend
    without one keeps its own attention."""
    module = _binding()
    kernels = _kernels()
    for name in module.Pi05PipelineSm90.ATTENTION_KERNELS:
        setattr(kernels, name, lambda *a, **k: 1 << 20)
    pipeline = _bare_pipeline(module, kernels, attn_ptrs={})
    assert pipeline._init_decoder_fused() is True
    assert pipeline._dec_attn_scratch is None


@pytest.mark.parametrize("method, flag, arguments", [
    ("_encoder_layer", "_prefix_fused", (3, 788, False, 0)),
    ("_vision_layer", "_vision_fused", (3, 768, False, 0)),
])
def test_unlowered_layers_are_the_shared_pipeline_s(monkeypatch, method, flag, arguments):
    module = _binding()
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline

    calls = []
    monkeypatch.setattr(Pi05Pipeline, method, lambda self, *a, **k: calls.append(a))
    pipeline = object.__new__(module.Pi05PipelineSm90)
    setattr(pipeline, flag, False)
    getattr(pipeline, method)(*arguments)
    assert calls == [arguments]


class _Launches:
    """Stands in for the kernel module, the GEMM runner and the attention
    backend: records what a layer launches, in order, with its arguments."""

    def __init__(self, refused=(), failing=()):
        self.calls = []
        self.refused = set(refused)       # chunked passes that launch nothing
        self.failing = set(failing)       # kernels that report a CUDA error

    def __getattr__(self, name):
        def launch(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if name in self.refused:
                return -1
            return 700 if name in self.failing else 0
        return launch

    @property
    def names(self):
        return [name for name, _, _ in self.calls]

    def arguments(self, name, index=0):
        return [args for called, args, _ in self.calls if called == name][index]


class _Named(dict):
    """Buffers, weights and pointers by name: each lookup is a distinct,
    recognizable value."""

    def __init__(self, make):
        super().__init__()
        self._make = make

    def __missing__(self, key):
        self[key] = self._make(key)
        return self[key]


def _buffer(name):
    return types.SimpleNamespace(ptr=types.SimpleNamespace(value=f"buf:{name}"))


def _layer_pipeline(module, launches):
    pipeline = object.__new__(module.Pi05PipelineSm90)
    pipeline.fvk = pipeline.gemm = launches
    pipeline.attn = types.SimpleNamespace(
        run=launches.run,
        dec_devpos=types.SimpleNamespace(data_ptr=lambda: "ptr:devpos"),
        dec_seqused=types.SimpleNamespace(data_ptr=lambda: "ptr:seqused"),
        enc_seqused=types.SimpleNamespace(data_ptr=lambda: "ptr:enc_seqused"),
        _enc_O=types.SimpleNamespace(data_ptr=lambda: "ptr:enc_O"),
        _vis_O72=types.SimpleNamespace(data_ptr=lambda: "ptr:vis_O"))
    pipeline._fixed_shape = False
    pipeline.bufs = _Named(_buffer)
    pipeline.weights = _Named(lambda name: [f"w:{name}:{i}" for i in range(32)])
    pipeline._attn_ptrs = _Named(lambda name: f"attn:{name}")
    pipeline._rms_ones_enc = _buffer("ones_enc")
    pipeline._rms_ones_dec = _buffer("ones_dec")
    pipeline._enc_kv_layer_ptrs = lambda i, offset_tokens=0: (f"K:{i}:{offset_tokens}", f"V:{i}:{offset_tokens}")
    pipeline.prefix_export = False
    pipeline._prefix_fused = pipeline._vision_fused = pipeline._vision_split = True
    return pipeline


_PREFIX_BODY = ["bf16_nn", "pi05_fused_qkv_split_rope", "run", "bf16_nn",
                "pi05_fused_residual_rms_norm", "bf16_nn", "bf16_nn", "pi05_fused_geglu", "bf16_nn"]


def test_prefix_layer_launches():
    """Layer 0 opens with its own norm; every other layer's attention norm is
    the kernel that closed the layer before it; the last layer stops at its
    K/V."""
    module = _binding()
    from flash_rt.models.pi05.pipeline_rtx import ENC_D, ENC_H, ENC_HD, ENC_L, ENC_NH

    def run(i, **state):
        launches = _Launches()
        pipeline = _layer_pipeline(module, launches)
        for name, value in state.items():
            setattr(pipeline, name, value)
        pipeline._encoder_layer(i, 781, False, 7)
        return launches

    assert run(0).names == ["rms_norm"] + _PREFIX_BODY + ["pi05_fused_residual_rms_norm"]
    assert run(ENC_L - 1).names == ["bf16_nn", "pi05_fused_qkv_split_rope"]
    # With the hidden state exported the last layer runs to its residual.
    assert run(ENC_L - 1, prefix_export=True).names == _PREFIX_BODY + ["residual_add"]

    launches = run(5)
    assert launches.names == _PREFIX_BODY + ["pi05_fused_residual_rms_norm"]
    x, x_norm, ones = "buf:encoder_x", "buf:encoder_x_norm", "buf:ones_enc"
    gate, hidden, qkv = "buf:encoder_gate_merged", "buf:encoder_hidden", "buf:encoder_QKV"
    # x_norm holds the addend and receives the norm; the residual stream is x.
    for index in (0, 1):
        assert launches.arguments("pi05_fused_residual_rms_norm", index) == (
            x_norm, x, ones, x_norm, 781, ENC_D, 1e-6, 7)
    assert launches.arguments("pi05_fused_geglu") == (gate, hidden, hidden, 781 * ENC_H, 7)
    assert launches.arguments("pi05_fused_qkv_split_rope") == (
        qkv, "buf:encoder_rope_weights", "attn:enc_Q", "K:5:0", "V:5:0", 781, ENC_NH, ENC_HD, 7)
    # qkv, o, gate, up, down: sources, weights and destinations.
    assert [args[:3] for name, args, _ in launches.calls if name == "bf16_nn"] == [
        (x_norm, "w:encoder_attn_qkv_w:5", qkv),
        (0, "w:encoder_attn_o_w:5", x_norm),            # the stub's attention output
        (x_norm, "w:encoder_ffn_gate_w:5", gate),
        (x_norm, "w:encoder_ffn_up_w:5", hidden),
        (hidden, "w:encoder_ffn_down_w:5", x_norm),
    ]


def test_chunked_passes_fall_back_to_the_shared_kernels_when_refused():
    module = _binding()
    launches = _Launches(refused={"pi05_fused_qkv_split_rope", "pi05_fused_geglu"})
    _layer_pipeline(module, launches)._encoder_layer(5, 781, False, 0)
    names = launches.names
    assert names[1:3] == ["pi05_fused_qkv_split_rope", "qkv_split_rope"]
    assert names[names.index("pi05_fused_geglu") + 1] == "gate_geglu"
    assert names.count("gate_geglu") == 1

    launches = _Launches(refused={"pi05_fused_bias_qkv_split"})
    _layer_pipeline(module, launches)._vision_layer(3, 768, False, 0)
    assert launches.names[1:4] == ["pi05_fused_bias_qkv_split", "add_bias_bf16", "qkv_split"]


@pytest.mark.parametrize("kernel, what", [
    ("pi05_fused_residual_rms_norm", "prefix FFN norm"),
    ("pi05_fused_geglu", "prefix GeGLU"),              # launched and failed: no second GeGLU in place
    ("pi05_fused_qkv_split_rope", "prefix QKV split"),
])
def test_a_failed_launch_is_an_error_not_a_fallback(kernel, what):
    module = _binding()
    launches = _Launches(failing={kernel})
    with pytest.raises(RuntimeError, match=what):
        _layer_pipeline(module, launches)._encoder_layer(5, 781, False, 0)
    assert launches.names[-1] == kernel


def test_vision_layer_launches():
    module = _binding()

    def run(is_last, **state):
        launches = _Launches()
        pipeline = _layer_pipeline(module, launches)
        for name, value in state.items():
            setattr(pipeline, name, value)
        pipeline._vision_layer(3, 768, False, 0, is_last=is_last)
        return launches.names

    body = ["run", "bf16_nn", "bias_residual_layer_norm_bf16", "bf16_nn", "bias_gelu_bf16_strict", "bf16_nn"]
    assert run(False) == ["bf16_nn", "pi05_fused_bias_qkv_split"] + body + ["bias_residual_layer_norm_bf16"]
    assert run(True) == ["bf16_nn", "pi05_fused_bias_qkv_split"] + body + ["bias_residual"]
    # Without the fused-pass build the shared bias and split are launched.
    assert run(False, _vision_split=False)[:3] == ["bf16_nn", "add_bias_bf16", "qkv_split"]


def test_unlowered_vision_layer_keeps_its_last_layer_flag(monkeypatch):
    module = _binding()
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline

    seen = []
    monkeypatch.setattr(Pi05Pipeline, "_vision_layer", lambda self, *a, **k: seen.append((a, k)))
    pipeline = object.__new__(module.Pi05PipelineSm90)
    pipeline._vision_fused = False
    pipeline._vision_layer(26, 768, False, 0, is_last=True)
    assert seen == [((26, 768, False, 0), {"is_last": True})]


def _decoder_pipeline(module, launches, *, scratch=True, fixed_shape=True):
    pipeline = _layer_pipeline(module, launches)
    pipeline._dec_fused = True
    pipeline._dec_attn_scratch = _buffer("attn_scratch") if scratch else None
    pipeline._fixed_shape = fixed_shape
    pipeline.encoder_seq_len, pipeline.chunk_size, pipeline.num_steps = 781, 50, 1
    pipeline.sde = pipeline.denoise_trace = False
    pipeline._copy_rtc_prefix = lambda *a: None
    pipeline._style_slice_ptr = lambda *a: "style:" + ":".join(str(x) for x in a)
    return pipeline


_EXPERT_TAIL = ["bf16_nn", "pi05_dec_fused_residual_ada_norm", "bf16_nn", "gate_geglu_merged",
                "bf16_nn", "pi05_dec_fused_residual_ada_norm"]


def test_action_attention_reads_the_projection_in_one_launch():
    module = _binding()
    from flash_rt.models.pi05.pipeline_rtx import DEC_HD, DEC_L, DEC_NH

    launches = _Launches()
    _decoder_pipeline(module, launches).transformer_decoder(stream=7)
    names = launches.names
    layer = ["bf16_nn", "pi05_dec_attn_cluster_qkv"] + _EXPERT_TAIL
    assert names == ["pi05_dec_fused_action_in_norm"] + layer * DEC_L + ["pi05_dec_fused_action_out_residual"]
    # projection, RoPE table, the layer's K/V cache from its first row, the
    # backend's output buffer; the valid prefix by device pointer in a
    # fixed-shape graph, with the captured prefix length as the bound.
    assert launches.arguments("pi05_dec_attn_cluster_qkv", 3) == (
        "buf:decoder_QKV", "buf:decoder_rope_weights", "K:3:0", "V:3:0", "attn:dec_O",
        50, DEC_NH, DEC_HD, 831, "ptr:devpos", 781, 1.0 / 16.0, "buf:attn_scratch", 7)
    # The output projection reads what the attention wrote.
    o_projection = [args for name, args, _ in launches.calls if name == "bf16_nn"][1]
    assert o_projection[:3] == ("attn:dec_O", "w:decoder_attn_o_w:0", "buf:x_normed_buf")

    launches = _Launches()
    _decoder_pipeline(module, launches, fixed_shape=False).transformer_decoder(stream=7)
    assert launches.arguments("pi05_dec_attn_cluster_qkv")[9:11] == (0, 781)


def test_action_attention_on_the_backend_without_the_kernel():
    module = _binding()
    launches = _Launches()
    _decoder_pipeline(module, launches, scratch=False).transformer_decoder(stream=7)
    assert launches.names[1:4] == ["bf16_nn", "qkv_split_rope_devpos", "run"]
    name, args, kwargs = launches.calls[3]
    assert args == ("decoder", 0) and kwargs == {"q_seq": 50, "kv_seq": 831, "stream": 7}
    # the split appends K and V after the valid prefix, given by device pointer
    assert launches.arguments("qkv_split_rope_devpos")[2:6] == ("attn:dec_Q", "K:0:0", "V:0:0", "ptr:devpos")

    launches = _Launches()
    _decoder_pipeline(module, launches, scratch=False, fixed_shape=False).transformer_decoder(stream=7)
    assert launches.names[1:4] == ["bf16_nn", "qkv_split_rope", "run"]
    # Not a fixed-shape graph: K and V go after the prefix's rows.
    assert launches.arguments("qkv_split_rope")[2:5] == ("attn:dec_Q", "K:0:781", "V:0:781")


# ── the arithmetic mode ──────────────────────────────────────────────


def test_arithmetic_modes_and_their_refusals():
    module = _binding()
    check_sm90_options = module.check_sm90_options

    assert module.ARITHMETIC_MODES == ("deploy", "train_isomorphic")
    check_sm90_options(arithmetic="deploy", environ={})
    check_sm90_options(arithmetic="train_isomorphic", environ={})
    check_sm90_options(arithmetic="train_isomorphic", decoder_kernel="auto",
                       environ={"FLASHRT_PI05_DECODER_KERNEL": "cublaslt"})
    with pytest.raises(ValueError, match="arithmetic must be one of"):
        check_sm90_options(arithmetic="exact", environ={})
    # The shared kernels and a per-process GEMM choice are other arithmetics.
    with pytest.raises(ValueError, match="decoder_kernel='cublaslt'"):
        check_sm90_options(arithmetic="train_isomorphic", decoder_kernel="cublaslt", environ={})
    with pytest.raises(ValueError, match="decoder_kernel='cublaslt'"):
        check_sm90_options(arithmetic="train_isomorphic",
                           environ={"FLASHRT_PI05_DECODER_KERNEL": "cublaslt"})
    with pytest.raises(ValueError, match="FLASHRT_PI05_SM90_GEMM_TIMING=1"):
        check_sm90_options(arithmetic="train_isomorphic",
                           environ={"FLASHRT_PI05_SM90_GEMM_TIMING": "1"})
    # Deploy takes both, as before.
    check_sm90_options(decoder_kernel="cublaslt", environ={"FLASHRT_PI05_SM90_GEMM_TIMING": "1"})


def test_constructor_refuses_an_unknown_arithmetic_before_the_checkpoint(tmp_path):
    Pi05TorchFrontendRtxSm90 = _binding().Pi05TorchFrontendRtxSm90

    with pytest.raises(ValueError, match="arithmetic must be one of"):
        Pi05TorchFrontendRtxSm90(tmp_path / "no-such-checkpoint", arithmetic="isomorphic")


def test_train_isomorphic_needs_the_fused_build(monkeypatch, tmp_path):
    """No fused passes in the build: the mode raises, it does not run the
    shared kernels' arithmetic under its name."""
    module = _binding()
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    opened = []
    monkeypatch.setattr(Pi05TorchFrontendRtx, "__init__", lambda self, *a, **k: opened.append(a))
    import flash_rt.frontends.torch.pi05_rtx_fused as fused
    monkeypatch.setattr(fused, "decoder_passes_selected", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="FLASHRT_ENABLE_PI05_FUSED_BF16=ON"):
        module.Pi05TorchFrontendRtxSm90(tmp_path, arithmetic="train_isomorphic")
    assert opened == []
    # Deploy on the same build is the shared kernels, as before.
    module.Pi05TorchFrontendRtxSm90(tmp_path)
    assert len(opened) == 1


def _isomorphic_pipeline(module, kernels=None, gemm=None, weights=None, fused=(True, True, True),
                         sde=False, denoise_trace=False):
    from flash_rt.models.pi05.pipeline_rtx import ENC_L

    cls = module.Pi05PipelineSm90
    pipeline = object.__new__(cls)
    passes = types.SimpleNamespace(**{name: (lambda *a, **k: 0)
                                      for name in cls.ISOMORPHIC_PASSES + cls.ISOMORPHIC_SHARED})
    pipeline.fvk = passes if kernels is None else kernels
    pipeline.gemm = types.SimpleNamespace(bf16_nn_unsplit=lambda *a, **k: None) if gemm is None else gemm
    pipeline.weights = _isomorphic_weights() if weights is None else weights
    pipeline._dec_fused, pipeline._vision_fused, pipeline._prefix_fused = fused
    pipeline.sde, pipeline.denoise_trace = sde, denoise_trace
    return pipeline


def _isomorphic_weights(**changed):
    from flash_rt.models.pi05.pipeline_rtx import ENC_L

    module = _binding()
    weights = {key: list(range(ENC_L)) for key in ("enc_norm_attn_f32", "enc_norm_ffn_f32")}
    weights["iso"] = {key: 0x1000 * (i + 1) for i, key in enumerate(module.Pi05PipelineSm90.ISOMORPHIC_ENDS)}
    weights.update(changed)
    return weights


def test_train_isomorphic_names_what_is_missing():
    module = _binding()
    from flash_rt.models.pi05.pipeline_rtx import ENC_L

    _isomorphic_pipeline(module)._check_isomorphic()

    def refused(**state):
        with pytest.raises(RuntimeError, match="arithmetic='train_isomorphic' is not available") as excinfo:
            _isomorphic_pipeline(module, **state)._check_isomorphic()
        return str(excinfo.value)

    cls = module.Pi05PipelineSm90
    one_pass = types.SimpleNamespace(**{name: (lambda *a, **k: 0)
                                        for name in cls.ISOMORPHIC_PASSES[1:] + cls.ISOMORPHIC_SHARED})
    assert cls.ISOMORPHIC_PASSES[0] in refused(kernels=one_pass)
    no_shared = types.SimpleNamespace(**{name: (lambda *a, **k: 0) for name in cls.ISOMORPHIC_PASSES})
    assert "FLASHRT_ENABLE_SHARED_ARITH=ON" in refused(kernels=no_shared)
    assert "GemmRunner.bf16_nn_unsplit" in refused(gemm=types.SimpleNamespace())
    for fused in ((False, True, True), (True, False, True), (True, True, False)):
        assert "FLASHRT_ENABLE_PI05_FUSED_BF16=ON" in refused(fused=fused)
    assert "weights['enc_norm_ffn_f32']" in refused(weights=_isomorphic_weights(enc_norm_ffn_f32=None))
    assert "weights['enc_norm_attn_f32']" in refused(weights=_isomorphic_weights(enc_norm_attn_f32=[0]))
    ends = dict(_isomorphic_weights()["iso"], state=0)
    assert "weights['iso']" in refused(weights=_isomorphic_weights(iso=ends))
    assert "weights['iso']" in refused(weights=_isomorphic_weights(iso=None))
    # the deploy sampler's stochastic step and trace read the BF16 state: the mode takes its own
    assert "isomorphic_sde / isomorphic_trace" in refused(sde=True)
    assert "isomorphic_sde / isomorphic_trace" in refused(denoise_trace=True)


def test_train_isomorphic_sampler_names_what_is_missing():
    module = _binding()
    cls = module.Pi05PipelineSm90

    def pipeline(sde=False, trace=False, kernels=None, ends=()):
        p = _isomorphic_pipeline(module, kernels=kernels)
        p.weights["iso"] = dict(p.weights["iso"], **{key: 0x9000 + i for i, key in enumerate(ends)})
        p._iso_sde, p._iso_trace = sde, trace
        return p

    sde_ends, trace_ends = cls.ISOMORPHIC_SDE_ENDS, cls.ISOMORPHIC_TRACE_ENDS
    every = types.SimpleNamespace(**{name: (lambda *a, **k: 0)
                                     for name in cls.ISOMORPHIC_PASSES + cls.ISOMORPHIC_SHARED + cls.ISOMORPHIC_SDE_KERNELS})
    pipeline(sde=True, trace=True, kernels=every, ends=sde_ends + trace_ends)._check_isomorphic()
    pipeline()._check_isomorphic()            # the deterministic sampler needs neither

    def refused(**state):
        with pytest.raises(RuntimeError, match="arithmetic='train_isomorphic' is not available") as excinfo:
            pipeline(**state)._check_isomorphic()
        return str(excinfo.value)

    assert "shared_affine_step" in refused(sde=True, ends=sde_ends)               # a build without the kernel
    assert "schedule and step_noise" in refused(sde=True, kernels=every)
    assert "trace_x and trace_v" in refused(trace=True)
    assert "trace_x and trace_v" in refused(sde=True, trace=True, kernels=every, ends=sde_ends)


def test_the_mode_s_sampler_options_need_the_mode():
    module = _binding()
    for option in ("isomorphic_sde", "isomorphic_trace"):
        with pytest.raises(ValueError, match="train_isomorphic sampler's"):
            module.Pi05PipelineSm90(None, None, None, {}, **{option: True})


def test_pipeline_refuses_an_unknown_arithmetic_before_it_builds():
    module = _binding()

    with pytest.raises(ValueError, match="arithmetic must be one of"):
        module.Pi05PipelineSm90(None, None, None, {}, arithmetic="fold")


def test_train_isomorphic_prefix_layer_launches():
    """The deploy sequence with each norm on its FP32 weight vector: the
    attention norm's for the kernel that opens a layer (or closed the one
    before it), the FFN norm's in the middle."""
    module = _binding()
    from flash_rt.models.pi05.pipeline_rtx import ENC_D, ENC_L

    def run(i, **state):
        launches = _Launches()
        pipeline = _layer_pipeline(module, launches)
        pipeline._isomorphic = True
        for name, value in state.items():
            setattr(pipeline, name, value)
        pipeline._encoder_layer(i, 781, False, 7)
        return launches

    renamed = {"pi05_fused_residual_rms_norm": "pi05_fused_residual_rms_norm_f32w", "run": "shared_attention"}
    body = [renamed.get(name, name) for name in _PREFIX_BODY]
    assert body != _PREFIX_BODY
    assert run(0).names == ["pi05_fused_rms_norm_f32w"] + body + ["pi05_fused_residual_rms_norm_f32w"]
    assert run(ENC_L - 1).names == ["bf16_nn", "pi05_fused_qkv_split_rope"]
    assert run(ENC_L - 1, prefix_export=True).names == body + ["residual_add"]

    launches = run(5)
    assert launches.names == body + ["pi05_fused_residual_rms_norm_f32w"]
    x, x_norm = "buf:encoder_x", "buf:encoder_x_norm"
    assert launches.arguments("pi05_fused_residual_rms_norm_f32w", 0) == (
        x_norm, x, "w:enc_norm_ffn_f32:5", x_norm, 781, ENC_D, 1e-6, 7)
    assert launches.arguments("pi05_fused_residual_rms_norm_f32w", 1) == (
        x_norm, x, "w:enc_norm_attn_f32:6", x_norm, 781, ENC_D, 1e-6, 7)
    assert run(0).arguments("pi05_fused_rms_norm_f32w") == (
        x, "w:enc_norm_attn_f32:0", x_norm, 781, ENC_D, 1e-6, 7)
    # the attention of stated arithmetic: every query row over the layer's 781 keys and values (the valid rows by a
    # device count in a fixed-shape graph), into the backend's output buffer, which the output projection reads
    assert launches.arguments("shared_attention") == (
        "attn:enc_Q", "K:5:0", "V:5:0", "ptr:enc_O", 0, 781, 1.0 / 16.0, 1, 1, 781 * 8, 256, 781 * 8 * 256, 781 * 256, True, 7)
    assert [args for name, args, _ in launches.calls if name == "bf16_nn"][1][0] == "ptr:enc_O"
    assert run(5, _fixed_shape=True).arguments("shared_attention")[4:6] == ("ptr:enc_seqused", 781)
    # The projections read the same weight slots; what the frontend puts
    # there is the unfolded weight.
    assert [args[1] for name, args, _ in launches.calls if name == "bf16_nn"] == [
        f"w:{key}:5" for key in ("encoder_attn_qkv_w", "encoder_attn_o_w", "encoder_ffn_gate_w",
                                 "encoder_ffn_up_w", "encoder_ffn_down_w")]


@pytest.mark.parametrize("kernel, layer, what", [
    ("pi05_fused_rms_norm_f32w", 0, "prefix attention norm"),
    ("pi05_fused_residual_rms_norm_f32w", 5, "prefix FFN norm"),
])
def test_a_failed_train_isomorphic_norm_is_an_error(kernel, layer, what):
    module = _binding()
    launches = _Launches(failing={kernel})
    pipeline = _layer_pipeline(module, launches)
    pipeline._isomorphic = True
    with pytest.raises(RuntimeError, match=what):
        pipeline._encoder_layer(layer, 781, False, 0)
    assert launches.names[-1] == kernel


def test_train_isomorphic_expert_launches():
    """The mode's action expert: an FP32 state behind the BF16 buffer, the
    action projection and the adaptive norms on FP32 parameters and one FP32
    modulation row per step and norm, the down projection unsplit, and the
    tail as an ordered FP32 projection and an FP32 Euler step."""
    module = _binding()
    np = pytest.importorskip("numpy")
    from flash_rt.models.pi05.pipeline_rtx import ACTION_DIM, DEC_D, DEC_H, DEC_L

    def run(isomorphic, steps=1):
        launches = _Launches()
        pipeline = _decoder_pipeline(module, launches)
        pipeline._isomorphic, pipeline.num_steps = isomorphic, steps
        pipeline.weights["iso"] = _isomorphic_weights()["iso"]
        pipeline.transformer_decoder(stream=7)
        return launches

    deploy = run(False)
    assert not [name for name in deploy.names if name.startswith("shared_") or name.endswith(("_f32", "_f32m", "_unsplit"))]

    launches = run(True, steps=2)
    layer = ["bf16_nn", "qkv_split_rope_devpos", "shared_attention", "bf16_nn", "pi05_dec_fused_residual_ada_norm_f32m",
             "bf16_nn", "gate_geglu_merged", "bf16_nn_unsplit", "pi05_dec_fused_residual_ada_norm_f32m"]
    step = ["pi05_dec_fused_action_in_norm_f32"] + layer * DEC_L + ["shared_linear_ordered", "shared_euler_step"]
    assert launches.names == ["gpu_copy"] + step * 2
    # RoPE with the action rows' K and V behind the valid prefix rows (compact keys), then the attention of stated
    # arithmetic over prefix + action keys: by device count in a fixed-shape graph
    assert launches.arguments("qkv_split_rope_devpos", 3)[2:6] == ("attn:dec_Q", "K:3:0", "V:3:0", "ptr:devpos")
    assert launches.arguments("shared_attention", 3) == (
        "attn:dec_Q", "K:3:0", "V:3:0", "attn:dec_O", "ptr:seqused", 831, 1.0 / 16.0, 1, 1, 50 * 8, 256,
        50 * 8 * 256, 831 * 256, True, 7)
    plain = _decoder_pipeline(module, _Launches(), fixed_shape=False)
    plain._isomorphic, plain.weights["iso"] = True, _isomorphic_weights()["iso"]
    plain.transformer_decoder(stream=7)
    assert plain.fvk.names[3:5] == ["qkv_split_rope", "shared_attention"]
    assert plain.fvk.arguments("qkv_split_rope")[2:5] == ("attn:dec_Q", "K:0:781", "V:0:781")
    assert plain.fvk.arguments("shared_attention")[4:6] == (0, 831)

    iso = _isomorphic_weights()["iso"]
    noise, x, x_normed, gate = "buf:diffusion_noise", "buf:decoder_x", "buf:x_normed_buf", "buf:gate_buf"
    row = 3 * DEC_D * 4                       # bytes of one FP32 modulation row

    def modulation(step_index, norm):
        return iso["modulation"] + (step_index * (2 * DEC_L + 1) + norm) * row

    # the FP32 state starts at the FP32 initial noise (iso["noise"]), not at its BF16 rounding
    assert launches.arguments("gpu_copy") == (iso["state"], iso["noise"], 50 * ACTION_DIM * 4, 7)
    for index in (0, 1):
        assert launches.arguments("pi05_dec_fused_action_in_norm_f32", index) == (
            noise, iso["action_in_w"], iso["action_in_b"], x, modulation(index, 0), x_normed, gate, 50, 1e-6, 7)
    # a step's norms in order: after the output projection (2 i + 1), after the down projection (2 i + 2);
    # the last one is the final norm
    norms = [args[3] for name, args, _ in launches.calls if name == "pi05_dec_fused_residual_ada_norm_f32m"]
    assert norms == [modulation(s, n) for s in (0, 1) for n in range(1, 2 * DEC_L + 1)]
    assert launches.arguments("pi05_dec_fused_residual_ada_norm_f32m") == (
        x_normed, x, gate, modulation(0, 1), x_normed, gate, 50, DEC_D, 1e-6, 7)
    downs = [args for name, args, _ in launches.calls if name == "bf16_nn_unsplit"]
    assert len(downs) == 2 * DEC_L
    assert downs[1] == ("buf:decoder_hidden", "w:decoder_ffn_down_w:1", x_normed, 50, DEC_D, DEC_H)
    # the tail: v from the final norm's BF16 rows, then x <- x + dt v with its BF16 rounding into the noise buffer
    assert launches.arguments("shared_linear_ordered", 1) == (
        x_normed, iso["action_out_w"], iso["action_out_b"], iso["velocity"], 50, DEC_D, ACTION_DIM, 32, True, 7)
    dt = float(np.float32(-1.0) / np.float32(2))
    assert launches.arguments("shared_euler_step", 1) == (
        iso["state"], iso["velocity"], dt, iso["state"], noise, 50 * ACTION_DIM, 7)
    with pytest.raises(NotImplementedError, match="RTC prefix"):
        pipeline = _decoder_pipeline(module, _Launches())
        pipeline._isomorphic = True
        pipeline.weights["iso"] = iso
        pipeline.transformer_decoder(stream=7, rtc_prefix_len=4)


def _sampler_weights():
    module = _binding()
    cls = module.Pi05PipelineSm90
    iso = dict(_isomorphic_weights()["iso"])
    iso.update({key: 0x100000 * (i + 1) for i, key in enumerate(cls.ISOMORPHIC_SDE_ENDS + cls.ISOMORPHIC_TRACE_ENDS)})
    return iso


@pytest.mark.parametrize("sde, trace", [(True, True), (True, False), (False, True)])
def test_train_isomorphic_sampler_launches(sde, trace):
    """The mode's tail with its sampler: after the velocity, the trace copies
    the step's input state and its velocity (FP32), then the stochastic step
    x <- (a x + b v) + sigma eps reads the step's [a, b, sigma] and noise rows
    from the device, or the deterministic step stays x + dt v."""
    module = _binding()
    np = pytest.importorskip("numpy")
    from flash_rt.models.pi05.pipeline_rtx import ACTION_DIM, DEC_L

    launches = _Launches()
    pipeline = _decoder_pipeline(module, launches)
    pipeline._isomorphic, pipeline.num_steps = True, 3
    pipeline._iso_sde, pipeline._iso_trace = sde, trace
    iso = pipeline.weights["iso"] = _sampler_weights()
    pipeline.transformer_decoder(stream=7)
    layer = ["bf16_nn", "qkv_split_rope_devpos", "shared_attention", "bf16_nn", "pi05_dec_fused_residual_ada_norm_f32m",
             "bf16_nn", "gate_geglu_merged", "bf16_nn_unsplit", "pi05_dec_fused_residual_ada_norm_f32m"]
    tail = ["shared_linear_ordered"] + (["gpu_copy", "gpu_copy"] if trace else []) + [
        "shared_affine_step" if sde else "shared_euler_step"]
    assert launches.names == ["gpu_copy"] + (["pi05_dec_fused_action_in_norm_f32"] + layer * DEC_L + tail) * 3
    rows = 50 * ACTION_DIM * 4                 # bytes of one FP32 state
    if trace:
        copies = [args for name, args, _ in launches.calls if name == "gpu_copy"]
        assert copies[0] == (iso["state"], iso["noise"], rows, 7)
        assert copies[5:7] == [(iso["trace_x"] + 2 * rows, iso["state"], rows, 7),
                               (iso["trace_v"] + 2 * rows, iso["velocity"], rows, 7)]
    if sde:
        coef = iso["schedule"] + 2 * 12        # step 2's [a, b, sigma]
        assert launches.arguments("shared_affine_step", 2) == (
            iso["state"], iso["velocity"], iso["step_noise"] + 2 * rows, coef, coef + 4, coef + 8,
            iso["state"], "buf:diffusion_noise", 50 * ACTION_DIM, 7)
    else:
        dt = float(np.float32(-1.0) / np.float32(3))
        assert launches.arguments("shared_euler_step", 2) == (
            iso["state"], iso["velocity"], dt, iso["state"], "buf:diffusion_noise", 50 * ACTION_DIM, 7)
    # the velocity is computed before the copies read it
    first = launches.names.index("shared_linear_ordered")
    assert launches.names[first + 1] == ("gpu_copy" if trace else "shared_affine_step" if sde else "shared_euler_step")


def test_time_embedding_is_one_rounding_of_the_float64_phase():
    np = pytest.importorskip("numpy")
    module = _binding()
    table = module.time_embedding_f32(10)
    assert table.dtype == np.float32 and table.shape == (10, 1024)
    # t = 1, then FP32 steps of -1 / 10; sin | cos of 2 pi t / period, periods 4e-3 .. 4 over 512 fractions
    t, dt = np.float32(1.0), np.float32(-1.0) / np.float32(10)
    fraction = np.arange(512, dtype=np.float64) / 511.0
    scaling = 1.0 / (4e-3 * (4.0 / 4e-3) ** fraction) * 2.0 * np.pi
    for step in range(10):
        argument = scaling * np.float64(t)
        # numpy's and the C library's sin / cos may differ in the last place of the float64: one FP32 unit at most
        expected = np.concatenate([np.sin(argument), np.cos(argument)]).astype(np.float32)
        assert np.abs(table[step].view(np.int32).astype(np.int64) - expected.view(np.int32)).max() <= 1
        assert (table[step] == expected).mean() > 0.999
        t = np.float32(t + dt)
    assert table[0, 512 + 511] == np.float32(np.cos(2.0 * np.pi / 4.0))   # t = 1, the longest period


def test_time_embedding_of_given_times():
    np = pytest.importorskip("numpy")
    module = _binding()
    default = module.time_embedding_f32(10)
    assert np.array_equal(module.time_embedding_f32(10, times=module.flow_timesteps_f32(10)).view(np.int32), default.view(np.int32))
    times = np.linspace(1.0, 0.1, 10, dtype=np.float32)        # another schedule's times: other rows where they differ
    other = module.time_embedding_f32(10, times=times)
    for step in range(10):
        same = times[step] == module.flow_timesteps_f32(10)[step]
        assert np.array_equal(other[step], default[step]) == bool(same)
    with pytest.raises(ValueError, match="10 values"):
        module.time_embedding_f32(10, times=times[:9])


@pytest.mark.parametrize("options", [{"sde": True}, {"denoise_trace": True}, {"sde": True, "denoise_trace": True}])
def test_train_isomorphic_takes_sde_and_trace_into_its_own_sampler(monkeypatch, tmp_path, options):
    """The mode's sampler is its own, on FP32 buffers: the shared frontend is
    built without the deploy sampler's BF16 ones."""
    module = _binding()
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    seen = {}
    monkeypatch.setattr(Pi05TorchFrontendRtx, "__init__", lambda self, checkpoint_dir, **k: seen.update(k))
    import flash_rt.frontends.torch.pi05_rtx_fused as fused
    monkeypatch.setattr(fused, "decoder_passes_selected", lambda *a, **k: True)
    for name in ("_merged_gate_up", "_unfold_prefix", "_isomorphic_ends"):
        monkeypatch.setattr(module.Pi05TorchFrontendRtxSm90, name, lambda self, *a: None)
    monkeypatch.setattr(module.Pi05TorchFrontendRtxSm90, "_checkpoint_path", tmp_path, raising=False)
    frontend = module.Pi05TorchFrontendRtxSm90(tmp_path, arithmetic="train_isomorphic", **options)
    assert seen["sde"] is False and seen["denoise_trace"] is False
    assert frontend._iso_sde == options.get("sde", False) and frontend._iso_trace == options.get("denoise_trace", False)
    seen.clear()
    deploy = module.Pi05TorchFrontendRtxSm90(tmp_path, **options)       # deploy: the shared frontend's, as given
    assert seen["sde"] == options.get("sde", False) and seen["denoise_trace"] == options.get("denoise_trace", False)
    assert not deploy._iso_sde and not deploy._iso_trace


def _sampler_frontend(module, sde=True, trace=True, steps=4):
    torch = pytest.importorskip("torch")
    frontend = object.__new__(module.Pi05TorchFrontendRtxSm90)
    frontend._isomorphic, frontend._iso_sde, frontend._iso_trace = True, sde, trace
    frontend._num_steps, frontend.chunk_size = steps, 5
    frontend._iso_times, frontend._iso_params, frontend._iso_schedule_set = None, None, False
    frontend._iso = {"schedule": torch.zeros(steps, 3), "step_noise": torch.zeros(steps, 5, 32)}
    frontend._lifecycle_lock, frontend._reload_failed = threading.RLock(), False
    return frontend


def test_sampler_schedule_is_checked_and_kept(monkeypatch):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    module = _binding()
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    frontend = _sampler_frontend(module)
    times = module.flow_timesteps_f32(4)
    a, b, sigma = np.full(4, 0.9, np.float32), np.full(4, -0.3, np.float32), np.array([0.2, 0.1, 0.05, 0.0], np.float32)
    frontend.set_sampler_schedule(times, a, b, sigma)                   # the current times: no tables computed
    assert frontend._iso_schedule_set and frontend._iso_times is None
    assert frontend._iso["schedule"].numpy().tolist() == np.stack([a, b, sigma], axis=1).tolist()
    for bad, message in ((dict(sigma=-sigma - 1), "non-negative"), (dict(a=a[:3]), "4 finite values"),
                         (dict(b=np.full(4, np.nan, np.float32)), "4 finite values")):
        values = {**dict(times=times, a=a, b=b, sigma=sigma), **bad}
        with pytest.raises(ValueError, match=message):
            frontend.set_sampler_schedule(**values)
    # other times compute the tables again from the parameters the last load or reload kept, whatever its source;
    # a failure keeps the old times
    other = np.linspace(1.0, 0.1, 4, dtype=np.float32)
    with pytest.raises(RuntimeError, match="from a checkpoint first"):
        frontend.set_sampler_schedule(other, a, b, sigma)
    assert frontend._iso_times is None
    computed = []
    monkeypatch.setattr(module.Pi05TorchFrontendRtxSm90, "_isomorphic_ends",
                        lambda self, source: computed.append((source, self._iso_times.tolist())))
    frontend.set_sampler_schedule(other, a, b, sigma)
    assert computed == [(None, other.tolist())]
    assert frontend._sampler_timesteps() == [float(t) for t in other]
    with pytest.raises(RuntimeError, match="sde=True"):
        _sampler_frontend(module, sde=False).set_sampler_schedule(times, a, b, sigma)


def test_sampler_noise_is_the_mode_s_own(monkeypatch):
    np = pytest.importorskip("numpy")
    module = _binding()
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    frontend = _sampler_frontend(module)
    eps = np.arange(4 * 5 * 32, dtype=np.float32).reshape(4, 5, 32) / 7.0
    with pytest.raises(RuntimeError, match="set_sampler_schedule"):
        frontend._fill_sde(eps, None, None, 0)
    frontend._iso_schedule_set = True
    with pytest.raises(ValueError, match="needs step_noise"):
        frontend._fill_sde(None, None, None, 0)
    with pytest.raises(ValueError, match="sde_sigma is the deploy sampler's"):
        frontend._fill_sde(eps, [0.1] * 4, None, 0)
    with pytest.raises(ValueError, match="noise must have shape"):
        frontend._fill_sde(eps[:3], None, None, 0)
    assert frontend._fill_sde(eps, None, None, 0) is None
    assert frontend._iso["step_noise"].numpy().tobytes() == eps.tobytes()     # FP32, as given
    deterministic = _sampler_frontend(module, sde=False)
    assert deterministic._fill_sde(None, None, None, 0) is None
    with pytest.raises(ValueError, match="sde=True"):
        deterministic._fill_sde(eps, None, None, 0)
    # deploy: the shared frontend's
    called = []
    monkeypatch.setattr(Pi05TorchFrontendRtx, "_fill_sde", lambda self, *a: called.append(a) or "deploy")
    frontend._isomorphic = False
    assert frontend._fill_sde(eps, [0.1] * 4, None, 0) == "deploy" and len(called) == 1


def test_the_mode_s_sampler_reaches_the_pipeline(monkeypatch):
    Pi05TorchFrontendRtxSm90 = _binding().Pi05TorchFrontendRtxSm90
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    monkeypatch.setattr(Pi05TorchFrontendRtx, "_pipeline_precision_kwargs", lambda self: {"use_fp8": False})
    frontend = object.__new__(Pi05TorchFrontendRtxSm90)
    frontend.arithmetic, frontend._isomorphic = "train_isomorphic", True
    frontend._iso_sde, frontend._iso_trace = True, True
    assert frontend._pipeline_precision_kwargs() == {"use_fp8": False, "arithmetic": "train_isomorphic",
                                                     "isomorphic_sde": True, "isomorphic_trace": True}


def test_raw_actions_follow_the_mode():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    Pi05TorchFrontendRtxSm90 = _binding().Pi05TorchFrontendRtxSm90
    frontend = object.__new__(Pi05TorchFrontendRtxSm90)
    frontend._lifecycle_lock, frontend._reload_failed = threading.RLock(), False
    frontend._isomorphic = False
    frontend._noise_out = torch.tensor([[1.5, -0.25]], dtype=torch.bfloat16)
    assert frontend.raw_actions().tolist() == [[1.5, -0.25]]
    frontend._isomorphic = True
    frontend._iso_actions = np.array([[0.1, 0.2]], dtype=np.float32)
    raw = frontend.raw_actions()
    assert raw.dtype == np.float32 and raw.tolist() == frontend._iso_actions.tolist()
    raw[0, 0] = 9.0                                   # a copy
    assert frontend._iso_actions[0, 0] == np.float32(0.1)


def test_train_isomorphic_siglip_attention_is_the_trainer_s_kernel():
    module = _binding()
    launches = _Launches()
    pipeline = _layer_pipeline(module, launches)
    pipeline._isomorphic = True
    pipeline.weights["iso"] = _isomorphic_weights()["iso"]
    pipeline._vision_layer(3, 768, False, 7)
    assert "run" not in launches.names and launches.names[2] == "shared_vision_attention"
    stats = pipeline.weights["iso"]["vision_stats"]
    assert launches.arguments("shared_vision_attention") == (
        "attn:vis_Q", "attn:vis_K", "attn:vis_V", "ptr:vis_O", stats, stats + 3 * 16 * 256 * 4,
        1.0 / 72 ** 0.5, 3, 256, 16, 72, 7)
    assert [args for name, args, _ in launches.calls if name == "bf16_nn"][1][0] == "ptr:vis_O"


def test_siglip_norms_take_the_mode_s_epsilon():
    module = _binding()
    from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline

    def epsilons(**state):
        launches = _Launches()
        pipeline = _layer_pipeline(module, launches)
        for name, value in state.items():
            setattr(pipeline, name, value)
        pipeline._vision_layer(3, 768, False, 0)
        return [args[-1] for name, args, _ in launches.calls if name == "bias_residual_layer_norm_bf16"]

    assert Pi05Pipeline._siglip_ln_eps == 1e-5
    assert epsilons() == [1e-5, 1e-5]
    assert epsilons(_siglip_ln_eps=1e-6) == [1e-6, 1e-6]


def test_train_isomorphic_keeps_the_library_s_gemm_algorithms(monkeypatch):
    module = _binding()
    pipeline = object.__new__(module.Pi05PipelineSm90)
    pipeline._isomorphic, pipeline._gemms_autotuned = True, False
    pipeline.autotune_gemms()
    assert pipeline._gemms_autotuned is True
    monkeypatch.setenv("FLASHRT_PI05_SM90_GEMM_TIMING", "1")
    with pytest.raises(ValueError, match="keeps the library's algorithms"):
        pipeline.autotune_gemms()


def test_train_isomorphic_refuses_the_shared_batched_and_rl_modes():
    """Batched and RL modes build shared pipelines, which compute deploy's
    arithmetic: asked for under this mode they raise (the mode's batch is
    infer_isomorphic_batch)."""
    Pi05TorchFrontendRtxSm90 = _binding().Pi05TorchFrontendRtxSm90
    frontend = object.__new__(Pi05TorchFrontendRtxSm90)
    frontend._isomorphic = True
    with pytest.raises(NotImplementedError, match="infer_isomorphic_batch"):
        frontend.set_batched_mode(enable=True, batch_size=4)
    with pytest.raises(NotImplementedError, match="RL / guidance mode"):
        frontend.set_rl_mode(cfg_enable=True)


def test_the_mode_reaches_the_pipeline_only_when_it_is_not_deploy(monkeypatch):
    Pi05TorchFrontendRtxSm90 = _binding().Pi05TorchFrontendRtxSm90
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    monkeypatch.setattr(Pi05TorchFrontendRtx, "_pipeline_precision_kwargs", lambda self: {"use_fp8": False})
    frontend = object.__new__(Pi05TorchFrontendRtxSm90)
    frontend.arithmetic, frontend._isomorphic = "deploy", False
    assert frontend._pipeline_precision_kwargs() == {"use_fp8": False}
    frontend.arithmetic, frontend._isomorphic = "train_isomorphic", True
    assert frontend._pipeline_precision_kwargs() == {"use_fp8": False, "arithmetic": "train_isomorphic"}


def test_unfolded_prefix_weights_are_the_checkpoint_s():
    """The projections become the checkpoint's own (transposed, Q/K in the
    interleaved order), in the tensors the pipelines already point at, and
    each norm's weight an FP32 vector 1 + g."""
    torch = pytest.importorskip("torch")
    module = _binding()
    from flash_rt.frontends.torch.pi05_rtx import _interleave_qk

    layers, dim, hidden, heads, head_dim = 2, 16, 24, 8, 4
    prefix = "paligemma_with_expert.paligemma.model.language_model.layers"
    generator = torch.Generator().manual_seed(5)

    def state_dict():
        state = {}
        for i in range(layers):
            shapes = {"self_attn.q_proj": (heads * head_dim, dim), "self_attn.k_proj": (head_dim, dim),
                      "self_attn.v_proj": (head_dim, dim), "mlp.gate_proj": (hidden, dim),
                      "mlp.up_proj": (hidden, dim)}
            for name, shape in shapes.items():
                state[f"{prefix}.{i}.{name}.weight"] = torch.randn(*shape, generator=generator)
            for name in ("input_layernorm", "post_attention_layernorm"):
                state[f"{prefix}.{i}.{name}.weight"] = torch.randn(dim, generator=generator) * 0.3
        return state

    frontend = object.__new__(module.Pi05TorchFrontendRtxSm90)
    frontend._enc_norm_attn_f32 = frontend._enc_norm_ffn_f32 = None
    frontend._ckpt_bf16 = {
        "encoder_attn_qkv_w": torch.zeros(layers, dim, (heads + 2) * head_dim, dtype=torch.bfloat16),
        "encoder_ffn_gate_w": torch.zeros(layers, dim, hidden, dtype=torch.bfloat16),
        "encoder_ffn_up_w": torch.zeros(layers, dim, hidden, dtype=torch.bfloat16),
    }
    held = {key: tensor.data_ptr() for key, tensor in frontend._ckpt_bf16.items()}

    def check(state):
        W = frontend._ckpt_bf16
        assert {key: tensor.data_ptr() for key, tensor in W.items()} == held
        for i in range(layers):
            get = lambda name: state[f"{prefix}.{i}.{name}.weight"]
            qkv = torch.cat([_interleave_qk(get("self_attn.q_proj"), heads),
                             _interleave_qk(get("self_attn.k_proj"), 1), get("self_attn.v_proj")], dim=0)
            assert torch.equal(W["encoder_attn_qkv_w"][i], qkv.t().to(torch.bfloat16))
            assert torch.equal(W["encoder_ffn_gate_w"][i], get("mlp.gate_proj").t().to(torch.bfloat16))
            assert torch.equal(W["encoder_ffn_up_w"][i], get("mlp.up_proj").t().to(torch.bfloat16))
            assert torch.equal(frontend._enc_norm_attn_f32[i], 1.0 + get("input_layernorm"))
            assert torch.equal(frontend._enc_norm_ffn_f32[i], 1.0 + get("post_attention_layernorm"))
        assert frontend._enc_norm_attn_f32.dtype == torch.float32
        assert tuple(frontend._enc_norm_attn_f32.shape) == (layers, dim)

    first = state_dict()
    frontend._unfold_prefix(first)
    check(first)
    vectors = (frontend._enc_norm_attn_f32.data_ptr(), frontend._enc_norm_ffn_f32.data_ptr())
    # A reload writes the same storage: the pointers the pipelines hold stay valid.
    second = {"model." + key: value for key, value in state_dict().items()}
    frontend._unfold_prefix(second)
    check({key[len("model."):]: value for key, value in second.items()})
    assert (frontend._enc_norm_attn_f32.data_ptr(), frontend._enc_norm_ffn_f32.data_ptr()) == vectors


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


def test_fused_reads_its_results_under_the_instance_lock(monkeypatch):
    """The FP32 state and the trace are read before the lock is let go (two callers on one frontend)."""
    torch = pytest.importorskip("torch")
    import threading
    _binding()
    from flash_rt.frontends.torch import pi05_rtx_fused as fused
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    lock = threading.RLock()

    class Owned:
        def __init__(self):
            self.reads = 0

        def cpu(self):
            assert lock._is_owned(), "a result read outside the instance lock"
            self.reads += 1
            return torch.zeros(2, 2)

    fe = object.__new__(fused.Pi05TorchFrontendRtxFused)
    fe._lifecycle_lock, fe._reload_failed = lock, False
    fe._isomorphic, fe._iso_trace = True, True
    state = Owned()
    fe._iso = {"state": state, "trace_x": Owned(), "trace_v": Owned()}
    fe.norm_stats = None
    monkeypatch.setattr(Pi05TorchFrontendRtx, "infer", lambda self, *a, **k: {})
    monkeypatch.setattr(fused, "unnormalize_actions", lambda a, stats: a)
    monkeypatch.setattr(fused.Pi05TorchFrontendRtxFused, "_sampler_timesteps", lambda self: [])
    fe.infer({})
    assert state.reads == 1 and not lock._is_owned()
    for name in ("infer", "set_prompt", "raw_actions", "set_sampler_schedule"):
        assert hasattr(getattr(fused.Pi05TorchFrontendRtxFused, name), "__wrapped__"), name


def test_train_isomorphic_returns_the_fp32_noise_it_started_from(monkeypatch):
    """return_noise=True: the FP32 initial noise the state started from (1.003 stays 1.003), not the BF16 staging
    buffer's rounding (1.0), read under the instance lock."""
    torch = pytest.importorskip("torch")
    import numpy as np
    _binding()
    from flash_rt.frontends.torch import pi05_rtx_fused as fused
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    lock = threading.RLock()
    noise = torch.full((5, 32), 1.003, dtype=torch.float32)
    fe = object.__new__(fused.Pi05TorchFrontendRtxFused)
    fe._lifecycle_lock, fe._reload_failed = lock, False
    fe._isomorphic, fe._iso_trace = True, False
    fe._iso = {"state": torch.zeros(5, 32), "noise": noise}
    fe.norm_stats = None

    def shared_infer(self, *args, **kwargs):  # the shared call returns its BF16 staging buffer
        return {"noise": noise.to(torch.bfloat16).float().numpy()} if kwargs.get("return_noise") else {}

    monkeypatch.setattr(Pi05TorchFrontendRtx, "infer", shared_infer)
    monkeypatch.setattr(fused, "unnormalize_actions", lambda a, stats: a)
    got = fe.infer({}, return_noise=True)["noise"]
    assert got.dtype == np.float32 and (got == np.float32(1.003)).all()
    assert "noise" not in fe.infer({})


def test_isomorphic_ends_keep_their_own_copy_of_the_parameters():
    """The FP32 parameters the two ends are computed from are the frontend's own copy: a caller's CPU FP32 tensors
    (which a conversion to CPU FP32 would keep as they are) changed after the reload do not reach them."""
    torch = pytest.importorskip("torch")
    _binding()
    from flash_rt.frontends.torch import pi05_rtx_fused as fused

    class Kernels:  # the ends' first launch fails: the parameters are kept by then
        def shared_linear_ordered(self, *args):
            return 1

        def shared_silu(self, *args):
            return 0

    fe = object.__new__(fused.Pi05TorchFrontendRtxFused)
    fe.fvk, fe._num_steps, fe._iso_times, fe._iso_params = Kernels(), 4, None, None
    fe._ckpt_bf16 = {"decoder_attn_qkv_w": torch.zeros(1)}
    source = {prefix + leaf: torch.ones(2, 2, dtype=torch.float32) for prefix in fused.Pi05TorchFrontendRtxFused._ISO_PARAMS
              for leaf in (".weight", ".bias")}
    with pytest.raises(RuntimeError, match="CUDA error"):
        fe._isomorphic_ends(source)
    key = "time_mlp_in.weight"
    source[key].mul_(3.0)                       # the caller changes its tensor after the reload
    assert torch.equal(fe._iso_params[key], torch.ones(2, 2))
    assert fe._iso_params[key].data_ptr() != source[key].data_ptr()
