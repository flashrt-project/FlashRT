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
    "FLASHRT_PI05_SM90_GEMM_TIMING", "FLASHRT_ISO_GEMM_MATCH",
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
    # train_isomorphic's GEMMs: the algorithms FlashRT-Train's cuda_sm80 target pins (its reference width)
    assert cls._pipeline_cls.ISOMORPHIC_GEMM_SAMPLES == 8
    assert Pi05PipelineFused.ISOMORPHIC_GEMM_SAMPLES is None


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


def test_rope_table_rounds_each_value_once():
    """train_isomorphic's rotary table: float64 to BF16 in one rounding, not through float32."""
    _binding()
    import numpy as np
    from flash_rt.models.pi05.pipeline_rtx_fused import _bf16_bits_rounded_once

    def exact(x):   # sign, exponent and 7 fraction bits of the float64, the dropped 45 bits rounded to nearest even
        b = np.asarray(x, np.float64).view(np.uint64)
        keep, rest, half = (b >> np.uint64(45)), b & np.uint64((1 << 45) - 1), np.uint64(1 << 44)
        up = (rest > half) | ((rest == half) & ((keep & np.uint64(1)) == 1))
        v = keep + up.astype(np.uint64)                  # sign | 11-bit exponent | 7 bits, carries included
        sign, e, m = v >> np.uint64(18), (v >> np.uint64(7)) & np.uint64(0x7ff), v & np.uint64(0x7f)
        e8 = np.where(e == 0, 0, e.astype(np.int64) - 1023 + 127).astype(np.uint64)
        return ((sign << np.uint64(15)) | (e8 << np.uint64(7)) | np.where(e == 0, 0, m).astype(np.uint64)).astype(np.uint16)

    rng = np.random.default_rng(0)
    x = np.concatenate([rng.standard_normal(200_000), np.sin(np.arange(1, 50_000) * 0.37), [0.0, -0.0, 1.0, -1.0]])
    assert np.array_equal(_bf16_bits_rounded_once(x), exact(x))
    # within float32 rounding of a BF16 tie: through float32 it would round to the tie, then to even (0x3e4a)
    assert _bf16_bits_rounded_once(np.array([0.1967773384577077]))[0] == 0x3E49


class _Runner:
    def __init__(self):
        self.calls = []

    def bf16_nn_selected(self, *args):
        self.calls.append(args)

    def other(self):
        return "runner's"


def test_selected_gemm_asks_at_the_sample_rows_and_splits_by_columns():
    _binding()
    from flash_rt.models.pi05.pipeline_rtx_fused import _SelectedGemm

    runner = _Runner()
    gemm = _SelectedGemm(runner, 8)
    gemm.bf16_nn(1000, 2000, 3000, 50, 1024, 4096, stream=7)
    gemm.bf16_nn_unsplit(1000, 2000, 3000, 50, 1024, 4096, stream=7)
    gemm.bf16_nn_parts(1000, 2000, 3000, 50, (2048, 256, 256), 1024, stream=7)
    assert runner.calls == [
        (1000, 2000, 3000, 50, 1024, 4096, 1024, 1024, 400, 7),
        (1000, 2000, 3000, 50, 1024, 4096, 1024, 1024, 400, 7),
        (1000, 2000, 3000, 50, 2048, 1024, 2560, 2560, 400, 7),
        (1000, 2000 + 2 * 2048, 3000 + 2 * 2048, 50, 256, 1024, 2560, 2560, 400, 7),
        (1000, 2000 + 2 * 2304, 3000 + 2 * 2304, 50, 256, 1024, 2560, 2560, 400, 7),
    ]
    assert gemm.other() == "runner's"


class _MatchingRunner(_Runner):
    def bf16_nn_matched(self, *args):
        self.calls.append(("matched",) + args)


def test_the_selected_algorithm_is_the_default_and_the_match_an_opt_in(monkeypatch):
    """train_isomorphic runs the trainer's selected algorithm unless FLASHRT_ISO_GEMM_MATCH=1 asks for the match."""
    _binding()
    from flash_rt.models.pi05.pipeline_rtx_fused import _SelectedGemm, selected_gemm_call

    runner = _MatchingRunner()
    assert selected_gemm_call(runner, environ={}) == runner.bf16_nn_selected
    assert selected_gemm_call(runner, environ={"FLASHRT_ISO_GEMM_MATCH": "0"}) == runner.bf16_nn_selected
    assert selected_gemm_call(runner, environ={"FLASHRT_ISO_GEMM_MATCH": "1"}) == runner.bf16_nn_matched
    plain = _Runner()                                                    # a build without the match
    assert selected_gemm_call(plain, environ={"FLASHRT_ISO_GEMM_MATCH": "1"}) == plain.bf16_nn_selected
    for value in ("yes", "true", "2"):
        with pytest.raises(ValueError, match="FLASHRT_ISO_GEMM_MATCH"):
            selected_gemm_call(runner, environ={"FLASHRT_ISO_GEMM_MATCH": value})
    _SelectedGemm(runner, 8).bf16_nn(1, 2, 3, 50, 1024, 4096)          # the process environment: cleared, the default
    monkeypatch.setenv("FLASHRT_ISO_GEMM_MATCH", "1")
    _SelectedGemm(runner, 8).bf16_nn(1, 2, 3, 50, 1024, 4096)
    assert [call[0] == "matched" for call in runner.calls] == [False, True]


def test_selected_gemm_takes_the_trainers_prefix_rows():
    _binding()
    from flash_rt.models.pi05.pipeline_rtx_fused import _SelectedGemm

    runner = _Runner()
    gemm = _SelectedGemm(runner, 8, {526: 552})     # the prompt's 526 prefix rows; the trainer's 512 + 40 slots
    gemm.bf16_nn(1, 2, 3, 526, 2048, 16384)
    gemm.bf16_nn(1, 2, 3, 512, 1152, 4304)
    assert [call[8] for call in runner.calls] == [8 * 552, 8 * 512]


def test_isomorphic_prefix_rows_is_the_modes(tmp_path):
    from flash_rt.frontends.torch.pi05_rtx_sm80 import Pi05TorchFrontendRtxSm80

    with pytest.raises(ValueError, match="isomorphic_prefix_rows"):
        Pi05TorchFrontendRtxSm80(tmp_path, arithmetic="deploy", isomorphic_prefix_rows=552)


def test_isomorphic_frame_table_is_the_trainers_pixel_map():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    _binding()
    from flash_rt.frontends.torch.pi05_rtx_fused import frame_value_table

    pixels = np.arange(256, dtype=np.float32)
    deploy = torch.from_numpy(pixels / 127.5 - 1.0).to(torch.bfloat16)
    assert torch.equal(frame_value_table().view(torch.int16), deploy.view(torch.int16))
    # FlashRT-Train's frt_images_to_model: FP32 (pixel * (1 / 255)) * 2 - 1, each operation rounded
    trainer = torch.from_numpy((pixels * np.float32(1 / 255)) * np.float32(2) - np.float32(1)).to(torch.bfloat16)
    iso = frame_value_table("train_isomorphic")
    assert torch.equal(iso.view(torch.int16), trainer.view(torch.int16))
    assert not torch.equal(iso.view(torch.int16), deploy.view(torch.int16))


def test_action_expert_reload_takes_exactly_the_expert():
    import threading

    import torch
    from flash_rt.frontends.torch import pi05_rtx_fused as fused
    from flash_rt.models.pi05.pipeline_rtx import DEC_L

    names = fused.ACTION_EXPERT_NAMES
    assert len(names) == len(set(names)) == 11 * DEC_L + 2 + 8
    assert set(fused._ISO_PARAMS) <= {name.rsplit(".", 1)[0] for name in names}

    fe = object.__new__(fused.Pi05TorchFrontendRtxFused)
    fe._lifecycle_lock, fe._reload_failed = threading.RLock(), False
    fe._int8_weights = fe._force_int8_decoder = False
    full = {name: torch.zeros(1) for name in names}
    with pytest.raises(ValueError, match="missing"):
        fe.reload_action_expert({k: v for k, v in full.items() if not k.startswith("time_mlp_in")})
    vision = "paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.bias"
    with pytest.raises(ValueError, match="reload_weights takes those"):
        fe.reload_action_expert({**full, vision: torch.zeros(1)})
    with pytest.raises(ValueError, match="floating-point"):
        fe.reload_action_expert({**full, "time_mlp_in.bias": torch.zeros(1, dtype=torch.int32)})
    assert not fe._reload_failed            # refused before anything was touched


def test_isomorphic_batch_prefix_only_after_a_call_of_one_pass():
    import threading

    import numpy as np
    from flash_rt.frontends.torch import pi05_rtx_fused as fused

    class Batch:                                 # a stand-in for Pi05IsoBatch: two observations a pass
        B = 2

        def __init__(self):
            self.passes = 0

        def run(self, images, prompts, noise, step_noise):
            self.passes += 1
            n = len(images)
            return np.zeros((n, 10, 32), np.float32), np.zeros((5, n, 10, 32), np.float32), np.zeros((5, n, 10, 32), np.float32)

        def prefix(self):
            return {"passes": self.passes}

    fe = object.__new__(fused.Pi05TorchFrontendRtxFused)
    fe._lifecycle_lock, fe._reload_failed = threading.RLock(), False
    fe._iso_schedule_set, fe._iso_batch_size = True, 2
    batch = Batch()
    fe._iso_batches = {(2, 40): batch}
    with pytest.raises(RuntimeError, match="no prefix"):
        fe.isomorphic_batch_prefix()

    def call(n):
        return fe.infer_isomorphic_batch([None] * n, ["p"] * n, np.zeros((n, 10, 32), np.float32),
                                         np.zeros((5, n, 10, 32), np.float32), text_tokens=40)

    actions, x, v = call(2)
    assert actions.shape == (2, 10, 32) and fe.isomorphic_batch_prefix() == {"passes": 1}
    actions, x, v = call(5)                      # three passes: no pass holds the call's prefix
    assert actions.shape == (5, 10, 32) and x.shape == (5, 5, 10, 32) and batch.passes == 4
    with pytest.raises(RuntimeError, match="no prefix"):
        fe.isomorphic_batch_prefix()
    call(1)
    assert fe.isomorphic_batch_prefix() == {"passes": 5}
    for name in ("infer_isomorphic_batch", "isomorphic_batch_prefix", "set_isomorphic_batch_size"):
        assert hasattr(getattr(fused.Pi05TorchFrontendRtxFused, name), "__wrapped__"), name


def test_isomorphic_mode_points_batched_callers_to_its_batch():
    import threading

    from flash_rt.frontends.torch import pi05_rtx_fused as fused

    fe = object.__new__(fused.Pi05TorchFrontendRtxFused)
    fe._lifecycle_lock, fe._reload_failed = threading.RLock(), False
    fe._isomorphic = True
    with pytest.raises(NotImplementedError, match="infer_isomorphic_batch"):
        fe.set_batched_mode(batch_size=4)


# ── load_model ───────────────────────────────────────────────────────


def _fake_sm80_binding(monkeypatch):
    """Stand in for the binding module so load_model runs without a build."""
    import sys
    import types

    from flash_rt import _extensions

    seen = {}

    class Recorder:
        def __init__(self, checkpoint, num_views=2, use_fp8=False, hardware=None,
                     num_steps=10, state_prompt_mode="exact"):
            seen.update(checkpoint=checkpoint, num_views=num_views, use_fp8=use_fp8,
                        hardware=hardware, num_steps=num_steps,
                        state_prompt_mode=state_prompt_mode)

    module = types.ModuleType(SM80_TARGET[0])
    setattr(module, SM80_TARGET[1], Recorder)
    monkeypatch.setitem(sys.modules, SM80_TARGET[0], module)
    monkeypatch.setattr(_extensions, "require", lambda *a, **k: None)
    return seen, Recorder


@pytest.mark.parametrize("options", [{}, {"use_fp8": False}])
def test_load_model_builds_the_sm80_binding_on_bf16(monkeypatch, caplog, options):
    """The documented call: load_model's default use_fp8=True is turned off, not passed to the BF16 binding."""
    import logging

    pytest.importorskip("torch")
    from flash_rt.api import load_model

    seen, recorder = _fake_sm80_binding(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="flash_rt.api"):
        model = load_model("ckpt", config="pi05", framework="torch", hardware="rtx_sm80",
                           num_views=2, num_steps=5, **options)
    assert isinstance(model.pipeline, recorder)
    assert seen == {"checkpoint": "ckpt", "num_views": 2, "use_fp8": False,
                    "hardware": "rtx_sm80", "num_steps": 5, "state_prompt_mode": "exact"}
    warned = any("SM80 (A100 / A800) runs the BF16 pipeline only; turning use_fp8" in r.getMessage()
                 for r in caplog.records)
    assert warned == ("use_fp8" not in options)


def test_load_model_detects_sm80_and_builds_the_binding(monkeypatch):
    """hardware="auto" on a cc 8.0 device: the binding, BF16."""
    pytest.importorskip("torch")
    from flash_rt.api import load_model

    _patch_cuda(monkeypatch, (8, 0))
    seen, recorder = _fake_sm80_binding(monkeypatch)
    model = load_model("ckpt", config="pi05", framework="torch")
    assert isinstance(model.pipeline, recorder)
    assert seen["use_fp8"] is False and seen["hardware"] == "rtx_sm80"


@pytest.mark.parametrize("options", [
    {"use_fp4": True},
    {"use_fp16": True, "use_fp8": False},
    {"use_fa4": True},
])
def test_load_model_refuses_requested_tiers_on_sm80(options):
    pytest.importorskip("torch")
    from flash_rt.api import load_model

    with pytest.raises(ValueError, match=r"SM80 \(A100 / A800\) supports BF16 only"):
        load_model("unused", config="pi05", hardware="rtx_sm80", **options)


@pytest.mark.parametrize("options", [{"config": "groot"}, {"config": "pi05", "framework": "jax"}])
def test_load_model_refuses_other_configs_on_sm80(monkeypatch, caplog, options):
    """The resolver's refusal comes first: no tier message, no warning."""
    import logging

    pytest.importorskip("torch")
    from flash_rt.api import load_model

    _fake_sm80_binding(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="flash_rt.api"):
        with pytest.raises(RuntimeError, match=r"SM80 \(A100 / A800\) supports"):
            load_model("unused", hardware="rtx_sm80", **options)
    assert not any("use_fp8" in r.getMessage() for r in caplog.records)
