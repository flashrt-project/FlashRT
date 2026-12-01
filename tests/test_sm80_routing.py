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


def _iso_frontend(monkeypatch, batches, batch_size=2):
    """A stand-in frontend for the batched call's bookkeeping: two views, horizon 10, five steps; the prompts'
    token count is their word count (no tokenizer)."""
    import collections
    import threading

    from flash_rt.frontends.torch import pi05_rtx_fused as fused
    from flash_rt.models.pi05 import pipeline_rtx_iso_batch as iso_batch

    monkeypatch.setattr(iso_batch, "prompt_token_ids", lambda prompt: tuple(range(len(prompt.split()))))
    fe = object.__new__(fused.Pi05TorchFrontendRtxFused)
    fe._lifecycle_lock, fe._reload_failed = threading.RLock(), False
    fe._iso_schedule_set, fe._iso_batch_size = True, batch_size
    fe.num_views, fe.chunk_size, fe._num_steps = 2, 10, 5
    fe._iso_batches = collections.OrderedDict(batches)
    return fe


def _iso_inputs(n, prompt="p"):
    import numpy as np

    frames = [[np.zeros((224, 224, 3), np.uint8)] * 2 for _ in range(n)]
    return frames, [prompt] * n, np.zeros((n, 10, 32), np.float32), np.zeros((5, n, 10, 32), np.float32)


def test_isomorphic_batch_prefix_only_after_a_call_of_one_pass(monkeypatch):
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

    batch = Batch()
    fe = _iso_frontend(monkeypatch, {(2, 40): batch})
    with pytest.raises(RuntimeError, match="no prefix"):
        fe.isomorphic_batch_prefix()

    def call(n):
        return fe.infer_isomorphic_batch(*_iso_inputs(n), text_tokens=40)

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


# ── the batched pass: the shared loops, the one weight mapping, no stale state ──


class _Recorder:
    """A stand-in for the kernel module: records every launch, returns success."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def launch(*args, **kwargs):
            self.calls.append(name)
            return 0
        return launch


class _AnyLayer(int):
    """A weight pointer of a stand-in table: any layer index gives a pointer."""

    def __getitem__(self, i):
        return _AnyLayer(1)


def _stand_in_batch(views=1, horizon=10, steps=5, text=8, layers=27):
    torch = pytest.importorskip("torch")
    from flash_rt.models.pi05 import pipeline_rtx_iso_batch as iso_batch

    batch = object.__new__(iso_batch.Pi05IsoBatch)
    batch.B, batch.V, batch.H, batch.S, batch.T = 1, views, horizon, steps, text
    batch.P = views * iso_batch.VIS_SEQ_PER_VIEW + text
    batch.slab = batch.P + horizon
    batch.num_steps, batch.chunk_size, batch.encoder_seq_len = steps, horizon, batch.P
    batch.vision_num_layers = layers
    batch.fvk, batch.W = _Recorder(), type("W", (dict,), {"__missing__": lambda self, k: _AnyLayer(1)})()
    gemms = []
    batch._gemm_call = lambda *args: gemms.append(args)
    bf, one = torch.bfloat16, lambda dtype=torch.bfloat16: torch.zeros(1, dtype=dtype)   # noqa: E731
    pixels = views * 224 * 224 * 3
    real = {
        "frame_index": torch.zeros(pixels, dtype=torch.int32), "images": torch.zeros(pixels, dtype=bf),
        "ex": torch.zeros(batch.P, iso_batch.ENC_D, dtype=bf), "proj": torch.zeros(views * 256, iso_batch.ENC_D, dtype=bf),
        "text": torch.zeros(1, text, iso_batch.ENC_D, dtype=bf), "noise_bf16": torch.zeros(horizon, 32, dtype=bf),
        "noise": torch.zeros(horizon, 32), "pos": torch.zeros(views * 256, iso_batch.VIS_D, dtype=bf),
    }
    names = ("patches vx vxn vqkv vq vk vv vo vhid vstats exn eqkv eq eo egate ehid erope kcache vcache kmodel prefix_counts "
             "dx dxn dgate dqkv dq do dmerged dhid drope dec_counts dec_offsets state velocity step_noise trace_x trace_v")
    batch.buf = {**{k: one() for k in names.split()}, **real}
    batch.frame_table = torch.zeros(256, dtype=bf)
    batch.fe = type("Fe", (), {})()
    batch.fe._iso = {k: one(torch.float32) for k in ("modulation", "action_in_w", "action_in_b", "action_out_w",
                                                      "action_out_b", "schedule")}
    return batch, gemms


def test_the_batched_pass_runs_the_shared_loops():
    """Pi05IsoBatch supplies the pieces (its layout and its launches) and runs Pi05Pipeline's loops: no loop of its own."""
    from flash_rt.models.pi05 import pipeline_rtx_iso_batch as iso_batch
    from flash_rt.models.pi05.pipeline_rtx import DEC_L, ENC_L, Pi05Loops, Pi05Pipeline

    cls = iso_batch.Pi05IsoBatch
    assert issubclass(cls, Pi05Loops) and issubclass(Pi05Pipeline, Pi05Loops)
    for loop in ("_vision_layers", "_encoder_layers", "transformer_decoder"):
        assert loop not in vars(cls) and loop not in vars(Pi05Pipeline), loop
    for piece in ("_vision_layer", "_encoder_layer", "_decoder_begin", "_decoder_step_in", "_decoder_layer",
                  "_decoder_step_out"):
        assert piece in vars(cls), piece

    steps, layers = 5, 27
    batch, gemms = _stand_in_batch(steps=steps, layers=layers)
    batch._run(0, 1, batch.P)
    calls = batch.fvk.calls
    assert calls.count("shared_vision_attention") == layers
    assert calls.count("shared_attention") == (ENC_L - 1) + steps * DEC_L
    assert calls.count("pi05_iso_qkv_split_rope_slab") == ENC_L + steps * DEC_L
    assert calls.count("pi05_dec_fused_action_in_norm_f32") == calls.count("shared_affine_step") == steps
    assert calls[-1] == "pi05_iso_keys_model_order"
    # every GEMM at the trainer's selection: 8 times a site's rows per sample
    assert {g[8] for g in gemms} == {8 * 256, 8 * batch.P, 8 * batch.H}


def test_the_expert_reload_and_the_whole_conversion_share_one_mapping(monkeypatch):
    torch = pytest.importorskip("torch")
    from flash_rt.frontends.torch import pi05_rtx, pi05_rtx_fused

    seen = []
    monkeypatch.setattr(pi05_rtx_fused, "convert_action_expert_tensors", lambda g, ckpt: seen.append(type(ckpt)))
    pi05_rtx_fused.convert_action_expert({name: torch.zeros(1) for name in pi05_rtx.ACTION_EXPERT_NAMES},
                                         lambda key, value, layer: None)
    assert seen == [pi05_rtx._SinkDict]
    assert pi05_rtx_fused.ACTION_EXPERT_NAMES is pi05_rtx.ACTION_EXPERT_NAMES
    assert pi05_rtx_fused.Pi05TorchFrontendRtxFused.ACTION_EXPERT_NAMES is pi05_rtx.ACTION_EXPERT_NAMES

    # the mapping itself, collected and streamed: the same tensors under the same keys and layers
    shapes = {"q_proj": (2048, 1024), "k_proj": (256, 1024), "v_proj": (256, 1024), "o_proj": (1024, 2048),
              "gate_proj": (4096, 1024), "up_proj": (4096, 1024), "down_proj": (1024, 4096),
              "dense.weight": (3072, 1024), "dense.bias": (3072,)}

    def g(name):
        shape = next((v for k, v in shapes.items() if k in name), None)
        if shape is None:
            shape = (32, 1024) if "action_in" in name or "action_out" in name else (1024, 1024)
            shape = shape if name.endswith("weight") else shape[:1]
        return torch.randn(shape, generator=torch.Generator().manual_seed(hash(name) % 2**31)).to(torch.bfloat16)

    collected = {}
    pi05_rtx.convert_action_expert_tensors(g, collected)
    streamed = {}

    def sink(key, value, layer):
        streamed[(key, layer)] = value

    pi05_rtx.convert_action_expert_tensors(g, pi05_rtx._SinkDict(sink))
    for (key, layer), value in streamed.items():
        expected = collected[key] if layer is None else collected[key][layer]
        assert torch.equal(value, expected), (key, layer)
    assert {key for key, _ in streamed} == set(collected)
    assert all(key.startswith("decoder_") for key in collected)


def test_a_failed_batched_call_leaves_no_earlier_prefix(monkeypatch):
    import numpy as np
    from flash_rt.models.pi05 import pipeline_rtx_iso_batch as iso_batch

    class Batch:
        B = 2

        def run(self, images, prompts, noise, step_noise):
            n = len(images)
            return np.zeros((n, 10, 32), np.float32), np.zeros((5, n, 10, 32), np.float32), np.zeros((5, n, 10, 32), np.float32)

        def prefix(self):
            return {"from": "the last call"}

    fe = _iso_frontend(monkeypatch, {(2, 40): Batch()})

    def call(text_tokens=40):
        return fe.infer_isomorphic_batch(*_iso_inputs(2), text_tokens=text_tokens)

    call()
    assert fe.isomorphic_batch_prefix() == {"from": "the last call"}
    # a batch that cannot be built (another text width: a new batch)
    def refuse(*args, **kwargs):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(iso_batch, "Pi05IsoBatch", refuse)
    with pytest.raises(RuntimeError, match="out of memory"):
        call(text_tokens=48)
    with pytest.raises(RuntimeError, match="no prefix"):
        fe.isomorphic_batch_prefix()
    # no schedule
    call()
    fe._iso_schedule_set = False
    with pytest.raises(RuntimeError, match="no schedule"):
        call()
    with pytest.raises(RuntimeError, match="no prefix"):
        fe.isomorphic_batch_prefix()


def test_a_whole_reload_refreshes_the_copies_of_the_batch_and_the_pipelines(monkeypatch):
    """Inside the reload's guard: every live pipeline's repeated position embedding and every batch's copies."""
    torch = pytest.importorskip("torch")
    from flash_rt.frontends.torch import pi05_rtx_fused as fused

    refreshed = []

    class Pipe:
        def _build_pos_embed_expanded(self):
            refreshed.append("pipeline position embedding")

    class Batch:
        def refresh_derived(self):
            refreshed.append("batch copies")

    fe = object.__new__(fused.Pi05TorchFrontendRtxFused)
    fe._isomorphic, fe._dec_gate_up = True, None
    fe._iso_batches = {(16, 40): Batch()}
    monkeypatch.setattr(fused.Pi05TorchFrontendRtxFused, "_live_pipelines", lambda self: [Pipe()])
    monkeypatch.setattr(fused.Pi05TorchFrontendRtxFused, "_unfold_prefix", lambda self, source: None)
    monkeypatch.setattr(fused.Pi05TorchFrontendRtxFused, "_isomorphic_ends", lambda self, source: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    fe._refresh_derived_weights("ckpt")
    assert refreshed == ["pipeline position embedding", "batch copies"]

    # the batch's own copies: the position embedding over its views, the prompts' rows dropped
    batch, _ = _stand_in_batch(views=2)
    pos = torch.randn(256, 1152).to(torch.bfloat16)
    batch.fe._ckpt_bf16 = {"vision_position_embedding": pos}
    batch._text_cache = {"prompt": "stale rows"}
    batch.refresh_derived()
    assert torch.equal(batch.buf["pos"], pos.repeat(2, 1)) and batch._text_cache == {}


def test_a_refused_batched_call_builds_no_batch(monkeypatch):
    """Inputs are checked on the host before a batch is chosen or built: a refused call allocates nothing."""
    import numpy as np
    from flash_rt.models.pi05 import pipeline_rtx_iso_batch as iso_batch

    built = []
    monkeypatch.setattr(iso_batch, "Pi05IsoBatch", lambda *args: built.append(args))
    fe = _iso_frontend(monkeypatch, {})
    frames, prompts, noise, eps = _iso_inputs(2)
    bad_frame = np.zeros((224, 224, 3), np.float32)
    refused = [
        (dict(text_tokens=0), "text_tokens"),
        (dict(text_tokens=True), "text_tokens"),
        (dict(images=[], prompts=[]), "one or more observations"),
        (dict(prompts=prompts[:1]), "one prompt each"),
        (dict(images=[frames[0][:1], frames[1]]), "2 views a sample"),
        (dict(images=[[bad_frame, bad_frame], frames[1]]), "uint8 frames"),
        (dict(images=[[None, None], frames[1]]), "uint8 frames"),
        (dict(noise=np.zeros((2, 10, 7), np.float32)), "noise is"),
        (dict(step_noise=np.zeros((4, 2, 10, 32), np.float32)), "step_noise is"),
        (dict(prompts=["one two three four five six"] * 2, text_tokens=5), "the prompt takes 6 tokens"),
        # the right shapes, not FP32 numbers: refused before a batch exists, not when it is filled
        (dict(noise=np.full((2, 10, 32), "x", dtype=object)), "noise must be FP32 numbers"),
        (dict(noise=np.full((2, 10, 32), None, dtype=object)), "noise must be finite"),     # NumPy: None -> NaN
        (dict(step_noise=np.full((5, 2, 10, 32), np.inf, np.float32)), "step_noise must be finite"),
        (dict(step_noise=np.full((5, 2, 10, 32), "x")), "step_noise must be FP32 numbers"),
        (dict(step_noise=[[[[object()] * 32] * 10] * 2] * 5), "step_noise must be FP32 numbers"),
    ]
    for change, message in refused:
        args = dict(images=frames, prompts=prompts, noise=noise, step_noise=eps, text_tokens=40)
        args.update(change)
        with pytest.raises(ValueError, match=message):
            fe.infer_isomorphic_batch(args.pop("images"), args.pop("prompts"), args.pop("noise"),
                                      args.pop("step_noise"), **args)
    assert built == [] and len(fe._iso_batches) == 0


def test_the_batch_cache_keeps_a_bounded_number_of_shapes(monkeypatch):
    """At most ISO_BATCH_SHAPES (batch size, text_tokens) batches are kept; the least recently used one releases its
    memory when another shape is built."""
    import numpy as np
    from flash_rt.frontends.torch import pi05_rtx_fused as fused
    from flash_rt.models.pi05 import pipeline_rtx_iso_batch as iso_batch

    events = []

    class Batch:
        def __init__(self, fe, size, text_tokens):
            self.B, self.key = size, (size, text_tokens)
            events.append(("built", self.key))

        def run(self, images, prompts, noise, step_noise):
            # what the call hands over: FP32 already, converted before the batch was chosen
            assert noise.dtype == np.float32 and step_noise.dtype == np.float32
            n = len(images)
            return np.zeros((n, 10, 32), np.float32), np.zeros((5, n, 10, 32), np.float32), np.zeros((5, n, 10, 32), np.float32)

        def release(self):
            events.append(("released", self.key))

    monkeypatch.setattr(iso_batch, "Pi05IsoBatch", Batch)
    monkeypatch.setattr(fused.torch.cuda, "empty_cache", lambda: events.append(("empty_cache",)))
    fe = _iso_frontend(monkeypatch, {})
    assert fused.Pi05TorchFrontendRtxFused.ISO_BATCH_SHAPES == 2
    for text_tokens in (40, 48, 40, 56, 64, 40):
        frames, prompts, noise, eps = _iso_inputs(2)
        fe.infer_isomorphic_batch(frames, prompts, noise.astype(np.float64).tolist(), eps.astype(np.float16),
                                  text_tokens=text_tokens)
        assert len(fe._iso_batches) <= 2
    assert events == [("built", (2, 40)), ("built", (2, 48)),
                      ("released", (2, 48)), ("empty_cache",), ("built", (2, 56)),     # 40 was used last: 48 goes
                      ("released", (2, 40)), ("empty_cache",), ("built", (2, 64)),
                      ("released", (2, 56)), ("empty_cache",), ("built", (2, 40))]
    assert list(fe._iso_batches) == [(2, 64), (2, 40)]


def test_a_batch_keeps_a_bounded_number_of_prompts(monkeypatch):
    torch = pytest.importorskip("torch")
    from flash_rt.models.pi05 import pipeline_rtx_iso_batch as iso_batch

    monkeypatch.setattr(iso_batch, "prompt_token_ids", lambda prompt: (1, 2, 3))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: type("S", (), {"synchronize": lambda self: None})())
    batch, _ = _stand_in_batch()
    batch._text_cache = iso_batch.OrderedDict()
    batch.fe.embedding_weight = torch.zeros(8, 16)
    for k in range(iso_batch.TEXT_ROWS_KEPT + 10):
        batch._text_rows(f"prompt {k}")
    assert len(batch._text_cache) == iso_batch.TEXT_ROWS_KEPT
    assert next(iter(batch._text_cache)) == "prompt 10"
