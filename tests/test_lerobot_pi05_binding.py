"""LeRobot π0.5 on the native pipeline: the binding and the frontend entries it uses.

What this file protects:

  * the weight view: transformers 5 keeps SigLIP's parameters under
    ``vision_tower.``; the view gives the loader the ``vision_tower.
    vision_model.`` names, leaves every other name alone and hands back the
    source tensors themselves;
  * the refusals: every policy option the pipeline does not compute is
    refused by name before anything is built;
  * the inputs: the views come from the policy's own image preparation,
    the prompt is the ids under each row's mask; an empty camera slot is left
    out, a view missing otherwise is refused;
  * the rows: a batch runs row by row, each row with its own prompt and
    noise, cut to the action dimension; or, where the frontend offers it
    and batching is "auto", as one batched pass of every row (one row, or
    batching "rows", still runs row by row);
  * the tiers: each hardware's offer and default, hardware without a row
    refused, a tier's options not overridable;
  * the calibration: taken from a dict or an existing file, else measured on
    the sample batch (and written to the file), else on the first batch's
    rows, always before that batch's chunks; written whole or not at all;
  * attach / detach: the policy's method is replaced on the instance and
    restored, its weights leave the device and come back;
  * the runtime LeRobot loads: declared under ``lerobot.runtimes``, binds
    pi05 for inference and refuses anything else with the reason;
  * the fused tier: kernels of its own, asked for only where the policy fits
    them; its calibration is a value of these weights.

The GPU tests (CUDA and the pi05_libero PyTorch checkpoint; set
``PI05_LIBERO_PYTORCH_CHECKPOINT``) check that the frontend's new entries
compute what the existing ones compute, bit for bit: ids against text, the
host's views against uint8 frames, the device-only result against
``infer``, ids on a captured pipeline embedded on the device against the
host path, and in-memory weights convert to the model the file converts to;
and that a calibration is an artifact: written by one frontend, loaded by
another with the same scales, refused for another tier, and taken by every
per-length pipeline. For the fused tier, at two chunk sizes: the native
pipeline's bits, close to BF16, a calibration file that gives the same bits
again, and a guided chunk close to the one BF16 computes.

Run::

    python -m pytest tests/test_lerobot_pi05_binding.py -v
"""

from __future__ import annotations

import gc
import os
import types

import numpy as np
import pytest
import torch

from flash_rt.hosts.lerobot import pi05 as binding

CKPT_PI05 = os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT", "<ckpts>/pi05_libero_pytorch")
requires_gpu_ckpt = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.path.isdir(CKPT_PI05)),
    reason=f"needs CUDA and the pi05 ckpt at {CKPT_PI05}")
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

TOKENS = binding.OBS_LANGUAGE_TOKENS
MASK = binding.OBS_LANGUAGE_ATTENTION_MASK


def _config(**overrides):
    feature = types.SimpleNamespace(shape=(7,))
    base = dict(
        type="pi05", use_visual_memory=False, use_proprioceptive_memory=False, rtc_config=None,
        n_obs_steps=1, empty_cameras=0, use_relative_actions=False, image_resolution=(224, 224),
        max_action_dim=32, chunk_size=50, num_inference_steps=10,
        image_features={"observation.images.a": None, "observation.images.b": None},
        output_features={"action": feature},
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


VIEWS = "views"   # where the stand-in's batches carry their prepared images


class _Policy(torch.nn.Module):
    """A stand-in with the surface the binding reads.

    Its ``_preprocess_images`` reads what LeRobot's does: ``config``, the
    device of ``parameters()`` and the batch.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or _config()
        self.weight = torch.nn.Parameter(torch.zeros(4))
        self.model = types.SimpleNamespace(
            sample_noise=lambda shape, device: torch.full(shape, 0.5, device=device))

    def _preprocess_images(self, batch):
        device = next(self.parameters()).device
        images = [v.to(device) for v in batch[VIEWS]]
        return images, [torch.ones(images[0].shape[0], dtype=torch.bool, device=device) for _ in images]

    def predict_action_chunk(self, batch, *, noise=None, **kwargs):
        return "own method"


class _Frontend:
    """Records what the binding asks of the frontend."""

    calibrated = True
    num_views = 2

    def __init__(self, holds_calibration=True, fp8=True):
        self.prompts, self.views, self.noises = [], [], []
        self.holds_calibration = holds_calibration
        self.fp8 = fp8
        self.calls = []
        self.state = {"format": 1, "identity": {}, "scales": {"a": 1.0}, "method": "stand-in"}

    def set_num_views(self, views):
        self.calls.append(("views", views))
        self.num_views = views

    def calibrate_samples(self, samples, percentile=99.9):
        self.calls.append(("calibrate", [list(s["prompt_tokens"]) for s in samples], percentile))
        self.holds_calibration = True

    def effective_precision(self):
        return {"fp8": self.fp8}

    def calibration_state(self):
        return dict(self.state)

    def load_calibration_state(self, state):
        self.calls.append(("load", state))
        self.holds_calibration = True

    def set_prompt_tokens(self, ids, per_frame=True):
        self.calls.append(("prompt", list(ids)))
        self.prompts.append(list(ids))

    def infer_normalized(self, observation, *, noise=None, generator=None, guidance=None):
        self.views.append(observation["image_tensors"].clone())
        self.noises.append(noise.clone())
        return noise.to(torch.bfloat16) + len(self.prompts)


# ── weight names ──────────────────────────────────────────────────────

def test_view_gives_the_loader_the_nested_siglip_names():
    a, b, c = torch.zeros(1), torch.ones(1), torch.full((1,), 2.0)
    source = {
        "model.paligemma_with_expert.paligemma.model.vision_tower.embeddings.patch_embedding.weight": a,
        "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.post_layernorm.bias": b,
        "model.paligemma_with_expert.gemma_expert.model.norm.dense.weight": c,
    }
    view = binding._PipelineNames(source)
    assert sorted(view.keys()) == sorted([
        "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight",
        "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.post_layernorm.bias",
        "model.paligemma_with_expert.gemma_expert.model.norm.dense.weight",
    ])
    assert view["model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight"] is a
    assert view["model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.post_layernorm.bias"] is b
    assert view["model.paligemma_with_expert.gemma_expert.model.norm.dense.weight"] is c


# ── refusals ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("overrides, words", [
    ({"use_visual_memory": True}, "visual memory"),
    ({"use_proprioceptive_memory": True}, "proprioceptive memory"),
    ({"n_obs_steps": 2}, "observation step"),
    ({"image_resolution": (256, 256)}, "image_resolution"),
    ({"max_action_dim": 24}, "max_action_dim"),
    ({"image_features": {}}, "no camera"),
    ({"type": "pi0"}, "policy type"),
    ({"min_period": 1e-3}, "time embedding"),
    ({"max_period": 8.0}, "time embedding"),
    ({"paligemma_variant": "gemma_300m"}, "PaliGemma variant"),
    ({"action_expert_variant": "gemma_2b"}, "action expert variant"),
])
def test_options_the_pipeline_does_not_compute_are_refused(overrides, words):
    with pytest.raises(binding.Unsupported, match=words):
        binding.check_supported(_Policy(_config(**overrides)))


@pytest.mark.parametrize("prefix", ["", "model."])
def test_the_token_embeddings_are_those_lerobot_embeds_with(prefix):
    """LeRobot trains ``embed_tokens`` and leaves ``lm_head``, which the loader reads, as it was."""
    trained, stale = torch.ones(3, 2), torch.zeros(3, 2)
    head = prefix + "paligemma_with_expert.paligemma.lm_head.weight"
    embeddings = prefix + "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    expert = prefix + "paligemma_with_expert.gemma_expert.lm_head.weight"
    for source in ({head: stale, embeddings: trained, expert: stale}, {embeddings: trained, head: stale},
                   {embeddings: trained}):
        assert binding._PipelineNames(source)[head] is trained
    assert binding._PipelineNames({head: stale})[head] is stale         # openpi's checkpoints have only this one
    assert binding._PipelineNames({embeddings: trained, expert: stale})[expert] is stale


def test_a_peft_wrapped_policy_is_refused():
    policy = _Policy()
    policy.get_base_model = lambda: policy
    with pytest.raises(binding.Unsupported, match="merge"):
        binding.check_supported(policy)


def test_the_plain_policy_passes():
    for overrides in ({}, {"use_relative_actions": True}, {"rtc_config": object()},
                      {"image_features": dict.fromkeys("abcde")}):
        binding.check_supported(_Policy(_config(**overrides)))


# ── inputs and rows ───────────────────────────────────────────────────

def _views(rows):
    g = torch.Generator().manual_seed(0)
    return [torch.rand((rows, 3, 224, 224), generator=g) * 2 - 1 for _ in range(2)]


def test_inputs_are_the_policys_views_and_the_ids_under_each_mask():
    views = _views(2)
    policy = _Policy()
    batch = {
        VIEWS: views,
        TOKENS: torch.tensor([[2, 10, 11, 0, 0], [2, 12, 13, 14, 0]]),
        MASK: torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool),
    }
    stacked, ids = binding.model_inputs(policy, batch)
    assert stacked.shape == (2, 2, 224, 224, 3)
    assert torch.equal(stacked[1, 0], views[0][1].permute(1, 2, 0))
    assert ids == [[2, 10, 11], [2, 12, 13, 14]]


def test_ids_outside_the_embedding_table_are_refused_before_anything_changes():
    import threading

    from flash_rt.hosts.lerobot._pi05_frontend import HostPi05Mixin
    taken = []
    frontend = types.SimpleNamespace(
        _lifecycle_lock=threading.RLock(), _reload_failed=False, _rl_config=None, _state_prompt_mode="fixed",
        embedding_weight=torch.zeros(10, 4), _last_prompt_call=None,
        _set_prompt_tokens_on_device=lambda ids, per_frame: taken.append(ids) or True)
    HostPi05Mixin.set_prompt_tokens(frontend, [0, 9])
    assert taken == [[0, 9]] and frontend._last_prompt_call == ("tokens", (0, 9), True)
    for ids in ([-1, 3], [3, 10]):
        with pytest.raises(ValueError, match="embedding table"):
            HostPi05Mixin.set_prompt_tokens(frontend, ids)
    assert taken == [[0, 9]] and frontend._last_prompt_call == ("tokens", (0, 9), True)


def _given(policy, *views):
    """``policy`` prepares these (view, mask) pairs, as LeRobot does: the views it has, then a masked blank for each
    camera it names and does not have."""
    policy._preprocess_images = lambda batch: ([v for v, _ in views], [m for _, m in views])
    rows = views[0][0].shape[0]
    return {TOKENS: torch.ones(rows, 3, dtype=torch.long), MASK: torch.ones(rows, 3, dtype=torch.bool)}


ON, OFF = torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)


def test_a_camera_the_robot_does_not_have_is_left_out():
    names = ["observation.images.a", "observation.images.b", "observation.images.empty_camera_0"]
    policy = _Policy(_config(empty_cameras=1, image_features=dict.fromkeys(names)))
    binding.check_supported(policy)
    assert binding.camera_views(policy.config) == 2
    a, b = _views(2)
    blank = -torch.ones_like(a)
    views, _ = binding.model_inputs(policy, _given(policy, (a, ON), (b, ON), (blank, OFF)))
    assert views.shape[1] == 2 and torch.equal(views[:, 1], b.permute(0, 2, 3, 1))
    with pytest.raises(binding.Unsupported, match="some rows"):
        binding.model_inputs(policy, _given(policy, (a, ON), (b, torch.tensor([True, False])), (blank, OFF)))


def test_the_first_observations_say_how_many_cameras_there_are():
    policy, (a, b) = _Policy(), _views(2)
    one = _given(policy, (a, ON), (-torch.ones_like(b), OFF))
    frontend = _Frontend(holds_calibration=False)
    binding.predict_chunk(frontend, policy, one)
    assert [c[0] for c in frontend.calls[:2]] == ["views", "calibrate"] and frontend.num_views == 1
    binding.predict_chunk(frontend, policy, one)
    assert [c[0] for c in frontend.calls].count("views") == 1
    with pytest.raises(binding.Unsupported, match="2 camera views in the batch; the pipeline is set up for 1"):
        binding.predict_chunk(frontend, policy, _given(policy, (a, ON), (b, ON)))


def test_a_calibration_brings_its_camera_count_to_a_frontend_without_one():
    from flash_rt.hosts.lerobot._pi05_frontend import check_identity
    mine = {"weights": "w", "num_views": 3}
    check_identity({"weights": "w", "num_views": 2}, mine, any_views=True)
    for theirs, any_views in (({"weights": "w", "num_views": 2}, False), ({"weights": "x", "num_views": 2}, True),
                              ({"weights": "w"}, True), ({"weights": "w", "num_views": 3, "precision": "nvfp4"}, True)):
        with pytest.raises(ValueError, match="calibration was measured with"):
            check_identity(theirs, mine, any_views=any_views)


def test_rows_run_one_by_one_with_their_own_prompt_and_noise():
    views = _views(3)
    policy = _Policy()
    frontend = _Frontend()
    batch = {
        VIEWS: views,
        TOKENS: torch.tensor([[2, 5, 0], [2, 6, 7], [2, 0, 0]]),
        MASK: torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.bool),
    }
    noise = torch.randn((3, 50, 32), generator=torch.Generator().manual_seed(1))
    out = binding.predict_chunk(frontend, policy, batch, noise=noise)
    assert frontend.prompts == [[2, 5], [2, 6, 7], [2]]
    for b in range(3):
        assert torch.equal(frontend.noises[b], noise[b])
        assert torch.equal(frontend.views[b][1], views[1][b].permute(1, 2, 0))
        expected = (noise[b].to(torch.bfloat16) + (b + 1))[:, :7].float()
        assert torch.equal(out[b], expected)
    assert out.shape == (3, 50, 7) and out.dtype == torch.float32


def test_without_noise_the_policys_sampler_draws_it():
    frontend = _Frontend()
    binding.predict_chunk(frontend, _Policy(),
                          {VIEWS: _views(1), TOKENS: torch.ones(1, 2, dtype=torch.long), MASK: torch.ones(1, 2, dtype=torch.bool)})
    assert torch.equal(frontend.noises[0], torch.full((50, 32), 0.5))


def test_a_noise_of_the_wrong_shape_is_refused():
    with pytest.raises(binding.Unsupported, match="noise"):
        binding.predict_chunk(_Frontend(), _Policy(),
                              {VIEWS: _views(1), TOKENS: torch.ones(1, 2, dtype=torch.long), MASK: torch.ones(1, 2, dtype=torch.bool)},
                              noise=torch.zeros(1, 50, 7))


class _BatchFrontend(_Frontend):
    """A stand-in frontend that offers the batched pass (or refuses it with a reason)."""

    def __init__(self, refusal=None, **kw):
        super().__init__(**kw)
        self.refusal = refusal
        self.batches = []

    def batch_refusal(self):
        return self.refusal

    def infer_normalized_batch(self, image_tensors, prompt_tokens, *, noise):
        self.batches.append((image_tensors.clone(), [list(t) for t in prompt_tokens], noise.clone()))
        return noise.to(torch.bfloat16) + 100


def _three_rows():
    batch = {
        VIEWS: _views(3),
        TOKENS: torch.tensor([[2, 5, 0], [2, 6, 7], [2, 0, 0]]),
        MASK: torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.bool),
    }
    return batch, torch.randn((3, 50, 32), generator=torch.Generator().manual_seed(2))


def test_rows_run_as_one_batched_pass_when_the_frontend_offers_it():
    batch, noise = _three_rows()
    frontend = _BatchFrontend()
    out = binding.predict_chunk(frontend, _Policy(), batch, noise=noise)
    assert frontend.prompts == [] and len(frontend.batches) == 1
    views, ids, passed = frontend.batches[0]
    assert ids == [[2, 5], [2, 6, 7], [2]]
    assert torch.equal(passed, noise)
    assert torch.equal(views[2, 1], batch[VIEWS][1][2].permute(1, 2, 0))
    assert torch.equal(out, (noise.to(torch.bfloat16) + 100)[:, :, :7].float())
    assert out.shape == (3, 50, 7) and out.dtype == torch.float32


@pytest.mark.parametrize("rows, refusal, batching", [
    (1, None, "auto"),                         # one row: the single pass
    (3, "the build lacks it", "auto"),         # the frontend refuses the batched pass
    (3, None, "rows"),                         # the caller asked for rows one by one
])
def test_rows_run_one_by_one_otherwise(rows, refusal, batching):
    batch, noise = _three_rows()
    batch = {k: (v[:rows] if torch.is_tensor(v) else [t[:rows] for t in v]) for k, v in batch.items()}
    frontend = _BatchFrontend(refusal=refusal)
    frontend.lerobot_batching = batching
    binding.predict_chunk(frontend, _Policy(), batch, noise=noise[:rows])
    assert frontend.batches == [] and len(frontend.prompts) == rows


def test_a_given_frontend_refuses_build_options():
    with pytest.raises(binding.Unsupported, match="options for building"):
        binding.attach(_Policy(), frontend=_Frontend(), precision="bf16")


@requires_gpu
def test_a_given_frontend_takes_the_batching_asked_for():
    policy, frontend = _Policy().cuda(), _BatchFrontend()
    binding.attach(policy, frontend=frontend, batching="rows", offload_policy=False)
    assert frontend.lerobot_batching == "rows"
    binding.detach(policy)
    with pytest.raises(binding.Unsupported, match="batching"):
        binding.attach(policy, frontend=frontend, batching="pairs", offload_policy=False)


def test_an_unknown_batching_is_refused_before_anything_is_built():
    with pytest.raises(binding.Unsupported, match="batching"):
        binding.build_frontend(_Policy(), batching="pairs")


# ── tiers ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("hardware, default", [("rtx_sm120", "fp8"), ("rtx_sm89", "fp8"),
                                                ("rtx_sm90", "bf16"), ("rtx_sm80", "bf16"), ("thor", "fp8")])
def test_each_hardware_has_its_default_tier(hardware, default):
    assert binding.resolve_tier(None, hardware) == default


def test_thor_takes_its_own_pipeline_and_names_what_it_does_not_compute(monkeypatch, caplog):
    from flash_rt.hardware.thor import fa4_backend
    built, installed = {}, True
    monkeypatch.setattr(fa4_backend, "is_available", lambda: installed)

    class Thor:
        def __init__(self, weights, **options):
            built.update(options)

        def effective_precision(self):
            return {"decoder": "fp8"}

    class ThorFP4(Thor):
        def effective_precision(self):
            return {"decoder": "nvfp4" if built["chunk_size"] in (10, 50) else "fp8"}

    monkeypatch.setitem(__import__("sys").modules, "flash_rt.hosts.lerobot._pi05_thor",
                        types.SimpleNamespace(HostPi05Thor=Thor, HostPi05ThorFP4=ThorFP4))
    frontend = binding.build_frontend(_Policy(), hardware="thor", batching="auto")
    assert built == {"num_views": 2, "chunk_size": 50, "num_steps": 10}
    assert type(frontend) is Thor and frontend.lerobot_tier == "fp8" and frontend.lerobot_batching == "rows"
    with caplog.at_level("INFO"):
        assert type(binding.build_frontend(_Policy(), hardware="thor", precision="nvfp4")) is ThorFP4
        assert not caplog.records
        binding.build_frontend(_Policy(_config(chunk_size=16)), hardware="thor", precision="nvfp4")
        assert "chunk_size of 16 and 10 steps runs the action decoder in fp8" in caplog.text
        installed = False
        binding.build_frontend(_Policy(), hardware="thor", precision="nvfp4")
        assert 'pip install "flash-rt[thor-fa4]"' in caplog.text
    binding.build_frontend(_Policy(_config(num_inference_steps=5)), hardware="thor")
    assert built["num_steps"] == 5
    with pytest.raises(binding.Unsupported, match="options on thor"):
        binding.build_frontend(_Policy(), hardware="thor", prompt_mode="exact")


@pytest.mark.parametrize("rows, steps, views, fa4, decoder, scheduled", [
    (50, 10, 2, True, True, True), (50, 10, 2, False, True, False), (50, 10, 3, True, True, False),
    (50, 5, 2, True, False, False), (10, 10, 2, True, True, False), (16, 10, 2, True, False, False)])
def test_thor_nvfp4_takes_the_native_decoder_and_schedule_where_they_fit(monkeypatch, rows, steps, views, fa4, decoder,
                                                                         scheduled):
    try:
        from flash_rt.hosts.lerobot import _pi05_thor as thor
    except ImportError as why:
        pytest.skip(f"the native Thor frontend does not import here: {why}")
    monkeypatch.setattr(thor.fa4_backend, "is_available", lambda: fa4)
    host = object.__new__(thor.HostPi05ThorFP4)
    host._chunk_size, host._asked_steps, host._asked_views = rows, steps, views
    options = host._native_options()
    assert options["action_horizon"] == (rows if rows in (10, 50) else 10) and options["use_fa4"] is fa4
    assert options["use_fp4_decoder"] is decoder
    assert (options["encoder_p1_combiner"], options["encoder_down_variant"]) == (
        ("epilogue_hw_nod_2sm", 47) if scheduled else ("epilogue_hw_nod", 8))


def test_attach_refuses_the_hardware_before_it_downloads_or_builds(monkeypatch):
    from flash_rt.hosts.lerobot import _attach
    monkeypatch.setattr(_attach, "detect_arch", lambda: "amd_rdna4")
    monkeypatch.setattr(_attach, "ensure_native_extensions", lambda model: pytest.fail("asked for extensions"))
    monkeypatch.setattr(torch.nn.Module, "parameters", lambda self: iter([types.SimpleNamespace(device=torch.device("cuda", 0))]))
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    with pytest.raises(binding.Unsupported, match="runs on"):
        binding.attach(_Policy())


@pytest.mark.parametrize("precision, hardware, words", [
    ("int4", "rtx_sm120", "tiers are"),
    ("nvfp4", "rtx_sm89", "offers"),
    ("fused", "rtx_sm90", "offers"),
    ("fused", "thor", "offers"),
    ("fp8", "rtx_sm90", "offers"),
    ("bf16", "thor", "offers"),
    (None, "amd_rdna4", "runs on"),
])
def test_a_tier_the_hardware_does_not_offer_is_refused(precision, hardware, words):
    with pytest.raises(binding.Unsupported, match=words):
        binding.resolve_tier(precision, hardware)


def test_a_tiers_options_cannot_be_overridden():
    with pytest.raises(binding.Unsupported, match="precision tier"):
        binding.build_frontend(_Policy(), precision="bf16", hardware="rtx_sm120", use_fp8=True)


# ── the fused tier ────────────────────────────────────────────────────

def test_the_fused_tier_is_refused_what_it_does_not_compute_before_its_kernels_are_asked_for(monkeypatch):
    from flash_rt.hosts import _targets
    from flash_rt.hosts.lerobot import _attach

    asked, built = [], []
    monkeypatch.setattr(_attach, "ensure_native_extensions", asked.append)
    monkeypatch.setattr(_attach, "detect_arch", lambda: "rtx_sm120")
    monkeypatch.setattr(torch.cuda, "device", lambda device: __import__("contextlib").nullcontext())
    monkeypatch.setattr(torch.nn.Module, "parameters",
                        lambda self: iter([types.SimpleNamespace(device=torch.device("cuda", 0))]))
    monkeypatch.setattr(binding, "build_frontend", lambda policy, **kw: built.append(kw["precision"]) or _Frontend())

    def attach(precision="fused", **config):
        binding.attach(_Policy(_config(**config)), offload_policy=False, precision=precision)

    rtc = types.SimpleNamespace(enabled=True, mode="trained")
    three = {f"observation.images.{name}": None for name in ("a", "b", "empty_camera_0")}
    for config, words in (({"image_features": {"observation.images.a": None}}, "1 camera; .*takes 2"),
                          ({"image_features": dict(list(three.items())[1:]), "empty_cameras": 1}, "1 camera; "),
                          ({"chunk_size": 65}, "chunk_size of 65; .*64 actions at most"),
                          ({"rtc_config": rtc}, "mode='trained'")):
        with pytest.raises(binding.Unsupported, match=words):
            attach(**config)
    assert asked == built == []
    attach()
    attach(image_features=three, empty_cameras=1, chunk_size=64)
    attach(precision="nvfp4", chunk_size=65)
    assert asked == ["pi05-fused", "pi05-fused", "pi05"] and built == ["fused", "fused", "nvfp4"]
    shared, fused = _targets.TARGETS["rtx_sm120"], _targets.MODELS["pi05-fused"]["rtx_sm120"]
    assert fused.options.items() > shared.options.items()       # its build serves the other precisions too


def test_the_fused_tier_on_sm89_is_refused_what_it_does_not_compute_before_its_kernels_are_asked_for(monkeypatch):
    from flash_rt.hosts import _targets
    from flash_rt.hosts.lerobot import _attach

    asked, card = [], types.SimpleNamespace(name="a card", major=8, minor=9, multi_processor_count=128)
    monkeypatch.setattr(_attach, "ensure_native_extensions", asked.append)
    monkeypatch.setattr(torch.cuda, "device", lambda device: __import__("contextlib").nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: card)
    monkeypatch.setattr(torch.nn.Module, "parameters",
                        lambda self: iter([types.SimpleNamespace(device=torch.device("cuda", 0))]))
    monkeypatch.setattr(binding, "build_frontend", lambda policy, **kw: _Frontend())

    def attach(precision="fused", **config):
        binding.attach(_Policy(_config(**{"chunk_size": 10, **config})), offload_policy=False, precision=precision,
                       hardware="rtx_sm89")

    guided = types.SimpleNamespace(enabled=True, mode="guided")
    for config, words in (({"image_features": {"observation.images.a": None}}, "1 camera; .*takes 2"),
                          ({"chunk_size": 50}, "chunk_size of 50; .*RTX 4090 computes 10 actions"),
                          ({"rtc_config": guided}, "real-time chunking.*other precisions take it")):
        with pytest.raises(binding.Unsupported, match=words):
            attach(**config)
    card.multi_processor_count = 58
    with pytest.raises(binding.Unsupported, match="RTX 4090.*58"):
        attach()
    assert asked == []
    attach("fp8", chunk_size=50)
    card.multi_processor_count = 128
    attach()
    assert asked == ["pi05", "pi05-fused"]
    # one build has both models' kernels, and what the other precisions need
    fused = _targets.MODELS["pi05-fused"]["rtx_sm89"]
    assert fused == _targets.MODELS["groot_n17-fused"]["rtx_sm89"]
    assert fused.options.items() > _targets.TARGETS["rtx_sm89"].options.items()


@pytest.mark.parametrize("hardware", ["rtx_sm120", "rtx_sm89"])
def test_the_fused_tier_takes_no_frontend_options(hardware, monkeypatch):
    from flash_rt.hosts.lerobot import _attach

    monkeypatch.setattr(_attach, "refuse_other_sm89_devices", lambda pipeline: None)
    with pytest.raises(binding.Unsupported, match="state_prompt_mode"):
        binding.build_frontend(_Policy(_config(chunk_size=10)), precision="fused", hardware=hardware,
                               state_prompt_mode="exact")


def _fused_sm89_stand_in():
    """The host's part of the RTX 4090's fused frontend over host memory of the native shape; its graph gives the noise
    plus the pictures' mean."""
    from flash_rt.hosts.lerobot._pi05_fused_sm89 import HostFusedSm89Mixin

    class Native:
        num_views, max_prompt_len, current_prompt_len, device = 2, 64, 0, "cpu"

        def set_prompt_tokens(self, ids):
            self.current_prompt_len = len(ids)

        def _graph(self, tokens):
            assert tokens == self.current_prompt_len
            return types.SimpleNamespace(launch=self._launch)

        def _launch(self, stream):
            assert self._host.done[0] == 0
            np.copyto(self._host.actions, self._host.noise.numpy() + self._host.pictures.mean())
            self._host.done[0] = 1

        def _await_done(self):
            assert self._host.done[0]

    fe = object.__new__(type("Host", (HostFusedSm89Mixin, Native), {"native": Native}))
    fe._stream = types.SimpleNamespace(cuda_stream=0, synchronize=lambda: None)
    fe._host = types.SimpleNamespace(pictures=np.zeros((2, 224, 224, 3), np.uint8), noise=torch.zeros(10, 32),
                                     actions=np.zeros((10, 32), np.float32), done=np.ones(1, np.int32))
    return fe


def test_the_fused_tier_on_sm89_drives_the_native_graph_and_keeps_no_calibration():
    fe, noise = _fused_sm89_stand_in(), torch.randn(10, 32)
    views = torch.stack([torch.full((224, 224, 3), v / 127.5 - 1) for v in (30.0, 90.0)])
    with pytest.raises(RuntimeError, match="set_prompt_tokens"):
        fe.infer_normalized({"image_tensors": views}, noise=noise)
    fe.set_prompt_tokens(list(range(1, 48)))
    first = fe.infer_normalized({"image_tensors": views}, noise=noise)
    assert torch.equal(first, noise + 60)
    fe.infer_normalized({"image_tensors": views}, noise=noise + 1)
    assert torch.equal(first, noise + 60)                       # the caller's own, not the memory of the next call
    assert fe.holds_calibration and fe.calibrate_samples([]) is None
    for refused, words in ((lambda: fe.calibration_state(), "nothing to calibrate"),
                           (lambda: fe.load_calibration_state({}), "nothing to calibrate"),
                           (lambda: fe.set_prompt_tokens([1] * 65), "65 tokens.*takes 64.*other precisions"),
                           (lambda: fe.set_num_views(3), "3 camera views"),
                           (lambda: fe.prepare_guidance(), "real-time chunking"),
                           (lambda: fe.infer_normalized({"image_tensors": views}, noise=noise, guidance=1), "real-time")):
        with pytest.raises((RuntimeError, ValueError), match=words):
            refused()
    assert fe.current_prompt_len == 47


def _fused_stand_in(weights):
    """The host's part of the fused frontend, with nothing on a device."""
    from flash_rt.hosts.lerobot._pi05_fused import HostFusedMixin

    class Native:
        calibrated, num_views, device = False, 2, "cpu"

    fe = object.__new__(type("Host", (HostFusedMixin, Native), {"native": Native}))
    fe._lifecycle_lock, fe._reload_failed = __import__("threading").RLock(), False
    fe._stream, fe._prompt_pipeline_cache = types.SimpleNamespace(synchronize=lambda: None), {20: "a graph"}
    fe._weights = types.SimpleNamespace(arguments=lambda gains: ("made with", gains))
    fe._source, fe._digest, fe._how, fe.gains = weights, None, {}, None
    return fe


def test_the_fused_calibration_is_a_value_of_these_weights(monkeypatch):
    import json

    monkeypatch.setattr(torch.cuda, "device", lambda device: __import__("contextlib").nullcontext())
    gains = {"vision": [{"qkv": {"query_gain": 2.0}}], "keys": 0.5}
    a, b, other = (_fused_stand_in({"w": torch.full((4,), v)}) for v in (1.0, 1.0, 2.0))
    with pytest.raises(RuntimeError, match="needs a calibration"):
        a.calibration_state()
    a._take(gains)
    a._how = {"method": "largest", "samples": 3}
    state = json.loads(json.dumps(a.calibration_state()))
    b.load_calibration_state(state)
    assert b.calibrated and b.calibration_state() == state and b._arguments == ("made with", gains)
    assert b._prompt_pipeline_cache == {}                                   # their graphs have the constants before
    state["gains"]["keys"] = 7.0
    assert b.gains["keys"] == 0.5
    with pytest.raises(ValueError, match="weights="):
        other.load_calibration_state(state)
    for bad in ({"format": 1, "scales": {}}, {**state, "format": 2}):
        with pytest.raises(ValueError, match="not a calibration"):
            b.load_calibration_state(bad)
    a.calibration_provisional = True
    with pytest.raises(RuntimeError, match="blank"):
        a.calibration_state()
    with pytest.raises(ValueError, match="percentile must be"):
        a.calibrate_samples([{}], percentile=99.0)
    with pytest.raises(ValueError, match="at least one"):
        a.calibrate_samples([])
    with pytest.raises(binding.Unsupported, match="3 camera views .*takes 2"):
        a.set_num_views(3)
    a.set_num_views(2)


# ── calibration ───────────────────────────────────────────────────────

def _batch(rows, ids_per_row=(2, 5)):
    return {VIEWS: _views(rows),
            TOKENS: torch.tensor([list(ids_per_row)] * rows),
            MASK: torch.ones(rows, len(ids_per_row), dtype=torch.bool)}


def test_without_a_calibration_the_first_batch_calibrates_before_its_chunks(tmp_path):
    frontend = _Frontend(holds_calibration=False)
    frontend.lerobot_calibration_path = tmp_path / "calib.json"
    binding.predict_chunk(frontend, _Policy(), _batch(3))
    kinds = [c[0] for c in frontend.calls]
    assert kinds == ["calibrate", "prompt", "prompt", "prompt"]
    assert frontend.calls[0][1] == [[2, 5]] * 3          # every row of the batch
    assert binding.read_calibration(tmp_path / "calib.json") == frontend.state
    binding.predict_chunk(frontend, _Policy(), _batch(1))
    assert [c[0] for c in frontend.calls].count("calibrate") == 1


def test_blank_warm_up_images_do_not_become_the_calibration(tmp_path):
    frontend = _Frontend(holds_calibration=False)
    frontend.lerobot_calibration_path = tmp_path / "calib.json"
    blank = _batch(2)
    blank[VIEWS] = [torch.zeros(2, 3, 224, 224) for _ in range(2)]      # a policy server's warm-up
    calibrated = lambda: [c[0] for c in frontend.calls].count("calibrate")   # noqa: E731
    for _ in range(2):                                                  # computed, on scales of its own
        assert binding.predict_chunk(frontend, _Policy(), blank).shape == (2, 50, 7)
    assert calibrated() == 1 and frontend.calibration_provisional
    assert not frontend.lerobot_calibration_path.exists()
    binding.predict_chunk(frontend, _Policy(), _batch(1))               # the first real observation
    assert calibrated() == 2 and not frontend.calibration_provisional
    assert binding.read_calibration(frontend.lerobot_calibration_path) == frontend.state
    binding.predict_chunk(frontend, _Policy(), blank)                   # a covered camera later changes nothing
    binding.predict_chunk(frontend, _Policy(), _batch(1))
    assert calibrated() == 2


def test_the_bf16_tier_takes_a_first_batch_of_constant_images():
    """BF16 measures no scales: its first batch only builds the graph, black frames included."""
    frontend = _Frontend(holds_calibration=False, fp8=False)
    batch = _batch(2)
    batch[VIEWS] = [torch.zeros(2, 3, 224, 224) for _ in range(2)]
    binding.predict_chunk(frontend, _Policy(), batch)
    assert frontend.calls[0][0] == "calibrate"


def test_a_held_calibration_is_not_measured_again():
    frontend = _Frontend(holds_calibration=True)
    binding.predict_chunk(frontend, _Policy(), _batch(2))
    assert all(c[0] == "prompt" for c in frontend.calls)


def test_calibration_samples_take_every_row_of_every_batch():
    samples = binding.calibration_samples(_Policy(), [_batch(2), _batch(3, (2, 7, 9))])
    assert [s["prompt_tokens"] for s in samples] == [[2, 5]] * 2 + [[2, 7, 9]] * 3
    assert samples[4]["image_tensors"].shape == (2, 224, 224, 3)


def test_a_calibration_file_is_written_whole_or_not_at_all(tmp_path, monkeypatch):
    path = tmp_path / "sub" / "calib.json"
    binding.write_calibration({"format": 1, "scales": {"x": 2.0}}, path)
    assert binding.read_calibration(path) == {"format": 1, "scales": {"x": 2.0}}
    from flash_rt.hosts.lerobot import _attach
    monkeypatch.setattr(_attach.json, "dump", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        binding.write_calibration({"format": 1, "scales": {"x": 3.0}}, path)
    assert binding.read_calibration(path) == {"format": 1, "scales": {"x": 2.0}}
    assert sorted(p.name for p in path.parent.iterdir()) == ["calib.json"]


# ── the runtime LeRobot loads ─────────────────────────────────────────

def test_the_runtime_is_declared_for_lerobot():
    import tomllib
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "pyproject.toml"), "rb") as f:
        group = tomllib.load(f)["project"]["entry-points"]["lerobot.runtimes"]
    module, _, name = group["flashrt"].partition(":")
    import importlib
    assert getattr(importlib.import_module(module), name).name == "flashrt"


def test_the_runtime_binds_pi05_inference_and_refuses_the_rest(monkeypatch):
    from flash_rt.hosts.lerobot.runtime import FlashRTRuntime
    runtime = FlashRTRuntime()
    seen = {}
    monkeypatch.setattr(binding, "attach", lambda policy, **kw: seen.update(kw) or policy)
    policy = _Policy()
    assert runtime.prepare(policy, sample_batch="b", precision="bf16") is policy
    assert seen == {"sample_batch": "b", "precision": "bf16"}
    assert runtime.supports("pi05") and not runtime.supports("pi05", "training") and not runtime.supports("act")
    with pytest.raises(NotImplementedError, match="training"):
        runtime.prepare(policy, mode="training")
    with pytest.raises(NotImplementedError, match="'act'"):
        runtime.prepare(_Policy(_config(type="act")))


# ── attach / detach ───────────────────────────────────────────────────

def test_attach_refuses_a_policy_off_cuda():
    with pytest.raises(binding.Unsupported, match="CUDA"):
        binding.attach(_Policy(), frontend=_Frontend())


@requires_gpu
def test_attach_replaces_the_method_moves_the_weights_and_detach_restores_both():
    policy = _Policy().cuda()
    frontend = _Frontend()
    batch = {VIEWS: _views(1), TOKENS: torch.ones(1, 2, dtype=torch.long, device="cuda"),
             MASK: torch.ones(1, 2, dtype=torch.bool, device="cuda")}
    binding.attach(policy, frontend=frontend)
    assert policy.weight.device.type == "cpu"
    policy.train()
    out = policy.predict_action_chunk(batch)
    assert not policy.training        # left in eval mode, as the policy's own method leaves it
    assert out.device.type == "cuda" and out.shape == (1, 50, 7)
    assert frontend.views[0].device.type == "cuda"
    with pytest.raises(binding.Unsupported, match="arguments"):
        policy.predict_action_chunk(batch, subtask="open")
    with pytest.raises(RuntimeError, match="already attached"):
        binding.attach(policy, frontend=frontend)
    binding.detach(policy)
    assert policy.weight.device.type == "cuda"
    assert policy.predict_action_chunk(batch) == "own method"


@requires_gpu
def test_a_chunk_is_computed_alike_whatever_the_callers_loop_has_around_it():
    """LeRobot's loops call under inference mode, under autocast with use_amp, and from a thread of their own."""
    import threading

    policy, frontend = _Policy().cuda(), _Frontend()
    binding.attach(policy, frontend=frontend)
    batch = {VIEWS: _views(1), TOKENS: torch.ones(1, 2, dtype=torch.long, device="cuda"),
             MASK: torch.ones(1, 2, dtype=torch.bool, device="cuda")}
    seen, compute = [], frontend.infer_normalized

    def infer_normalized(*args, **kwargs):
        seen.append((torch.is_inference_mode_enabled(), torch.is_autocast_enabled("cuda"), torch.is_grad_enabled()))
        return compute(*args, **kwargs)

    def loop():
        with torch.inference_mode(), torch.autocast("cuda"):
            policy.predict_action_chunk(batch)

    frontend.infer_normalized = infer_normalized
    thread = threading.Thread(target=loop)
    thread.start()
    thread.join()
    policy.predict_action_chunk(batch)
    assert seen == [(False, False, False)] * 2
    binding.detach(policy)


@requires_gpu
def test_attach_without_offload_keeps_the_weights_on_the_device():
    policy = _Policy().cuda()
    binding.attach(policy, frontend=_Frontend(), offload_policy=False)
    assert policy.weight.device.type == "cuda"
    binding.detach(policy)
    assert policy.predict_action_chunk({}) == "own method"


@requires_gpu
def test_attach_takes_the_calibration_from_a_dict_or_a_file_before_the_sample_batch(tmp_path):
    state = {"format": 1, "identity": {}, "scales": {"a": 1.0}}
    for calibration in (state, tmp_path / "calib.json"):
        if not isinstance(calibration, dict):
            binding.write_calibration(state, calibration)
        policy, frontend = _Policy().cuda(), _Frontend(holds_calibration=False)
        binding.attach(policy, frontend=frontend, calibration=calibration, sample_batch=_batch(2))
        assert [c[0] for c in frontend.calls] == ["load"] and frontend.calls[0][1] == state
        binding.detach(policy)


@requires_gpu
def test_attach_measures_the_sample_batch_and_writes_the_file(tmp_path):
    path = tmp_path / "calib.json"
    policy, frontend = _Policy().cuda(), _Frontend(holds_calibration=False)
    batch = _batch(2)
    batch[TOKENS], batch[MASK] = batch[TOKENS].cuda(), batch[MASK].cuda()
    binding.attach(policy, frontend=frontend, calibration=path, sample_batch=batch, calibration_percentile=99.0)
    assert frontend.calls == [("calibrate", [[2, 5], [2, 5]], 99.0)]
    assert binding.read_calibration(path) == frontend.state
    binding.detach(policy)


@requires_gpu
def test_attach_without_a_source_leaves_the_calibration_to_the_first_batch(tmp_path):
    policy, frontend = _Policy().cuda(), _Frontend(holds_calibration=False)
    binding.attach(policy, frontend=frontend, calibration=tmp_path / "later.json")
    assert frontend.calls == [] and frontend.lerobot_calibration_path == tmp_path / "later.json"
    binding.detach(policy)


# ── the frontend's entries against its existing ones (GPU, checkpoint) ──

def _frame(seed):
    rng = np.random.default_rng(seed)
    return {"image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)}


def _host_views(frame):
    return torch.stack([torch.from_numpy(frame[k].astype(np.float32) / 127.5 - 1.0)
                        for k in ("image", "wrist_image")]).cuda()


@pytest.fixture
def frontend_bf16():
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx as _Native
    from flash_rt.hosts.lerobot._pi05_frontend import host_frontend_class
    Pi05TorchFrontendRtx = host_frontend_class(_Native)   # the frontend as a host drives it
    fe = Pi05TorchFrontendRtx(CKPT_PI05, num_views=2, chunk_size=50, use_fp8=False, state_prompt_mode="fixed")
    yield fe
    del fe
    gc.collect()
    torch.cuda.empty_cache()


@requires_gpu_ckpt
@pytest.mark.parametrize("with_state", [False, True])
def test_prompt_ids_compute_what_the_text_computes(frontend_bf16, with_state):
    from flash_rt.core.utils.pi05_prompt import PI05_STATE_PROMPT_MAX_LEN
    from flash_rt.frontends.torch.pi05_rtx import MAX_PROMPT_LEN_DEFAULT, _prompt_token_ids
    fe = frontend_bf16
    text = "put the black bowl on the plate"
    state = np.linspace(-0.9, 0.9, 8).astype(np.float32) if with_state else None
    frame = _frame(1)
    noise = torch.randn((50, 32), generator=torch.Generator().manual_seed(2))
    fe.set_prompt(text, state)
    if not fe.calibrated:
        fe.calibrate(frame)
    by_text = fe.infer(frame, noise=noise)["actions"]
    ids = _prompt_token_ids(text, max_len=PI05_STATE_PROMPT_MAX_LEN if with_state else MAX_PROMPT_LEN_DEFAULT, state=state)
    fe.set_prompt_tokens(ids, per_frame=with_state)
    by_ids = fe.infer(frame, noise=noise)["actions"]
    assert np.array_equal(by_text, by_ids)


@requires_gpu_ckpt
def test_host_views_and_the_device_result_compute_what_uint8_frames_and_infer_compute(frontend_bf16):
    fe = frontend_bf16
    frame = _frame(3)
    noise = torch.randn((50, 32), generator=torch.Generator().manual_seed(4))
    fe.set_prompt("open the middle drawer of the cabinet")
    if not fe.calibrated:
        fe.calibrate(frame)
    fe.infer(frame, noise=noise)
    by_frames = fe._noise_out.clone()
    by_views = fe.infer_normalized({"image_tensors": _host_views(frame)}, noise=noise.cuda())
    assert torch.equal(by_frames, by_views)


@requires_gpu_ckpt
def test_a_captured_pipeline_takes_the_next_prompt_ids_on_the_device(frontend_bf16, monkeypatch):
    fe = frontend_bf16
    first, second = (sample["prompt_tokens"] for sample in _calibration_samples(2))
    frame = _frame(5)
    noise = torch.randn((50, 32), generator=torch.Generator().manual_seed(6))
    fe.set_prompt_tokens(first)
    if not fe.calibrated:
        fe.calibrate(frame)
    with monkeypatch.context() as m:           # the host path: rows embedded, copied out and uploaded
        m.setattr(fe, "_set_prompt_tokens_on_device", lambda ids, per_frame: False)
        fe.set_prompt_tokens(second)
        by_host = fe.infer(frame, noise=noise)["actions"]
    fe.set_prompt_tokens(first)

    def uploaded(*args, **kwargs):
        raise AssertionError("the prompt went through host memory")

    monkeypatch.setattr(fe.pipeline, "set_language_embeds", uploaded)
    fe.set_prompt_tokens(second)
    by_device = fe.infer(frame, noise=noise)["actions"]
    assert np.array_equal(by_host, by_device)


def _release():
    gc.collect()
    torch.cuda.empty_cache()


@requires_gpu_ckpt
def test_in_memory_weights_convert_to_what_the_file_converts_to():
    """The constructor converts ``weights=`` and ``model.safetensors`` with
    the same function; the converted model must be the same, bit for bit.
    (Two frontends' actions are not compared: each autotunes its GEMM
    algorithms by timing, which can pick different algorithms.)"""
    from safetensors.torch import load_file
    from flash_rt.frontends.torch.pi05_rtx import convert_pi05_safetensors
    path = os.path.join(CKPT_PI05, "model.safetensors")
    _release()
    from_file = {k: v.cpu() if torch.is_tensor(v) else v for k, v in convert_pi05_safetensors(path).items()}
    _release()
    weights = load_file(path)
    from_memory = {k: v.cpu() if torch.is_tensor(v) else v for k, v in convert_pi05_safetensors(weights).items()}
    del weights
    _release()
    assert from_file.keys() == from_memory.keys()
    for name, tensor in from_file.items():
        if torch.is_tensor(tensor):
            other = from_memory[name]
            assert tensor.dtype == other.dtype and torch.equal(tensor, other), name
        else:
            assert tensor == from_memory[name], name


@requires_gpu_ckpt
def test_the_converted_model_embeds_with_the_table_lerobot_trains():
    from safetensors.torch import load_file
    from flash_rt.frontends.torch.pi05_rtx import convert_pi05_safetensors
    _release()
    weights = {name: weight for name, weight in load_file(os.path.join(CKPT_PI05, "model.safetensors")).items()
               if not name.endswith(binding._EMBEDDINGS)}
    head, = (name for name in weights if name.endswith(binding._LM_HEAD))
    trained = weights[head] * 1.5
    converted = {}
    for name, source in {"trained": {**weights, head.removesuffix(binding._LM_HEAD) + binding._EMBEDDINGS: trained},
                         "one table": {**weights, head: trained}}.items():
        _release()
        converted[name] = convert_pi05_safetensors(binding._PipelineNames(source))["embedding_weight"].cpu()
    assert torch.equal(converted["trained"], converted["one table"])


@requires_gpu_ckpt
def test_without_norm_stats_infer_says_why():
    from safetensors.torch import load_file
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx as _Native
    from flash_rt.hosts.lerobot._pi05_frontend import host_frontend_class
    Pi05TorchFrontendRtx = host_frontend_class(_Native)   # the frontend as a host drives it
    gc.collect()
    torch.cuda.empty_cache()
    fe = Pi05TorchFrontendRtx(None, weights=load_file(os.path.join(CKPT_PI05, "model.safetensors")),
                              norm_stats=None, num_views=2, chunk_size=50, use_fp8=False)
    fe.set_prompt("pick up the red cup")
    with pytest.raises(RuntimeError, match="infer_normalized"):
        fe.infer(_frame(7))
    del fe
    gc.collect()
    torch.cuda.empty_cache()


def _calibration_samples(n):
    from flash_rt.frontends.torch.pi05_rtx import _prompt_token_ids
    from flash_rt.core.utils.pi05_prompt import PI05_STATE_PROMPT_MAX_LEN
    out = []
    for i in range(n):
        state = np.linspace(-0.9 + 0.1 * i, 0.9 - 0.05 * i, 8).astype(np.float32)
        task = ["put the black bowl on the plate", "open the drawer",
                "pick up the alphabet soup and place it in the basket"][i % 3]
        ids = _prompt_token_ids(task, max_len=PI05_STATE_PROMPT_MAX_LEN, state=state)
        out.append({"prompt_tokens": ids, "image_tensors": _host_views(_frame(10 + i))})
    return out


def _fp8_frontend(mode="fixed", use_fp8=True):
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx as _Native
    from flash_rt.hosts.lerobot._pi05_frontend import host_frontend_class
    Pi05TorchFrontendRtx = host_frontend_class(_Native)   # the frontend as a host drives it
    return Pi05TorchFrontendRtx(CKPT_PI05, num_views=2, chunk_size=50, use_fp8=use_fp8, state_prompt_mode=mode,
                                prefix_precision="fp8", decoder_precision="fp8", kernel_mode="cublaslt")


@requires_gpu_ckpt
def test_a_calibration_written_by_one_frontend_is_loaded_by_another_with_the_same_scales(tmp_path):
    _release()
    fe = _fp8_frontend()
    fe.calibrate_samples(_calibration_samples(3))
    state = fe.calibration_state()
    assert state["method"] == "percentile" and state["samples"] == 3 and len(state["scales"]) > 100
    binding.write_calibration(state, tmp_path / "calib.json")
    del fe
    _release()
    other = _fp8_frontend()
    other.load_calibration_state(binding.read_calibration(tmp_path / "calib.json"))
    assert other.holds_calibration and not other.calibrated          # held until the first prompt
    sample = _calibration_samples(1)[0]
    other.set_prompt_tokens(sample["prompt_tokens"])
    assert other.calibrated
    assert other.calibration_state()["scales"] == state["scales"]
    actions = other.infer_normalized({"image_tensors": sample["image_tensors"]},
                                     noise=torch.randn((50, 32), generator=torch.Generator().manual_seed(8)).cuda())
    assert torch.isfinite(actions).all()
    del other
    _release()


@requires_gpu_ckpt
def test_a_calibration_is_refused_by_a_frontend_of_another_tier(tmp_path):
    _release()
    fe = _fp8_frontend()
    fe.calibrate_samples(_calibration_samples(1))
    state = fe.calibration_state()
    del fe
    _release()
    bf16 = _fp8_frontend(use_fp8=False)
    with pytest.raises(ValueError, match="precision"):
        bf16.load_calibration_state(state)
    tampered = dict(state, identity=dict(state["identity"], weights="0" * 64))
    with pytest.raises(ValueError, match="weights"):
        bf16.load_calibration_state(dict(tampered, identity=dict(tampered["identity"], precision=bf16.effective_precision())))
    del bf16
    _release()


@requires_gpu_ckpt
def test_every_per_length_pipeline_takes_the_one_calibration():
    _release()
    fe = _fp8_frontend(mode="exact")
    samples = _calibration_samples(3)
    assert len({len(s["prompt_tokens"]) for s in samples}) > 1       # more than one prompt length
    fe.calibrate_samples(samples)
    held = fe.calibration_state()["scales"]
    for sample in samples + _calibration_samples(5)[3:]:
        fe.set_prompt_tokens(sample["prompt_tokens"])
        assert fe.calibrated
        got = {n: float(b.download_new((1,), np.float32)[0]) for n, b in fe.pipeline.fp8_act_scales.items()}
        assert got == held
    del fe
    _release()


@requires_gpu_ckpt
def test_a_refused_calibration_leaves_the_previous_one_in_place():
    _release()
    fe = _fp8_frontend()
    rng_before = torch.cuda.get_rng_state()
    fe.calibrate_samples(_calibration_samples(2))
    assert torch.equal(torch.cuda.get_rng_state(), rng_before)        # the host's random stream is untouched
    good = fe.calibration_state()
    bad = dict(good, scales={k: v for i, (k, v) in enumerate(good["scales"].items()) if i})   # one scale short
    with pytest.raises(ValueError, match="no scale"):
        fe.load_calibration_state(bad)
    assert fe.calibrated and fe.calibration_state()["scales"] == good["scales"]
    del fe
    _release()


@requires_gpu_ckpt
@pytest.mark.parametrize("rows", [1, 2])
def test_after_a_blank_warm_up_the_first_real_batch_computes_what_it_computes_cold(rows, tmp_path):
    """The calibration and the actions are the bits of a frontend that never saw the blank images."""
    from flash_rt.hosts.lerobot._attach import calibrate_on_first_batch
    _release()
    real = _calibration_samples(rows)
    blank = [dict(s, image_tensors=torch.full_like(s["image_tensors"], -1.0)) for s in _calibration_samples(rows + 1)[1:]]
    views = torch.stack([s["image_tensors"] for s in real])
    noise = torch.randn((rows, 50, 32), generator=torch.Generator().manual_seed(6)).cuda()

    def run(warm):
        fe = _fp8_frontend()
        fe.gemm = binding.same_bits_runner(fe.gemm)      # as the binding builds it: no algorithm picked by timing
        fe.lerobot_calibration_path = tmp_path / f"{warm}.json"
        if warm:
            calibrate_on_first_batch(fe, blank, blank=True)
            if rows > 1:
                fe.infer_normalized_batch(views * 0 - 1, [s["prompt_tokens"] for s in blank], noise=noise)
            with pytest.raises(RuntimeError, match="blank"):
                fe.calibration_state()
        calibrate_on_first_batch(fe, real, blank=False)
        ids = [s["prompt_tokens"] for s in real]
        if rows > 1:
            out = fe.infer_normalized_batch(views, ids, noise=noise)
        else:
            fe.set_prompt_tokens(ids[0])
            out = fe.infer_normalized({"image_tensors": views[0]}, noise=noise[0])
        return out.clone(), fe.calibration_state()["scales"]

    cold, cold_scales = run(False)
    _release()
    warm, warm_scales = run(True)
    assert warm_scales == cold_scales
    assert torch.equal(warm, cold)
    _release()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA streams")
def test_cold_measurement_orders_lazy_scale_zeroing_before_accumulation():
    from flash_rt.hosts.lerobot._pi05_frontend import HostPi05Mixin

    def run_pipeline(*, stream):
        # Lazy CudaBuffer.device_zeros uses the default stream during this pass.
        assert stream == torch.cuda.current_stream().cuda_stream == torch.cuda.default_stream().cuda_stream

    def noop(*args):
        pass

    pipe = types.SimpleNamespace(fp8_act_scales={}, input_images_buf=None, input_noise_buf=None,
                                 run_pipeline=run_pipeline)
    replay = torch.cuda.Stream()
    host = types.SimpleNamespace(pipeline=pipe, _graph_torch_stream=replay, set_prompt_tokens=noop,
                                 _fill_img_buf=noop, _copy_tensor_to_pipeline_buf_stream=noop,
                                 _private_noise=noop, _img_buf=None, _noise_buf=None,
                                 _cudart=types.SimpleNamespace(cudaStreamSynchronize=noop))
    with torch.cuda.stream(replay):
        HostPi05Mixin._measure_samples(host, [{"prompt_tokens": [], "image_tensors": []}])
        assert torch.cuda.current_stream() == replay
    assert host._graph_torch_stream is replay


# ── GPU: the fused tier ───────────────────────────────────────────────

def _fused_frontend(chunk_size):
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4
    from flash_rt.hosts.lerobot._pi05_fused import host_frontend_class
    from safetensors import safe_open

    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 required")
    if not hasattr(pytest.importorskip("flash_rt.flash_rt_kernels"), "pi05_fused_nvfp4_kernels"):
        pytest.skip("needs a build with the fused Pi0.5 kernels")
    with safe_open(os.path.join(CKPT_PI05, "model.safetensors"), "pt", device="cpu") as file:
        weights = {name: file.get_tensor(name) for name in file.keys()}
    return host_frontend_class(Pi05TorchFrontendRtxFusedNvfp4)(weights, chunk_size=chunk_size)


def _cosine(a, b):
    return float(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), 0))


def _bf16_frontend(chunk_size, samples):
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
    from flash_rt.hosts.lerobot._pi05_frontend import host_frontend_class

    exact = host_frontend_class(Pi05TorchFrontendRtx)(CKPT_PI05, num_views=2, chunk_size=chunk_size, use_fp8=False,
                                                      state_prompt_mode="fixed")
    exact.set_prompt_tokens(samples[0]["prompt_tokens"])
    if not exact.calibrated:
        exact.calibrate(_frame(10))
    return exact


@requires_gpu_ckpt
@pytest.mark.parametrize("chunk_size", [10, 50])
def test_the_fused_tier(chunk_size, tmp_path):
    from flash_rt.hosts.lerobot._attach import calibrate_on_first_batch
    from flash_rt.hosts.lerobot._rtc import Guidance

    samples = _calibration_samples(3)
    noise = torch.randn((3, chunk_size, 32), generator=torch.Generator().manual_seed(6)).cuda()
    keep = torch.linspace(0.2, 1.0, chunk_size).repeat(10, 1)
    before = torch.randn(chunk_size, 32, generator=torch.Generator().manual_seed(7)).cuda() * 0.3

    def run(fe, guidance=None):
        out = []
        for sample, start in zip(samples, noise):
            fe.set_prompt_tokens(sample["prompt_tokens"])
            out.append(fe.infer_normalized({"image_tensors": sample["image_tensors"]}, noise=start, guidance=guidance).clone())
        return out

    fe = _fused_frontend(chunk_size)
    assert fe.effective_precision()["decoder_kernel"] == "fused" and not fe.holds_calibration
    with pytest.raises(RuntimeError, match="not calibrated"):
        run(fe)
    fe.lerobot_calibration_path = tmp_path / "fused.json"
    blank = [dict(s, image_tensors=torch.full_like(s["image_tensors"], -1.0)) for s in samples[:1]]
    calibrate_on_first_batch(fe, blank, blank=True)             # a warm-up; measured again on the first real batch
    calibrate_on_first_batch(fe, samples, blank=False)
    got = run(fe)
    assert all(out.shape == (chunk_size, 32) and out.is_cuda for out in got)

    # what the native frontend computes from the same pictures, ids and noise
    for i, (sample, start) in enumerate(zip(samples, noise)):
        frame = _frame(10 + i)
        fe._set_tokens(sample["prompt_tokens"])
        output = np.empty((chunk_size, 32), np.float32)
        fe._host.call(type(fe)._graph(fe, fe.current_prompt_len).executable, fe._stream.cuda_stream,
                      (frame["image"], frame["wrist_image"], fe._tokens, start.cpu().numpy().view(np.uint8)), output)
        assert np.array_equal(output, got[i].cpu().numpy())

    # guidance that changes nothing, that keeps the first rows, and one that pulls to a chunk
    free = Guidance(before, torch.ones(10, chunk_size), torch.zeros(10, chunk_size))
    assert [torch.equal(a, b) for a, b in zip(run(fe, free), got)] == [True] * 3
    fixed = torch.ones(10, chunk_size)
    fixed[:, :4] = 0.0
    held = run(fe, Guidance(before, fixed, torch.zeros(10, chunk_size)))
    assert all(torch.allclose(out[:4], start[:4], atol=1e-5) for out, start in zip(held, noise))
    assert not any(torch.allclose(out[4:], start[4:], atol=0.1) for out, start in zip(held, noise))
    pulled = Guidance(before, keep, (1 - keep) * 0.1)
    guided = run(fe, pulled)
    assert [torch.equal(a, b) for a, b in zip(run(fe), got)] == [True] * 3               # and nothing of it stays

    again = _fused_frontend(chunk_size)
    again.load_calibration_state(binding.read_calibration(tmp_path / "fused.json"))
    assert [torch.equal(a, b) for a, b in zip(run(again), got)] == [True] * 3
    assert [torch.equal(a, b) for a, b in zip(run(again, pulled), guided)] == [True] * 3
    del fe, again
    _release()

    exact = _bf16_frontend(chunk_size, samples)
    for mine, theirs in ((got, run(exact)), (guided, run(exact, pulled))):
        assert min(_cosine(a[:, :7], b[:, :7]) for a, b in zip(mine, theirs)) > 0.97
    del exact
    _release()


@requires_gpu_ckpt
def test_the_fused_tier_on_sm89():
    from flash_rt.frontends.torch._fused_sm89_device import check_device
    from flash_rt.frontends.torch.pi05_rtx_fused_sm89 import Pi05TorchFrontendRtxFusedSm89
    from flash_rt.hosts.lerobot._pi05_fused_sm89 import host_frontend_class
    from safetensors import safe_open

    try:
        check_device("Pi0.5", torch.cuda.current_device())
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if not hasattr(pytest.importorskip("flash_rt.flash_rt_kernels"), "fused_sm89_kernels"):
        pytest.skip("needs a build with the fused kernels for SM89")
    with safe_open(os.path.join(CKPT_PI05, "model.safetensors"), "pt", device="cpu") as file:
        weights = {name: file.get_tensor(name) for name in file.keys()}
    fe = host_frontend_class(Pi05TorchFrontendRtxFusedSm89)(weights, chunk_size=10, num_steps=10)
    samples = _calibration_samples(3)
    noise = torch.randn((3, 10, 32), generator=torch.Generator().manual_seed(6)).cuda()

    def run(fe):
        out = []
        for sample, start in zip(samples, noise):
            fe.set_prompt_tokens(sample["prompt_tokens"])
            out.append(fe.infer_normalized({"image_tensors": sample["image_tensors"]}, noise=start).clone())
        return out

    got = run(fe)
    assert [torch.equal(a, b) for a, b in zip(run(fe), got)] == [True] * 3
    del fe
    _release()
    exact = _bf16_frontend(10, samples)
    assert min(_cosine(a[:, :7], b[:, :7]) for a, b in zip(got, run(exact))) > 0.99
    del exact
    _release()
