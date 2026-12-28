"""LeRobot GR00T N1.7 on the native pipeline: the binding and the frontend entries it uses.

What this file protects:

  * the refusals: a model the pipeline does not compute (another GR00T, a
    LoRA, other heads, layers or rope) is refused by name before anything
    is built;
  * the inputs: each row's prompt is its ids at their real length (left
    padding dropped), its images are its slice of the pixel values, its
    layout (length, image positions, grid) keys the tables; videos, holes in
    the mask and a mismatch of images and image runs are refused;
  * the layouts: a frontend per layout, built once and reused; prompts of a
    known layout run on it with their own ids; the caller's RNG is left as
    it was;
  * the rows: each with its own noise, cut to the policy's horizon and
    action dimension; real-time chunking is refused;
  * the batching: rows of one image layout run as one batched pass (at most
    16 a pass), rows of another layout and leftovers alone; "rows" and a
    build without the pass run every row alone; a calibration change drops
    the passes;
  * the calibration: measured on the first batch (and written) unless held,
    blank warm-up frames computed but never kept as the calibration;
  * the runtime binds groot.

The GPU tests (CUDA, the LeRobot GR00T N1.7 LIBERO checkpoint and its base
model; set ``GROOT_N17_LEROBOT_CHECKPOINT`` and ``GROOT_N17_BASE_MODEL_PATH``)
check, bit for bit: the M-RoPE tables against the policy's own position ids
and rotary embedding; prompt switches coming back to the same outputs; a
calibration written by one set of frontends reproducing the outputs in
another; and a calibration of other weights refused. For the batched pass:
one row alone is the single pass; a row reads neither the pad rows past its
prompt nor the other rows (with self-checks: the VL self-attention or the
DiT's text attention reading every row is seen); a batch of mixed lengths
stays with the single pass; rows of another layout are refused; the
calibration cannot change under a pass; through ``predict_chunk``. For the
NVFP4 tier: its calibration carries the cross K/V's activation scales, its
forks share one quantization of the weights and one set of scales, a new set
of frontends reproduces its outputs from the file, and a calibration without
those scales is refused.

Run::

    python -m pytest tests/test_lerobot_groot_binding.py -v
"""

from __future__ import annotations

import gc
import json
import os
import types

import pytest
import torch

from flash_rt.hosts.lerobot import groot as binding

IMG = 151655


# ── stand-ins ─────────────────────────────────────────────────────────

class GR00TN17:
    """Named as the model class the binding checks for."""


def _policy(**overrides):
    facts = {
        "action_horizon": 40, "max_action_dim": 132, "max_state_dim": 132, "state_history_length": 1,
        "num_timestep_buckets": 1000, "use_alternate_vl_dit": True, "attend_text_every_n_blocks": 2,
        "add_pos_embed": True, "use_vlln": True, "reproject_vision": False, "backbone_embedding_dim": 2048,
        "dit_layers": 32, "llm_layers": 16, "rope_theta": 5_000_000, "deepstack": [5, 11, 17],
        "type": "groot", "embodiment_tag": "libero_sim", "lora_rank": 0,
    }
    facts.update(overrides)
    ns = types.SimpleNamespace
    head_config = ns(**{k: facts[k] for k in (
        "action_horizon", "max_action_dim", "max_state_dim", "state_history_length", "use_alternate_vl_dit",
        "attend_text_every_n_blocks", "add_pos_embed", "use_vlln", "reproject_vision", "backbone_embedding_dim")},
        diffusion_model_cfg={"num_layers": facts["dit_layers"], "num_attention_heads": 32, "attention_head_dim": 48,
                             "interleave_self_attention": True, "output_dim": 1024},
        vl_self_attention_cfg={"num_layers": 4, "num_attention_heads": 32, "attention_head_dim": 64})
    text = ns(hidden_size=2048, num_attention_heads=16, num_key_value_heads=8, head_dim=128,
              rope_parameters={"mrope_section": [24, 20, 20], "rope_theta": facts["rope_theta"],
                               "mrope_interleaved": True})
    vision = ns(depth=24, deepstack_visual_indexes=facts["deepstack"], patch_size=16, spatial_merge_size=2,
                temporal_patch_size=2, hidden_size=1024, out_hidden_size=2048)
    model = GR00TN17()
    model.action_head = ns(config=head_config, num_timestep_buckets=facts["num_timestep_buckets"],
                           num_inference_timesteps=4)
    model.backbone = ns(model=ns(config=ns(text_config=text, vision_config=vision, image_token_id=IMG)),
                        language_model=ns(layers=[None] * facts["llm_layers"]))
    config = ns(type=facts["type"], embodiment_tag=facts["embodiment_tag"], lora_rank=facts["lora_rank"],
                image_features={"observation.images.image": None, "observation.images.wrist_image": None},
                output_features={"action": ns(shape=(7,))})
    return ns(config=config, _groot_model=model, _prepare_n1_7_rtc_inputs=lambda inputs, **given: (inputs, None))


class _Fork:
    def __init__(self, base):
        self.base, self.prompts, self.calls = base, [], []

    def set_prompt(self, *, aux):
        torch.manual_seed(0)            # the real one seeds its warm-up
        self.prompts.append(aux)

    def infer(self, state, *, aux, initial_noise, num_inference_timesteps):
        self.calls.append((state, aux, initial_noise, num_inference_timesteps))
        return initial_noise.float() + float(state.sum())


class _Base:
    device = "cpu"

    def __init__(self, calibrated=False):
        self.calibrated, self.forks, self.calibrated_on = calibrated, [], None

    @property
    def holds_calibration(self):
        return self.calibrated

    def fork(self):
        assert self.calibrated, "a fork needs the calibration"
        self.forks.append(_Fork(self))
        return self.forks[-1]

    def calibrate_samples(self, samples, *, percentile=99.9, num_inference_timesteps=4):
        torch.manual_seed(0)
        self.calibrated_on, self.calibrated = samples, True

    def calibration_state(self):
        return {"format": 1, "scales": {"x": 1.0}}

    def load_calibration_state(self, state):
        self.calibrated = True


def _frontends(calibrated=True):
    return binding.Frontends(_Base(calibrated), tier="fp8", image_token_id=IMG, horizon=16, steps=4)


def _ids(text_tokens):
    """A prompt: template, two images of 4 tokens each, then the text."""
    return [1, 2] + [IMG] * 4 + [3, 4] + [IMG] * 4 + [5] + list(text_tokens) + [6]


def _batch(prompts, *, blank=False):
    """A preprocessed batch: left-padded ids, two 8x8-patch images per row."""
    width = max(len(_ids(p)) for p in prompts)
    ids = torch.zeros(len(prompts), width, dtype=torch.long)
    mask = torch.zeros(len(prompts), width, dtype=torch.long)
    for b, p in enumerate(prompts):
        row = _ids(p)
        ids[b, width - len(row):] = torch.tensor(row)
        mask[b, width - len(row):] = 1
    g = torch.Generator().manual_seed(len(prompts))
    pixels = torch.zeros(len(prompts) * 2 * 16, 1536) if blank else torch.randn(len(prompts) * 2 * 16, 1536, generator=g)
    return {"input_ids": ids, "attention_mask": mask, "pixel_values": pixels,
            "image_grid_thw": torch.tensor([[1, 4, 4]] * (2 * len(prompts))),
            "state": torch.randn(len(prompts), 1, 132, generator=g), "embodiment_id": torch.full((len(prompts),), 2)}


# ── refusals ──────────────────────────────────────────────────────────

def test_the_n17_libero_model_passes():
    binding.check_supported(_policy())


@pytest.mark.parametrize("overrides, words", [
    ({"type": "pi05"}, "policy type"),
    ({"embodiment_tag": "my_robot"}, "embodiment"),
    ({"action_horizon": 16}, "action_horizon"),
    ({"num_timestep_buckets": 100}, "num_timestep_buckets"),
    ({"use_alternate_vl_dit": False}, "use_alternate_vl_dit"),
    ({"dit_layers": 16}, "model dit"),
    ({"llm_layers": 12}, "model llm"),
    ({"rope_theta": 1_000_000}, "model mrope"),
    ({"deepstack": [8, 16, 24]}, "model vit"),
])
def test_a_model_the_pipeline_does_not_compute_is_refused(overrides, words):
    with pytest.raises(binding.Unsupported, match=words):
        binding.check_supported(_policy(**overrides))


def test_another_gr00t_model_is_refused():
    policy = _policy()
    policy._groot_model = types.SimpleNamespace()
    with pytest.raises(binding.Unsupported, match="N1.7"):
        binding.check_supported(policy)


def test_tiers_per_hardware():
    assert binding.resolve_tier(None, "rtx_sm120") == "fp8"
    assert binding.resolve_tier("nvfp4", "rtx_sm120") == "nvfp4"
    assert binding.resolve_tier(None, "rtx_sm89") == binding.resolve_tier(None, "thor") == "fp8"
    assert binding.resolve_tier("nvfp4", "thor") == "nvfp4"
    assert binding.resolve_tier("fused", "rtx_sm120") == binding.resolve_tier("fused", "rtx_sm89") == "fused"
    with pytest.raises(binding.Unsupported, match="precision"):
        binding.resolve_tier("fused", "thor")
    with pytest.raises(binding.Unsupported, match="precision"):
        binding.resolve_tier("nvfp4", "rtx_sm89")
    with pytest.raises(binding.Unsupported, match="hardware"):
        binding.resolve_tier(None, "rtx_sm90")
    with pytest.raises(binding.Unsupported, match="precision"):
        binding.resolve_tier("bf16", "rtx_sm120")


# ── inputs ────────────────────────────────────────────────────────────

def test_a_thor_frontend_takes_a_frame_as_the_host_has_it():
    """The native Thor class behind ThorFrames: a prompt from token ids and pixels alone, another prompt of the layout
    embedded per frame, and the frame's features before the action head."""
    from flash_rt.hosts.lerobot._groot_thor import ThorFrames

    class Native:
        device = "cpu"

        def __init__(self):
            self._embed_tokens_w = torch.arange(20, dtype=torch.float16)[:, None].repeat(1, 4)
            self.seen = []

        def set_prompt(self, *, aux, prompt=None):
            self.seen.append(aux)
            self._kbb_llm_base = torch.zeros(aux["llm_input_embeds"].shape[1], 4, dtype=torch.float16)

        def run_backbone_graph(self, aux):
            return self._kbb_llm_base.clone()

        def infer(self, state, **kwargs):
            return self._backbone_features, kwargs

    class Host(ThorFrames, Native):
        def _use_merger_fp16(self):
            pass

    host = Host()
    frame = {"input_ids": torch.tensor([[3, 1, 2]]), "pixel_values": torch.zeros(4, 1536)}
    host.set_prompt(aux=frame)
    assert host.seen[0]["pixel_values"] is frame["pixel_values"]
    for ids in ([3, 1, 2], [5, 6, 7]):
        features, passed = host.infer(None, aux={**frame, "input_ids": torch.tensor([ids])}, initial_noise="noise")
        assert features[:, 0].tolist() == ids and passed == {"initial_noise": "noise"}


def test_rows_are_the_ids_at_their_real_length_with_their_own_images():
    fe = _frontends()
    batch = _batch([[7, 8, 9], [7]])
    rows = binding.model_rows(fe, batch)
    assert [r["aux"]["input_ids"].tolist() for r in rows] == [[_ids([7, 8, 9])], [_ids([7])]]
    assert torch.equal(rows[0]["aux"]["pixel_values"], batch["pixel_values"][:32])
    assert torch.equal(rows[1]["aux"]["pixel_values"], batch["pixel_values"][32:])
    assert torch.equal(rows[1]["state"], batch["state"][1:])
    mask = rows[0]["aux"]["visual_pos_masks"][0]
    assert mask.tolist() == [i == IMG for i in _ids([7, 8, 9])]
    assert rows[0]["aux"]["rope_cos"].shape == (1, len(_ids([7, 8, 9])), 128)
    assert rows[0]["key"] != rows[1]["key"]


def test_a_layout_keys_one_set_of_tables_whatever_the_text():
    fe = _frontends()
    a, b = binding.model_rows(fe, _batch([[7, 8]])), binding.model_rows(fe, _batch([[9, 10]]))
    assert a[0]["key"] == b[0]["key"]
    assert a[0]["aux"]["rope_cos"] is b[0]["aux"]["rope_cos"]
    assert a[0]["aux"]["input_ids"].tolist() != b[0]["aux"]["input_ids"].tolist()


def test_text_positions_follow_the_images_extent():
    fe = _frontends()
    cos = binding.model_rows(fe, _batch([[7]]))[0]["aux"]["rope_cos"][0]
    # 2 text, image 1 (2x2 merged: positions 2..3), 2 text from 4, image 2 from 6, ...: the text after an
    # image starts at its start + max(t, h, w); text rows are equal on the three axes
    from flash_rt.models.groot_n17.mrope_table import RopeConfig, compute_inv_freq
    inv = compute_inv_freq(RopeConfig())
    assert torch.allclose(cos[6, :64], torch.cos(inv * 4), atol=1e-6)        # first text after image 1
    assert torch.allclose(cos[12, :64], torch.cos(inv * 8), atol=1e-6)       # first text after image 2


@pytest.mark.parametrize("change, words", [
    (lambda b: b.update(pixel_values_videos=torch.zeros(1)), "video"),
    (lambda b: b["attention_mask"][0].__setitem__(5, 0), "holes"),
    (lambda b: b.update(image_grid_thw=torch.tensor([[2, 4, 4], [1, 4, 4]])), "temporal"),
    (lambda b: b["input_ids"][0].__setitem__(9, 3), "image runs"),
])
def test_inputs_the_pipeline_does_not_take_are_refused(change, words):
    batch = _batch([[7, 8]])
    change(batch)
    with pytest.raises(binding.Unsupported, match=words):
        binding.model_rows(_frontends(), batch)


# ── layouts and rows ──────────────────────────────────────────────────

def test_a_frontend_per_layout_built_once_and_the_callers_rng_kept():
    fe = _frontends()
    policy = _policy()
    torch.manual_seed(1234)
    before = torch.get_rng_state()
    for prompts in ([[7, 8]], [[7, 8, 9]], [[10, 11]], [[7, 8]]):
        binding.predict_chunk(fe, policy, _batch(prompts), noise=torch.zeros(1, 40, 132))
    assert len(fe.base.forks) == 2 and len(fe.layouts) == 2
    two = fe.base.forks[0]
    assert len(two.prompts) == 1 and len(two.calls) == 3
    assert [c[1]["input_ids"].tolist() for c in two.calls] == [[_ids([7, 8])], [_ids([10, 11])], [_ids([7, 8])]]
    assert torch.equal(torch.get_rng_state(), before)


def test_rows_run_with_their_own_noise_cut_to_the_horizon_and_action_dim():
    fe = _frontends()
    batch = _batch([[7, 8], [7, 8]])
    noise = torch.arange(2 * 40 * 132, dtype=torch.float32).reshape(2, 40, 132)
    out = binding.predict_chunk(fe, _policy(), batch, noise=noise)
    assert out.shape == (2, 16, 7)
    for b in range(2):
        assert torch.equal(out[b], noise[b, :16, :7] + float(batch["state"][b].sum()))


def test_arguments_the_pipeline_does_not_take_are_refused_and_their_absence_passes():
    fe = _frontends()
    noise = torch.zeros(1, 40, 132)
    binding.predict_chunk(fe, _policy(), _batch([[7]]), noise=noise, inference_delay=None, prev_chunk_left_over=None)
    with pytest.raises(binding.Unsupported, match="num_steps"):
        binding.predict_chunk(fe, _policy(), _batch([[7]]), noise=noise, num_steps=2)


def test_a_noise_of_the_wrong_shape_is_refused():
    with pytest.raises(binding.Unsupported, match="noise"):
        binding.predict_chunk(_frontends(), _policy(), _batch([[7]]), noise=torch.zeros(1, 16, 132))


# ── calibration ───────────────────────────────────────────────────────

def test_without_a_calibration_the_first_batch_calibrates_and_is_written(tmp_path):
    fe = _frontends(calibrated=False)
    fe.lerobot_calibration_path = tmp_path / "groot.json"
    torch.manual_seed(5)
    before = torch.get_rng_state()
    binding.predict_chunk(fe, _policy(), _batch([[7], [8, 9]]), noise=torch.zeros(2, 40, 132))
    assert [s["input_ids"].shape[-1] for s in fe.base.calibrated_on] == [len(_ids([7])), len(_ids([8, 9]))]
    assert json.loads((tmp_path / "groot.json").read_text()) == {"format": 1, "scales": {"x": 1.0}}
    assert torch.equal(torch.get_rng_state(), before)


def test_blank_warm_up_frames_do_not_become_the_calibration(tmp_path):
    fe = _frontends(calibrated=False)
    fe.lerobot_calibration_path = tmp_path / "groot.json"
    noise = torch.zeros(1, 40, 132)
    for _ in range(2):
        binding.predict_chunk(fe, _policy(), _batch([[7]], blank=True), noise=noise)
    assert fe.calibration_provisional and not fe.lerobot_calibration_path.exists()
    blank_sample = fe.base.calibrated_on
    with pytest.raises(RuntimeError, match="blank"):
        fe.calibration_state()
    binding.predict_chunk(fe, _policy(), _batch([[7]]), noise=noise)     # the first real observation
    assert not fe.calibration_provisional and fe.lerobot_calibration_path.exists()
    assert fe.base.calibrated_on is not blank_sample


def test_the_runtime_binds_groot(monkeypatch):
    from flash_rt.hosts.lerobot.runtime import FlashRTRuntime
    runtime = FlashRTRuntime()
    seen = {}
    monkeypatch.setattr(binding, "attach", lambda policy, **kw: seen.update(kw) or policy)
    policy = _policy()
    assert runtime.supports("groot") and runtime.prepare(policy, sample_batch="b") is policy
    assert seen == {"sample_batch": "b"}


# ── batching (the routing; the batched pass itself is checked on the GPU) ──

class _BatchPass:
    def __init__(self):
        self.calls = []

    def run(self, samples, noise):
        self.calls.append(len(samples))
        return torch.stack([noise[b].float() + float(state.sum()) + 1000.0 for b, (_, state) in enumerate(samples)])


def _routed(monkeypatch, fe, available=True):
    fake, asked = _BatchPass(), []

    def batch_for(rows):
        asked.append([r["key"][0] for r in rows])
        return fake if available else None
    monkeypatch.setattr(fe, "batch_for", batch_for)
    return fake, asked


def _alone(noise, batch, b, passed=False):
    return noise[b, :16, :7] + float(batch["state"][b].sum()) + (1000.0 if passed else 0.0)


def test_the_rows_of_each_image_layout_run_as_one_pass(monkeypatch):
    fe = _frontends()
    fake, asked = _routed(monkeypatch, fe)
    batch = _batch([[7, 8], [7, 8, 9], [10], [11, 12]])
    batch["image_grid_thw"][6:8] = torch.tensor([1, 2, 8])     # row 3: the same patches, other grids
    noise = torch.arange(4 * 40 * 132, dtype=torch.float32).reshape(4, 40, 132)
    out = binding.predict_chunk(fe, _policy(), batch, noise=noise)
    assert fake.calls == [3, 1] and asked == [[16, 17, 15], [16]]
    for b in range(4):
        assert torch.equal(out[b], _alone(noise, batch, b, passed=True)), b
    assert sum(len(f.calls) for f in fe.base.forks) == 0


def test_one_row_runs_as_a_pass_of_one(monkeypatch):
    fe = _frontends()
    fake, asked = _routed(monkeypatch, fe)
    batch = _batch([[7, 8, 9]])
    noise = torch.arange(40 * 132, dtype=torch.float32).reshape(1, 40, 132)
    out = binding.predict_chunk(fe, _policy(), batch, noise=noise)
    assert fake.calls == [1] and asked == [[17]]
    assert torch.equal(out[0], _alone(noise, batch, 0, passed=True))


@pytest.mark.parametrize("rows, passes", [(17, [16, 1]), (18, [16, 2]), (33, [16, 16, 1])])
def test_a_large_batch_runs_in_passes_of_at_most_16(monkeypatch, rows, passes):
    fe = _frontends()
    fake, _ = _routed(monkeypatch, fe)
    out = binding.predict_chunk(fe, _policy(), _batch([[7, 8]] * rows), noise=torch.zeros(rows, 40, 132))
    assert fake.calls == passes and out.shape == (rows, 16, 7)
    assert sum(len(f.calls) for f in fe.base.forks) == 0


@pytest.mark.parametrize("why", ["rows", "no pass"])
def test_batching_rows_or_no_pass_runs_every_row_alone(monkeypatch, why):
    fe = _frontends()
    fake, asked = _routed(monkeypatch, fe, available=(why != "no pass"))
    if why == "rows":
        fe.lerobot_batching = "rows"
    batch = _batch([[7, 8], [7, 8, 9]])
    noise = torch.arange(2 * 40 * 132, dtype=torch.float32).reshape(2, 40, 132)
    out = binding.predict_chunk(fe, _policy(), batch, noise=noise)
    assert fake.calls == [] and (asked == [] if why == "rows" else len(asked) == 1)
    for b in range(2):
        assert torch.equal(out[b], _alone(noise, batch, b))


def test_batching_is_an_option_of_a_given_frontend_and_a_calibration_change_drops_the_passes(monkeypatch):
    fe = _frontends()
    seen = {}
    monkeypatch.setattr(binding._attach, "attach", lambda b, policy, frontend, **kw: seen.update(kw) or policy)
    with pytest.raises(binding.Unsupported, match="batching"):
        binding.attach(_policy(), fe, batching="sometimes")
    binding.attach(_policy(), fe, batching="rows", calibration={"x": 1})
    assert fe.lerobot_batching == "rows" and seen == {"calibration": {"x": 1}}
    fe.batches["layout"] = object()
    fe.load_calibration_state({"format": 1})
    assert fe.batches == {}


# ── the fused tier ────────────────────────────────────────────────────

def _row(text, side=16, views=2):
    n = views * (side // 2) ** 2
    return {"key": (n + text, tuple(range(2, 2 + n)), ((1, side, side),) * views)}


def test_the_fused_tier_says_what_it_does_not_compute():
    from flash_rt.hosts.lerobot import _groot_fused

    assert _groot_fused.refusal(_row(32)) is None
    assert "32 text tokens" in _groot_fused.refusal(_row(33))
    assert _groot_fused.refusal(_row(16, side=14)) and _groot_fused.refusal(_row(16, views=1))
    fe = binding.Frontends(_Base(True), tier="fused", image_token_id=IMG, horizon=16, steps=4)
    with pytest.raises(binding.Unsupported, match="33.*the other precisions take it"):
        fe.for_row(_row(33))
    assert fe.base.forks == []


def test_a_tier_nobody_compared_on_that_hardware_warns(caplog):
    from flash_rt.hosts.lerobot import _attach

    for tier, hardware, warned in (("fused", "rtx_sm120", False), ("fp8", "rtx_sm89", False), ("fused", "rtx_sm89", True)):
        caplog.clear()
        _attach.warn_unverified(binding.HARDWARE, tier, hardware)
        assert ("not been checked" in caplog.text) is warned, (tier, hardware)


def test_the_fused_tier_has_kernels_of_its_own(monkeypatch):
    from flash_rt.hosts import _build, _targets
    from flash_rt.hosts.lerobot import _attach

    asked = []
    monkeypatch.setattr(_attach, "ensure_native_extensions", lambda model: asked.append(model))
    monkeypatch.setattr(_attach, "detect_arch", lambda: "rtx_sm120")
    monkeypatch.setattr(binding, "build_frontend", lambda policy, **kw: _frontends())
    for precision in (None, "nvfp4", "fused"):
        policy = _policy()
        policy.parameters = lambda: iter([types.SimpleNamespace(device=torch.device("cuda", 0))])
        monkeypatch.setattr(torch.cuda, "device", lambda device: __import__("contextlib").nullcontext())
        binding.attach(policy, offload_policy=False, precision=precision)
    assert asked == ["groot_n17", "groot_n17", "groot_n17-fused"]
    shared, fused = _targets.TARGETS["rtx_sm120"], _targets.MODELS["groot_n17-fused"]["rtx_sm120"]
    assert fused.options.items() > shared.options.items()       # its build serves the other precisions too
    path, why = _build.find_nvcc("12.8", "sm120", fused.toolkit)
    assert path is None and "PyTorch built with CUDA 13" in why


def test_what_the_fused_tier_does_not_run_on_is_refused_before_its_kernels_are_asked_for(monkeypatch):
    from flash_rt.hosts.lerobot import _attach

    asked, card = [], types.SimpleNamespace(name="a card", major=8, minor=9, multi_processor_count=58)
    monkeypatch.setattr(_attach, "ensure_native_extensions", asked.append)
    monkeypatch.setattr(torch.cuda, "device", lambda device: __import__("contextlib").nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: card)
    monkeypatch.setattr(binding, "build_frontend", lambda policy, **kw: _frontends())

    def attach(hardware, cameras=2, precision="fused"):
        policy = _policy()
        policy.config.image_features = dict.fromkeys(range(cameras))
        policy.parameters = lambda: iter([types.SimpleNamespace(device=torch.device("cuda", 0))])
        binding.attach(policy, offload_policy=False, precision=precision, hardware=hardware)

    with pytest.raises(binding.Unsupported, match="1 cameras"):
        attach("rtx_sm120", cameras=1)
    with pytest.raises(binding.Unsupported, match="RTX 4090.*58"):
        attach("rtx_sm89")
    assert asked == []
    attach("rtx_sm89", cameras=1, precision="fp8")
    card.multi_processor_count = 128
    attach("rtx_sm89")
    assert asked == ["groot_n17", "groot_n17-fused"]


def _fused(keeps_scales=True):
    """The host mixin over a stand-in for the native fused frontend."""
    from flash_rt.hosts.lerobot._groot_fused import HostFusedMixin

    class Native:
        def __init__(self, weights):
            self._weights_mapping, self.embodiment_tag, self.made, self.latency_records = weights, "libero_sim", [], []

        def _make_weights(self, position, steps):
            self.made.append(steps)
            self._weights, self._weights_held = {"w": 1}, ["held"]
            self._image_kv = (None, None, None, torch.tensor([2.0]))

        def set_prompt(self, *, aux, prompt=None, num_inference_timesteps=4):
            self._make_weights(None, num_inference_timesteps)
            self._operand_scales = [torch.tensor([float(v)]) for v in aux["scales"]]
            self._image_alpha = self._operand_scales[1] * self._image_kv[3]
            self._weights["text_gs"] = id(self._operand_scales[0])

    cls = type("Host", (HostFusedMixin, Native), {"native": Native, "_DIT_QUANT": "nvfp4_fused" if keeps_scales else "int4"})
    return cls({"a": torch.arange(4.0)}, steps=3)


def test_the_fused_layouts_share_one_set_of_weights_and_one_calibration():
    base = _fused()
    assert not base.holds_calibration
    base.calibrate_samples([{"scales": (1.0, 5.0)}])
    a, b = base.fork(), base.fork()
    a.set_prompt(aux={"scales": (7.0, 7.0)})
    b.set_prompt(aux={"scales": (8.0, 8.0)})
    assert base.made == [3]                                                 # once, for the policy's steps
    assert a._weights_held is b._weights_held and a._weights is not b._weights
    for layout in (a, b):                                                   # not the frame each was prepared on
        assert [float(s) for s in layout._operand_scales] == [1.0, 5.0] and float(layout._image_alpha) == 10.0


def test_the_fused_calibration_is_a_value_of_these_weights():
    base = _fused()
    base.calibrate_samples([{"scales": (1.0, 5.0)}, {"scales": (3.0, 4.0)}], percentile=100.0)
    state = json.loads(json.dumps(base.calibration_state()))
    assert state["scales"] == {"text": 3.0, "image": 5.0} and state["samples"] == 2
    other = _fused()
    other.load_calibration_state(state)
    assert other.calibration_state() == state
    changed = _fused()
    changed._weights_mapping["a"][0] = 9.0
    with pytest.raises(ValueError, match="weights"):
        changed.load_calibration_state(state)
    with pytest.raises(ValueError, match="not a calibration"):
        other.load_calibration_state({"format": 1, "scales": {"backbone": {}}})
    assert _fused(keeps_scales=False).holds_calibration                     # SM89 keeps nothing from a frame


# ── GPU: the policy's own tables, prompt switches, the calibration artifact ──

CKPT = os.environ.get("GROOT_N17_LEROBOT_CHECKPOINT", "<ckpts>/gr00t17-lerobot-libero_10")
BASE_MODEL = os.environ.get("GROOT_N17_BASE_MODEL_PATH", "<ckpts>/GR00T-N1.7-LIBERO/libero_10")
requires_gpu_ckpt = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.path.isdir(CKPT) and os.path.isdir(BASE_MODEL)),
    reason=f"needs CUDA, the LeRobot GR00T N1.7 checkpoint at {CKPT} and its base model at {BASE_MODEL}")

TASKS = ("put the black bowl on the plate", "pick up the book and place it in the back compartment of the caddy",
         "put the black plate on the bowl")


@pytest.fixture(scope="module")
def lerobot_groot():
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.groot.modeling_groot import GrootPolicy

    cfg = PreTrainedConfig.from_pretrained(CKPT, cli_overrides=[f"--base_model_path={BASE_MODEL}", "--device=cpu"])
    policy = GrootPolicy.from_pretrained(CKPT, config=cfg).eval()
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=CKPT)
    yield policy, pre
    del policy
    gc.collect()


def _frame(pre, seed, task):
    g = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(torch.linspace(0, 1, 256), torch.linspace(0, 1, 256), indexing="ij")
    def image():
        base = torch.stack([x, y, (x + y) / 2]) * torch.rand(3, 1, 1, generator=g)
        return (base + 0.1 * torch.rand(3, 256, 256, generator=g)).clamp(0, 1)
    return pre({"observation.images.image": image(), "observation.images.wrist_image": image(),
                "observation.state": torch.rand(8, generator=g), "task": task})


def _frontends_of(policy, precision=None):
    with torch.cuda.device(0):
        return binding.build_frontend(policy, precision=precision)


@requires_gpu_ckpt
def test_the_layout_tables_are_the_policys_own_position_ids_and_rotary_embedding(lerobot_groot):
    policy, pre = lerobot_groot
    backbone = policy._groot_model.backbone
    rotary = backbone.language_model.rotary_emb.to("cuda")
    try:
        for seed, task in enumerate(TASKS):
            batch = _frame(pre, seed, task)
            model_input = {k: batch[k].cpu() for k in ("input_ids", "attention_mask", "image_grid_thw")}
            backbone._ensure_mm_token_type_ids(model_input)
            backbone._ensure_legacy_qwen3_position_ids(model_input)
            position_ids = model_input["position_ids"].to("cuda")
            if position_ids.shape[0] == 4:      # the text row goes to attention, the other three to the rope
                position_ids = position_ids[1:]
            cos, sin = rotary(torch.zeros(1, dtype=torch.float32, device="cuda"), position_ids)
            ids = batch["input_ids"][0].cpu()
            grids = [tuple(g) for g in batch["image_grid_thw"].tolist()]
            tables = binding._layout_tables(ids, grids, IMG, torch.device("cuda"))
            assert torch.equal(tables["rope_cos"], cos) and torch.equal(tables["rope_sin"], sin)
            assert torch.equal(tables["visual_pos_masks"][0], ids == IMG)
    finally:
        rotary.to("cpu")


@requires_gpu_ckpt
@pytest.mark.parametrize("batching", ["auto", "rows"])
def test_prompt_switches_come_back_to_the_same_outputs(lerobot_groot, batching):
    policy, pre = lerobot_groot
    fe = _frontends_of(policy)
    fe.lerobot_batching = batching
    batches = [_frame(pre, 0, TASKS[0]), _frame(pre, 1, TASKS[1]), _frame(pre, 2, TASKS[2])]
    noise = torch.randn(1, 40, 132, generator=torch.Generator().manual_seed(9)).cuda()
    first = binding.predict_chunk(fe, policy, batches[0], noise=noise).clone()
    other = binding.predict_chunk(fe, policy, batches[1], noise=noise).clone()
    same_layout = binding.predict_chunk(fe, policy, batches[2], noise=noise).clone()
    again = binding.predict_chunk(fe, policy, batches[0], noise=noise)
    assert torch.equal(first, again)
    assert not torch.equal(first, other)
    # TASKS[2] has TASKS[0]'s length: its own ids on the first layout's frontend
    assert batches[2]["input_ids"].shape == batches[0]["input_ids"].shape
    assert not torch.equal(same_layout, first)
    if batching == "rows":       # a frontend per prompt layout
        assert len(fe.layouts) == 2
    else:                        # one pass for the image layout, the prompts' lengths as data
        assert len(fe.batches) == 1 and len(fe.layouts) == 1
    del fe
    gc.collect()
    torch.cuda.empty_cache()


@requires_gpu_ckpt
def test_after_a_blank_warm_up_the_first_real_batch_computes_what_it_computes_cold(lerobot_groot):
    policy, pre = lerobot_groot
    real = _frame(pre, 1, TASKS[1])
    blank = dict(_frame(pre, 0, TASKS[0]))
    blank["pixel_values"] = torch.full_like(blank["pixel_values"], -1.0)
    noise = torch.randn(1, 40, 132, generator=torch.Generator().manual_seed(9)).cuda()
    outs, scales = [], []
    for warm in (False, True):
        fe = _frontends_of(policy)
        if warm:
            binding.predict_chunk(fe, policy, blank, noise=noise)
            assert fe.calibration_provisional
        outs.append(binding.predict_chunk(fe, policy, real, noise=noise).clone())
        scales.append(fe.calibration_state()["scales"])
        del fe
        gc.collect()
        torch.cuda.empty_cache()
    assert scales[0] == scales[1]
    assert torch.equal(outs[0], outs[1])


@requires_gpu_ckpt
def test_a_calibration_written_reproduces_the_outputs_in_new_frontends(lerobot_groot, tmp_path):
    policy, pre = lerobot_groot
    batches = [_frame(pre, 3, TASKS[0]), _frame(pre, 4, TASKS[1])]
    noise = torch.randn(1, 40, 132, generator=torch.Generator().manual_seed(10)).cuda()
    fe = _frontends_of(policy)
    binding.calibrate(fe, policy, batches, save_to=tmp_path / "groot.json")
    outs = [binding.predict_chunk(fe, policy, b, noise=noise).clone() for b in batches]
    state = fe.calibration_state()
    assert state["method"] == "percentile" and state["samples"] == 2
    del fe
    gc.collect()
    torch.cuda.empty_cache()
    fe = _frontends_of(policy)
    fe.load_calibration_state(binding.read_calibration(tmp_path / "groot.json"))
    assert [torch.equal(binding.predict_chunk(fe, policy, b, noise=noise), o) for b, o in zip(batches, outs)] == [True, True]
    other = dict(state, identity=dict(state["identity"], weights="0" * 64))
    with pytest.raises(ValueError, match="weights"):
        fe.load_calibration_state(other)
    del fe
    gc.collect()
    torch.cuda.empty_cache()


# ── GPU: the batched pass ─────────────────────────────────────────────

def _cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(a @ b / (a.norm() * b.norm()))


def _unmasked(bp, site):
    """``bp`` with one attention reading every row of a sample: its valid counts set to all rows, in the graph."""
    if site == "vl_self_attn":
        run = bp.attn.run

        def every_row(s, li, q_seq, *, kv_seq=None, stream=0):
            if s == "vl_self_attn":
                bp.attn.valid.fill_(bp.attn.rows)
            return run(s, li, q_seq, kv_seq=kv_seq, stream=stream)
        bp.attn.run = every_row
    else:
        dit = bp._dit

        def every_row(step, n, R, s):
            bp.dit.text_valid.fill_(R - bp.image_rows)
            return dit(step, n, R, s)
        bp._dit = every_row
    return bp


@requires_gpu_ckpt
@pytest.mark.parametrize("precision, cls", [("fp8", "GrootN17Fp8Batch"), ("nvfp4", "GrootN17Nvfp4Batch")])
def test_the_batched_pass(lerobot_groot, monkeypatch, precision, cls):
    from flash_rt.hosts.lerobot import _groot_batch as batched

    policy, pre = lerobot_groot
    fe = _frontends_of(policy, precision)
    rows = [binding.model_rows(fe, _frame(pre, seed, task))[0]
            for seed, task in ((20, TASKS[0]), (21, TASKS[1]), (22, TASKS[2]))]
    lengths = [r["key"][0] for r in rows]
    assert lengths[0] == lengths[2] < lengths[1]
    fe.calibrate_samples(rows)
    noise = torch.randn(3, 40, 132, generator=torch.Generator().manual_seed(12)).cuda()
    alone = [fe.for_row(r).infer(r["state"], aux=r["aux"], initial_noise=noise[b:b + 1],
                                 num_inference_timesteps=fe.steps)[0] for b, r in enumerate(rows)]
    bp = fe.batch_for(rows)
    assert type(bp).__name__ == cls and bp.row_invariant
    samples = [(r["aux"], r["state"]) for r in rows]

    # in the frontend's algorithms for the call's rows, one row alone at its prompt's length is the single pass bit
    # for bit (both layouts): the pass's layout, tables and kernels are the frontend's
    exact = batched.for_frontend(bp.ref, 3, bp.rows_max, row_invariant=False)
    for b in (0, 1):
        assert torch.equal(exact.run([samples[b]], noise[b:b + 1])[0], alone[b]), b
    # self-check: there, mixed lengths move a row (other GEMM algorithms, another split of the LLM's keys)
    loose = exact.run(samples, noise)
    assert not all(torch.equal(loose[b], exact.run([samples[b]], noise[b:b + 1])[0]) for b in range(3))
    del exact, loose

    # row-invariant: a row is the same bits alone, among mixed lengths and in another slot, and close to the
    # single pass on the actions the policy uses (the prompt rows' GEMM algorithms, the LLM attention in one pass
    # and on NVFP4 the DiT's tile configuration differ from the frontend's; ~1e-4 of 1 - cosine)
    out = bp.run(samples, noise)
    assert torch.equal(bp.run(samples, noise), out)
    for b in range(3):
        assert torch.equal(bp.run([samples[b]], noise[b:b + 1])[0], out[b]), b
        assert _cos(out[b, :16, :7], alone[b][:16, :7]) > 0.999, (b, _cos(out[b, :16, :7], alone[b][:16, :7]))
    turned = bp.run(samples[::-1], noise.flip(0))
    assert torch.equal(turned.flip(0), out)

    # a row reads neither the pad rows past its prompt nor the other rows
    monkeypatch.setattr(batched, "PAD_TOKEN_ID", 13)
    assert torch.equal(bp.run(samples, noise), out)
    monkeypatch.setattr(batched, "PAD_TOKEN_ID", 151643)
    other = binding.model_rows(fe, _frame(pre, 23, TASKS[1]))[0]
    swapped = bp.run([samples[0], (other["aux"], other["state"]), samples[2]], noise)
    assert torch.equal(swapped[0], out[0]) and torch.equal(swapped[2], out[2])
    assert not torch.equal(swapped[1], out[1])

    # self-checks: either attention reading every row of a sample sees the pad rows
    for site in ("vl_self_attn", "dit_text"):
        wrong = _unmasked(batched.for_frontend(bp.ref, 3, bp.rows_max), site)
        first = wrong.run(samples, noise)
        monkeypatch.setattr(batched, "PAD_TOKEN_ID", 13)
        assert not torch.equal(wrong.run(samples, noise)[0], first[0]), site
        monkeypatch.setattr(batched, "PAD_TOKEN_ID", 151643)
        del wrong

    # rows of another layout, too many rows or too long a prompt are refused
    shifted = dict(rows[0]["aux"], visual_pos_masks=torch.roll(rows[0]["aux"]["visual_pos_masks"], 1, dims=-1))
    with pytest.raises(ValueError, match="positions"):
        bp.run([(shifted, rows[0]["state"])], noise[:1])
    regrid = dict(rows[0]["aux"], grid_thw=rows[0]["aux"]["grid_thw"].flip(-1) + 1)
    with pytest.raises(ValueError, match="grid"):
        bp.run([(regrid, rows[0]["state"])], noise[:1])
    with pytest.raises(ValueError, match="samples"):
        bp.run(samples * 2, torch.cat([noise, noise]))
    short = batched.for_frontend(bp.ref, 1, lengths[1] - 1)
    with pytest.raises(ValueError, match="holds up to"):
        short.run([samples[1]], noise[1:2])
    del short

    # the calibration cannot change under a pass, which holds its reference frontend; without one it can
    state = fe.calibration_state()
    fe.batches.clear()
    fe.layouts.clear()
    gc.collect()
    with pytest.raises(RuntimeError, match="prompt"):
        fe.base.load_calibration_state(state)
    del bp, alone, swapped, out, other, samples, rows
    gc.collect()
    fe.base.load_calibration_state(state)
    torch.cuda.empty_cache()


@requires_gpu_ckpt
@pytest.mark.parametrize("precision", ["fp8", "nvfp4"])
def test_the_nk_layout(lerobot_groot, precision):
    """FP8 weights kept [N, K] (the layout a CUDA 12 cuBLASLt needs on SM120): the backbone's calibration the
    same, the frontend close to [K, N] on the actions the policy uses, the batched pass row-invariant."""
    from flash_rt.hosts._native import kernels_for
    from flash_rt.frontends._fp8_layout import kn_available

    policy, pre = lerobot_groot
    rows = None
    out = {}
    kn = kn_available(kernels_for("groot_n17"))     # a CUDA 12 cuBLASLt has no [K, N] FP8 kernels on SM120
    for layout in ("kn", "nk") if kn else ("nk",):
        with torch.cuda.device(0):
            fe = binding.build_frontend(policy, precision=precision, fp8_layout=layout)
        rows = [binding.model_rows(fe, _frame(pre, 60 + b, TASKS[b]))[0] for b in range(3)]
        fe.calibrate_samples(rows)
        noise = torch.randn(3, 40, 132, generator=torch.Generator().manual_seed(17)).cuda()
        alone = torch.stack([fe.for_row(r).infer(r["state"], aux=r["aux"], initial_noise=noise[b:b + 1],
                                                 num_inference_timesteps=fe.steps)[0] for b, r in enumerate(rows)])
        bp = fe.batch_for(rows)
        samples = [(r["aux"], r["state"]) for r in rows]
        batched = bp.run(samples, noise)
        for b in range(3):
            assert torch.equal(bp.run([samples[b]], noise[b:b + 1])[0], batched[b]), (layout, b)
        base = fe.base
        assert base.fp8_layout == layout
        assert tuple(base._llm_qkv_w[0].shape) == ((4096, 2048) if layout == "nk" else (2048, 4096))
        state = fe.calibration_state()
        out[layout] = (alone, batched, state["scales"])
        del fe, bp, base
        gc.collect()
        torch.cuda.empty_cache()
    if not kn:
        return
    # the backbone's scales are measured on its FP16 weights; the DiT's maxima on the FP8 backbone's output
    kn, nk = out["kn"][2], out["nk"][2]
    assert kn["backbone"] == nk["backbone"]
    for key, values in (kn.get("dit") or {}).items():
        for x, y in zip(values, nk["dit"][key]):
            assert abs(x - y) <= 0.05 * abs(x), (key, x, y)
    for b in range(3):
        for i in (0, 1):
            c = _cos(out["nk"][i][b, :16, :7], out["kn"][i][b, :16, :7])
            assert c > 0.999, (i, b, c)


@requires_gpu_ckpt
def test_the_nvfp4_dit_and_cross_kv_compute_a_sample_alike_at_any_number_of_samples(lerobot_groot):
    """What the NVFP4 pass adds to the backbone does not move with the number of samples: a sample's cross K/V and
    its DiT step (on the same input) are the same bits among three samples as among two, in any slot, and alone."""
    policy, pre = lerobot_groot
    fe = _frontends_of(policy, "nvfp4")
    rows = [binding.model_rows(fe, _frame(pre, 50 + b, TASKS[b]))[0] for b in range(3)]
    lengths = [r["key"][0] for r in rows]
    fe.calibrate_samples(rows)
    bp = fe.batch_for(rows)
    noise = torch.randn(3, 40, 132, generator=torch.Generator().manual_seed(15)).cuda()
    bp.run([(r["aux"], r["state"]) for r in rows], noise)        # the K/V sources of a real pass
    R, ni = max(lengths), bp.image_rows
    nt, S = R - ni, 41
    text, image = bp.ck_text[:3 * nt].clone(), bp.ck_image[:3 * ni].clone()
    h = (torch.randn(3 * S, 1536, generator=torch.Generator(device="cuda").manual_seed(16), device="cuda")
         * 0.5).to(torch.bfloat16)
    with torch.cuda.device(0), torch.cuda.stream(bp.stream):
        s = bp.stream.cuda_stream
        bp.dit.text_valid[:3].copy_(torch.tensor([L - ni for L in lengths], dtype=torch.int32))
        bp._cross_kv(3, R, s)
        kv = {name: bp.ck[name]["out"].clone() for name in ("text", "image")}
        bp.dit_h[:3 * S].copy_(h)
        bp._dit(0, 3, R, s)
        hmod = bp.hmod[:3 * S].clone()
        for b in range(3):
            pair = ((b + 1) % 3, b)                      # sample b in the second slot of two
            for slot, c in enumerate(pair):
                bp.ck_text[slot * nt:(slot + 1) * nt].copy_(text[c * nt:(c + 1) * nt])
                bp.ck_image[slot * ni:(slot + 1) * ni].copy_(image[c * ni:(c + 1) * ni])
                bp.dit_h[slot * S:(slot + 1) * S].copy_(h[c * S:(c + 1) * S])
                bp.dit.text_valid[slot:slot + 1].fill_(lengths[c] - ni)
            bp._cross_kv(2, R, s)
            assert torch.equal(bp.ck["text"]["out"][nt:2 * nt], kv["text"][b * nt:(b + 1) * nt]), b
            assert torch.equal(bp.ck["image"]["out"][ni:2 * ni], kv["image"][b * ni:(b + 1) * ni]), b
            bp._dit(0, 2, R, s)
            assert torch.equal(bp.hmod[S:2 * S], hmod[b * S:(b + 1) * S]), b
            bp.ck_text[:nt].copy_(text[b * nt:(b + 1) * nt])  # alone
            bp.ck_image[:ni].copy_(image[b * ni:(b + 1) * ni])
            bp.dit_h[:S].copy_(h[b * S:(b + 1) * S])
            bp.dit.text_valid[:1].fill_(lengths[b] - ni)
            bp._cross_kv(1, R, s)
            assert torch.equal(bp.ck["text"]["out"][:nt], kv["text"][b * nt:(b + 1) * nt]), b
            assert torch.equal(bp.ck["image"]["out"][:ni], kv["image"][b * ni:(b + 1) * ni]), b
            bp._dit(0, 1, R, s)
            assert torch.equal(bp.hmod[:S], hmod[b * S:(b + 1) * S]), b
        # self-check: the comparison sees a sample's valid text rows (one too few changes its step)
        bp.dit.text_valid[1:2].fill_(lengths[b] - ni - 1)
        bp.dit_h[S:2 * S].copy_(h[b * S:(b + 1) * S])
        bp._dit(0, 2, R, s)
        assert not torch.equal(bp.hmod[S:2 * S], hmod[b * S:(b + 1) * S])
    bp.stream.synchronize()
    del fe, bp
    gc.collect()
    torch.cuda.empty_cache()


def _frames(pre, specs):
    """One preprocessed batch of several frames (LeRobot pads the prompts on the left)."""
    obs = []
    for seed, task in specs:
        g = torch.Generator().manual_seed(seed)
        y, x = torch.meshgrid(torch.linspace(0, 1, 256), torch.linspace(0, 1, 256), indexing="ij")

        def image():
            base = torch.stack([x, y, (x + y) / 2]) * torch.rand(3, 1, 1, generator=g)
            return (base + 0.1 * torch.rand(3, 256, 256, generator=g)).clamp(0, 1)
        obs.append((image(), image(), torch.rand(8, generator=g)))
    return pre({"observation.images.image": torch.stack([o[0] for o in obs]),
                "observation.images.wrist_image": torch.stack([o[1] for o in obs]),
                "observation.state": torch.stack([o[2] for o in obs]), "task": [t for _, t in specs]})


@requires_gpu_ckpt
def test_predict_chunk_batches_rows_of_one_image_layout(lerobot_groot):
    policy, pre = lerobot_groot
    fe = _frontends_of(policy)
    specs = [(30 + b, TASKS[b % 2]) for b in range(3)]
    batch = _frames(pre, specs)
    noise = torch.randn(3, 40, 132, generator=torch.Generator().manual_seed(13)).cuda()
    fe.calibrate_samples(binding.model_rows(fe, batch))
    out = binding.predict_chunk(fe, policy, batch, noise=noise)
    assert len(fe.batches) == 1
    bp = next(iter(fe.batches.values()))
    direct = bp.run([(r["aux"], r["state"]) for r in binding.model_rows(fe, batch)], noise)[:, :16, :7]
    assert torch.equal(out, direct)
    for b, spec in enumerate(specs):            # one row: the same bits as in the batch
        assert torch.equal(binding.predict_chunk(fe, policy, _frames(pre, [spec]), noise=noise[b:b + 1])[0], out[b])
    fe.lerobot_batching = "rows"
    each = binding.predict_chunk(fe, policy, batch, noise=noise)
    for b, spec in enumerate(specs):
        alone = binding.predict_chunk(fe, policy, _frames(pre, [spec]), noise=noise[b:b + 1])
        assert torch.equal(each[b], alone[0]), b
        # the 16x7 actions: ~0.9999 here (the bit-level checks are the pass's own test)
        assert _cos(out[b], each[b]) > 0.999, (b, _cos(out[b], each[b]))
    del fe, bp
    gc.collect()
    torch.cuda.empty_cache()


@requires_gpu_ckpt
def test_the_nvfp4_tier_holds_its_cross_kv_scales_and_shares_its_weights(lerobot_groot, tmp_path):
    policy, pre = lerobot_groot
    batches = [_frame(pre, 40, TASKS[0]), _frame(pre, 41, TASKS[1])]
    noise = torch.randn(1, 40, 132, generator=torch.Generator().manual_seed(14)).cuda()
    with torch.cuda.device(0):
        fe = binding.build_frontend(policy, precision="nvfp4", batching="rows")
    binding.calibrate(fe, policy, batches, save_to=tmp_path / "nvfp4.json")
    state = fe.calibration_state()
    held = state["scales"]["cross_kv"]
    assert set(held) == {"text", "image"} and state["identity"]["frontend"] == "GrootN17TorchFrontendRtxFP4"
    outs = [binding.predict_chunk(fe, policy, b, noise=noise).clone() for b in batches]
    fe.lerobot_batching = "auto"
    passed = [binding.predict_chunk(fe, policy, b, noise=noise).clone() for b in batches]
    forks = list(fe.layouts.values())
    assert len(forks) == 2 and forks[0]._dit_nvfp4_sites is forks[1]._dit_nvfp4_sites
    for name in ("text", "image"):
        expected = (torch.tensor([held[name]], dtype=torch.float32, device="cuda") / 448.0).clamp_min(1e-12)
        for f in forks:
            group = f._ck_nvfp4["groups"][name]
            assert torch.equal(group["a_gs"], expected), name
            assert group["w"] is forks[0]._ck_nvfp4["groups"][name]["w"]
    del fe, forks
    gc.collect()
    torch.cuda.empty_cache()
    with torch.cuda.device(0):
        fe = binding.build_frontend(policy, precision="nvfp4", batching="rows")
    without = dict(state, scales={k: v for k, v in state["scales"].items() if k != "cross_kv"})
    with pytest.raises(ValueError, match="cross K/V"):
        fe.load_calibration_state(without)
    fe.load_calibration_state(binding.read_calibration(tmp_path / "nvfp4.json"))
    assert [torch.equal(binding.predict_chunk(fe, policy, b, noise=noise), o) for b, o in zip(batches, outs)] == [True] * 2
    fe.lerobot_batching = "auto"
    assert [torch.equal(binding.predict_chunk(fe, policy, b, noise=noise), o) for b, o in zip(batches, passed)] == [True] * 2
    del fe
    gc.collect()
    torch.cuda.empty_cache()


@requires_gpu_ckpt
def test_the_bits_do_not_depend_on_the_loop_around_the_call(lerobot_groot):
    """The first call from a thread, under inference mode and autocast, then plain ones: LeRobot's loops do all three."""
    import threading

    policy, pre = lerobot_groot
    frames = [{k: v.cuda() if torch.is_tensor(v) else v for k, v in _frame(pre, seed, TASKS[1]).items()} for seed in (51, 53)]
    noise = torch.randn(1, 40, 132, generator=torch.Generator().manual_seed(15)).cuda()

    def chunks():
        return [policy.predict_action_chunk(frame, noise=noise).clone() for frame in frames]

    def loop():
        with torch.inference_mode(), torch.autocast("cuda"):
            under.extend(chunks())

    policy.cuda()
    try:
        binding.attach(policy, precision="nvfp4", sample_batch=frames)
        under = []
        thread = threading.Thread(target=loop)
        thread.start()
        thread.join()
        with torch.no_grad():
            plain = chunks()
        assert len(under) == 2 and all(torch.equal(a, b) for a, b in zip(under, plain))
        binding.detach(policy)
    finally:
        policy.cpu()
        torch.cuda.empty_cache()


@requires_gpu_ckpt
def test_the_fused_tier(lerobot_groot, tmp_path):
    from flash_rt.hosts.lerobot._groot_fused import HostFusedMixin

    policy, pre = lerobot_groot
    try:
        import flash_rt.flash_rt_kernels as fvk
    except ImportError:
        pytest.skip("needs the native extensions")
    if not (hasattr(fvk, "groot_n17_fused_kernels") or hasattr(fvk, "fused_sm89_kernels")):
        pytest.skip("needs a build with the fused GR00T N1.7 kernels")
    # Pictures where no precision is near closing or opening the gripper: on others (seeds 50 and 52)
    # rounding alone turns one step of it over, in any tier.
    batches = [_frame(pre, 51, TASKS[1]), _frame(pre, 53, TASKS[3 % len(TASKS)])]
    noise = torch.randn(1, 40, 132, generator=torch.Generator().manual_seed(15)).cuda()
    fe = _frontends_of(policy, "fused")
    assert isinstance(fe.base, HostFusedMixin)
    binding.calibrate(fe, policy, batches, save_to=tmp_path / "fused.json")
    outs = [binding.predict_chunk(fe, policy, b, noise=noise).clone() for b in batches]
    first, second = fe.layouts.values()
    assert first._weights_held is second._weights_held
    del first, second, fe
    gc.collect()
    torch.cuda.empty_cache()
    policy.cuda()
    try:
        for b, out in zip(batches, outs):
            b = {k: v.cuda() if torch.is_tensor(v) else v for k, v in b.items()}
            with torch.no_grad():
                own = policy.predict_action_chunk(b, noise=noise)[:, :out.shape[1], :out.shape[2]]
            assert _cos(out, own) > 0.998
    finally:
        policy.cpu()
        torch.cuda.empty_cache()
    fe = _frontends_of(policy, "fused")
    fe.load_calibration_state(binding.read_calibration(tmp_path / "fused.json"))
    again = [binding.predict_chunk(fe, policy, b, noise=noise) for b in reversed(batches)][::-1]
    assert [torch.equal(a, o) for a, o in zip(again, outs)] == [True, True]
    del fe
    gc.collect()
    torch.cuda.empty_cache()
