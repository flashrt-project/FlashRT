"""LeRobot's MolmoAct2 on the native pipeline (:mod:`flash_rt.hosts.lerobot.molmoact2`).

On the CPU: what is refused, what the binding hands the frontend. With ``MOLMOACT2_LEROBOT_CHECKPOINT`` (a directory
holding a MolmoAct2 checkpoint of LeRobot's whose config names the base model's directory), LeRobot and an SM120 GPU:
its actions against the policy's own.
"""

import json
import os
import pathlib
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flash_rt.hosts.lerobot import _attach  # noqa: E402
from flash_rt.hosts.lerobot import molmoact2 as binding  # noqa: E402

CKPT = os.environ.get("MOLMOACT2_LEROBOT_CHECKPOINT", "")
FRAMES = pathlib.Path(__file__).resolve().parents[1] / "examples/thor/assets/pi05_libero.npz"
PATCH, START, END, EOS = 154626, 154624, 154625, 151645
ROWS, WIDTH = 10, 7


def _policy(part="", hf=None, mode="continuous", steps=None, rtc=False, **changes):
    """A policy of the released shape; ``hf`` changes ``part`` of the model's config, ``changes`` the policy's."""
    model = {name: types.SimpleNamespace(**values) for name, values in binding._MODEL.items() if name}
    config = types.SimpleNamespace(**binding._MODEL[""], **model, flow_matching_num_steps=10, image_patch_id=PATCH,
                                   num_state_tokens=256, state_token_start_id=151675)
    for name, value in (hf or {}).items():
        setattr(getattr(config, part) if part else config, name, value)
    values = {"type": "molmoact2", "use_peft": False, "chunk_size": ROWS, "n_action_steps": ROWS,
              "num_inference_steps": steps, "inference_action_mode": mode, "image_features": {"a": 0, "b": 0},
              "image_keys": [],
              "action_feature": types.SimpleNamespace(shape=(WIDTH,)), **changes}
    weight = types.SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16))
    flow_sees = lambda *, input_ids, attention_mask: attention_mask & (input_ids != EOS)  # noqa: E731
    return types.SimpleNamespace(
        config=types.SimpleNamespace(**values), model=types.SimpleNamespace(), _checkpoint_action_mode="both",
        _hf_model=lambda: types.SimpleNamespace(config=config), _rtc_enabled=lambda: rtc,
        _resolve_inference_action_mode=lambda asked: asked or mode, _encoder_attention_mask_for_action_expert=flow_sees,
        _action_expert=lambda: types.SimpleNamespace(action_embed=weight),
        _rollout_generator_for_inputs=lambda batch, *, batch_size, device: torch.Generator(device).manual_seed(5))


@pytest.mark.parametrize("changes, message", [
    ({}, None),
    ({"mode": None}, None),                                 # LeRobot's own error, when a chunk is asked for
    ({"chunk_size": 32}, None),
    ({"type": "pi05"}, "policy type 'pi05'"),
    ({"mode": "discrete"}, "inference_action_mode 'discrete'"),
    ({"chunk_size": 50}, "chunk_size 50"),
    ({"steps": 24}, "num_inference_steps 24"),
    ({"rtc": True}, None),
    ({"image_features": {"a": 0, "b": 0, "c": 0}}, None),
    ({"image_keys": ["a"]}, None),
    ({"image_features": {}}, "no camera"),
    ({"part": "text_config", "hf": {"num_hidden_layers": 28}}, "text_config num_hidden_layers 28"),
    ({"part": "adapter_config", "hf": {"hidden_act": "gelu"}}, "adapter_config hidden_act 'gelu'"),
    ({"hf": {"action_expert_depth_gate": True}}, "action_expert_depth_gate True"),
])
def test_the_model_the_pipeline_computes(changes, message):
    if message is None:
        return binding.check_supported(_policy(**changes))
    with pytest.raises(binding.Unsupported, match=message):
        binding.check_supported(_policy(**changes))


def test_every_tier_offered_names_its_native_precision():
    assert tuple(binding.TIERS) == binding.HARDWARE["rtx_sm120"]["tiers"]
    assert binding.resolve_tier(None, "rtx_sm120") == "nvfp4_fp8"
    with pytest.raises(binding.Unsupported, match="'fp8' on rtx_sm120"):
        binding.resolve_tier("fp8", "rtx_sm120")


def test_a_calibration_of_another_tier_is_refused(frontend_module):
    def frontend(nvfp4, fp8):
        out = object.__new__(frontend_module.HostMolmoAct2Mixin)
        out.precision, out.num_steps, out._host_stats, out._digest = "nvfp4", 10, (ROWS, WIDTH), "d"
        out._nvfp4, out._fp8, out._skinny, out._scales, out._how = nvfp4, fp8, {}, {"a": 1.0}, {}
        return out

    state = json.loads(json.dumps(frontend({"txt": 0, "vis": 0}, {}).calibration_state()))
    with pytest.raises(ValueError, match="quantized"):
        frontend({"txt": 0}, {"vis": 0}).load_calibration_state(state)


def test_attach_drops_the_graphs_the_policy_captured(monkeypatch):
    """They hold the addresses of weights that move."""
    policy, order = _policy(), []
    flow, depth = types.SimpleNamespace(action_flow_graph="g"), types.SimpleNamespace(graph="g")
    model = types.SimpleNamespace(config=policy._hf_model().config, depth_decode_cuda_graph_manager=depth)
    policy._hf_model, policy._backbone = lambda: model, lambda: types.SimpleNamespace(action_cuda_graph_manager=flow)
    monkeypatch.setattr(_attach, "attach", lambda *a, **k: order.append((flow.action_flow_graph, depth.graph)))
    binding.attach(policy)
    assert order == [(None, None)]


def test_the_scales_are_held_with_room(frontend_module, monkeypatch):
    """Of one sample the largest value, of several their percentile, each twice as large."""
    class Scale:
        value = 0.0

        def zero_(self):
            self.value = 0.0

        def download_new(self, shape, dtype):
            return np.full(shape, self.value, dtype)

    class Pipeline(types.SimpleNamespace):
        def run_pipeline(self, stream):
            for name, value in self.sample.items():
                self.fp8_scales.setdefault(name, Scale()).value = value

    out = object.__new__(frontend_module.HostMolmoAct2Mixin)
    out.precision, out._scales, out._room = "nvfp4", None, 704
    out.pipeline = Pipeline(fp8_scales={}, lay_out=lambda layout: None)
    out._drop_layouts, out._new_layout = lambda: None, lambda prompt: None
    out._write = lambda ids, patches, noise: setattr(out.pipeline, "sample", patches)
    out._install = lambda scales: setattr(out, "_scales", scales)
    monkeypatch.setattr(frontend_module.HostMolmoAct2Mixin, "_stream_int", 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    samples = [types.SimpleNamespace(prompt=types.SimpleNamespace(ids=()), patches=values, noise=None)
               for values in ({"a": 1.0, "b": 3.0}, {"a": 2.0, "b": 0.5})]
    out.calibrate_samples(samples[:1])
    assert out._scales == {"a": 2.0, "b": 6.0} and out._how["method"] == "single_sample"
    out.calibrate_samples(samples, percentile=100.0)
    assert out._scales == {"a": 4.0, "b": 6.0} and out._how["samples"] == 2


def test_the_policys_own_lora_layers_are_merged_into_its_model(monkeypatch):
    """With ``train_mode_vlm="lora"`` the policy wraps its model itself."""
    peft = pytest.importorskip("peft")
    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    x = torch.randn(4, 8)
    wrapped = peft.get_peft_model(model, peft.LoraConfig(r=2, target_modules=["0"], init_lora_weights=False)).eval()
    policy, own = _policy(), wrapped(x)
    policy.model = wrapped
    policy._backbone = lambda: None
    with pytest.raises(binding.Unsupported, match="LoRA layers"):
        binding.build_frontend(policy)
    monkeypatch.setattr(_attach, "attach", lambda module, policy, *a, **k: policy)
    assert type(binding.attach(policy).model) is torch.nn.Sequential
    assert torch.allclose(policy.model(x), own, atol=1e-6)


def _batch(paddings=(0, 3), between=4, picture=binding.PICTURE, views=2):
    """A prompt: a first token (the end token's id), the pictures with ``between`` tokens between them, text with an
    end token in it. Each row is padded on the left."""
    image = [START] + [PATCH] * (picture - 2) + [END]
    tokens = [EOS, 11, 12] + image + ([20 + i for i in range(between)] + image) * (views - 1) + [31, 32, EOS, 33, 34]
    marked = [t in (START, PATCH, END) for t in tokens]
    width, rows = len(tokens) + max(paddings), len(paddings)
    fill = lambda values, pad: torch.tensor([[pad] * (width - len(values) - 0) + values for _ in paddings])  # noqa: E731
    ids, types_, kept = fill(tokens, 0), fill(marked, False), torch.zeros(rows, width, dtype=torch.long)
    for row, padding in enumerate(paddings):
        ids[row], types_[row] = 0, False
        ids[row, padding:padding + len(tokens)] = torch.tensor(tokens)
        types_[row, padding:padding + len(tokens)] = torch.tensor(marked)
        kept[row, padding:padding + len(tokens)] = 1
    return {"input_ids": ids, "attention_mask": kept, "token_type_ids": types_,
            "pixel_values": torch.arange(float(views * rows))[:, None, None].expand(-1, *binding.PATCHES) / 255 * 2 - 1,
            "image_grids": torch.tensor([binding.GRID] * (views * rows)),
            "action_dim_is_pad": torch.tensor([[i >= WIDTH for i in range(32)]] * rows)}


@pytest.fixture
def frontend_module():
    """The names of the frontend's module the binding needs; the module itself loads the CUDA runtime."""
    try:
        from flash_rt.hosts.lerobot import _molmoact2_frontend
    except (ImportError, OSError, RuntimeError) as exc:
        pytest.skip(f"needs the CUDA runtime: {exc}")
    return _molmoact2_frontend


def test_a_prompt_is_its_tokens_without_the_padding_its_pictures_and_what_the_flow_does_not_see(frontend_module):
    first, second = binding.prompts(_policy(), _batch())
    size = binding.PICTURE
    assert first.ids.tolist() == second.ids.tolist() and first.ids[0] == EOS
    assert first.pictures == second.pictures == ((3, 3 + size), (7 + size, 7 + 2 * size))
    assert first.hidden == (0, 9 + 2 * size)
    assert len(first.ids) == 12 + 2 * size


@pytest.mark.parametrize("changes, message", [
    ({"between": 0}, "row 0 has pictures at tokens"),
    ({"picture": 100}, "row 0 has pictures at tokens"),
    ({"views": 3}, "the pipeline takes 2 of 198 tokens"),
])
def test_a_prompt_the_pipeline_does_not_take_is_refused(frontend_module, changes, message):
    with pytest.raises(binding.Unsupported, match=message):
        binding.prompts(_policy(), _batch(**changes))


class _Frontend:
    num_steps, holds_calibration, calibration_provisional = 10, True, False

    def __init__(self):
        self.calls, self.samples = [], None

    def predict(self, prompt, patches, noise, guidance=None):
        self.calls.append((len(prompt.ids), tuple(patches.shape), round(float((patches[0, 0] + 1) / 2 * 255), 3)))
        return noise

    def calibrate_samples(self, samples, **_):
        self.samples, self.holds_calibration = samples, True

    def calibration_state(self):
        return {"scales": {}}


def test_each_row_runs_with_its_own_prompt_pictures_and_noise(frontend_module):
    frontend, noise = _Frontend(), torch.randn(2, ROWS, 32)
    out = binding.predict_chunk(frontend, _policy(n_action_steps=8), _batch(), noise=noise)
    assert out.dtype == torch.float32 and torch.equal(out, noise[:, :8, :WIDTH])
    assert noise[..., WIDTH:].abs().sum() > 0                                  # the caller's noise is left alone
    size = 12 + 2 * binding.PICTURE
    assert frontend.calls == [(size, (1458, 588), 0.0), (size, (1458, 588), 2.0)]
    three = _policy(image_features=dict.fromkeys("abc"))
    binding.predict_chunk(frontend, three, _batch(views=3), noise=noise)
    assert frontend.calls[2:] == [(size + 4 + binding.PICTURE, (2187, 588), first) for first in (0.0, 3.0)]
    drawn = binding.predict_chunk(frontend, _policy(), _batch())
    expected = torch.randn(2, ROWS, 32, generator=torch.Generator().manual_seed(5), dtype=torch.bfloat16)
    assert torch.equal(drawn, expected[..., :WIDTH].float())


def test_the_first_batch_calibrates_and_a_blank_one_only_for_now(frontend_module):
    frontend = _Frontend()
    frontend.holds_calibration = False
    blank = {**_batch(), "pixel_values": torch.zeros(4, *binding.PATCHES)}
    binding.predict_chunk(frontend, _policy(), blank)
    assert frontend.calibration_provisional and len(frontend.samples) == 2
    binding.predict_chunk(frontend, _policy(), _batch())
    assert not frontend.calibration_provisional
    noises = [sample.noise for sample in frontend.samples]
    assert not torch.equal(*noises) and all(noise[:, WIDTH:].abs().sum() == 0 for noise in noises)
    binding.calibrate(frontend, _policy(), [_batch()])
    assert all(torch.equal(sample.noise, noise) for sample, noise in zip(frontend.samples, noises))


@pytest.mark.parametrize("batch, kwargs, message", [
    ({"image_grids": torch.tensor([[14, 14, 27, 27]] * 4)}, {}, "14, 14, 27, 27"),
    ({"pixel_values": torch.zeros(6, *binding.PATCHES)}, {}, r"pictures of \(6, 729, 588\)"),
    ({"token_type_ids": None}, {}, "a batch without token_type_ids"),
    ({"pixel_values_videos": torch.zeros(1)}, {}, "video frames"),
    ({"action_dim_is_pad": torch.zeros(2, 32, dtype=torch.bool)}, {}, "action_dim_is_pad"),
    ({}, {"noise": torch.zeros(2, 30, 32)}, "noise shaped"),
    ({}, {"num_steps": 4}, "num_steps 4; the frontend was built for 10"),
    ({}, {"inference_action_mode": "discrete"}, "inference_action_mode 'discrete'"),
    ({}, {"enable_depth": True}, "enable_depth"),
])
def test_what_the_pipeline_does_not_take_is_refused_by_name(frontend_module, batch, kwargs, message):
    frontend = _Frontend()
    with pytest.raises(binding.Unsupported, match=message):
        binding.predict_chunk(frontend, _policy(), {**_batch(), **batch}, **kwargs)
    assert frontend.calls == []


def test_the_pictures_go_to_the_levels_of_the_camera():
    levels = torch.arange(256.0)
    pixels = levels / 255 * 2 - 1
    assert torch.equal(binding.patches(pixels + 1e-3), binding.patches(pixels))
    assert torch.allclose(binding.patches(pixels), pixels, atol=1e-6)


def test_the_rows_the_flow_sees_fill_the_places_of_the_others(frontend_module, monkeypatch):
    monkeypatch.setattr(frontend_module, "CudaBuffer", types.SimpleNamespace(from_numpy=lambda values: values))
    layout = lambda hidden: frontend_module.HostMolmoAct2Mixin._new_layout(  # noqa: E731
        None, frontend_module.Prompt(range(20), ((3, 6), (8, 11)), hidden))
    assert (layout((0, 14)).context, layout((0, 14)).moves) == (18, [(0, 18), (14, 19)])
    assert (layout((0, 19)).context, layout((0, 19)).moves) == (18, [(0, 18)])      # a hidden row at the end is left out
    assert (layout(()).context, layout(()).moves) == (20, [])


def test_the_native_frontend_and_pipeline_are_made_for_the_policy_s_cameras(frontend_module, monkeypatch):
    given, made = {}, {}

    class Native(frontend_module.native_module.MolmoAct2TorchFrontendRtx):
        def __init__(self, root, **kwargs):
            given.update(kwargs)
            self.precision, self.device, self.num_views, self._vis_fused_layers = "bf16", "cpu", kwargs["num_views"], {0}

        def set_prompt(self, task):
            ids, _, pictures = self._prompt_ids(task, None)
            self.pipeline = types.SimpleNamespace(weights={"w": 1}, S=len(ids), num_steps=given["num_steps"], use_fp8=False,
                                                  act_dim=7, horizon=ROWS, num_views=len(pictures))

    monkeypatch.setattr(frontend_module, "HostPipeline", lambda gemm, fvk, fa2, weights, **sizes: made.update(
        sizes, weights=weights))
    monkeypatch.setattr(frontend_module.native_module, "fvk", types.SimpleNamespace(GemmRunner=lambda: None))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    frontend_module.host_frontend_class(Native)(
        {}, **binding.TIERS["nvfp4"], action_rows=ROWS, action_dim=7, num_steps=4, tokens={}, num_views=4)
    assert given == {"precision": "nvfp4", "nvfp4_scope": "tvp", "num_steps": 4, "num_views": 4}
    assert made == {"prompt_len": frontend_module.CONTEXT_MAX, "num_steps": 4, "use_fp8": False, "act_dim": 7,
                    "action_horizon": ROWS, "vis_fused": True, "num_views": 4, "weights": {"w": 1}}


# ── on the GPU ────────────────────────────────────────────────────────

requires_gpu_ckpt = pytest.mark.skipif(not (CKPT and torch.cuda.is_available()),
                                       reason="MOLMOACT2_LEROBOT_CHECKPOINT and a GPU")


@requires_gpu_ckpt
def test_against_the_policys_own_actions(tmp_path):
    import lerobot.policies.molmoact2  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy

    config = PreTrainedConfig.from_pretrained(CKPT)
    config.device, config.pretrained_path = "cuda", CKPT
    policy = MolmoAct2Policy.from_pretrained(CKPT, config=config).eval()
    packing = {"checkpoint_path": config.checkpoint_path, "discrete_action_tokenizer": config.discrete_action_tokenizer}
    pre, _ = make_pre_post_processors(config, pretrained_path=CKPT, preprocessor_overrides={
        "device_processor": {"device": "cuda"}, "molmoact2_pack_inputs": packing})
    # Frames of a robot: on drawn pictures the policy's own gripper closes a step earlier or later when the pixels are
    # one grey level off. On these its own actions then stay within cosine 0.9995.
    g, tasks = torch.Generator().manual_seed(0), ("put the bowl on the plate", "open the top drawer", "open the drawer")
    main, wrist = config.image_features
    with np.load(FRAMES) as frames:
        rows = [{main: frames[f"img_{i}"], wrist: frames[f"wrist_{i}"], "observation.state": frames[f"state_{i}"]}
                for i in range(3)]
    rows = [{name: torch.from_numpy(value.transpose(2, 0, 1) / np.float32(255) if value.ndim == 3 else value)
             for name, value in row.items()} for row in rows]
    batch = lambda which: pre({**{name: torch.stack([rows[i][name] for i in which]) for name in rows[0]},  # noqa: E731
                               "task": [tasks[i] for i in which]})
    noise = torch.randn(3, config.chunk_size, 32, generator=g).cuda()
    own = [policy.predict_action_chunk(batch([i]), noise=noise[i:i + 1]) for i in range(3)]
    for tier in binding.TIERS:
        saved = tmp_path / f"{tier}.json"
        options = {} if tier == "bf16" else {"calibration": saved, "sample_batch": [batch([i]) for i in range(3)]}
        binding.attach(policy, precision=tier, **options)
        ours = [policy.predict_action_chunk(batch([i]), noise=noise[i:i + 1]) for i in range(3)]
        cos = [torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0).item() for a, b in zip(ours, own)]
        assert min(cos) > {"nvfp4_fp8": 0.99, "nvfp4": 0.98, "bf16": 0.9999}[tier], (tier, cos)
        together = policy.predict_action_chunk(batch([0, 1, 2]), noise=noise)
        assert all(torch.equal(together[i], ours[i][0]) for i in range(3))
        if tier != "bf16":
            frontend, state = policy._flashrt_frontend, json.loads(saved.read_text())
            frontend.load_calibration_state(state)
            assert torch.equal(policy.predict_action_chunk(batch([1]), noise=noise[1:2]), ours[1])
            state["identity"]["num_steps"] += 1
            with pytest.raises(ValueError, match="num_steps"):
                frontend.load_calibration_state(state)
            del frontend
        binding.detach(policy)
    assert torch.equal(policy.predict_action_chunk(batch([1]), noise=noise[1:2]), own[1])
    assert _attach.detach(policy) is policy
