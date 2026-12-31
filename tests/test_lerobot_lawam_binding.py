"""LeRobot's LaWAM on the native pipeline (:mod:`flash_rt.hosts.lerobot.lawam`).

On the CPU: what is refused, what the binding hands the frontend. With ``LAWAM_LEROBOT_CHECKPOINT`` (a directory
holding a LaWAM checkpoint of LeRobot's), LeRobot and an SM120 GPU: its actions against the policy's own.
"""

import json
import os
import types

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hosts.lerobot import lawam as binding  # noqa: E402

CKPT = os.environ.get("LAWAM_LEROBOT_CHECKPOINT", "")
IMAGE, PAD, HOLE = 151655, 0, 7


def _policy(horizon=8, **changes):
    values = {**binding._CONFIG, "type": "lawam", "action_horizon": horizon, "chunk_size": 50, "embodiment_id": 25,
              "lam_image_hw": [256, 256], "flow_num_target_vision_tokens": 0, "primary_image_features": ["a"],
              "wrist_image_features": ["b"], "base_vlm": "vlm", "use_peft": False, **changes}
    config = types.SimpleNamespace(**values, action_feature=types.SimpleNamespace(shape=(7,)))
    text = types.SimpleNamespace(hidden_size=2048, num_attention_heads=16, num_key_value_heads=8, head_dim=128,
                                 intermediate_size=6144)
    vision = types.SimpleNamespace(depth=24, hidden_size=1024, num_heads=16, intermediate_size=4096, patch_size=16,
                                   spatial_merge_size=2, deepstack_visual_indexes=[5, 11, 17])
    vlm = types.SimpleNamespace(config=types.SimpleNamespace(text_config=text, vision_config=vision),
                                model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[None] * 16)))
    flow = types.SimpleNamespace(config=types.SimpleNamespace(num_inference_steps=10), _compute_dtype=lambda: torch.float32)
    backend = types.SimpleNamespace(vlm=vlm, flow=flow)
    return types.SimpleNamespace(config=config, model=types.SimpleNamespace(policy_backend=backend))


@pytest.mark.parametrize("changes, message", [
    ({}, None),
    ({"horizon": 24}, None),
    ({"horizon": 32}, "action_horizon 32"),
    ({"type": "pi05"}, "policy type 'pi05'"),
    ({"flow_use_state": True}, "flow_use_state"),
    ({"flow_num_layers": 12}, "flow_num_layers"),
    ({"wrist_image_features": []}, None),
    ({"wrist_image_features": ["b", "c"]}, None),
    ({"flow_num_target_vision_tokens": 32}, "future tokens"),
])
def test_the_model_the_pipeline_computes(changes, message):
    if message is None:
        return binding.check_supported(_policy(**changes))
    with pytest.raises(binding.Unsupported, match=message):
        binding.check_supported(_policy(**changes))


def test_the_flow_of_the_default_tier_keeps_its_own_rows():
    policy = _policy(horizon=8)
    assert binding.native_config(policy, "w8a16")["action_horizon"] == 24
    config = binding.native_config(policy, "bf16")
    assert (config["action_horizon"], config["flow_num_inference_steps"], config["embodiment_id"]) == (8, 10, 25)
    json.dumps(config)
    assert set(binding.TIERS) == set(binding.HARDWARE["rtx_sm120"]["tiers"])


def _batch(rows=2, robot=25, side=256, grid=16, padding=3):
    """Prompts of one length, the second row's padded on the left."""
    length = 40
    ids = torch.arange(1000, 1000 + length).repeat(rows, 1)
    act, flow = torch.zeros(rows, length, dtype=torch.bool), torch.zeros(rows, length, dtype=torch.bool)
    act[:, 20:28] = flow[:, 30:38] = True
    ids[act | flow] = HOLE
    kept = torch.ones(rows, length, dtype=torch.long)
    kept[1:, :padding] = 0
    return {"input_ids": ids, "attention_mask": kept, "act_placeholder_mask": act, "flow_placeholder_mask": flow,
            "image_grid_thw": torch.tensor([[1, grid, grid]] * (2 * rows)), "action_hz": torch.full((rows,), 20.0),
            "pixel_values": torch.arange(rows * 512.0)[:, None].expand(-1, 1536),
            "primary_image": torch.zeros(rows, 3, side, side), "embodiment_id": torch.full((rows,), robot)}


def test_a_prompt_is_its_tokens_without_the_padding_and_the_places_of_the_queries():
    first, second = binding.prompts(_batch())
    assert len(first) == 40 and second == first[3:]
    assert [i for i, token in enumerate(first) if token == -1] == [*range(20, 28), *range(30, 38)]
    assert HOLE not in first and first[0] == 1000


class _Frontend:
    num_views = 2

    def __init__(self):
        self.calls = []

    def predict(self, ids, patches, picture, noise, hz):
        self.calls.append((len(ids), tuple(patches.shape), float(patches[0, 0]), tuple(picture.shape), hz))
        return noise[:8]


def test_each_row_runs_with_its_own_prompt_and_pictures():
    frontend, noise = _Frontend(), torch.randn(2, 50, 32)
    out = binding.predict_chunk(frontend, _policy(), _batch(), noise=noise)
    assert torch.equal(out, noise[:, :8, :7])
    assert frontend.calls == [(40, (512, 1536), 0.0, (3, 256, 256), 20.0), (37, (512, 1536), 512.0, (3, 256, 256), 20.0)]
    assert binding.predict_chunk(frontend, _policy(), _batch()).shape == (2, 8, 7)


@pytest.mark.parametrize("batch, kwargs, message", [
    (dict(side=224), {}, "224"),
    (dict(grid=14), {}, "14"),
    (dict(robot=3), {}, r"embodiment_id \[3\]"),
    ({}, {"noise": torch.zeros(2, 8, 32)}, "noise shaped"),
    ({}, {"prev_chunk_left_over": 1}, "prev_chunk_left_over"),
])
def test_what_the_pipeline_does_not_take_is_refused_by_name(batch, kwargs, message):
    frontend = _Frontend()
    with pytest.raises(binding.Unsupported, match=message):
        binding.predict_chunk(frontend, _policy(), _batch(**batch), **kwargs)
    assert frontend.calls == []


def test_a_prompt_without_the_places_of_the_queries_is_refused():
    batch = _batch()
    batch["flow_placeholder_mask"][1, 37] = False
    with pytest.raises(binding.Unsupported, match="row 1 has places for 8 action and 7 flow queries"):
        binding.predict_chunk(_Frontend(), _policy(), batch)


# ── on the GPU ────────────────────────────────────────────────────────

requires_gpu_ckpt = pytest.mark.skipif(not (CKPT and torch.cuda.is_available()), reason="LAWAM_LEROBOT_CHECKPOINT and a GPU")


@requires_gpu_ckpt
def test_against_the_policys_own_actions():
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.lawam.modeling_lawam import LaWAMPolicy

    config = PreTrainedConfig.from_pretrained(CKPT)
    config.device = "cuda"
    policy = LaWAMPolicy.from_pretrained(CKPT, config=config).eval()
    pre, _ = make_pre_post_processors(config, pretrained_path=CKPT,
                                      preprocessor_overrides={"device_processor": {"device": "cuda"}})
    g = torch.Generator().manual_seed(0)
    ramp = torch.linspace(0, 1, 256).expand(3, 256, 256)
    tasks = ("put the bowl on the plate", "open the top drawer and put the bowl inside", "open the drawer")
    cameras = [*config.primary_image_features, *config.wrist_image_features]
    rows = [{camera: ramp * torch.rand(3, 1, 1, generator=g) for camera in cameras} for _ in tasks]
    batch = lambda which: pre({**{c: torch.stack([rows[i][c] for i in which]) for c in cameras},  # noqa: E731
                               "observation.state": torch.zeros(len(which), 8), "task": [tasks[i] for i in which]})
    noise = torch.randn(3, config.chunk_size, 32, generator=g).cuda()
    own = [policy.predict_action_chunk(batch([i]), noise=noise[i:i + 1]).float() for i in range(3)]
    for tier in ("bf16", "w8a16"):
        binding.attach(policy, precision=tier)
        ours = [policy.predict_action_chunk(batch([i]), noise=noise[i:i + 1]) for i in range(3)]
        cos = [torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0).item() for a, b in zip(ours, own)]
        assert min(cos) > 0.995, (tier, cos)
        together = policy.predict_action_chunk(batch([0, 1, 2]), noise=noise)
        assert all(torch.equal(together[i], ours[i][0]) for i in range(3))
        binding.detach(policy)
    assert torch.equal(policy.predict_action_chunk(batch([1]), noise=noise[1:2]).float(), own[1])
