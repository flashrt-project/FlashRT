"""LeRobot's DM05 on the native pipeline (:mod:`flash_rt.hosts.lerobot.dm05`).

On the CPU: what is refused, what the binding hands the frontend, the configuration of each tier. With
``DM05_LEROBOT_CHECKPOINT`` (a directory holding ``lerobot/dm05_libero``), LeRobot and an SM120 GPU: its actions
against the policy's own.
"""

import dataclasses
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hosts.lerobot import dm05 as binding  # noqa: E402

CKPT = os.environ.get("DM05_LEROBOT_CHECKPOINT", "")
IMAGE, VIEWS = 262144, 2


def _policy(model=None, **config):
    names = ("observation.images.front", "observation.images.wrist")
    config = {"type": "dm05", "n_obs_steps": 1, "image_resolution": [448, 448], "image_keys": None,
              "image_features": dict.fromkeys(names), "diffusion_steps": 10, "chunk_size": 10, "max_action_dim": 32,
              "output_features": {"action": types.SimpleNamespace(shape=(7,))}, "device": "cuda",
              "tokenizer_max_length": None, **config}
    text = dict(num_hidden_layers=34, hidden_size=2560, intermediate_size=10240, num_attention_heads=8,
                num_key_value_heads=4, head_dim=256)
    vision = dict(num_hidden_layers=27, hidden_size=1152, intermediate_size=4304, num_attention_heads=16,
                  patch_size=14, image_size=448)
    space = types.SimpleNamespace
    core = space(vlm_config=space(vision_config=space(**vision), text_config=space(**text), mm_tokens_per_image=256),
                 action_config=space(**{**text, "hidden_size": 1024, "intermediate_size": 4096, **(model or {})}),
                 chunk_size=config["chunk_size"], action_dim=32, bf16=True)
    policy = space(config=space(**config), model=space(config=core))
    policy._prepare_model_inputs = lambda batch, include_actions: dict(batch)
    policy._prepare_initial_noise = lambda noise, batch_size, dtype: noise.to(dtype)
    return policy


@pytest.mark.parametrize("policy, message", [
    (dict(type="pi05"), "policy type 'pi05'"),
    (dict(image_resolution=(224, 224)), "image_resolution"),
    (dict(model=dict(hidden_size=2048)), "action expert"),
    (dict(image_features={}), "no camera"),
])
def test_a_policy_the_pipeline_does_not_compute_is_refused_by_name(policy, message):
    binding.check_supported(_policy())
    with pytest.raises(binding.Unsupported, match=message):
        binding.check_supported(_policy(**policy))


def _batch(texts=(30, 20), pad=2, views=VIEWS, side=448, **more):
    """Rows of ``texts`` text tokens behind the pictures', padded on the right like the policy's processor does."""
    length = max(texts) + pad + 256 * views
    ids, types_, mask = (torch.zeros(len(texts), length, dtype=torch.long) for _ in range(3))
    for row, text in enumerate(texts):
        ids[row, :256 * views], types_[row, :256 * views] = IMAGE, 1
        ids[row, 256 * views:256 * views + text] = torch.arange(5, 5 + text)
        mask[row, :256 * views + text] = 1
    pictures = torch.arange(float(len(texts) * views)).view(-1, 1, 1, 1).expand(-1, 3, side, side)
    return {"input_ids": ids, "token_type_ids": types_, "attention_mask": mask, "pixel_values": pictures, **more}


class _Frontend:
    num_views, num_steps, max_prompt, holds_calibration, calibration_provisional = VIEWS, 10, 1024, True, False

    def __init__(self):
        self.calls = []

    def chunk(self, sample, noise):
        self.calls.append((len(sample["ids"]), sum(sample["types"]), sample["images"][:, 0, 0, 0].tolist()))
        return noise[:, :7].float()


def test_each_row_runs_without_its_padding_with_its_own_pictures_and_noise():
    frontend, noise = _Frontend(), torch.arange(640.0).view(2, 10, 32)
    out = binding.predict_chunk(frontend, _policy(), _batch(), noise=noise)
    assert frontend.calls == [(542, 512, [0.0, 1.0]), (532, 512, [2.0, 3.0])]
    assert torch.equal(out, noise.bfloat16()[:, :, :7].float())
    torch.manual_seed(3)
    drawn = binding.predict_chunk(frontend, _policy(), _batch(), diffusion_steps=10)
    torch.manual_seed(3)
    assert torch.equal(drawn, torch.randn(2, 10, 32, dtype=torch.bfloat16)[:, :, :7].float())     # the policy's draw


@pytest.mark.parametrize("batch, kwargs, message", [
    (dict(texts=(513,)), {}, "1025 prompt tokens"),
    (dict(views=1), {}, "pictures"),
    (dict(side=224), {}, "pictures"),
    (dict(token_type_ids=torch.zeros(2, 544, dtype=torch.long)), {}, "0 picture tokens"),
    (dict(prefill_actions=torch.zeros(1)), {}, "prefill_actions"),
    (dict(position_ids=torch.zeros(1)), {}, "position_ids"),
    ({}, {"diffusion_steps": 5}, "diffusion_steps=5"),
    ({}, {"prev_chunk_left_over": 1}, "prev_chunk_left_over"),
])
def test_what_the_pipeline_does_not_take_is_refused_by_name(batch, kwargs, message):
    frontend = _Frontend()
    with pytest.raises(binding.Unsupported, match=message):
        binding.predict_chunk(frontend, _policy(), _batch(**batch), **kwargs)
    assert frontend.calls == []


def test_attaching_leaves_the_policys_device_as_it_was(monkeypatch):
    """The policy writes there where its weights went; what is made from the config would follow them to the host."""
    wrapper, merged = _policy(), _policy()
    merged.config.device = "cpu"
    monkeypatch.setattr(binding._attach, "attach", lambda *_, **__: merged)
    assert binding.attach(wrapper) is merged and merged.config.device == "cuda"


def test_the_fp8_tier_has_no_4_bit_product_and_long_chunks_no_int8(monkeypatch):
    import flash_rt
    from flash_rt.hosts.lerobot._dm05_frontend import pipeline_config

    @dataclasses.dataclass
    class Config:                                       # the native one is in a module that needs the kernels
        prefix_nvfp4: dict = dataclasses.field(default_factory=lambda: {"gate": (0, 33)})
        prefix_fp8: dict = dataclasses.field(default_factory=lambda: {"o": (0, 24)})
        action_int8: tuple = ("q", "gate")
        ae_decode_splits: int = 8
        prefix_fuse_qkv: bool = True

    kernels = types.SimpleNamespace(dm05_ae_decode_attn_supports_r=lambda rows: rows in (8, 16, 20, 24, 32))
    monkeypatch.setitem(sys.modules, "flash_rt.flash_rt_dm05", kernels)
    monkeypatch.setattr(flash_rt, "flash_rt_dm05", kernels, raising=False)
    monkeypatch.setitem(sys.modules, "flash_rt.models.dm05.pipeline_rtx", types.SimpleNamespace(Dm05Config=Config))
    fp8, nvfp4 = pipeline_config("fp8", 10, 34), pipeline_config("nvfp4", 50, 34)
    assert fp8.prefix_nvfp4 == {} and set(fp8.prefix_fp8.values()) == {(0, 33)} and len(fp8.prefix_fp8) == 7
    assert (nvfp4.prefix_nvfp4, nvfp4.prefix_fp8) == (Config().prefix_nvfp4, Config().prefix_fp8)
    # 50 actions are more than the action expert's own attention and INT8 kernels take
    assert (fp8.ae_decode_splits, nvfp4.ae_decode_splits) == (8, 0)
    assert (fp8.action_int8, nvfp4.action_int8) == (Config().action_int8, ())
    assert (fp8.prefix_fuse_qkv, nvfp4.prefix_fuse_qkv) == (True, False)


# ── on the GPU ────────────────────────────────────────────────────────

requires_gpu_ckpt = pytest.mark.skipif(not (CKPT and torch.cuda.is_available()),
                                       reason="DM05_LEROBOT_CHECKPOINT and a GPU")


@requires_gpu_ckpt
def test_against_the_policys_own_actions():
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.dm05.modeling_dm05 import DM05Policy
    from lerobot.policies.factory import make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(CKPT)
    config.device = "cpu"                       # LeRobot loads on the card with twice the memory
    policy = DM05Policy.from_pretrained(CKPT, config=config).eval().to("cuda")
    prepare, _ = make_pre_post_processors(config, pretrained_path=CKPT,
                                          preprocessor_overrides={"device_processor": {"device": "cuda"}})
    g = torch.Generator().manual_seed(0)
    ramp = torch.linspace(0, 1, 256).expand(3, 256, 256)
    image = lambda rows: ramp * torch.rand(rows, 3, 1, 1, generator=g)  # noqa: E731
    tasks = ["put the bowl on the plate", "open the drawer", "pick up the red mug and place it in the basket"]
    raw = {"observation.images.front": image(3), "observation.images.wrist": image(3),
           "observation.state": torch.rand(3, 8, generator=g) / 4, "task": tasks}
    batches = [prepare({k: v[i:i + 1] for k, v in raw.items()}) for i in range(3)]
    noise = torch.randn(3, 10, 32, generator=g).cuda()
    own = [policy.predict_action_chunk(b, noise=noise[i:i + 1]) for i, b in enumerate(batches)]
    # What a small change of the pictures does to the policy: four grey levels up or down, pixel by pixel. On ramps it
    # opens or closes the gripper then, so only the arm's six values are compared.
    pixels, moved = "observation.dm05.pixel_values", []
    for i, b in enumerate(batches):
        signs = (torch.randint(0, 2, b[pixels].shape, generator=g) * 2 - 1).to(b[pixels])
        moved.append(policy.predict_action_chunk({**b, pixels: b[pixels] + signs * 8 / 255}, noise=noise[i:i + 1]))

    binding.attach(policy, sample_batch=batches)
    assert policy.config.device.startswith("cuda")
    ours = [policy.predict_action_chunk(b, noise=noise[i:i + 1]) for i, b in enumerate(batches)]
    apart = lambda some: [float((a - b).float()[..., :6].abs().max()) for a, b in zip(some, own)]  # noqa: E731
    print("largest difference of the arm: FlashRT", apart(ours), "the policy, pictures moved", apart(moved))
    # prompts of three lengths: in one batch the shorter ones are padded
    together = policy.predict_action_chunk(prepare(raw), noise=noise)
    assert all(torch.equal(together[i], ours[i][0]) for i in range(3))

    binding.detach(policy)
    assert all(torch.equal(policy.predict_action_chunk(b, noise=noise[i:i + 1]), own[i]) for i, b in enumerate(batches))
    assert max(apart(ours)) < 2 * max(apart(moved))
