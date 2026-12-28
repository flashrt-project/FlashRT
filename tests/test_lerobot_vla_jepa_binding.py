"""LeRobot's VLA-JEPA on the native pipeline (:mod:`flash_rt.hosts.lerobot.vla_jepa`).

On the CPU: the names, the config, what is refused, what the binding hands the frontend. With
``VLA_JEPA_LEROBOT_CHECKPOINT`` (a directory holding ``lerobot/VLA-JEPA-LIBERO``), LeRobot and an SM120 GPU: its
actions against the policy's own.
"""

import os
import types

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hosts.lerobot import vla_jepa as binding  # noqa: E402

CKPT = os.environ.get("VLA_JEPA_LEROBOT_CHECKPOINT", "")
CAMERAS = ("observation.images.image", "observation.images.image2")


def test_the_tensors_the_frontend_reads():
    names = ["model.qwen.model.model.visual.blocks.0.attn.qkv.weight", "model.qwen.model.model.language_model.norm.weight",
             "model.action_model.future_tokens.weight", "model.qwen.model.lm_head.weight", "model.video_encoder.x",
             "model.video_predictor.y"]
    assert list(binding.native_tensors(dict.fromkeys(names))) == [
        "model.visual.blocks.0.attn.qkv.weight", "model.language_model.norm.weight",
        "model.action_model.future_tokens.weight"]


@pytest.mark.parametrize("text", [
    {"rope_parameters": {"rope_theta": 5e6, "rope_type": "default", "mrope_section": [24, 20, 20]}, "rope_scaling": None},
    {"rope_scaling": {"mrope_section": [24, 20, 20]}, "rope_theta": 5e6},
])
def test_the_rotary_embeddings_numbers_are_where_the_frontend_reads_them(text):
    config = types.SimpleNamespace(to_dict=lambda: {"text_config": dict(text), "vision_config": {}})
    out = binding.native_config(config)["text_config"]
    assert out["rope_scaling"]["mrope_section"] == [24, 20, 20] and out["rope_theta"] == 5e6


def _policy(tokens=230, state=True, **changes):
    text = types.SimpleNamespace(hidden_size=2048, num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                                 head_dim=128, intermediate_size=6144)
    vision = types.SimpleNamespace(hidden_size=1024, depth=24, num_heads=16, out_hidden_size=2048, patch_size=16,
                                   spatial_merge_size=2, temporal_patch_size=2, deepstack_visual_indexes=[5, 11, 17])
    config = types.SimpleNamespace(**{**dict(
        type="vla_jepa", action_hidden_size=1024, num_embodied_action_tokens_per_instruction=32,
        resize_images_to=[224, 224]), **changes})
    seen = []

    def build_inputs(images, instructions, action_prompt, embodied_prompt):
        seen.append((len(images[0]), instructions[0], action_prompt, embodied_prompt))
        return {"input_ids": torch.arange(tokens)[None], "image_grid_thw": torch.tensor([[1, 16, 16]] * len(images[0]))}

    def prepare(batch, training):
        assert not training
        return {"images": [[row[0], row[1]] for row in batch["pictures"]], "instructions": batch["task"],
                **({"state": batch["state"]} if state else {})}

    block = types.SimpleNamespace(attn1=types.SimpleNamespace(heads=12))
    head = types.SimpleNamespace(input_embedding_dim=768, state_encoder=object(),
                                 model=types.SimpleNamespace(transformer_blocks=[block] * 16))
    qwen = types.SimpleNamespace(model=types.SimpleNamespace(config=types.SimpleNamespace(
        text_config=text, vision_config=vision)), build_inputs=build_inputs)
    return types.SimpleNamespace(
        config=config, _prepare_model_inputs=prepare, seen=seen,
        model=types.SimpleNamespace(qwen=qwen, action_model=head, replace_prompt="<a>", embodied_replace_prompt="<e>",
                                    embodied_action_token_id=9))


@pytest.mark.parametrize("changes, message", [
    (dict(type="pi0"), "pi0"),
    (dict(resize_images_to=None), "resize_images_to None"),
    (dict(num_embodied_action_tokens_per_instruction=16), "num_embodied_action_tokens_per_instruction 16"),
    (dict(action_hidden_size=512), "action head"),
])
def test_what_the_pipeline_does_not_compute_is_refused_by_name(changes, message):
    binding.check_supported(_policy())
    with pytest.raises(binding.Unsupported, match=message):
        binding.check_supported(_policy(**changes))


class _Frontend:
    num_views, seq_len, chunk_size, action_dim = 2, 256, 7, 7
    lerobot_tier = "fp8"

    def __init__(self):
        self.prompts, self.calls = {}, []

    def holds_prompt(self, prompt):
        return prompt in self.prompts

    def add_prompt(self, prompt, ids, grid, token):
        self.prompts[prompt] = (len(ids), tuple(grid.shape), token)

    def lengthen(self, path, seq_len):
        assert os.path.exists(os.path.join(path, "model.safetensors"))
        self.prompts, self.seq_len = {}, seq_len

    def chunk(self, prompt, images, state, noise):
        self.calls.append((prompt, tuple(images.shape), float(state.flatten()[0])))
        return noise


def _batch(tasks=("open", "close", "open")):
    rows = len(tasks)
    return {"pictures": torch.rand(rows, 2, 3, 224, 224), "task": list(tasks),
            "state": torch.arange(rows * 8.0).view(rows, 1, 8)}


def test_each_row_runs_with_its_own_instruction_which_is_tokenized_once():
    frontend, policy, noise = _Frontend(), _policy(), torch.randn(3, 7, 7)
    out = binding.predict_chunk(frontend, policy, _batch(), noise=noise)
    assert torch.equal(out, noise)
    assert frontend.calls == [("open", (2, 3, 224, 224), 0.0), ("close", (2, 3, 224, 224), 8.0),
                              ("open", (2, 3, 224, 224), 16.0)]
    assert policy.seen == [(2, "open", "<a>", "<e>"), (2, "close", "<a>", "<e>")]
    assert frontend.prompts["open"] == (230, (2, 3), 9)
    assert binding.predict_chunk(frontend, policy, _batch()).shape == (3, 7, 7)


def test_a_longer_instruction_builds_the_pipeline_for_it(monkeypatch, caplog):
    frontend, policy = _Frontend(), _policy(tokens=257)
    policy.state_dict = lambda: {"model.action_model.x": torch.zeros(1)}
    monkeypatch.setattr(binding, "native_config", lambda config: {})
    assert binding.predict_chunk(frontend, policy, _batch()).shape == (3, 7, 7)
    assert frontend.seq_len == 384 and len(frontend.calls) == 3
    assert "building the pipeline again" in caplog.text


@pytest.mark.parametrize("policy, kwargs, message", [
    (dict(tokens=513), {}, "513 prompt tokens"),
    (dict(state=False), {}, "without a state"),
    ({}, {"noise": torch.zeros(1, 7, 7)}, "noise shaped"),
    ({}, {"prev_chunk_left_over": 1}, "prev_chunk_left_over"),
])
def test_what_the_pipeline_does_not_take_is_refused_by_name(policy, kwargs, message):
    frontend = _Frontend()
    with pytest.raises(binding.Unsupported, match=message):
        binding.predict_chunk(frontend, _policy(**policy), _batch(), **kwargs)
    assert frontend.calls == []


# ── on the GPU ────────────────────────────────────────────────────────

requires_gpu_ckpt = pytest.mark.skipif(not (CKPT and torch.cuda.is_available()),
                                       reason="VLA_JEPA_LEROBOT_CHECKPOINT and a GPU")


@requires_gpu_ckpt
def test_against_the_policys_own_actions():
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.vla_jepa.modeling_vla_jepa import VLAJEPAPolicy

    config = PreTrainedConfig.from_pretrained(CKPT)
    config.device = "cuda"
    policy = VLAJEPAPolicy.from_pretrained(CKPT, config=config).eval()
    g = torch.Generator().manual_seed(0)
    ramp = torch.linspace(0, 1, 224).expand(3, 224, 224)
    batches = [{**{c: (ramp * torch.rand(3, 1, 1, generator=g))[None].cuda() for c in CAMERAS},
                "observation.state": (torch.rand(1, 8, generator=g) * 2 - 1).cuda(), "task": [task]}
               for task in ("put the bowl on the plate", "open the top drawer of the cabinet and put the cup inside",
                            "put the bowl on the plate", "pick up the black bowl next to the stove " * 8)]
    noise = torch.randn(1, 7, 7, generator=g).cuda()
    own = [policy.predict_action_chunk(b, noise=noise).float() for b in batches]
    close = lambda a, b: torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0).item()  # noqa: E731
    binding.attach(policy, precision="bf16")
    ours = [policy.predict_action_chunk(b, noise=noise) for b in batches[:3]]
    assert min(map(close, ours, own)) > 0.98
    binding.detach(policy)
    binding.attach(policy)
    ours = [policy.predict_action_chunk(b, noise=noise) for b in batches[:3]]
    assert policy._flashrt_frontend.seq_len == 256
    long = policy.predict_action_chunk(batches[3], noise=noise)         # more tokens than it was built for
    assert policy._flashrt_frontend.seq_len == 384
    ours = [policy.predict_action_chunk(b, noise=noise) for b in batches[:3]] + [long]
    # the arm only: on pictures no camera took, the gripper is a coin toss for the quantized tiers
    assert max((a - b)[..., :6].abs().max().item() for a, b in zip(ours, own)) < 0.15
    together = {k: torch.cat([b[k] for b in batches]) for k in (*CAMERAS, "observation.state")}
    together = policy.predict_action_chunk({**together, "task": [b["task"][0] for b in batches]},
                                           noise=noise.expand(4, -1, -1))
    assert all(torch.equal(together[i], ours[i][0]) for i in range(4))
    binding.detach(policy)
    assert torch.equal(policy.predict_action_chunk(batches[1], noise=noise).float(), own[1])
