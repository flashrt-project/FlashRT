"""LeRobot's X-VLA on the native pipeline (:mod:`flash_rt.hosts.lerobot.xvla`).

On the CPU: the names, what is refused, what the binding hands the frontend. With ``XVLA_LEROBOT_CHECKPOINT`` (a
directory holding ``lerobot/xvla-libero``), LeRobot and an SM120 GPU: its actions against the policy's own.
"""

import os
import types

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hosts.lerobot import xvla as binding  # noqa: E402

CKPT = os.environ.get("XVLA_LEROBOT_CHECKPOINT", "")
VLM = "model.vlm."


@pytest.mark.parametrize("lerobot, native", [
    ("vision_tower.convs.0.conv.weight", "vision_tower.convs.0.proj.weight"),
    ("vision_tower.convs.1.norm.weight", "vision_tower.convs.1.norm.weight"),
    ("vision_tower.blocks.2.5.spatial_block.conv1.weight", "vision_tower.blocks.2.5.spatial_block.conv1.fn.dw.weight"),
    ("vision_tower.blocks.2.5.spatial_block.norm1.bias", "vision_tower.blocks.2.5.spatial_block.window_attn.norm.bias"),
    ("vision_tower.blocks.0.0.channel_block.channel_attn.qkv.weight",
     "vision_tower.blocks.0.0.channel_block.channel_attn.fn.qkv.weight"),
    ("vision_tower.blocks.0.0.channel_block.ffn.fc1.weight", "vision_tower.blocks.0.0.channel_block.ffn.fn.net.fc1.weight"),
    ("vision_tower.blocks.0.0.channel_block.norm2.weight", "vision_tower.blocks.0.0.channel_block.ffn.norm.weight"),
    ("language_model.encoder.layers.3.fc1.weight", "language_model.model.encoder.layers.3.fc1.weight"),
    ("multi_modal_projector.image_proj_norm.weight", "image_proj_norm.weight"),
    ("multi_modal_projector.image_position_embed.row_embeddings.weight", "image_pos_embed.row_embeddings.weight"),
])
def test_the_policys_names_become_the_released_checkpoints(lerobot, native):
    assert binding._native_name(VLM + lerobot) == VLM + native


def test_the_tensors_the_frontend_reads():
    shared = torch.ones(4, 2)
    state = {f"{VLM}multi_modal_projector.image_projection.weight": torch.arange(6.0).view(2, 3),
             f"{VLM}language_model.shared.weight": shared, "model.transformer.pos_emb": torch.zeros(3)}
    out = binding.native_tensors(state)
    assert torch.equal(out[f"{VLM}image_projection"], torch.arange(6.0).view(2, 3).t())
    # the prompt is embedded with the table the policy embeds it with
    assert out[f"{VLM}language_model.model.encoder.embed_tokens.weight"] is shared
    assert "model.transformer.pos_emb" in out


@pytest.mark.parametrize("names, empty, views, trained", [
    (("image", "image2", "empty_camera_0"), 1, 4, 3),   # as LeRobot loads the released checkpoint: counted twice
    (("image", "image2"), 1, 3, 3),                     # a config that does not list it
    (("image", "image2", "image3"), 0, 3, 3),
])
def test_the_camera_slots_the_model_was_trained_with(names, empty, views, trained):
    config = types.SimpleNamespace(num_image_views=views, empty_cameras=empty,
                                   image_features={f"observation.images.{n}": None for n in names})
    assert binding.trained_views(config) == trained


def _space(gone=(9, 19), scale=1.0):
    def preprocess(state, action):
        state, action = state.clone() * scale, action.clone()
        for channel in gone:
            state[..., channel] = action[..., channel] = 0
        return state, action
    return types.SimpleNamespace(name="space", preprocess=preprocess, postprocess=lambda a: a + 100)


def test_the_channels_an_action_space_zeroes():
    assert binding.zeroed_channels(_space()) == (9, 19)
    assert binding.zeroed_channels(_space(gone=())) == ()
    for other in (_space(gone=(1, 2, 3)), _space(scale=2.0)):
        with pytest.raises(binding.Unsupported, match="action space 'space'"):
            binding.zeroed_channels(other)


class _Frontend:
    def __init__(self):
        self.calls, self.domain = [], None

    def set_domain(self, domain):
        self.domain = domain

    def chunk(self, ids, images, state, noise):
        self.calls.append((self.domain, tuple(ids.shape), tuple(images.shape), float(state[0])))
        return noise


def _policy(rows=2, tokens=50, views=(True, True, False), side=224):
    given = {"input_ids": torch.zeros(rows, tokens, dtype=torch.long),
             "image_input": torch.zeros(rows, len(views), 3, side, side),
             "image_mask": torch.tensor([list(views)] * rows), "domain_id": torch.arange(3, 3 + rows),
             "proprio": torch.arange(rows * 20.0).view(rows, 20)}
    return types.SimpleNamespace(_build_model_inputs=lambda batch: given, model=types.SimpleNamespace(action_space=_space()),
                                 config=types.SimpleNamespace(dtype=torch.float32))


def test_each_row_runs_with_its_own_domain_and_the_policys_postprocessing():
    frontend, noise = _Frontend(), torch.randn(2, 30, 20)
    out = binding.predict_chunk(frontend, _policy(), {}, noise=noise)
    assert torch.equal(out, noise + 100)
    assert frontend.calls == [(3, (50,), (2, 3, 224, 224), 0.0), (4, (50,), (2, 3, 224, 224), 20.0)]
    assert binding.predict_chunk(frontend, _policy(), {}).shape == (2, 30, 20)


@pytest.mark.parametrize("policy, kwargs, message", [
    (dict(tokens=49), {}, "49 prompt tokens"),
    (dict(views=(True, False, False)), {}, "cameras"),
    (dict(views=(True, True, True)), {}, "cameras"),
    (dict(side=256), {}, "256"),
    ({}, {"noise": torch.zeros(1, 30, 20)}, "noise shaped"),
    ({}, {"prev_chunk_left_over": 1}, "prev_chunk_left_over"),
])
def test_what_the_pipeline_does_not_take_is_refused_by_name(policy, kwargs, message):
    frontend = _Frontend()
    with pytest.raises(binding.Unsupported, match=message):
        binding.predict_chunk(frontend, _policy(**policy), {}, **kwargs)
    assert frontend.calls == []


def test_a_checkpoint_written_for_the_frontend_is_gone_afterwards(tmp_path):
    from safetensors.torch import load_file

    from flash_rt.hosts.lerobot._checkpoint import checkpoint_dir

    table = torch.arange(6.0).view(2, 3)
    given = {"a": table, "tied": table, "t": table.t()}
    with checkpoint_dir(given, {"k": 1}, {"stats.safetensors": {"s": torch.ones(1)}}) as path:
        read = load_file(os.path.join(path, "model.safetensors"))
        assert all(torch.equal(read[name], value) for name, value in given.items())
        assert os.path.exists(os.path.join(path, "stats.safetensors")) and "\"k\"" in open(os.path.join(path, "config.json")).read()
    assert not os.path.exists(path)


# ── on the GPU ────────────────────────────────────────────────────────

requires_gpu_ckpt = pytest.mark.skipif(not (CKPT and torch.cuda.is_available()), reason="XVLA_LEROBOT_CHECKPOINT and a GPU")


@requires_gpu_ckpt
def test_against_the_policys_own_actions():
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

    config = PreTrainedConfig.from_pretrained(CKPT)
    config.device = "cuda"
    policy = XVLAPolicy.from_pretrained(CKPT, config=config).eval()
    g = torch.Generator().manual_seed(0)
    ramp = torch.linspace(0, 1, 224).expand(3, 224, 224)
    image = lambda: ((ramp * torch.rand(3, 1, 1, generator=g) - 0.45) / 0.225)[None]  # noqa: E731
    batches = [{"observation.images.image": image(), "observation.images.image2": image(),
                "observation.state": torch.rand(1, 20, generator=g), "domain_id": torch.tensor([domain]),
                "observation.language.tokens": torch.randint(3, 5000, (1, 50), generator=g)} for domain in (3, 5, 3, 0)]
    batches = [{k: v.cuda() for k, v in b.items()} for b in batches]
    noise = torch.randn(1, 30, 20, generator=g).cuda()
    own = [policy.predict_action_chunk(b, noise=noise).float() for b in batches]
    binding.attach(policy)
    ours = [policy.predict_action_chunk(b, noise=noise) for b in batches]
    cos = [torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0).item() for a, b in zip(ours, own)]
    assert min(cos) > 0.995, cos                # every robot's own weights
    together = policy.predict_action_chunk({k: torch.cat([b[k] for b in batches]) for k in batches[0]},
                                           noise=noise.expand(4, -1, -1))
    assert all(torch.equal(together[i], ours[i][0]) for i in range(4))
    binding.detach(policy)
    assert torch.equal(policy.predict_action_chunk(batches[1], noise=noise).float(), own[1])
