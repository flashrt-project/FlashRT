"""LeRobot's π0 on the native pipeline (:mod:`flash_rt.hosts.lerobot.pi0`).

On the CPU: what is refused, what the binding hands the frontend, when it calibrates. With ``PI0_LEROBOT_CHECKPOINT``
(a directory holding ``lerobot/pi0_libero_finetuned_v044``), LeRobot and an RTX GPU: its actions against the policy's.
"""

import os
import types

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hosts.lerobot import pi0 as binding  # noqa: E402

CKPT = os.environ.get("PI0_LEROBOT_CHECKPOINT", "")
CAMERAS = ("observation.images.image", "observation.images.image2")


def _config(**changes):
    values = dict(type="pi0", paligemma_variant="gemma_2b", action_expert_variant="gemma_300m", num_inference_steps=10,
                  max_state_dim=32, max_action_dim=32, image_resolution=(224, 224), min_period=4e-3, max_period=4.0,
                  n_obs_steps=1, use_relative_actions=False, rtc_config=None, chunk_size=50, tokenizer_max_length=48,
                  empty_cameras=0, image_features=dict.fromkeys(CAMERAS),
                  output_features={"action": types.SimpleNamespace(shape=(7,))})
    return types.SimpleNamespace(**{**values, **changes})


@pytest.mark.parametrize("changes, message", [
    (dict(type="pi05"), "pi05"),
    (dict(image_resolution=(256, 256)), "image_resolution"),
    (dict(paligemma_variant="gemma_300m"), "paligemma_variant"),
    (dict(image_features={}), "no camera"),
])
def test_what_the_pipeline_does_not_compute_is_refused_by_name(changes, message):
    with pytest.raises(binding.Unsupported, match=message):
        binding.check_supported(types.SimpleNamespace(config=_config(**changes)))


def test_a_policy_it_computes():
    for changes in ({}, dict(num_inference_steps=5), dict(use_relative_actions=True), dict(rtc_config=object()),
                    dict(image_features=dict.fromkeys("abcd"))):
        binding.check_supported(types.SimpleNamespace(config=_config(**changes)))
    assert binding.resolve_tier(None, "rtx_sm120") == "fp8"
    with pytest.raises(binding.Unsupported, match="nvfp4"):
        binding.resolve_tier("nvfp4", "rtx_sm120")


def test_the_loader_gets_the_embeddings_lerobot_trains():
    """LeRobot trains ``embed_tokens`` and leaves ``lm_head``, where the native loader reads them, as it was."""
    model, trained, stale = "model.paligemma_with_expert.", torch.ones(3, 2), torch.zeros(3, 2)
    head, embeddings = f"{model}paligemma.lm_head.weight", f"{model}paligemma.model.language_model.embed_tokens.weight"
    expert = f"{model}gemma_expert.lm_head.weight"
    out = binding.native_tensors({head: stale, embeddings: trained, expert: stale})
    assert out[head] is trained and out[expert] is stale and embeddings not in out
    assert binding.native_tensors({head: stale})[head] is stale         # a checkpoint with one table


class _Frontend:
    max_prompt_len, num_views = 48, 2
    calibration_provisional = False
    lerobot_tier = "fp8"

    def __init__(self):
        self.calls, self.calibrated, self.holds_calibration = [], [], False

    def set_num_views(self, views):
        self.num_views = views

    def calibrate_samples(self, samples, percentile=99.9):
        self.calibrated.append([len(s["prompt_tokens"]) for s in samples])
        self.holds_calibration, self.calibration_provisional = True, False

    def chunk(self, ids, views, state, noise, guidance=None):
        self.calls.append((list(ids), tuple(views.shape), float(state[0])))
        return noise


def _policy():
    def images(batch):
        return [batch[c] * 2 - 1 for c in CAMERAS], [torch.ones(len(batch[c]), dtype=torch.bool) for c in CAMERAS]
    return types.SimpleNamespace(
        config=_config(), _preprocess_images=images,
        prepare_state=lambda batch: torch.nn.functional.pad(batch["observation.state"], (0, 24)),
        model=types.SimpleNamespace(sample_noise=lambda shape, device: torch.zeros(shape, device=device)))


def _batch(rows=2, blank=False):
    tokens = torch.arange(2, 50).repeat(rows, 1)
    mask = torch.stack([torch.arange(48) < 10 + row for row in range(rows)])
    picture = torch.zeros if blank else torch.rand
    return {**{c: picture(rows, 3, 224, 224) for c in CAMERAS}, "observation.state": torch.arange(rows * 8.0).view(rows, 8),
            "observation.language.tokens": tokens, "observation.language.attention_mask": mask}


def test_each_row_runs_with_its_own_prompt_and_state():
    frontend, noise = _Frontend(), torch.randn(2, 50, 32)
    out = binding.predict_chunk(frontend, _policy(), _batch(), noise=noise)
    assert torch.equal(out, noise[:, :, :7])
    assert [(len(ids), views, state) for ids, views, state in frontend.calls] == [
        (10, (2, 224, 224, 3), 0.0), (11, (2, 224, 224, 3), 8.0)]
    assert frontend.calibrated == [[10, 11]]                # on the first batch, once
    binding.predict_chunk(frontend, _policy(), _batch())
    assert len(frontend.calibrated) == 1


def test_the_tiers_say_what_is_computed_in_fp8(monkeypatch, tmp_path):
    from flash_rt.hosts.lerobot import _pi0_frontend

    built = []
    monkeypatch.setattr(binding, "check_supported", lambda policy: None)
    monkeypatch.setattr(binding._attach, "native_frontend", lambda table, where, tier, *rest: (tier or "fp8", object))
    monkeypatch.setattr(_pi0_frontend, "host_frontend_class",
                        lambda native: lambda path, **kwargs: built.append(kwargs) or types.SimpleNamespace())
    policy = _policy()
    policy.state_dict = dict
    for options, fp8 in (({}, (True, False)), ({"use_fp8_decoder": True}, (True, True)), ({"precision": "fp16"}, (False, False))):
        binding.build_frontend(policy, **options)
        assert (built[-1]["use_fp8"], built[-1]["use_fp8_decoder"]) == fp8
        assert built[-1]["num_steps"] == policy.config.num_inference_steps
    with pytest.raises(binding.Unsupported, match="use_fp8_decoder in the fp16 tier"):
        binding.build_frontend(policy, precision="fp16", use_fp8_decoder=True)


def test_a_blank_warm_up_does_not_settle_the_calibration():
    frontend = _Frontend()
    binding.predict_chunk(frontend, _policy(), _batch(blank=True))
    assert frontend.calibration_provisional
    binding.predict_chunk(frontend, _policy(), _batch())
    assert len(frontend.calibrated) == 2 and not frontend.calibration_provisional


@pytest.mark.parametrize("kwargs, message", [
    ({"noise": torch.zeros(2, 50, 7)}, "noise shaped"),
    ({"num_steps": 1}, "num_steps"),
])
def test_what_it_does_not_take_is_refused_by_name(kwargs, message):
    frontend = _Frontend()
    with pytest.raises(binding.Unsupported, match=message):
        binding.predict_chunk(frontend, _policy(), _batch(), **kwargs)
    assert frontend.calls == []


# ── on the GPU ────────────────────────────────────────────────────────

requires_gpu_ckpt = pytest.mark.skipif(not (CKPT and torch.cuda.is_available()), reason="PI0_LEROBOT_CHECKPOINT and a GPU")


@requires_gpu_ckpt
def test_against_the_policys_own_actions(tmp_path):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy

    config = PreTrainedConfig.from_pretrained(CKPT)
    config.device, config.compile_model = "cuda", False
    policy = PI0Policy.from_pretrained(CKPT, config=config).eval()
    g = torch.Generator().manual_seed(0)
    ramp = torch.linspace(0, 1, 256).expand(3, 256, 256)

    def batch(tokens, seed):
        g.manual_seed(seed)
        ids = torch.randint(3, 5000, (1, 48), generator=g)
        return {k: v.cuda() for k, v in {
            **{c: (ramp * torch.rand(3, 1, 1, generator=g))[None] for c in CAMERAS},
            "observation.state": torch.rand(1, 8, generator=g) * 2 - 1, "observation.language.tokens": ids,
            "observation.language.attention_mask": torch.arange(48)[None] < tokens}.items()}

    # the second and the third prompt are different and of one length: the pipeline they share must take the new one
    batches = [batch(12, 0), batch(17, 1), batch(17, 2)]
    noise = torch.randn(1, 50, 32, generator=g).cuda()
    own = [policy.predict_action_chunk(b, noise=noise).float() for b in batches]
    close = lambda a, b: torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0).item()  # noqa: E731
    # a fine-tuned policy's output head is not its embedding table; LeRobot reads the head nowhere
    head = policy.model.paligemma_with_expert.paligemma.lm_head
    head.weight = torch.nn.Parameter(torch.randn_like(head.weight), requires_grad=False)
    assert torch.equal(policy.predict_action_chunk(batches[1], noise=noise).float(), own[1])
    binding.attach(policy, precision="fp16")            # nothing to calibrate
    assert min(close(policy.predict_action_chunk(b, noise=noise), o) for b, o in zip(batches, own)) > 0.999
    binding.detach(policy)
    path = tmp_path / "calibration.json"
    binding.attach(policy, sample_batch=batches, calibration=path)
    ours = [policy.predict_action_chunk(b, noise=noise) for b in batches]
    cos = [close(a, b) for a, b in zip(ours, own)]
    # Random words and ramps are far from what the policy saw: one grey level moves LeRobot's own chunk to a cosine of
    # 0.997 here (1.0 on camera frames, where this tier stays above 0.9997). The 16-bit tier above holds the wiring.
    assert min(cos) > 0.97, cos
    together = policy.predict_action_chunk({k: torch.cat([b[k] for b in batches]) for k in batches[0]},
                                           noise=noise.expand(3, -1, -1))
    assert all(torch.equal(together[i], ours[i][0]) for i in range(3))
    binding.detach(policy)
    assert torch.equal(policy.predict_action_chunk(batches[1], noise=noise).float(), own[1])
    binding.attach(policy, calibration=path)            # the file alone: the same bits
    assert all(torch.equal(policy.predict_action_chunk(b, noise=noise), o) for b, o in zip(batches, ours))
