"""LeRobot policies as a fine-tuning on another robot leaves them, on the native pipelines: another number of cameras,
an adapter that is not merged, and, where LeRobot has real-time chunking, a chunk that continues the one before. All
of it at once, against the policy's own actions.

Each policy needs a GPU its pipeline runs on, LeRobot with ``peft``, and its checkpoint's directory in the variable
:data:`POLICIES` names (the ones the tests of the released checkpoints read). The observations are frames of a robot.
"""

import dataclasses
import gc
import importlib
import os
import pathlib

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

FRAMES = pathlib.Path(__file__).resolve().parents[1] / "examples/thor/assets/pi05_libero.npz"
TASK, ROWS = "put the black bowl on the plate", 3
# TASK in the tokens of PaliGemma, alone and with a state behind it, and in BART's
PROMPT = [2, 1065, 573, 2656, 14581, 611, 573, 8811, 108]
PROMPT_WITH_STATE = [
    2, 7071, 235292, 2507, 573, 2656, 14581, 611, 573, 8811, 235269, 3040, 235292, 235248, 235274, 235284, 235321,
    235248, 235274, 235304, 235276, 235248, 235274, 235324, 235274, 235248, 235274, 235284, 235321, 235248, 235274,
    235284, 235324, 235248, 235274, 235284, 235318, 235248, 235284, 235276, 235276, 235248, 235308, 235318, 235289,
    108, 4022, 235292, 235248]
PROMPT_BART = [0, 9179, 5, 909, 5749, 15, 5, 5299, 2]


@dataclasses.dataclass
class Case:
    checkpoint: str                             # the environment variable with the checkpoint's directory
    cameras: int
    tier: str                                   # the one closest to the policy: the wiring is what is looked at
    closest: float                              # the smallest cosine to the policy's own chunk
    adapter: float = 0.3                        # how far it moves a layer's weights, as a share of them
    targets: "str | None" = "all-linear"        # None: the layers LeRobot adapts by itself
    noise: "tuple | None" = None                # its shape, where it is not (chunk_size, max_action_dim)
    prompt: "list | None" = None                # tokens for the policy; without them its processor makes the batch
    rtc: bool = False
    call: dict = dataclasses.field(default_factory=dict)
    config: dict = dataclasses.field(default_factory=dict)


POLICIES = {
    "pi05": Case("PI05_LIBERO_PYTORCH_CHECKPOINT", 4, "bf16", 0.99, prompt=PROMPT_WITH_STATE, rtc=True),
    "pi0": Case("PI0_LEROBOT_CHECKPOINT", 4, "fp16", 0.99, adapter=0.1, prompt=PROMPT, rtc=True,
                config={"num_inference_steps": 8}),
    "groot": Case("GROOT_N17_LEROBOT_CHECKPOINT", 1, "fp8", 0.99, adapter=0.1, noise=(40, 132), rtc=True),
    "molmoact2": Case("MOLMOACT2_LEROBOT_CHECKPOINT", 3, "bf16", 0.99, adapter=0.03, targets=None, noise=(10, 32),
                      rtc=True, call={"inference_action_mode": "continuous"}),
    "xvla": Case("XVLA_LEROBOT_CHECKPOINT", 3, "bf16", 0.99, adapter=0.5, prompt=PROMPT_BART, noise=(30, 20)),
    "vla_jepa": Case("VLA_JEPA_LEROBOT_CHECKPOINT", 3, "bf16", 0.99, adapter=0.05, noise=(7, 7)),
    "lawam": Case("LAWAM_LEROBOT_CHECKPOINT", 3, "bf16", 0.99, noise=(50, 32)),
    "dm05": Case("DM05_LEROBOT_CHECKPOINT", 3, "fp8", 0.98, noise=(10, 32)),
}


def _config(name, case, path):
    """The checkpoint's config with ``case.cameras`` cameras; also their names."""
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.configs.policies import PreTrainedConfig

    base = os.environ.get("GROOT_N17_BASE_MODEL_PATH")
    config = PreTrainedConfig.from_pretrained(
        path, cli_overrides=[f"--base_model_path={base}"] if name == "groot" and base else [])
    # LeRobot moves DM05 to the card with twice its memory: it is loaded in the host's
    config.device, config.pretrained_path = "cpu" if name == "dm05" else "cuda", path
    named = [k for k, v in (config.input_features or {}).items() if v.type is FeatureType.VISUAL]
    kept = {k: v for k, v in (config.input_features or {}).items() if k not in named}
    shape = config.input_features[named[0]].shape if named else (3, 224, 224)
    cameras = [k for k in named if "empty_camera" not in k] or ["observation.images.image"]
    cameras = (cameras + [f"observation.images.extra{i}" for i in range(case.cameras)])[:case.cameras]
    config.input_features = {**kept, **{k: PolicyFeature(type=FeatureType.VISUAL, shape=shape) for k in cameras}}
    if not config.output_features:              # a checkpoint of weights alone
        config.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(8,))
        config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    changes = {"compile_model": False, "empty_cameras": 0, "image_keys": cameras,
               "primary_image_features": cameras[:1], "wrist_image_features": cameras[1:], **case.config}
    for key, value in changes.items():
        if getattr(config, key, None):
            setattr(config, key, value)
    if case.rtc:
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        config.rtc_config = RTCConfig(execution_horizon=6)
    return config, cameras


def _pictures(cameras: int) -> list:
    """Per row, one picture per camera, [3, 224, 224] in [0, 1], and the state; a third camera and on see other frames."""
    with np.load(FRAMES) as frames:
        picture = lambda kind, i: torch.from_numpy(frames[f"{kind}_{i % 8}"]).permute(2, 0, 1) / 255  # noqa: E731
        return [([picture("img" if c % 2 == 0 else "wrist", i + c // 2) for c in range(cameras)],
                 torch.from_numpy(frames[f"state_{i}"])) for i in range(ROWS)]


def _batches(name, case, config, cameras, path) -> list:
    rows = _pictures(len(cameras))
    if case.prompt is None:
        from lerobot.policies.factory import make_pre_post_processors

        device = {"device": "cuda"}
        overrides = {"lawam": {"lawam_qwen_inputs": {"primary_image_features": cameras[:1],
                                                     "wrist_image_features": cameras[1:]}},
                     "molmoact2": {"molmoact2_pack_inputs": {"image_keys": cameras}},
                     "dm05": {"dm05_tokenizer_processor": {"image_keys": cameras}}}.get(name, {})
        prepare, _ = make_pre_post_processors(config, pretrained_path=path,
                                              preprocessor_overrides={"device_processor": device, **overrides})
        return [prepare({**{k: p[None] for k, p in zip(cameras, pictures)}, "observation.state": state[None],
                         "task": [TASK]}) for pictures, state in rows]
    ids = torch.tensor([case.prompt])
    if name == "xvla":
        mean, std = (torch.tensor(v)[:, None, None] for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        rows = [([(p - mean) / std for p in pictures], torch.cat([state, torch.zeros(12)])) for pictures, state in rows]
        ids = torch.nn.functional.pad(ids, (0, 50 - ids.shape[1]), value=1)
    return [{k: v.cuda() for k, v in {
        **{k: p[None] for k, p in zip(cameras, pictures)}, "observation.state": state[None],
        "domain_id": torch.tensor([3]),
        "observation.language.tokens": ids, "observation.language.attention_mask": torch.ones_like(ids).bool()}.items()}
        for pictures, state in rows]


def _adapted(policy, case):
    """The policy in the wrapper LeRobot trains an adapter in, the adapter's weights not zero any more."""
    given = {"method_type": "LORA", "r": 4, **({"target_modules": case.targets} if case.targets else {})}
    wrapper = policy.wrap_with_peft(peft_cli_overrides=given).eval()
    generator, moved = torch.Generator("cuda").manual_seed(5), 0
    for module in wrapper.modules():
        if "default" not in getattr(module, "lora_B", ()):
            continue
        a, b = (getattr(module, which)["default"].weight for which in ("lora_A", "lora_B"))
        for weight in (a, b):
            weight.data = torch.randn(weight.shape, generator=generator, device="cuda").to(weight)
        change = torch.trace((b.float().T @ b.float()) @ (a.float() @ a.float().T)).sqrt() * module.scaling["default"]
        weight = torch.linalg.vector_norm(module.get_base_layer().weight.detach(), dtype=torch.float32)
        b.data *= case.adapter * weight / change
        moved += 1
    assert moved > 10
    return wrapper


def _cosine(ours, own) -> float:
    ours, own = ours.double().flatten(), own.double().flatten()
    return float(ours @ own / ours.norm() / own.norm())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", POLICIES)
def test_against_the_policys_own_actions(name):
    case = POLICIES[name]
    path = os.environ.get(case.checkpoint, "")
    if not os.path.isdir(path):
        pytest.skip(f"needs a checkpoint's directory in {case.checkpoint}")
    pytest.importorskip("peft")
    from lerobot.policies.factory import get_policy_class

    binding = importlib.import_module(f"flash_rt.hosts.lerobot.{name}")
    config, cameras = _config(name, case, path)
    policy = get_policy_class(config.type).from_pretrained(path, config=config).eval()
    if name == "dm05":
        policy = policy.to(torch.bfloat16)
    if hasattr(policy, "init_rtc_processor"):
        policy.init_rtc_processor()
    policy = _adapted(policy.to("cuda"), case)
    batches = _batches(name, case, config, cameras, path)
    shape = case.noise or (config.chunk_size, config.max_action_dim)
    noise = torch.randn(ROWS, *shape, generator=torch.Generator().manual_seed(0)).cuda()

    def chunks(before=None):
        """Every observation's chunk, and behind those the ones that continue the chunk of the observation before."""
        with torch.no_grad():
            alone = [policy.predict_action_chunk(b, noise=noise[i:i + 1], **case.call).float()
                     for i, b in enumerate(batches)]
            left = [chunk[:, 3:] for chunk in (before or alone)[:ROWS]]
            behind = [policy.predict_action_chunk(b, noise=noise[i:i + 1], inference_delay=2,
                                                  prev_chunk_left_over=left[i - 1], **case.call).float()
                      for i, b in enumerate(batches)] if case.rtc else []
        return alone + behind

    own = chunks()
    with policy.disable_adapter():
        without = chunks()
    policy = binding.attach(policy, precision=case.tier)
    assert not hasattr(policy, "get_base_model")
    ours = chunks(own)
    cosines = [_cosine(a, b) for a, b in zip(ours, own)]
    print(name, "FlashRT", cosines, "largest difference", [float((a - b).abs().max()) for a, b in zip(ours, own)],
          "the policy without its adapter", [_cosine(a, b) for a, b in zip(without, own)])
    assert min(cosines) > case.closest
    assert all(_cosine(a, b) < cosine for a, b, cosine in zip(without, own, cosines))
    if case.rtc:            # what continues a chunk is another chunk
        assert all(_cosine(own[i + ROWS], own[i]) < cosines[i + ROWS] for i in range(ROWS))
    binding.detach(policy)
    del policy
    gc.collect()
    torch.cuda.empty_cache()
