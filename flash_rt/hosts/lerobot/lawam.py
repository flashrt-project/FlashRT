"""LeRobot LaWAM on the native LaWAM pipeline.

:func:`attach` replaces the policy's ``predict_action_chunk`` with one computed by the native frontend;
:func:`detach` puts the policy's own method back. The inputs are the ones LeRobot's processor prepared, unchanged: the
token ids and the places of the queries among them, the patch rows of the pictures, the picture of the latent action
model, the action rate and the noise. The output is what the policy's method returns, the normalised actions; the
postprocessor un-normalises them.

The pipeline computes LaWAM in the shape the released checkpoints have: Qwen3-VL-2B cut to 16 layers, cameras of
256 x 256 (any number), no robot state. It predicts up to 24 actions, in any number of denoising steps, for the
robot (``embodiment_id``) the policy is configured for. The rows of a batch run one after another at their own prompt
lengths, each with the same result as alone. There is nothing to calibrate.
"""

from __future__ import annotations

import torch

from flash_rt.hosts.lerobot import _attach
from flash_rt.hosts.lerobot._attach import Unsupported, detach
from flash_rt.hosts.lerobot._checkpoint import checkpoint_dir

__all__ = ["Unsupported", "attach", "build_frontend", "check_supported", "detach", "predict_chunk"]

HARDWARE = {"rtx_sm120": {"tiers": ("w8a16", "bf16"), "default": "w8a16", "verified": True}}
FRONTEND = ("flash_rt.frontends.torch.lawam_rtx", "LawamTorchFrontendRtx")

# The native frontend's precision per stage. "w8a16" is its default: the towers in FP16, the flow's weights in INT8 and
# NVFP4 under 16-bit activations. "bf16" keeps every weight in 16 bits. The native fp8 towers are not offered: their
# activation scales would have to come from a calibration of the host's.
TIERS = {
    "w8a16": {},
    "bf16": {"dit": "bf16", "dit_ffn": None, "dit_qkv": None, "lam_mod": "fp16", "llm_attn": "bf16", "dit_impl": "chain"},
}

HORIZON, WIDTH = 24, 32
PREFIX = "model.policy_backend."
_UNREAD = ("lam.encoder.", "lam.state_decoder.", "lam.vq.")      # the latent action model's training half

# The model the pipeline computes, as read from the policy; one that differs is refused with the first difference.
_CONFIG = {
    "lam_dim": 1024, "lam_num_heads": 16, "lam_ffn_expansion_factor": 4, "lam_dec_layers": 12, "lam_code_dim": 32,
    "lam_num_queries": 1, "lam_norm_latents": True, "lam_norm_latents_type": "ln", "lam_decoder_last_ln": True,
    "lam_patch_size": 16, "dinov3_hidden_size": 768, "dinov3_intermediate_size": 3072, "dinov3_num_hidden_layers": 12,
    "dinov3_num_attention_heads": 12, "dinov3_num_register_tokens": 4, "num_action_queries": 8,
    "flow_action_num_queries": 8, "future_prediction": True, "flow_action_dim": WIDTH, "flow_hidden_dim": 1024,
    "flow_num_layers": 16, "flow_attention_heads": 16, "flow_vlm_dim": 2048, "flow_vision_dim": 768,
    "flow_num_vision_tokens": 256, "flow_use_state": False, "flow_cfg_guidance_scale": 1.0,
    "flow_num_timestep_buckets": 1000, "flow_interleave_self_attention": True, "flow_use_alternate_vldit": True,
    "flow_attend_text_every_n_blocks": 2, "flow_use_action_positional_embeddings": True,
}
_MODEL = {
    **_CONFIG, "lam_image_hw": (256, 256), "future tokens": 0,
    "llm": (16, 2048, 16, 8, 128, 6144), "vit": (24, 1024, 16, 4096, 16, 2, (5, 11, 17)),
}


def _model_facts(policy) -> dict:
    config, vlm = policy.config, policy.model.policy_backend.vlm
    text, vision = vlm.config.text_config, vlm.config.vision_config
    return {
        **{name: getattr(config, name) for name in _CONFIG}, "lam_image_hw": tuple(config.lam_image_hw),
        "future tokens": max(0, int(config.flow_num_target_vision_tokens)),
        "llm": (len(vlm.model.language_model.layers), text.hidden_size, text.num_attention_heads,
                text.num_key_value_heads, text.head_dim, text.intermediate_size),
        "vit": (vision.depth, vision.hidden_size, vision.num_heads, vision.intermediate_size, vision.patch_size,
                vision.spatial_merge_size, tuple(vision.deepstack_visual_indexes)),
    }


def cameras(config) -> int:
    return len(config.primary_image_features) + len(config.wrist_image_features)


def check_supported(policy) -> None:
    """Raise :class:`Unsupported` naming the first thing the pipeline does not compute."""
    _attach.refuse_adapter(policy)
    if policy.config.type != "lawam":
        raise Unsupported(f"policy type {policy.config.type!r}; this binding computes lawam")
    _attach.check_model(_model_facts(policy), _MODEL)
    if policy.config.action_horizon > HORIZON:
        raise Unsupported(f"action_horizon {policy.config.action_horizon}; the pipeline predicts up to {HORIZON} actions")


def resolve_tier(precision, hardware: str) -> str:
    return _attach.resolve_tier(HARDWARE, precision, hardware)


def native_config(policy, tier: str) -> dict:
    """What the native frontend reads of a checkpoint's ``config.json``. The flow of "w8a16" is one kernel of
    ``HORIZON`` action rows; the frontend cuts it to the policy's."""
    config = policy.config
    return {
        "chunk_size": config.chunk_size, "action_horizon": HORIZON if tier == "w8a16" else config.action_horizon,
        "embodiment_id": config.embodiment_id,
        "flow_num_inference_steps": policy.model.policy_backend.flow.config.num_inference_steps,
        "num_action_queries": config.num_action_queries, "flow_action_num_queries": config.flow_action_num_queries,
        "output_features": {"action": {"shape": [WIDTH]}}, "base_vlm": config.base_vlm,
    }


def build_frontend(policy, *, precision=None, hardware=None, allow_unverified=False, **frontend_kwargs):
    """The native frontend computing ``policy``'s chunks with the weights it holds now."""
    from flash_rt.hosts.lerobot._lawam_frontend import host_frontend_class

    check_supported(policy)
    tier, native = _attach.native_frontend(HARDWARE, FRONTEND, precision, hardware, allow_unverified)
    tensors = {name: tensor for name, tensor in policy.state_dict().items()
               if not name.removeprefix(PREFIX).startswith(_UNREAD)}
    # the range the native frontend un-normalises into: LeRobot's postprocessor does that
    unit = {"action.min": -torch.ones(WIDTH), "action.max": torch.ones(WIDTH)}
    with checkpoint_dir(tensors, native_config(policy, tier),
                        {"policy_postprocessor_step_0_unnormalizer_processor.safetensors": unit}) as path:
        frontend = host_frontend_class(native)(
            path, views=cameras(policy.config), horizon=policy.config.action_horizon,
            device=f"cuda:{torch.cuda.current_device()}",
            precision=TIERS[tier], **frontend_kwargs)
    frontend.lerobot_tier = tier
    return frontend


def prompts(batch) -> list:
    """The prompt of each row: its token ids without the padding, ``QUERY`` in the places of the queries."""
    from flash_rt.hosts.lerobot._lawam_frontend import QUERY

    act, flow = batch["act_placeholder_mask"].bool(), batch["flow_placeholder_mask"].bool()
    ids = batch["input_ids"].masked_fill(act | flow, QUERY)
    out = []
    for row, (tokens, kept, first, second) in enumerate(zip(*(t.tolist() for t in (
            ids, batch["attention_mask"], act, flow)))):
        first, second = ([i for i, marked in enumerate(marks) if marked] for marks in (first, second))
        if (len(first), len(second)) != (_MODEL["num_action_queries"], _MODEL["flow_action_num_queries"]) or (
                first[-1] > second[0]):
            raise Unsupported(f"row {row} has places for {len(first)} action and {len(second)} flow queries; the "
                              "pipeline takes 8 and, behind them, 8")
        out.append([token for token, keep in zip(tokens, kept) if keep])
    return out


@torch.no_grad()
def predict_chunk(frontend, policy, batch, noise=None, **kwargs):
    """``policy.predict_action_chunk(batch, noise=noise)`` computed by ``frontend``."""
    _attach.refuse_arguments(kwargs)
    config, picture, grid = policy.config, batch["primary_image"], batch["image_grid_thw"]
    rows, views = batch["input_ids"].shape[0], frontend.num_views
    if grid.tolist() != [[1, 16, 16]] * (views * rows) or tuple(picture.shape) != (rows, 3, 256, 256):
        raise Unsupported(f"pictures of {tuple(picture.shape)} and patches {grid.tolist()}; the pipeline takes "
                          f"{views} cameras of 256 x 256 a row")
    robots = set(batch["embodiment_id"].tolist())
    if robots != {config.embodiment_id}:
        raise Unsupported(f"embodiment_id {sorted(robots)}; the frontend has the weights of {config.embodiment_id}, the "
                          "policy's")
    shape = (rows, config.chunk_size, WIDTH)
    if noise is None:
        noise = torch.randn(shape, device=picture.device, dtype=policy.model.policy_backend.flow._compute_dtype())
    if tuple(noise.shape) != shape:
        raise Unsupported(f"noise shaped {tuple(noise.shape)}, expected {shape}")
    noise = noise.to(picture.device)
    patches = batch["pixel_values"].view(rows, views * 256, -1)
    out = [frontend.predict(ids, patches[row], picture[row], noise[row], hz)
           for row, (ids, hz) in enumerate(zip(prompts(batch), batch["action_hz"].tolist()))]
    return torch.stack(out)[..., :config.action_feature.shape[0]]


KERNEL_COMPONENT = "lawam"


def attach(policy, frontend=None, **options):
    """Make ``policy.predict_action_chunk`` run on the native pipeline; returns ``policy``. Options:
    ``precision`` ("w8a16", "bf16"), ``offload_policy`` and those of :func:`build_frontend`."""
    import sys

    return _attach.attach(sys.modules[__name__], policy, frontend, **options)
