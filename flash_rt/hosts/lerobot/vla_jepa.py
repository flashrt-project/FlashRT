"""LeRobot VLA-JEPA on the native VLA-JEPA pipeline (Qwen3-VL-2B and the DiT-B action head).

:func:`attach` replaces the policy's ``predict_action_chunk`` with one computed by the native frontend;
:func:`detach` puts the policy's own method back. The inputs are LeRobot's, unchanged: the pictures as the policy
resizes them, the token ids its processor makes of the instruction, the normalized state and the noise. The output is
what the policy's method returns, normalized actions. The world model takes no part in it, as in the policy.

The rows of a batch run one after another, each with the same result as alone. There is nothing to calibrate. The
pipeline is built for prompts of up to 256 tokens, some 40 of them the instruction's; a longer one builds it again.
"""

from __future__ import annotations

import logging

import torch

from flash_rt.hosts.lerobot import _attach
from flash_rt.hosts.lerobot._attach import Unsupported, detach
from flash_rt.hosts.lerobot._checkpoint import checkpoint_dir

logger = logging.getLogger(__name__)

__all__ = ["Unsupported", "attach", "build_frontend", "check_supported", "detach", "predict_chunk"]

HARDWARE = {"rtx_sm120": {"tiers": ("nvfp4", "fp8", "bf16"), "default": "fp8", "verified": True}}
FRONTEND = ("flash_rt.frontends.torch.vla_jepa_rtx", "VlaJepaTorchFrontendRtx")
TIERS = {"nvfp4": {"llm_precision": "nvfp4", "dit_precision": "nvfp4", "llm_attention": "fp8_fp4out"},
         "fp8": {"llm_precision": "fp8", "dit_precision": "bf16", "llm_attention": "fp8"},
         "bf16": {"llm_precision": "bf16", "dit_precision": "bf16", "llm_attention": "fa2", "bf16_vision": True}}

SIDE, TOKENS_PER_VIEW = 224, 64     # a 224 x 224 picture becomes 16 x 16 patches, 64 tokens
# of a prompt, in tokens; TEXT_ROOM is what the pipeline is built with beside the pictures', for the action queries
# and the instruction
LENGTH_STEP, LONGEST, TEXT_ROOM = 128, 512, 128

# The model the pipeline computes, as read from the policy; one that differs is refused with the first difference.
_MODEL = {
    "language": (2048, 28, 16, 8, 128, 6144), "vision": (1024, 24, 16, 2048, 16, 2, 2, (5, 11, 17)),
    "action head": (12, 64, 16, 1024), "num_embodied_action_tokens_per_instruction": 32,
    "resize_images_to": (SIDE, SIDE),
}

_QWEN = "model.qwen.model."
_READ = (f"{_QWEN}model.visual.", f"{_QWEN}model.language_model.", "model.action_model.")


def native_tensors(state_dict) -> dict:
    """The tensors the native frontend reads, under their names there: Qwen's own for the backbone, the policy's for
    the action head."""
    return {name.removeprefix(_QWEN): tensor for name, tensor in state_dict.items() if name.startswith(_READ)}


def native_config(config) -> dict:
    """The backbone's config as the native frontend reads it: the rotary embedding's numbers where the released
    checkpoint has them."""
    out = config.to_dict()
    text = out["text_config"]
    rope = text.get("rope_parameters") or text["rope_scaling"]
    text["rope_scaling"] = {"mrope_section": list(rope["mrope_section"])}
    text["rope_theta"] = float(rope.get("rope_theta") or text["rope_theta"])
    out["input_features"] = {}      # (asked of the policy's config; the pictures come prepared)
    return out


def _model_facts(policy) -> dict:
    config, model = policy.config, policy.model
    text, vision = model.qwen.model.config.text_config, model.qwen.model.config.vision_config
    head = model.action_model
    blocks = head.model.transformer_blocks
    return {
        "language": (text.hidden_size, text.num_hidden_layers, text.num_attention_heads, text.num_key_value_heads,
                     text.head_dim, text.intermediate_size),
        "vision": (vision.hidden_size, vision.depth, vision.num_heads, vision.out_hidden_size, vision.patch_size,
                   vision.spatial_merge_size, vision.temporal_patch_size, tuple(vision.deepstack_visual_indexes)),
        "action head": (blocks[0].attn1.heads, head.input_embedding_dim // blocks[0].attn1.heads, len(blocks),
                        config.action_hidden_size),
        "num_embodied_action_tokens_per_instruction": config.num_embodied_action_tokens_per_instruction,
        "resize_images_to": tuple(config.resize_images_to) if config.resize_images_to else None,
    }


def check_supported(policy) -> None:
    """Raise :class:`Unsupported` naming the first thing the pipeline does not compute."""
    _attach.refuse_adapter(policy)
    if policy.config.type != "vla_jepa":
        raise Unsupported(f"policy type {policy.config.type!r}; this binding computes vla_jepa")
    _attach.check_model(_model_facts(policy), _MODEL)
    if policy.model.action_model.state_encoder is None:
        raise Unsupported("a policy without a state; the pipeline's action head takes one")


def resolve_tier(precision, hardware: str) -> str:
    return _attach.resolve_tier(HARDWARE, precision, hardware)


def build_frontend(policy, *, precision=None, hardware=None, allow_unverified=False, **frontend_kwargs):
    """The native frontend computing ``policy``'s chunks with the weights it holds now."""
    from flash_rt.hosts.lerobot._vla_jepa_frontend import host_frontend_class

    check_supported(policy)
    tier, native = _attach.native_frontend(HARDWARE, FRONTEND, precision, hardware, allow_unverified)
    config, views = policy.config, len(policy.config.image_features)
    shape = {"num_views": views, "num_image_tokens": views * TOKENS_PER_VIEW, "chunk_size": config.chunk_size,
             "action_dim": config.action_dim, "state_dim": config.state_dim,
             "num_inference_timesteps": config.num_inference_timesteps,
             "timestep_buckets": config.action_num_timestep_buckets}
    # with one or two cameras the native length, 256
    shape["seq_len"] = max(256, min(LONGEST, _rounded(shape["num_image_tokens"] + TEXT_ROOM)))
    with _checkpoint(policy) as path:
        frontend = host_frontend_class(native)(path, **{**shape, **TIERS[tier], **frontend_kwargs})
    frontend.lerobot_tier = tier
    return frontend


def _rounded(tokens: int) -> int:
    return -(-tokens // LENGTH_STEP) * LENGTH_STEP


def _checkpoint(policy):
    return checkpoint_dir(native_tensors(policy.state_dict()), native_config(policy.model.qwen.model.config))


def _add_prompt(frontend, policy, instruction: str) -> None:
    """The token ids of ``instruction``, made by the policy's own processor (which needs the pictures' size only)."""
    model = policy.model
    blank = [torch.zeros(3, SIDE, SIDE) for _ in range(frontend.num_views)]
    given = model.qwen.build_inputs([blank], [instruction], action_prompt=model.replace_prompt,
                                    embodied_prompt=model.embodied_replace_prompt)
    ids = given["input_ids"][0]
    if len(ids) > frontend.seq_len:
        longer = _rounded(len(ids))
        if longer > LONGEST:
            raise Unsupported(f"{len(ids)} prompt tokens (of the pictures, the instruction and the action queries); the "
                              f"pipeline takes up to {LONGEST}")
        logger.warning("FlashRT %s: %d prompt tokens; building the pipeline again for up to %d (once, some seconds; "
                       "runtime_kwargs seq_len=%d builds it so at the start)",
                       frontend.lerobot_tier, len(ids), longer, longer)
        with _checkpoint(policy) as path:
            frontend.lengthen(path, longer)
    frontend.add_prompt(instruction, ids.cpu(), given["image_grid_thw"].cpu(), model.embodied_action_token_id)


@torch.no_grad()
def predict_chunk(frontend, policy, batch, noise=None, **kwargs):
    """``policy.predict_action_chunk(batch, noise=noise)`` computed by ``frontend``."""
    _attach.refuse_arguments(kwargs)
    given = policy._prepare_model_inputs(batch, training=False)
    images, instructions, state = given["images"], given["instructions"], given.get("state")
    if state is None:
        raise Unsupported("a batch without a state; the pipeline's action head takes one")
    rows = len(images)
    shape = (rows, frontend.chunk_size, frontend.action_dim)
    if noise is None:
        noise = torch.randn(shape, dtype=torch.float32, device=state.device)
    if tuple(noise.shape) != shape:
        raise Unsupported(f"noise shaped {tuple(noise.shape)}, expected {shape}")
    noise = noise.to(state.device)
    out = []
    for row, instruction in enumerate(instructions):
        if not frontend.holds_prompt(instruction):
            _add_prompt(frontend, policy, instruction)
        out.append(frontend.chunk(instruction, torch.stack(images[row]), state[row], noise[row]))
    return torch.stack(out)


KERNEL_COMPONENT = "vla_jepa"


def attach(policy, frontend=None, **options):
    """Make ``policy.predict_action_chunk`` run on the native pipeline; returns ``policy``. Options:
    ``precision`` ("nvfp4", "fp8" or "bf16"), ``offload_policy`` and those of :func:`build_frontend`."""
    import sys

    return _attach.attach(sys.modules[__name__], policy, frontend, **options)
