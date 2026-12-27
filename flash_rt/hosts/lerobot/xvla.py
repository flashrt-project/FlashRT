"""LeRobot X-VLA on the native X-VLA pipeline.

:func:`attach` replaces the policy's ``predict_action_chunk`` with one computed by the native frontend;
:func:`detach` puts the policy's own method back. The inputs are LeRobot's, unchanged: the token ids, the pictures
(prepared by the policy's own method: resizing, padding), the state, the domain and the noise. The output is what the
policy's method returns, its action space's postprocessing included.

The pipeline computes X-VLA in the shape the released checkpoints have: 50 prompt tokens, two cameras and one empty
one, 30 actions of width 20. Any domain, any action space that is that wide, any state up to 20 values and any number
of denoising steps. The rows of a batch run one after another, each with the same result as alone. There is nothing to
calibrate.
"""

from __future__ import annotations

import re

import torch

from flash_rt.hosts.lerobot import _attach
from flash_rt.hosts.lerobot._attach import Unsupported, detach
from flash_rt.hosts.lerobot._checkpoint import checkpoint_dir

__all__ = ["Unsupported", "attach", "build_frontend", "check_supported", "detach", "predict_chunk"]

# (the native pipeline's fp8 and bf16 stop in its text encoder, on a buffer only nvfp4 allocates)
HARDWARE = {"rtx_sm120": {"tiers": ("nvfp4",), "default": "nvfp4", "verified": True}}
FRONTEND = ("flash_rt.frontends.torch.xvla_rtx", "XVLATorchFrontendRtx")

TOKENS, CHUNK, WIDTH, CAMERAS, SIDE = 50, 30, 20, 2, 224

# The model the pipeline computes, as read from the policy; one that differs is refused with the first difference.
_MODEL = {
    "chunk_size": CHUNK, "action width": WIDTH, "state width": WIDTH, "hidden_size": 1024, "depth": 24, "num_heads": 16,
    "mlp_ratio": 4.0, "len_soft_prompts": 32, "dim_time": 32, "use_hetero_proj": False, "use_proprio": True,
    "views": CAMERAS + 1, "vision": ((256, 512, 1024, 2048), (1, 1, 9, 1), (8, 16, 32, 64), 12, 1024),
    "text": (12, 16, 4096, 1024),
}

# LeRobot's names of the Florence-2 part -> the names the released checkpoint has, which the native frontend reads.
_VLM = "model.vlm."
_ATTENTION = {"spatial_block": "window_attn", "channel_block": "channel_attn"}
_BLOCK = re.compile(r"(vision_tower\.blocks\.\d+\.\d+\.(spatial_block|channel_block)\.)(\w+)\.(.+)")
_PARTS = {"vision_tower.convs": (r"^(vision_tower\.convs\.\d+\.)conv\.", r"\1proj."),
          "language_model": (r"^language_model\.", "language_model.model."),
          "image_proj_norm": (r"^multi_modal_projector\.image_proj_norm\.", "image_proj_norm."),
          "position": (r"^multi_modal_projector\.image_position_embed\.", "image_pos_embed."),
          "temporal": (r"^multi_modal_projector\.visual_temporal_embed\.", "visual_temporal_embed.")}


def _native_name(name: str) -> str:
    if not name.startswith(_VLM):
        return name
    name = name[len(_VLM):]
    block = _BLOCK.match(name)
    if block:
        head, kind, part, rest = block.groups()
        attention = _ATTENTION[kind]
        part = {"conv1": "conv1.fn.dw", "conv2": "conv2.fn.dw", "norm1": f"{attention}.norm", "norm2": "ffn.norm",
                attention: f"{attention}.fn", "ffn": "ffn.fn.net"}[part]
        return f"{_VLM}{head}{part}.{rest}"
    for pattern, replacement in _PARTS.values():
        name = re.sub(pattern, replacement, name)
    return _VLM + name


def native_tensors(state_dict) -> dict:
    """The policy's tensors under the names (and in the layout) the native frontend reads."""
    out = {}
    for name, tensor in state_dict.items():
        if name == f"{_VLM}multi_modal_projector.image_projection.weight":
            out[f"{_VLM}image_projection"] = tensor.t()
        else:
            out[_native_name(name)] = tensor
    # the table the policy embeds a prompt with
    out[f"{_VLM}language_model.model.encoder.embed_tokens.weight"] = state_dict[f"{_VLM}language_model.shared.weight"]
    return out


def trained_views(config) -> int:
    """The camera slots the model was made with. LeRobot writes an empty camera into the saved input features and,
    when it reads them back, counts it a second time (one more slot of zeros behind the last)."""
    views, saved = config.num_image_views, sum("empty_camera" in name for name in config.image_features)
    if saved and views == len(config.image_features) + config.empty_cameras:
        views -= min(saved, config.empty_cameras)
    return views


def _model_facts(policy) -> dict:
    config, model = policy.config, policy.model
    vision, text = model.vlm.config.vision_config, model.vlm.config.text_config
    return {
        "chunk_size": config.chunk_size, "action width": model.dim_action, "state width": model.dim_proprio,
        "hidden_size": config.hidden_size, "depth": config.depth, "num_heads": config.num_heads,
        "mlp_ratio": float(config.mlp_ratio), "len_soft_prompts": config.len_soft_prompts, "dim_time": config.dim_time,
        "use_hetero_proj": config.use_hetero_proj, "use_proprio": config.use_proprio,
        "views": trained_views(config),
        "vision": (tuple(vision.embed_dim), tuple(vision.depths), tuple(vision.num_heads), vision.window_size,
                   vision.projection_dim),
        "text": (text.encoder_layers, text.encoder_attention_heads, text.encoder_ffn_dim, text.d_model),
    }


def zeroed_channels(space) -> tuple:
    """The channels the policy's action space zeroes before the model sees a state and an action, as its own
    ``preprocess`` does it; :class:`Unsupported` for one that does anything else there."""
    probe = torch.arange(1.0, WIDTH + 1).expand(1, 1, WIDTH)
    state, action = space.preprocess(probe[:, 0].clone(), probe.clone())
    gone = tuple((action[0, 0] == 0).nonzero().flatten().tolist())
    expected = probe[0, 0].clone()
    expected[list(gone)] = 0
    if len(gone) > 2 or state.shape != (1, WIDTH) or not (
            torch.equal(state[0], expected) and torch.equal(action[0, 0], expected)):
        raise Unsupported(f"action space {space.name!r}: the pipeline zeroes at most two channels, the same of the "
                          "state and the actions, before the model")
    return gone


def check_supported(policy) -> None:
    """Raise :class:`Unsupported` naming the first thing the pipeline does not compute."""
    _attach.refuse_adapter(policy)
    if policy.config.type != "xvla":
        raise Unsupported(f"policy type {policy.config.type!r}; this binding computes xvla")
    _attach.check_model(_model_facts(policy), _MODEL)
    zeroed_channels(policy.model.action_space)


def resolve_tier(precision, hardware: str) -> str:
    return _attach.resolve_tier(HARDWARE, precision, hardware)


def build_frontend(policy, *, precision=None, hardware=None, allow_unverified=False, **frontend_kwargs):
    """The native frontend computing ``policy``'s chunks with the weights it holds now."""
    from flash_rt.hosts.lerobot._xvla_frontend import host_frontend_class

    check_supported(policy)
    tier, native = _attach.native_frontend(HARDWARE, FRONTEND, precision, hardware, allow_unverified)
    config = policy.config
    with checkpoint_dir(native_tensors(policy.state_dict()), {"tokenizer_name": config.tokenizer_name}) as path:
        frontend = host_frontend_class(native)(
            path, precision=tier, state_width=WIDTH, zeroed=zeroed_channels(policy.model.action_space),
            steps=max(1, int(config.num_denoising_steps)), **frontend_kwargs)
    frontend.lerobot_tier = tier
    return frontend


@torch.no_grad()
def predict_chunk(frontend, policy, batch, noise=None, **kwargs):
    """``policy.predict_action_chunk(batch, noise=noise)`` computed by ``frontend``."""
    _attach.refuse_arguments(kwargs)
    given = policy._build_model_inputs(batch)
    ids, images, mask, state = (given[k] for k in ("input_ids", "image_input", "image_mask", "proprio"))
    rows = ids.shape[0]
    if ids.shape[1] != TOKENS:
        raise Unsupported(f"{ids.shape[1]} prompt tokens; the pipeline takes {TOKENS} (the tokenizer step's max_length)")
    if mask.tolist() != [[view < CAMERAS for view in range(mask.shape[1])]] * rows:
        raise Unsupported(f"cameras {mask.tolist()[0]}; the pipeline takes {CAMERAS}, the empty ones behind them")
    if tuple(images.shape[-2:]) != (SIDE, SIDE):
        raise Unsupported(f"pictures of {tuple(images.shape[-2:])}; the pipeline takes {SIDE} x {SIDE}: set "
                          f"resize_imgs_with_padding=({SIDE}, {SIDE})")
    shape = (rows, CHUNK, WIDTH)
    if noise is None:
        noise = torch.randn(shape, device=images.device, dtype=policy.config.dtype)
    if tuple(noise.shape) != shape:
        raise Unsupported(f"noise shaped {tuple(noise.shape)}, expected {shape}")
    noise = noise.to(images.device)
    out = []
    for row, domain in enumerate(given["domain_id"].tolist()):
        frontend.set_domain(domain)
        out.append(frontend.chunk(ids[row], images[row, :CAMERAS], state[row], noise[row]))
    return policy.model.action_space.postprocess(torch.stack(out))


KERNEL_COMPONENT = "xvla"


def attach(policy, frontend=None, **options):
    """Make ``policy.predict_action_chunk`` run on the native pipeline; returns ``policy``. Options:
    ``precision`` ("nvfp4"), ``offload_policy`` and those of :func:`build_frontend`."""
    import sys

    return _attach.attach(sys.modules[__name__], policy, frontend, **options)
