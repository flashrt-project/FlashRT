"""LeRobot DM05 on the native DM05 pipeline.

:func:`attach` replaces the policy's ``predict_action_chunk`` with one computed by the native pipeline;
:func:`detach` puts the policy's own method back. The inputs are LeRobot's, unchanged: the token ids and types, the
pictures as its processor scaled them, and the noise (drawn as the policy draws it when none is given).

What it takes: any number of cameras, prompts as long as the policy's tokenizer allows, any action width the model
has, the number of denoising steps the policy is configured for. The rows of a batch run one after another, each with
the same result as alone. A conditioning action prefix is refused. The scales of the static products are a calibration,
loaded from a file or measured on samples or on the first batch.
"""

from __future__ import annotations

import sys

import torch

from flash_rt.hosts.lerobot import _attach
from flash_rt.hosts.lerobot._attach import Unsupported, calibrate_on_first_batch, detach, write_calibration

__all__ = ["Unsupported", "attach", "build_frontend", "calibrate", "check_supported", "detach", "predict_chunk"]

# "nvfp4" is the native frontend's only tier. The 4-bit feed-forward of its prefix takes the actions 2 to 6 times as far
# from the policy's as "fp8" does (on LIBERO up to 0.36 against 0.07), for an eighth less time.
HARDWARE = {"rtx_sm120": {"tiers": ("fp8", "nvfp4"), "default": "fp8", "verified": True}}
FRONTEND = ("flash_rt.frontends.torch.dm05_rtx", "Dm05TorchFrontendRtx")

SIDE, VIEW_TOKENS = 448, 256
TEXT = 512                  # room for a prompt's text where the policy sets no limit

# The model the pipeline computes, as read from the policy; one that differs is refused with the first difference.
_TEXT = (34, 2560, 10240, 8, 4, 256)
_MODEL = {"n_obs_steps": 1, "image_resolution": (SIDE, SIDE), "tokens of a picture": VIEW_TOKENS,
          "vision": (27, 1152, 4304, 16, 14, SIDE), "language model": _TEXT,
          "action expert": (34, 1024, 4096, *_TEXT[3:])}


def _model_facts(policy) -> dict:
    config, core = policy.config, policy.model.config
    vision, sizes = core.vlm_config.vision_config, ("num_hidden_layers", "hidden_size", "intermediate_size",
                                                    "num_attention_heads", "num_key_value_heads", "head_dim")
    return {"n_obs_steps": config.n_obs_steps, "image_resolution": tuple(config.image_resolution),
            "tokens of a picture": core.vlm_config.mm_tokens_per_image,
            "vision": tuple(getattr(vision, name) for name in (*sizes[:4], "patch_size", "image_size")),
            "language model": tuple(getattr(core.vlm_config.text_config, name) for name in sizes),
            "action expert": tuple(getattr(core.action_config, name) for name in sizes)}


def cameras(policy) -> int:
    return len(policy.config.image_keys or policy.config.image_features)


def check_supported(policy) -> None:
    """Raise :class:`Unsupported` naming the first thing the pipeline does not compute."""
    _attach.refuse_adapter(policy)
    if policy.config.type != "dm05":
        raise Unsupported(f"policy type {policy.config.type!r}; this binding computes dm05")
    _attach.check_model(_model_facts(policy), _MODEL)
    if not cameras(policy):
        raise Unsupported("no camera")


def resolve_tier(precision, hardware: str) -> str:
    return _attach.resolve_tier(HARDWARE, precision, hardware)


def build_frontend(policy, *, precision=None, hardware=None, allow_unverified=False):
    """The native frontend computing ``policy``'s chunks with the weights it holds now."""
    from flash_rt.hosts.lerobot._dm05_frontend import host_frontend_class

    check_supported(policy)
    tier, native = _attach.native_frontend(HARDWARE, FRONTEND, precision, hardware, allow_unverified)
    config = policy.config
    frontend = host_frontend_class(native)(
        policy.model, tier=tier, num_views=cameras(policy), num_steps=config.diffusion_steps, chunk=config.chunk_size,
        max_prompt=config.tokenizer_max_length or cameras(policy) * VIEW_TOKENS + TEXT, width=_action_width(policy))
    frontend.lerobot_tier = tier
    return frontend


def _action_width(policy) -> int:
    feature = (policy.config.output_features or {}).get("action")
    return int(feature.shape[-1]) if feature is not None and feature.shape else int(policy.config.max_action_dim)


def samples_of(frontend, policy, batch) -> list:
    """Per row of a batch: the prompt's token ids and types without their padding, and the pictures."""
    given = policy._prepare_model_inputs(batch, include_actions=False)
    _attach.refuse_arguments({name: given.get(name) for name in ("position_ids", "prefill_actions",
                                                                "action_prefill_len")})
    ids, types, views = given["input_ids"], given["token_type_ids"], frontend.num_views
    mask = given.get("attention_mask")
    packed = torch.stack([ids, types, torch.ones_like(ids) if mask is None else mask.to(ids.dtype)]).cpu()
    pictures = given["pixel_values"]
    if pictures.shape != (len(ids) * views, 3, SIDE, SIDE):
        raise Unsupported(f"pictures {tuple(pictures.shape)}; the pipeline takes {views} of 3 x {SIDE} x {SIDE} a row")
    samples = []
    for row, (tokens, kinds, keep) in enumerate(packed.unbind(1)):
        keep = keep.bool()
        tokens, kinds = tokens[keep], kinds[keep]
        if len(tokens) > frontend.max_prompt:
            raise Unsupported(f"{len(tokens)} prompt tokens; the pipeline takes {frontend.max_prompt}")
        if int(kinds.sum()) != views * VIEW_TOKENS:
            raise Unsupported(f"{int(kinds.sum())} picture tokens in the prompt; {views} views have "
                              f"{views * VIEW_TOKENS}")
        samples.append({"ids": tuple(tokens.tolist()), "types": tuple(kinds.tolist()),
                        "images": pictures[row * views:(row + 1) * views]})
    return samples


def calibrate(frontend, policy, batches, *, percentile=99.9, save_to=None) -> dict:
    """Measure the calibration on the rows of ``batches``; returns it (and writes it to ``save_to``)."""
    batches = [batches] if isinstance(batches, dict) else batches
    frontend.calibrate_samples([s for batch in batches for s in samples_of(frontend, policy, batch)],
                               percentile=percentile)
    state = frontend.calibration_state()
    if save_to is not None:
        write_calibration(state, save_to)
    return state


@torch.no_grad()
def predict_chunk(frontend, policy, batch, noise=None, diffusion_steps=None, **kwargs):
    """``policy.predict_action_chunk(batch, noise=noise)`` computed by ``frontend`` (in float32)."""
    _attach.refuse_arguments(kwargs)
    if diffusion_steps not in (None, frontend.num_steps):
        raise Unsupported(f"diffusion_steps={diffusion_steps}; the pipeline was built for {frontend.num_steps}")
    samples = samples_of(frontend, policy, batch)
    if not frontend.holds_calibration or frontend.calibration_provisional:
        pictures = torch.stack([s["images"].flatten(1) for s in samples])
        calibrate_on_first_batch(frontend, samples, blank=bool((pictures.amax(-1) == pictures.amin(-1)).all()))
    core = policy.model.config
    if noise is None:
        noise = torch.randn(len(samples), core.chunk_size, core.action_dim, device=samples[0]["images"].device,
                            dtype=torch.bfloat16 if core.bf16 else torch.float32)
    else:
        noise = policy._prepare_initial_noise(noise, batch_size=len(samples), dtype=torch.bfloat16)
    return torch.stack([frontend.chunk(sample, noise[row]) for row, sample in enumerate(samples)])


KERNEL_COMPONENT = "dm05"


def attach(policy, frontend=None, **options):
    """Make ``policy.predict_action_chunk`` run on the native pipeline; returns ``policy``. Options: ``precision``
    ("fp8", the default, or "nvfp4") and :func:`flash_rt.hosts.lerobot._attach.attach`'s (``calibration``,
    ``sample_batch``, ``offload_policy``, ...)."""
    device = policy.config.device
    policy = _attach.attach(sys.modules[__name__], policy, frontend, **options)
    policy.config.device = device           # DM05Policy.to() writes there where its weights went: the host's memory
    return policy
