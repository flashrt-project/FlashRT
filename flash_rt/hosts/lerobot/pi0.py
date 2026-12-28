"""LeRobot π0 on the native π0 pipeline.

:func:`attach` replaces the policy's ``predict_action_chunk`` with one computed by the native frontend; :func:`detach`
puts the policy's own method back. The inputs are LeRobot's, unchanged: the prompt's token ids, the views after the
policy's own resize and pixel mapping, the normalised and padded state, and the noise. The output is what the policy's
method returns: normalised actions, cut to the action dimension.

The views and the token ids are prepared as π0.5's are (:mod:`flash_rt.hosts.lerobot.pi05`), a camera the batch does not
have included: it is left out, as LeRobot masks its slot. The rows of a batch run one after another, each with the same
result as alone.

In fp8 the pictures and the prompt are computed in FP8 and the action expert in FP16: the expert's activations follow
the state and the noise, and in FP8 a gripper that closes a few steps early was the result. ``use_fp8_decoder=True``
computes the expert in FP8 too. FP8 needs a calibration: from a file, from samples, or from the first observation.
"""

from __future__ import annotations

import torch

from flash_rt.hosts.lerobot import _attach, _rtc, pi05
from flash_rt.hosts.lerobot._attach import (
    Unsupported,
    calibrate_on_first_batch,
    detach,
    read_calibration,
    write_calibration,
)
from flash_rt.hosts.lerobot._checkpoint import checkpoint_dir

__all__ = ["Unsupported", "attach", "build_frontend", "calibrate", "check_supported", "detach", "predict_chunk",
           "read_calibration"]

HARDWARE = {"rtx_sm120": {"tiers": ("fp8", "fp16"), "default": "fp8", "verified": True},
            "rtx_sm89": {"tiers": ("fp8", "fp16"), "default": "fp8", "verified": True}}
FRONTEND = ("flash_rt.frontends.torch.pi0_rtx", "Pi0TorchFrontendRtx")
TIERS = {"fp8": {"use_fp8": True, "use_fp8_decoder": False}, "fp16": {"use_fp8": False, "use_fp8_decoder": False}}

WIDTH = 32                      # of the state and the actions the model computes
_MODEL = {"paligemma_variant": "gemma_2b", "action_expert_variant": "gemma_300m", "max_state_dim": WIDTH,
          "max_action_dim": WIDTH, "image_resolution": (224, 224), "min_period": 4e-3, "max_period": 4.0,
          "n_obs_steps": 1}


def check_supported(policy) -> None:
    """Raise :class:`Unsupported` naming the first option the pipeline does not compute."""
    _attach.refuse_adapter(policy)
    config = policy.config
    if config.type != "pi0":
        raise Unsupported(f"policy type {config.type!r}; this binding computes pi0")
    facts = {name: getattr(config, name, value) for name, value in _MODEL.items()}
    _attach.check_model({**facts, "image_resolution": tuple(config.image_resolution)}, _MODEL)
    if not pi05.camera_views(config):
        raise Unsupported("no camera")


def resolve_tier(precision, hardware: str) -> str:
    return _attach.resolve_tier(HARDWARE, precision, hardware)


def native_tensors(state_dict) -> dict:
    """The policy's tensors under the names the native loader reads. The loader takes the prompt's table from
    ``lm_head``; it gets the one LeRobot embeds with and trains (:class:`flash_rt.hosts.lerobot.pi05._PipelineNames`)."""
    names = pi05._PipelineNames(state_dict)
    return {name: names[name] for name in names.keys() if not name.endswith("language_model.embed_tokens.weight")}


def build_frontend(policy, *, precision=None, hardware=None, allow_unverified=False, **frontend_kwargs):
    """The native frontend computing ``policy``'s chunks with the weights it holds now."""
    from flash_rt.hosts.lerobot._pi0_frontend import host_frontend_class

    check_supported(policy)
    tier, native = _attach.native_frontend(HARDWARE, FRONTEND, precision, hardware, allow_unverified)
    options = {**TIERS[tier], **frontend_kwargs}
    if options["use_fp8_decoder"] and not options["use_fp8"]:
        raise Unsupported("use_fp8_decoder in the fp16 tier; the pipeline computes the action expert in FP8 with the "
                          "fp8 tier only")
    config = policy.config
    with checkpoint_dir(native_tensors(policy.state_dict())) as path:
        frontend = host_frontend_class(native)(
            path, num_views=pi05.camera_views(config), chunk_size=config.chunk_size,
            max_prompt_len=config.tokenizer_max_length, num_steps=config.num_inference_steps, **options)
    frontend.lerobot_tier = tier
    return frontend


def calibration_samples(policy, batches) -> list:
    """The rows of one batch or a list of batches as the frontend's calibration samples."""
    samples = []
    for batch in [batches] if isinstance(batches, dict) else batches:
        views, token_ids = pi05.model_inputs(policy, batch)
        state = policy.prepare_state(batch)
        samples += [{"image_tensors": views[row], "prompt_tokens": ids, "state": state[row]}
                    for row, ids in enumerate(token_ids)]
    return samples


def calibrate(frontend, policy, batches, *, percentile=99.9, save_to=None) -> dict:
    """Measure the calibration on the rows of ``batches``; returns it (and writes it to ``save_to``)."""
    samples = calibration_samples(policy, batches)
    pi05.settle_views(frontend, samples[0]["image_tensors"].shape[0])
    frontend.calibrate_samples(samples, percentile=percentile)
    state = frontend.calibration_state()
    if save_to is not None:
        write_calibration(state, save_to)
    return state


@torch.no_grad()
def predict_chunk(frontend, policy, batch, noise=None, **kwargs):
    """``policy.predict_action_chunk(batch, noise=noise)`` computed by ``frontend``, with the policy's arguments for
    real-time chunking where its config has that on."""
    given = _rtc.split(kwargs)
    config = policy.config
    samples = calibration_samples(policy, batch)
    views = samples[0]["image_tensors"]
    shape = (len(samples), config.chunk_size, WIDTH)
    if noise is None:
        noise = policy.model.sample_noise(shape, views.device)
    if tuple(noise.shape) != shape:
        raise Unsupported(f"noise shaped {tuple(noise.shape)}, expected {shape}")
    longest = max(len(sample["prompt_tokens"]) for sample in samples)
    if longest > frontend.max_prompt_len:
        raise Unsupported(f"{longest} prompt tokens; the policy's tokenizer_max_length is {frontend.max_prompt_len}")
    pi05.settle_views(frontend, views.shape[0])
    if not frontend.holds_calibration or frontend.calibration_provisional:
        flat = torch.stack([sample["image_tensors"].flatten(1) for sample in samples])
        calibrate_on_first_batch(frontend, samples, blank=bool((flat.amax(-1) == flat.amin(-1)).all()))
    guidance = _rtc.guided(policy, given, rows=len(samples), horizon=shape[1], width=WIDTH,
                           steps=config.num_inference_steps)
    out = [frontend.chunk(sample["prompt_tokens"], sample["image_tensors"], sample["state"],
                          noise[row].to(views.device), guidance and guidance[row])
           for row, sample in enumerate(samples)]
    if guidance is None and _rtc.enabled(policy):
        frontend.prepare_guidance()     # now, not in the call that continues this chunk
    return torch.stack(out)[:, :, :config.output_features[pi05.ACTION].shape[0]]


KERNEL_COMPONENT = "pi0"


def attach(policy, frontend=None, **options):
    """Make ``policy.predict_action_chunk`` run on the native pipeline; returns ``policy``. Options: ``precision``
    ("fp8" or "fp16"), the calibration's and ``offload_policy`` (:func:`flash_rt.hosts.lerobot._attach.attach`)."""
    import sys

    return _attach.attach(sys.modules[__name__], policy, frontend, **options)
