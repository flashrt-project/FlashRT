"""LeRobot π0.5 on the native Pi0.5 pipeline.

The policy stays the object LeRobot's scripts hold. :func:`attach` replaces
its ``predict_action_chunk`` with one computed by the native frontend, so
``select_action`` and its action queue, ``lerobot-eval`` and anything else
that asks the policy for a chunk run on the pipeline; :func:`detach` puts the
policy's own method back.

The inputs are LeRobot's, unchanged: the token ids its processor wrote (task
and discretised state, at their real length), the views after its own resize
and pixel mapping, and the starting noise. The output is what the policy's
method returns: normalised actions, cut to the action dimension; the
un-normalisation stays in the policy's postprocessor.

A batch of several observations runs as one batched pass where the frontend
offers it (the FP8 tier on a build with its kernels): a row's result does not
depend on the other rows' contents, though its last bits can move with the
number of rows and the longest prompt in the batch (they set the GEMM
shapes). Elsewhere, or with ``batching="rows"``, the rows run one after
another on the single-observation pass, each exactly as it would alone.

Precision is one named tier per hardware (:data:`HARDWARE`, :data:`TIERS`),
passed to the frontend explicitly, so no environment variable changes it;
the tier the frontend ends up computing is checked against the one asked
for. A quantized tier's calibration is one artifact: loaded from a file,
measured on the samples the caller gives, or, failing both, measured on the
first batch; with a file path it is written there and every later process
computes with the same scales.
"""

from __future__ import annotations

from flash_rt.hosts._native import kernels_for
import logging
import pathlib
import sys
import types

import torch

from flash_rt.hosts.lerobot import _attach, _rtc
from flash_rt.hosts.lerobot._same_bits import same_bits_runner
from flash_rt.hosts.lerobot._pi05_frontend import host_frontend_class
from flash_rt.hosts.lerobot._attach import (
    Unsupported,
    calibrate_on_first_batch,
    detach,
    read_calibration,
    write_calibration,
)

logger = logging.getLogger(__name__)

__all__ = ["Unsupported", "attach", "build_frontend", "calibrate", "check_supported", "detach",
           "predict_chunk", "read_calibration", "write_calibration"]

ACTION = "action"
OBS_LANGUAGE_TOKENS = "observation.language.tokens"
OBS_LANGUAGE_ATTENTION_MASK = "observation.language.attention_mask"
ACTION_WIDTH = 32
IMAGE_SIZE = (224, 224)

# Per hardware: the tiers offered, the default, and whether this binding has
# been checked against LeRobot on that hardware (it runs with a warning where not).
HARDWARE = {
    "rtx_sm120": {"tiers": ("fp8", "bf16", "nvfp4", "fused"), "default": "fp8"},
    "rtx_sm89": {"tiers": ("fp8", "bf16", "fused"), "default": "fp8"},
    "rtx_sm90": {"tiers": ("bf16",), "default": "bf16"},
    "rtx_sm80": {"tiers": ("bf16",), "default": "bf16"},
    "thor": {"tiers": ("fp8", "nvfp4"), "default": "fp8"},
}

# Each tier as frontend options and as the precision the frontend must report.
# The FP8 tier takes the skinny decoder kernels where the build and device
# have them and the library GEMMs elsewhere; NVFP4 needs them. Both run a
# chunk of 17 to 64 rows on the wide skinny kernels (decoder_wide_rows).
# "fused" is another pipeline (_pi05_fused.py, on SM89 _pi05_fused_sm89.py): the whole policy in kernels made for one
# shape.
TIERS = {
    "bf16": {"options": {"use_fp8": False},
             "expect": {"fp8": False, "int8": False}},
    "fp8": {"options": {"use_fp8": True, "prefix_precision": "fp8", "decoder_precision": "fp8",
                        "decoder_wide_rows": True},
            "expect": {"fp8": True, "int8": False, "prefix": "fp8", "decoder": "fp8"}},
    "nvfp4": {"options": {"use_fp8": True, "prefix_precision": "nvfp4", "decoder_precision": "nvfp4",
                          "kernel_mode": "skinny", "decoder_wide_rows": True},
              "expect": {"fp8": True, "int8": False, "prefix": "nvfp4", "decoder": "nvfp4",
                         "decoder_kernel": "skinny"}},
    "fused": {"options": {}, "expect": {"fp8": True, "prefix": "nvfp4", "decoder": "nvfp4", "decoder_kernel": "fused"}},
}

# Policy options the pipeline does not compute; each is refused with its name.
# (min_period and max_period set the time embedding, which the pipeline fixes
# at the model's 4e-3 and 4.0; the variants set the layer shapes.)
_REFUSALS = (
    ("paligemma_variant", "gemma_2b", "another PaliGemma variant"),
    ("action_expert_variant", "gemma_300m", "another action expert variant"),
    ("min_period", 4e-3, "another time embedding range"),
    ("max_period", 4.0, "another time embedding range"),
    ("use_visual_memory", False, "visual memory"),
    ("use_proprioceptive_memory", False, "proprioceptive memory"),
    ("n_obs_steps", 1, "more than one observation step"),
)

_SIGLIP = "paligemma.model.vision_tower."
_SIGLIP_NESTED = _SIGLIP + "vision_model."
_EMBEDDINGS = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
_LM_HEAD = "paligemma_with_expert.paligemma.lm_head.weight"


class _PipelineNames:
    """A read-only view of a state dict or a safetensors file under the names the pipeline's loader reads.

    transformers 5 keeps the SigLIP tower's parameters directly under
    ``vision_tower.``; the loader reads the ``vision_tower.vision_model.``
    names of the earlier layout. The loader also takes the token embeddings
    from ``lm_head``, which openpi's checkpoints tie to them; LeRobot embeds
    with ``embed_tokens`` and trains that one alone, so where a source has it,
    ``lm_head`` reads as it. Only names change; no tensor is copied.
    """

    def __init__(self, source):
        if isinstance(source, (str, pathlib.Path)):
            from safetensors import safe_open

            self._file = safe_open(str(source), framework="pt")
            names = list(self._file.keys())
            self._get = self._file.get_tensor
        else:
            names = list(source.keys())
            self._get = source.__getitem__
        self._to_source = {self._pipeline_name(n): n for n in names}
        for name in names:
            if name.endswith(_EMBEDDINGS):
                self._to_source[name.removesuffix(_EMBEDDINGS) + _LM_HEAD] = name

    @staticmethod
    def _pipeline_name(name: str) -> str:
        at = name.find(_SIGLIP)
        if at < 0 or name.startswith(_SIGLIP_NESTED, at):
            return name
        return name[:at] + _SIGLIP_NESTED + name[at + len(_SIGLIP):]

    def keys(self):
        return list(self._to_source)

    def __getitem__(self, name):
        return self._get(self._to_source[name])

    def __contains__(self, name):
        return name in self._to_source


def camera_views(config) -> int:
    """How many cameras the policy names, without the slots ``empty_cameras`` adds."""
    empty = {f"observation.images.empty_camera_{i}" for i in range(getattr(config, "empty_cameras", 0))}
    return sum(key not in empty for key in config.image_features)


def check_supported(policy) -> None:
    """Raise :class:`Unsupported` naming the first option the pipeline does not compute."""
    _attach.refuse_adapter(policy)
    config = policy.config
    if getattr(config, "type", "pi05") != "pi05":
        raise Unsupported(f"policy type {config.type!r}; this binding computes pi05")
    for name, expected, what in _REFUSALS:
        if getattr(config, name, expected) != expected:
            raise Unsupported(f"{what} ({name}={getattr(config, name)!r})")
    if tuple(config.image_resolution) != IMAGE_SIZE:
        raise Unsupported(f"image_resolution {tuple(config.image_resolution)}; the pipeline takes {IMAGE_SIZE}")
    if config.max_action_dim != ACTION_WIDTH:
        raise Unsupported(f"max_action_dim {config.max_action_dim}; the pipeline's action width is {ACTION_WIDTH}")
    if not camera_views(config):
        raise Unsupported("no camera")


def resolve_tier(precision: str | None, hardware: str) -> str:
    """The tier to run: ``precision`` or the hardware's default, refused where it is not offered."""
    entry = HARDWARE.get(hardware)
    if entry is None:
        raise Unsupported(f"hardware {hardware!r}; this binding runs on {sorted(HARDWARE)}")
    tier = entry["default"] if precision is None else precision
    if tier not in TIERS:
        raise Unsupported(f"precision {tier!r}; the tiers are {sorted(TIERS)}")
    if tier not in entry["tiers"]:
        raise Unsupported(f"precision {tier!r} on {hardware}; it offers {list(entry['tiers'])}")
    return tier


def check_tier(policy, tier: str, hardware: str) -> None:
    """Refuse the policy or the device ``tier`` does not run; asked before its kernels are downloaded or built."""
    if tier != "fused":
        return
    config = policy.config
    shape = {"views": camera_views(config), "chunk_size": config.chunk_size}
    if hardware == "rtx_sm89":
        from flash_rt.hosts.lerobot import _pi05_fused_sm89

        _attach.refuse_other_sm89_devices("Pi0.5")
        why = _pi05_fused_sm89.refusal(**shape, rtc=_rtc.enabled(policy))
    else:
        from flash_rt.hosts.lerobot import _pi05_fused

        trained = _rtc.enabled(policy) and getattr(config.rtc_config, "mode", "guided") == "trained"
        why = _pi05_fused.refusal(**shape, trained_rtc=trained)
    if why is not None:
        raise Unsupported(f"{why} (the other precisions take it)")


def _tier_options(tier: str) -> dict:
    options = dict(TIERS[tier]["options"])
    if tier == "fp8":
        fvk = kernels_for("pi05")

        probe = getattr(fvk, "pi05_dec_skinny_available", None)
        options["kernel_mode"] = "skinny" if probe is not None and probe() else "cublaslt"
    return options


def _frontend_class(hardware: str):
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
    from flash_rt.hardware import resolve_pipeline_class

    cls = resolve_pipeline_class("pi05", "torch", hardware)
    if not (isinstance(cls, type) and issubclass(cls, Pi05TorchFrontendRtx)):
        raise Unsupported(f"the pi05 frontend on {hardware} does not take host-prepared inputs")
    return host_frontend_class(cls)


BATCHING = ("auto", "rows")


def _weights(policy, checkpoint_dir):
    if checkpoint_dir is not None:
        return _PipelineNames(pathlib.Path(checkpoint_dir) / "model.safetensors")
    return _PipelineNames(policy.state_dict())


def _thor_frontend(policy, tier, prompt_mode, checkpoint_dir, frontend_kwargs):
    """Thor's own pipeline: one graph for every prompt length, the rows one after another."""
    config = policy.config
    if frontend_kwargs or prompt_mode != "fixed":
        raise Unsupported(f"frontend options on thor ({sorted(frontend_kwargs) or 'prompt_mode'})")
    from flash_rt.hosts.lerobot._pi05_thor import HostPi05Thor, HostPi05ThorFP4

    cls = {"fp8": HostPi05Thor, "nvfp4": HostPi05ThorFP4}[tier]
    frontend = cls(_weights(policy, checkpoint_dir), num_views=camera_views(config), chunk_size=config.chunk_size,
                   num_steps=config.num_inference_steps)
    effective = frontend.effective_precision()
    if effective["decoder"] != tier:
        logger.info("FlashRT: %s on thor with a chunk_size of %d and %d steps runs the action decoder in %s; its NVFP4 "
                    "decoder takes 10 or 50 rows in 10 steps", tier, config.chunk_size, config.num_inference_steps,
                    effective["decoder"])
    _attach.look_for_fa4()
    frontend.lerobot_tier, frontend.lerobot_batching = tier, "rows"
    return frontend


def _fused_frontend(policy, tier, hardware, checkpoint_dir, frontend_kwargs):
    """The fused pipeline: a graph for every prompt length, the rows one after another."""
    if frontend_kwargs:
        raise Unsupported(f"frontend options in the fused tier ({sorted(frontend_kwargs)})")
    if hardware == "rtx_sm89":
        from flash_rt.frontends.torch.pi05_rtx_fused_sm89 import Pi05TorchFrontendRtxFusedSm89 as native
        from flash_rt.hosts.lerobot import _pi05_fused_sm89 as host
    else:
        from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4 as native
        from flash_rt.hosts.lerobot import _pi05_fused as host

    cls = host.host_frontend_class(native)
    frontend = cls(_weights(policy, checkpoint_dir), chunk_size=policy.config.chunk_size,
                   num_steps=policy.config.num_inference_steps)
    frontend.lerobot_tier, frontend.lerobot_batching = tier, "rows"
    return frontend


def build_frontend(policy, *, precision=None, prompt_mode="fixed", checkpoint_dir=None,
                   hardware=None, allow_unverified=False, batching="auto", **frontend_kwargs):
    """The native frontend computing ``policy``'s chunks, in a named precision tier.

    The weights are the policy's own (``policy.state_dict()``, what it holds
    now: a fine-tuned or merged model included) unless ``checkpoint_dir``
    names a directory with a ``model.safetensors`` to read instead.
    ``prompt_mode`` is the frontend's ``state_prompt_mode``: "fixed" (one
    pipeline for every prompt length) or "exact" (one per length; faster
    per call, a build the first time a length appears); the fused tier always
    has one per length, made in some 20 ms. The tier's options
    cannot be overridden through ``frontend_kwargs``. ``batching`` is how a
    batch of several observations runs: "auto" (one batched pass where the
    frontend offers it, the rows one after another elsewhere) or "rows"
    (always one after another, each row exactly as it would run alone).
    """
    from flash_rt.hardware import detect_arch

    if batching not in BATCHING:
        raise Unsupported(f"batching is one of {BATCHING}, got {batching!r}")
    check_supported(policy)
    hardware = hardware or detect_arch()
    tier = resolve_tier(precision, hardware)
    if hardware == "thor":
        return _thor_frontend(policy, tier, prompt_mode, checkpoint_dir, frontend_kwargs)
    check_tier(policy, tier, hardware)
    if tier == "fused":
        return _fused_frontend(policy, tier, hardware, checkpoint_dir, frontend_kwargs)
    options = _tier_options(tier)
    clash = sorted(set(options) & set(frontend_kwargs))
    if clash:
        raise Unsupported(f"{clash} are set by the precision tier; choose precision= instead")
    config = policy.config
    weights = _weights(policy, checkpoint_dir)
    frontend = _frontend_class(hardware)(
        None,
        num_views=camera_views(config),
        chunk_size=config.chunk_size,
        num_steps=config.num_inference_steps,
        weights=weights,
        norm_stats=None,
        state_prompt_mode=prompt_mode,
        **options,
        **frontend_kwargs,
    )
    # The frontend times cuBLASLt's candidates for each GEMM and keeps the
    # fastest, a pick (and so the bits) that can differ between processes;
    # here every GEMM keeps the heuristic's algorithm, run by the fastest
    # algorithm with the same bits, so a process computes what any other does.
    frontend.gemm = same_bits_runner(frontend.gemm)
    effective = frontend.effective_precision()
    for key, value in TIERS[tier]["expect"].items():
        if effective.get(key) != value:
            raise Unsupported(f"the {tier} tier was asked for but the frontend computes {key}={effective.get(key)!r} "
                              "(an environment override such as FVK_PI05_RTX_FORCE_BF16 or FVK_PI05_RTX_FORCE_INT8?)")
    frontend.lerobot_tier = tier
    frontend.lerobot_batching = batching
    return frontend


# ── inputs ────────────────────────────────────────────────────────────

def _prepare_images(policy, batch):
    """The policy's own ``_preprocess_images`` on the compute device.

    That method prepares the views on the device of the policy's weights;
    after :func:`attach` has moved them off the GPU it is called with the
    compute device in their place. It reads only ``config`` and that device.
    """
    if getattr(policy, "_flashrt_device", None) is None:
        return policy._preprocess_images(batch)
    marker = torch.empty(0, device=policy._flashrt_device)
    stand_in = types.SimpleNamespace(config=policy.config, parameters=lambda: iter((marker,)))
    return type(policy)._preprocess_images(stand_in, batch)


def model_inputs(policy, batch):
    """``(views, token_ids)`` for a batch, as the policy's model gets them.

    ``views`` is ``(B, V, H, W, 3)`` in [-1, 1] from the policy's own image
    preparation, on the compute device. A camera the policy names and the
    batch does not have is left out: LeRobot fills its slot with a blank image
    and masks it, so it takes no position and nothing attends to it.
    ``token_ids`` holds, per row, the ids under that row's attention mask.
    """
    images, image_masks = _prepare_images(policy, batch)
    given = torch.stack(list(image_masks)).cpu()
    if bool((given.any(dim=1) != given.all(dim=1)).any()):
        raise Unsupported("a camera view masked in some rows of the batch")
    images = [image for image, here in zip(images, given[:, 0].tolist()) if here]
    views = torch.stack([image.permute(0, 2, 3, 1) for image in images], dim=1)
    # The ids pick each row's pipeline on the host: one transfer for the whole batch.
    tokens = batch[OBS_LANGUAGE_TOKENS]
    ids, masks = torch.stack((tokens.long(), batch[OBS_LANGUAGE_ATTENTION_MASK].to(tokens.device).long())).cpu()
    token_ids = [row[keep.bool()].tolist() for row, keep in zip(ids, masks)]
    return views, token_ids


def settle_views(frontend, views: int) -> None:
    """Have ``frontend`` run on the batch's camera count. A pipeline is built for one count, and the policy may name
    more cameras than the robot has, so the first observations decide it (a warm-up's do); once the frontend is
    calibrated the count stays."""
    if views == frontend.num_views:
        return
    if frontend.holds_calibration and not getattr(frontend, "calibration_provisional", False):
        raise Unsupported(f"{views} camera views in the batch; the pipeline is set up for {frontend.num_views}")
    logger.info("FlashRT: %d camera views in the batch, the pipeline was built for %d; building it for %d",
                views, frontend.num_views, views)
    frontend.set_num_views(views)


def calibration_samples(policy, batches):
    """The rows of one batch or a list of batches as the frontend's calibration samples."""
    if isinstance(batches, dict):
        batches = [batches]
    samples = []
    for batch in batches:
        views, token_ids = model_inputs(policy, batch)
        samples += [{"image_tensors": views[b], "prompt_tokens": ids} for b, ids in enumerate(token_ids)]
    return samples


# ── calibration ───────────────────────────────────────────────────────

def calibrate(frontend, policy, batches, *, percentile=99.9, save_to=None) -> dict:
    """Measure the calibration on the rows of ``batches``; returns it (and writes it to ``save_to``)."""
    samples = calibration_samples(policy, batches)
    settle_views(frontend, samples[0]["image_tensors"].shape[0])
    if samples[0]["image_tensors"].is_cuda:
        # Calibration runs on a stream of the frontend's; let it see the views.
        torch.cuda.current_stream().synchronize()
    frontend.calibrate_samples(samples, percentile=percentile)
    state = frontend.calibration_state()
    if save_to is not None:
        write_calibration(state, save_to)
    return state


@torch.no_grad()
def predict_chunk(frontend, policy, batch, noise=None, **kwargs):
    """``policy.predict_action_chunk(batch, noise=noise)`` computed by ``frontend``.

    Returns ``(B, chunk_size, action_dim)`` float32 on the compute device.
    ``noise`` is ``(B, chunk_size, 32)``; without it the draw is the policy's
    own sampler's. Several rows run as one batched pass when the frontend
    offers it and its batching is "auto" (a row independent of the other
    rows' contents, in the tier's arithmetic but not the single pass's bits;
    its last bits can move with the number of rows and the longest prompt);
    otherwise one after another on the single-observation pipeline, each
    exactly as it would alone. A frontend without a calibration takes one
    from this batch's rows first.

    With real-time chunking (``policy.config.rtc_config``) the arguments
    ``inference_delay``, ``prev_chunk_left_over`` and ``execution_horizon``
    are the policy's own; rows that continue a chunk run one after another.
    """
    given = _rtc.split(kwargs)
    config = policy.config
    views, token_ids = model_inputs(policy, batch)
    rows = views.shape[0]
    shape = (rows, config.chunk_size, ACTION_WIDTH)
    if noise is None:
        noise = policy.model.sample_noise(shape, views.device)
    if tuple(noise.shape) != shape:
        raise Unsupported(f"noise shaped {tuple(noise.shape)}, expected {shape}")
    noise = noise.to(views.device)

    settle_views(frontend, views.shape[1])
    if not frontend.holds_calibration or getattr(frontend, "calibration_provisional", False):
        # the FP8 scales are measured on this batch (the BF16 tier only builds its graph here)
        flat = views.reshape(rows, views.shape[1], -1)
        blank = bool(frontend.effective_precision().get("fp8")
                     and (flat.amax(dim=-1) == flat.amin(dim=-1)).all())
        if views.is_cuda:
            torch.cuda.current_stream().synchronize()
        calibrate_on_first_batch(frontend, [{"image_tensors": views[b], "prompt_tokens": ids}
                                            for b, ids in enumerate(token_ids)], blank=blank)

    action_dim = config.output_features[ACTION].shape[0]
    guidance, noise = _guidance(policy, given, noise)
    if guidance is None and _batched(frontend, rows):
        return frontend.infer_normalized_batch(views, token_ids, noise=noise)[:, :, :action_dim].float()
    out = torch.empty((rows, config.chunk_size, action_dim), dtype=torch.float32, device=views.device)
    for b, guide in enumerate(guidance or [None] * rows):
        frontend.set_prompt_tokens(token_ids[b])
        out[b] = frontend.infer_normalized({"image_tensors": views[b]}, noise=noise[b], guidance=guide)[:, :action_dim]
        if guide is not None:
            guide.settle(out[b])
    if guidance is None and _rtc.enabled(policy):
        frontend.prepare_guidance()     # now, not in the call that continues this chunk
    return out


def _guidance(policy, given: dict, noise):
    """``(the guidance of each row or None, the noise they start from)``."""
    rows, horizon, width = noise.shape
    steps = policy.config.num_inference_steps
    if not (_rtc.enabled(policy) and _rtc.mode(policy) == "trained"):
        return _rtc.guided(policy, given, rows=rows, horizon=horizon, width=width, steps=steps), noise
    guidance = _rtc.trained(policy, given, noise, steps=steps)
    if guidance is not None:            # the rows taken over are where they end from the first step on
        noise = noise.clone()
        for row, guide in zip(noise, guidance):
            guide.settle(row)
    return guidance, noise


def _batched(frontend, rows: int) -> bool:
    """Whether a batch of ``rows`` runs as one batched pass on ``frontend``."""
    if rows < 2 or getattr(frontend, "lerobot_batching", "auto") != "auto":
        return False
    refusal = getattr(frontend, "batch_refusal", None)
    return refusal is not None and refusal() is None


# ── attach / detach ───────────────────────────────────────────────────

KERNEL_COMPONENT = "pi05"
TIER_COMPONENTS = {"fused": "pi05-fused"}


def attach(policy, frontend=None, **options):
    """Make ``policy.predict_action_chunk`` run on the native pipeline; returns ``policy``.

    ``frontend`` is reused when given, else built by :func:`build_frontend`
    with the build options (``precision``, ``prompt_mode``, ...); a given
    frontend takes ``batching`` and no other build option. The calibration
    options (``calibration``, ``sample_batch``, ``calibration_percentile``)
    and ``offload_policy`` are :func:`flash_rt.hosts.lerobot._attach.attach`'s.
    """
    if frontend is not None and "batching" in options:
        batching = options.pop("batching")
        if batching not in BATCHING:
            raise Unsupported(f"batching is one of {BATCHING}, got {batching!r}")
        frontend.lerobot_batching = batching
    return _attach.attach(sys.modules[__name__], policy, frontend, **options)
