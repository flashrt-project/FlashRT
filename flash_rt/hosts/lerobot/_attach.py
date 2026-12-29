"""What every LeRobot binding shares: attaching a frontend to a policy and
detaching it, and the calibration file.

A binding module provides ``check_supported(policy)``,
``build_frontend(policy, **options)``, ``calibrate(frontend, policy,
batches, *, percentile, save_to)`` and ``predict_chunk(frontend, policy,
batch, noise=None, **kwargs)``; :func:`attach` wires them into the policy.
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import json
import logging
import os
import pathlib
import tempfile
import time
import traceback
import types

import torch

from flash_rt.hardware import detect_arch

from .._native import ensure_native_extensions

logger = logging.getLogger(__name__)


class Unsupported(RuntimeError):
    """The policy, the batch or the device asks for something this binding does not compute."""


def look_for_fa4() -> None:
    """Say how to get FlashAttention-4 where it is not installed: the Thor pipelines that use it are slower without."""
    from flash_rt.hardware.thor import fa4_backend

    if not fa4_backend.is_available():
        logger.warning('FlashRT: FlashAttention-4 makes this policy faster on thor: pip install "flash-rt[thor-fa4]" (%s)',
                       fa4_backend.status())


def refuse_adapter(policy) -> None:
    """A frontend is built from a policy's own tensors; :func:`attach` merges an adapter into them first."""
    if hasattr(policy, "get_base_model"):
        raise Unsupported("a PEFT-wrapped policy; attach() merges its adapter, building a frontend from it does not "
                          "(policy.merge_and_unload())")


def merged(policy, check_supported):
    """``policy``, with the adapter of a PEFT wrapper (LoRA and its kin) merged into the weights: the policy itself, as
    LeRobot's own classes hold it. The pipelines compute one set of weights, and the merged ones give the actions of
    the weights plus the adapter. What the pipeline does not compute is refused before anything is merged. The wrapper
    given is used up: PEFT merges in place."""
    if not hasattr(policy, "get_base_model"):
        return policy
    check_supported(policy.get_base_model())
    return merge_adapter(policy)


def merge_adapter(wrapper):
    """The module inside a PEFT wrapper, the adapter merged into its weights. In host memory: a layer's change is a
    matrix of the layer's size in fp32, for a table of tokens gigabytes that a card holding the policy may not have."""
    merge = getattr(wrapper, "merge_and_unload", None)
    if merge is None:
        kinds = sorted({str(getattr(c.peft_type, "value", c.peft_type)) for c in wrapper.peft_config.values()})
        raise Unsupported(f"a PEFT adapter of type {', '.join(kinds)}: it cannot be merged into the weights")
    t0, device = time.perf_counter(), next(wrapper.parameters()).device
    with torch.no_grad():
        wrapper.to("cpu")
        module = merge().to(device)
    logger.info("FlashRT: merged the policy's PEFT adapter into its weights in %.1f s", time.perf_counter() - t0)
    return module


def refuse_arguments(kwargs: dict) -> None:
    used = sorted(k for k, v in kwargs.items() if v is not None)
    if used:
        raise Unsupported(f"predict_action_chunk arguments {used}")


def refuse_rtc(policy) -> None:
    """Refuse a policy set up for real-time chunking (``lerobot-rollout --inference.type=rtc`` does it before it asks
    the runtime) where LeRobot's own policy does not compute it either."""
    if getattr(policy.config, "rtc_config", None) is not None:
        raise Unsupported(f"real-time chunking (rtc_config); LeRobot's {policy.config.type} has none")


def check_model(facts: dict, expected: dict) -> None:
    """Refuse a policy whose model is not the one the pipeline computes, with the first difference."""
    for name, value in expected.items():
        if facts[name] != value:
            raise Unsupported(f"model {name} {facts[name]!r}; the pipeline computes {value!r}")


def resolve_tier(table: dict, precision: "str | None", hardware: str) -> str:
    """The tier to run: ``precision`` or the hardware's default, refused where ``table`` (a binding's ``HARDWARE``)
    does not offer it."""
    entry = table.get(hardware)
    if entry is None:
        raise Unsupported(f"hardware {hardware!r}; this binding runs on {sorted(table)}")
    tier = entry["default"] if precision is None else precision
    if tier not in entry["tiers"]:
        raise Unsupported(f"precision {tier!r} on {hardware}; it offers {list(entry['tiers'])}")
    return tier


def refuse_other_sm89_devices(pipeline: str) -> None:
    """The fused pipelines for SM89 are made for the RTX 4090's number of multiprocessors."""
    from flash_rt.frontends.torch._fused_sm89_device import check_device

    try:
        check_device(pipeline, torch.cuda.current_device())
    except RuntimeError as exc:
        raise Unsupported(str(exc)) from None


def native_frontend(table: dict, frontend: tuple, precision, hardware) -> tuple:
    """(the tier to run, the native frontend class ``frontend`` names as (module, class)) on this hardware."""
    hardware = hardware or detect_arch()
    tier = resolve_tier(table, precision, hardware)
    return tier, getattr(importlib.import_module(frontend[0]), frontend[1])


def read_calibration(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_calibration(state: dict, path) -> None:
    """Write ``state`` to ``path`` whole or not at all."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def calibrate_on_first_batch(frontend, samples, *, blank: bool) -> None:
    """Give ``frontend`` the calibration it lacks from the batch it is asked for.

    A host may warm its policy up on blank images before the first real
    observation. Such a batch is computed on scales measured on itself, and
    they are provisional: not written to the calibration file, and measured
    again on the first batch with real images.
    """
    provisional = getattr(frontend, "calibration_provisional", False)
    if frontend.holds_calibration and (blank or not provisional):
        return
    tier, rows = getattr(frontend, "lerobot_tier", "?"), len(samples)
    if blank:
        logger.info("FlashRT %s: blank images (a warm-up); the calibration waits for the first real observation", tier)
    else:
        logger.warning(
            "FlashRT %s: calibrating on the first batch (%d observation%s); pass calibration=<file> "
            "or sample_batch= for a calibration that does not depend on which batch came first",
            tier, rows, "" if rows == 1 else "s")
    frontend.calibrate_samples(samples)
    frontend.calibration_provisional = blank
    path = getattr(frontend, "lerobot_calibration_path", None)
    if path is not None and not blank:
        write_calibration(frontend.calibration_state(), path)


@contextlib.contextmanager
def own_context(device):
    """What a frontend computes in, whatever the caller's loop has around the call (a thread of its own, autocast,
    inference mode): ``device`` current, no autocast, and tensors a later call may write to in any mode."""
    with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", enabled=False):
        yield


def attach(binding, policy, frontend=None, *, sample_batch=None, calibration=None, calibration_percentile=99.9,
           offload_policy=True, **build_kwargs):
    """Make ``policy.predict_action_chunk`` run on ``binding``'s frontend; returns ``policy``.

    Of a policy in a PEFT wrapper the adapter is merged first (:func:`merged`), and the policy returned is the one
    without the wrapper.

    ``frontend`` is reused when given (no ``build_kwargs`` then), else built
    by the binding's ``build_frontend`` with ``build_kwargs``. Of these,
    ``allow_unverified`` has no effect; it is taken because configs written
    for flash-rt 0.3.3 may have it.

    The calibration comes from, in this order: ``calibration`` as a dict or
    as the path of an existing file (checked against this frontend's model,
    tier and shapes); ``sample_batch`` (a batch or a list of batches the
    policy's preprocessor produced; written to ``calibration`` when that is
    a path); the first batch the policy is asked for (likewise written;
    blank warm-up images only stand in until a real observation comes).

    With ``offload_policy`` the policy's own weights, which the attached
    method does not read, move to host memory before the pipeline is built,
    so the device holds one copy of the model; :func:`detach` moves them
    back. Calls the pipeline does not compute raise :class:`Unsupported`.
    """
    if getattr(policy, "_flashrt_frontend", None) is not None:
        raise RuntimeError("policy is already attached; detach it first")
    if frontend is not None and build_kwargs:
        raise Unsupported(f"{sorted(build_kwargs)} are options for building a frontend; "
                          "the frontend given is built already")
    if calibration is not None and not hasattr(binding, "calibrate"):
        raise Unsupported(f"calibration={calibration!r}: this pipeline has nothing to calibrate")
    policy = merged(policy, binding.check_supported)
    binding.check_supported(policy)
    t0 = time.perf_counter()
    device = next(policy.parameters()).device
    if device.type != "cuda":
        raise Unsupported(f"policy on {device}; the pipeline runs on CUDA")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if frontend is None:
        with torch.cuda.device(device):
            # what this hardware does not run is refused before anything is downloaded or built for it
            hardware = build_kwargs.get("hardware") or detect_arch()
            tier = binding.resolve_tier(build_kwargs.get("precision"), hardware)
            if hasattr(binding, "check_tier"):
                binding.check_tier(policy, tier, hardware)
            ensure_native_extensions(getattr(binding, "TIER_COMPONENTS", {}).get(tier, binding.KERNEL_COMPONENT))
    if offload_policy:
        with torch.cuda.device(device):
            policy.to("cpu")
            torch.cuda.empty_cache()
        policy._flashrt_device = device
    built = None
    try:
        with own_context(device):
            built = frontend if frontend is not None else binding.build_frontend(policy, **build_kwargs)
            path = None
            if isinstance(calibration, dict):
                built.load_calibration_state(calibration)
            elif calibration is not None:
                path = pathlib.Path(calibration)
                if path.exists():
                    built.load_calibration_state(read_calibration(path))
            if not built.holds_calibration and sample_batch is not None:
                binding.calibrate(built, policy, sample_batch, percentile=calibration_percentile, save_to=path)
            built.lerobot_calibration_path = path
    except BaseException as exc:
        if offload_policy:
            # Release what this call built (held by the traceback's frames too)
            # before the policy's weights come back to the device.
            traceback.clear_frames(exc.__traceback__)
            built = None
            gc.collect()
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
                policy._flashrt_device = None
                try:
                    policy.to(device)
                except torch.OutOfMemoryError:
                    exc.add_note(f"the policy's weights stay in host memory; policy.to({str(device)!r}) restores them")
        raise
    frontend = built

    def predict_action_chunk(self, batch, *, noise=None, **kwargs):
        if self.training:
            # The policy's own method leaves it in eval mode; walking every
            # submodule on each call would cost more than the pipeline's
            # input staging.
            self.eval()
        with own_context(self._flashrt_compute_device):
            return binding.predict_chunk(self._flashrt_frontend, self, batch, noise=noise, **kwargs)

    policy._flashrt_frontend = frontend
    policy._flashrt_compute_device = device
    policy._flashrt_build_seconds = time.perf_counter() - t0
    policy.predict_action_chunk = types.MethodType(predict_action_chunk, policy)
    return policy


def detach(policy):
    """Undo :func:`attach`; the policy computes its chunks itself again. Returns ``policy``."""
    if getattr(policy, "_flashrt_frontend", None) is None:
        return policy
    del policy.predict_action_chunk
    policy._flashrt_frontend = None
    device = getattr(policy, "_flashrt_device", None)
    if device is not None:
        # The frontend's device memory goes back first (unless the caller
        # still holds the frontend), then the policy's weights come back.
        gc.collect()
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        policy._flashrt_device = None
        policy.to(device)
    return policy
