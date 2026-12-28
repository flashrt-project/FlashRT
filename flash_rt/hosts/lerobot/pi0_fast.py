"""LeRobot π0-FAST on the native π0-FAST pipeline.

:func:`attach` replaces the policy's ``predict_action_chunk`` with one computed by the native frontend;
:func:`detach` puts the policy's own method back. The inputs are LeRobot's, unchanged: the token ids its processor
wrote (task and discretised state) and the pictures after the policy's own resizing. The pipeline generates the
policy's greedy tokens and the policy turns them into actions itself (``detokenize_actions``).

What it takes: 1 to 3 cameras, prompts up to 255 tokens, any action width, chunk and number of decoding steps. The
rows of a batch run one after another, each with the same result as alone. Sampling (``temperature`` above 0) is
refused, and so is the native pipeline's own precision, FP8: with it a third of the tokens are not the policy's.
There is nothing to calibrate.
"""

from __future__ import annotations

import sys

import torch

from flash_rt.hosts.lerobot import _attach
from flash_rt.hosts.lerobot._attach import Unsupported, detach
from flash_rt.hosts.lerobot._checkpoint import checkpoint_dir
from flash_rt.hosts.lerobot.pi05 import _PipelineNames, camera_views, model_inputs

__all__ = ["Unsupported", "attach", "build_frontend", "check_supported", "detach", "predict_chunk"]

HARDWARE = {"rtx_sm120": {"tiers": ("bf16",), "default": "bf16", "verified": True}}
FRONTEND = ("flash_rt.frontends.torch.pi0fast", "Pi0FastTorchFrontend")

SIDE = 224
END = "|"                   # the policy cuts its tokens there
PREFIX = "Action: "         # what the policy writes before the action tokens

_MODEL = {"paligemma_variant": "gemma_2b", "image_resolution": (SIDE, SIDE), "n_obs_steps": 1}
_WRAP = "model.paligemma_with_expert."


def native_tensors(state_dict) -> dict:
    """The policy's tensors under the names the native frontend reads. The output head and the embedding stay the two
    tables the policy has: LeRobot trains both (π0.5's binding reads one for the other)."""
    return {_PipelineNames._pipeline_name(name).removeprefix(_WRAP): tensor for name, tensor in state_dict.items()}


def check_supported(policy) -> None:
    """Raise :class:`Unsupported` naming the first option the pipeline does not compute."""
    _attach.refuse_adapter(policy)
    config = policy.config
    if config.type != "pi0_fast":
        raise Unsupported(f"policy type {config.type!r}; this binding computes pi0_fast")
    _attach.refuse_rtc(policy)
    _attach.check_model({**{name: getattr(config, name) for name in _MODEL},
                         "image_resolution": tuple(config.image_resolution)}, _MODEL)
    if config.temperature != 0:
        raise Unsupported(f"temperature {config.temperature}; the pipeline takes the most likely token (temperature 0)")
    if not 1 <= camera_views(config) <= 3:
        raise Unsupported(f"{camera_views(config)} camera views; the pipeline takes 1 to 3")


def resolve_tier(precision, hardware: str) -> str:
    return _attach.resolve_tier(HARDWARE, precision, hardware)


def _likely_tokens(policy) -> list:
    """The ids a generated token is most often among: the action tokens, "Action: " and the end marker."""
    tokenizer = policy._paligemma_tokenizer
    last = tokenizer.vocab_size - 1 - policy.config.fast_skip_tokens        # action token 0; the others count down
    words = tokenizer.encode(PREFIX, add_special_tokens=False)
    return [*range(last - len(policy.action_tokenizer.bpe_tokenizer) + 1, last + 1), *words]


def build_frontend(policy, *, precision=None, hardware=None, allow_unverified=False, num_views=None):
    """The native frontend computing ``policy``'s tokens with the weights it holds now. ``num_views``: the robot's
    cameras, where they are fewer than the policy names (LeRobot masks the others)."""
    from flash_rt.hosts.lerobot._pi0_fast_frontend import host_frontend_class

    check_supported(policy)
    tier, native = _attach.native_frontend(HARDWARE, FRONTEND, precision, hardware, allow_unverified)
    with checkpoint_dir(native_tensors(policy.state_dict())) as path:
        frontend = host_frontend_class(native)(
            path, num_views=int(num_views or camera_views(policy.config)),
            max_decode_steps=policy.config.max_decoding_steps,
            end=policy._paligemma_tokenizer.convert_tokens_to_ids(END), likely=_likely_tokens(policy))
    frontend.lerobot_tier = tier
    return frontend


def samples_of(frontend, policy, batch) -> list:
    """Per row of a batch: the pictures the policy's model sees, and the prompt's ids with the BOS it adds."""
    views, token_ids = model_inputs(policy, batch)
    if views.shape[1] != frontend.num_views:
        raise Unsupported(f"{views.shape[1]} camera views in the batch; the pipeline was built for "
                          f"{frontend.num_views} (the option num_views)")
    longest = max(map(len, token_ids)) + 1
    if longest > frontend.Se_max - frontend.sig_S:
        raise Unsupported(f"{longest} prompt tokens; the pipeline takes {frontend.Se_max - frontend.sig_S}")
    bos = policy._paligemma_tokenizer.bos_token_id
    return [{"images": views[row], "ids": [*ids, bos]} for row, ids in enumerate(token_ids)]


@torch.no_grad()
def predict_chunk(frontend, policy, batch, noise=None, **kwargs):
    """``policy.predict_action_chunk(batch)`` computed by ``frontend``."""
    _attach.refuse_arguments({"noise": noise, **kwargs})
    config = policy.config
    samples = samples_of(frontend, policy, batch)
    steps = config.max_decoding_steps
    tokens = torch.zeros(len(samples), steps, dtype=torch.long)
    for row, sample in enumerate(samples):
        generated = frontend.generate(sample["images"], sample["ids"], steps)
        tokens[row, :len(generated)] = torch.tensor(generated)
    return policy.detokenize_actions(tokens.to(samples[0]["images"].device), action_horizon=config.n_action_steps,
                                     action_dim=config.output_features["action"].shape[0])


# the kernels are the ones every host pipeline shares (no row of its own in _targets.MODELS)
KERNEL_COMPONENT = "pi0_fast"


def attach(policy, frontend=None, **options):
    """Make ``policy.predict_action_chunk`` run on the native pipeline; returns ``policy``. Options: ``precision``
    ("bf16"), ``num_views``, and :func:`flash_rt.hosts.lerobot._attach.attach`'s (``offload_policy``, ...)."""
    return _attach.attach(sys.modules[__name__], policy, frontend, **options)
