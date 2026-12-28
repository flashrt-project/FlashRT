"""LeRobot MolmoAct2 on the native MolmoAct2 pipeline.

:func:`attach` replaces the policy's ``predict_action_chunk`` with one computed by the native frontend;
:func:`detach` puts the policy's own method back. The inputs are the ones LeRobot's processor prepared, unchanged: the
token ids (the state is among them), which of them are pictures, the patches and the noise. The output is what the
policy's method returns, the normalised actions; the postprocessor un-normalises them.

The pipeline computes the continuous (flow matching) actions of the released model, with any number of cameras;
discrete actions are refused. LoRA layers in the model are merged into its weights. The rows of a batch run one
after another at their own prompt lengths, each with the same result as alone.

The quantized tiers keep the activation scales of their FP8 stages in a calibration: from a file, from ``sample_batch``
or, failing both, from the first batch the policy is asked for. ``bf16`` has nothing to calibrate.
"""

from __future__ import annotations

import torch

from flash_rt.hosts.lerobot import _attach, _rtc
from flash_rt.hosts.lerobot._attach import Unsupported, detach

__all__ = ["Unsupported", "attach", "build_frontend", "calibrate", "check_supported", "detach", "predict_chunk"]

HARDWARE = {"rtx_sm120": {"tiers": ("nvfp4_fp8", "nvfp4", "bf16"), "default": "nvfp4_fp8", "verified": True}}
FRONTEND = ("flash_rt.frontends.torch.molmoact2_rtx", "MolmoAct2TorchFrontendRtx")

# The native frontend's precision and, for nvfp4, its ``nvfp4_scope``. "nvfp4" is the native default. It has
# the vision tower and the pooling in NVFP4 too, where most of its distance from LeRobot's actions comes from;
# "nvfp4_fp8" has all of them but the tower's first MLP projection in FP8. The native "fp8" stops at its first
# calibrated text layer.
TIERS = {
    "nvfp4_fp8": {"precision": "nvfp4", "nvfp4_scope": "tvm"},
    "nvfp4": {"precision": "nvfp4", "nvfp4_scope": "tvp"},
    "bf16": {"precision": "bf16", "nvfp4_scope": None},
}

WIDTH = 32
GRID = [14, 14, 0, 0]               # a picture as one crop of 378 x 378: 14 x 14 tokens, nothing in higher resolution
PATCHES = (729, 588)
PICTURE = 14 * 14 + 2               # its tokens in the prompt: the patches between a start and an end token

# The model the pipeline computes, as read from its config; one that differs is refused with the first difference.
_MODEL = {
    "text_config": {
        "num_hidden_layers": 36, "hidden_size": 2560, "intermediate_size": 9728, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "hidden_act": "silu", "norm_after": False, "use_qk_norm": True,
        "qk_norm_type": "qwen3", "qkv_bias": False, "rope_theta": 5000000.0},
    "vit_config": {
        "num_hidden_layers": 27, "hidden_size": 1152, "intermediate_size": 4304, "num_attention_heads": 16,
        "head_dim": 72, "hidden_act": "gelu_pytorch_tanh", "image_num_pos": 729, "image_patch_size": 14},
    "adapter_config": {
        "hidden_size": 1152, "intermediate_size": 9728, "text_hidden_size": 2560, "num_attention_heads": 16,
        "head_dim": 72, "hidden_act": "silu", "pooling_attention_mask": True, "vit_layers": [-3, -9]},
    "action_expert_config": {
        "num_layers": 36, "hidden_size": 768, "num_heads": 8, "mlp_ratio": 4.0, "ffn_multiple_of": 256,
        "timestep_embed_dim": 256, "qk_norm": True, "rope": True, "context_layer_norm": True, "causal_attn": False},
    "": {"max_action_dim": WIDTH, "action_expert_depth_gate": False, "mask_action_dim_padding": True,
         "state_format": "discrete"},
}
_EXPECTED = {f"{part} {name}".strip(): value for part, names in _MODEL.items() for name, value in names.items()}


def _model_facts(config) -> dict:
    facts = {}
    for part, names in _MODEL.items():
        values = getattr(config, part) if part else config
        for name in names:
            value = getattr(values, name)
            facts[f"{part} {name}".strip()] = list(value) if isinstance(value, tuple) else value
    return facts


def _steps(policy, asked=None) -> int:
    return int(asked or policy.config.num_inference_steps or policy._hf_model().config.flow_matching_num_steps)


def cameras(config) -> int:
    return len(config.image_keys or config.image_features)


def check_supported(policy) -> None:
    """Raise :class:`Unsupported` naming the first thing the pipeline does not compute."""
    _attach.refuse_adapter(policy)
    config = policy.config
    if config.type != "molmoact2":
        raise Unsupported(f"policy type {config.type!r}; this binding computes molmoact2")
    if config.inference_action_mode == "discrete":
        _continuous(policy, None)
    _attach.check_model(_model_facts(policy._hf_model().config), _EXPECTED)
    if not cameras(config):
        raise Unsupported("no camera")
    if config.chunk_size > 32:
        raise Unsupported(f"chunk_size {config.chunk_size}; the pipeline predicts up to 32 actions")
    if _steps(policy) > 23:
        raise Unsupported(f"num_inference_steps {_steps(policy)}; the pipeline takes up to 23")


def _continuous(policy, asked) -> None:
    """Refuse what is not plain flow matching (LeRobot raises for a mode the checkpoint was not trained for)."""
    mode = policy._resolve_inference_action_mode(asked)
    if mode != "continuous":
        raise Unsupported(f"inference_action_mode {mode!r}; the pipeline computes the continuous one")


def resolve_tier(precision, hardware: str) -> str:
    return _attach.resolve_tier(HARDWARE, precision, hardware)


def build_frontend(policy, *, precision=None, hardware=None, allow_unverified=False, **frontend_kwargs):
    """The native frontend computing ``policy``'s chunks with the weights it holds now."""
    from flash_rt.hosts.lerobot._molmoact2_frontend import host_frontend_class

    check_supported(policy)
    if hasattr(policy.model, "get_base_model"):
        raise Unsupported("LoRA layers in the model; attach() merges them, building a frontend from them does not "
                          "(policy.model = policy.model.merge_and_unload())")
    tier, native = _attach.native_frontend(HARDWARE, FRONTEND, precision, hardware, allow_unverified)
    model = policy._hf_model()
    frontend = host_frontend_class(native)(
        model.state_dict(), **TIERS[tier], action_rows=policy.config.chunk_size,
        action_dim=policy.config.action_feature.shape[0], num_steps=_steps(policy),
        tokens={name: getattr(model.config, name)
                for name in ("num_state_tokens", "state_token_start_id", "image_patch_id")},
        num_views=cameras(policy.config), device=f"cuda:{torch.cuda.current_device()}", **frontend_kwargs)
    frontend.lerobot_tier = tier
    return frontend


# ── a batch ───────────────────────────────────────────────────────────


def _flow_mask(policy, ids, mask):
    """The prompt rows the flow sees, as ``policy.predict_action_chunk`` decides it."""
    if policy._checkpoint_action_mode is None and not policy._rtc_enabled():
        return policy._backbone()._get_encoder_attention_mask(ids, mask)
    return policy._encoder_attention_mask_for_action_expert(input_ids=ids, attention_mask=mask)


def _pictures(row: int, marked: list, ids: list, patch: int, views: int) -> tuple:
    """The (first, last + 1) rows of each picture in a prompt."""
    edges = [i for i in range(len(marked) + 1) if (i < len(marked) and marked[i]) != (i > 0 and marked[i - 1])]
    spans = tuple(zip(edges[::2], edges[1::2]))
    if (len(spans) != views or any(ids[first + 1:last - 1] != [patch] * (PICTURE - 2) for first, last in spans)
            or ids.count(patch) != views * (PICTURE - 2)):
        raise Unsupported(f"row {row} has pictures at tokens {list(spans)}; the pipeline takes {views} of {PICTURE} "
                          "tokens, with text between them")
    return spans


def prompts(policy, batch) -> list:
    """The prompt of each row."""
    from flash_rt.hosts.lerobot._molmoact2_frontend import Prompt

    ids, kept, patch = batch["input_ids"], batch["attention_mask"].bool(), policy._hf_model().config.image_patch_id
    views = cameras(policy.config)
    seen, out = _flow_mask(policy, ids, kept).bool().tolist(), []
    for row, (tokens, keep, marked, visible) in enumerate(zip(
            ids.tolist(), kept.tolist(), batch["token_type_ids"].bool().tolist(), seen)):
        at = [i for i, k in enumerate(keep) if k]
        spans = _pictures(row, [marked[i] for i in at], [tokens[i] for i in at], patch, views)
        out.append(Prompt(ids[row][kept[row]], spans, tuple(i for i, source in enumerate(at) if not visible[source])))
    return out


def patches(pixels) -> torch.Tensor:
    """The pictures as the policy's vision tower takes them: on the grid of the camera's 256 levels."""
    levels = torch.round((pixels.float() + 1.0) * 0.5 * 255.0).clamp(0.0, 255.0)
    return levels / 255.0 * 2.0 - 1.0


def _rows(policy, batch) -> list:
    """(prompt, patches) of each row; refuses what the pipeline does not take."""
    rows, width, views = batch["input_ids"].shape[0], policy.config.action_feature.shape[0], cameras(policy.config)
    for name in ("pixel_values", "attention_mask", "token_type_ids", "image_grids", "action_dim_is_pad"):
        if batch.get(name) is None:
            raise Unsupported(f"a batch without {name}")
    if batch.get("pixel_values_videos") is not None:
        raise Unsupported("video frames (pixel_values_videos)")
    pixels, grids = batch["pixel_values"], batch["image_grids"].tolist()
    if grids != [GRID] * (views * rows) or tuple(pixels.shape) != (views * rows, *PATCHES):
        raise Unsupported(f"pictures of {tuple(pixels.shape)} in grids {grids}; the pipeline takes {views} cameras a "
                          "row, each one crop of 378 x 378")
    if batch["action_dim_is_pad"].tolist() != [[i >= width for i in range(WIDTH)]] * rows:
        raise Unsupported(f"action_dim_is_pad does not mark the dimensions behind the policy's {width}")
    return list(zip(prompts(policy, batch), patches(pixels).view(rows, views * PATCHES[0], PATCHES[1])))


def _samples(policy, batches) -> list:
    """The rows of ``batches`` as the frontend calibrates on them, each with a noise of its own, always the same."""
    import types

    generator, out = torch.Generator().manual_seed(0), []
    for batch in [batches] if isinstance(batches, dict) else batches:
        for prompt, pixels in _rows(policy, batch):
            noise = torch.randn(policy.config.chunk_size, WIDTH, generator=generator)
            noise[:, policy.config.action_feature.shape[0]:] = 0.0
            out.append(types.SimpleNamespace(prompt=prompt, patches=pixels, noise=noise))
    return out


def calibrate(frontend, policy, batches, *, percentile=99.9, save_to=None) -> dict:
    """Measure the calibration on the rows of ``batches``; returns it (and writes it to ``save_to``)."""
    frontend.calibrate_samples(_samples(policy, batches), percentile=percentile)
    state = frontend.calibration_state()
    if save_to is not None:
        _attach.write_calibration(state, save_to)
    return state


@torch.no_grad()
def predict_chunk(frontend, policy, batch, noise=None, *, inference_action_mode=None, num_steps=None, generator=None,
                  **kwargs):
    """``policy.predict_action_chunk(batch, noise=noise)`` computed by ``frontend``, with the policy's arguments for
    real-time chunking where its config has that on."""
    given = _rtc.split(kwargs)
    _continuous(policy, inference_action_mode)
    if _steps(policy, num_steps) != frontend.num_steps:
        raise Unsupported(f"num_steps {_steps(policy, num_steps)}; the frontend was built for {frontend.num_steps}")
    rows, config, device = _rows(policy, batch), policy.config, batch["pixel_values"].device
    shape = (len(rows), config.chunk_size, WIDTH)
    if noise is None:
        if generator is None:
            generator = policy._rollout_generator_for_inputs(batch, batch_size=len(rows), device=device)
        dtype = policy._action_expert().action_embed.weight.dtype
        noise = torch.randn(shape, device=device, generator=generator, dtype=dtype)
    if tuple(noise.shape) != shape:
        raise Unsupported(f"noise shaped {tuple(noise.shape)}, expected {shape}")
    width = config.action_feature.shape[0]
    noise = noise.to(device, copy=True)
    noise[..., width:] = 0.0
    if not frontend.holds_calibration or getattr(frontend, "calibration_provisional", False):
        pixels = batch["pixel_values"]
        blank = bool((pixels == pixels[:1, :1]).all())
        _attach.calibrate_on_first_batch(frontend, _samples(policy, batch), blank=blank)
    guidance = _rtc.guided(policy, given, rows=len(rows), horizon=shape[1], width=WIDTH, steps=frontend.num_steps)
    out = [frontend.predict(prompt, pixels, noise[row], guidance and guidance[row])
           for row, (prompt, pixels) in enumerate(rows)]
    if guidance is None and _rtc.enabled(policy):
        for prompt, _ in rows:          # now, not in the call that continues these chunks
            frontend.prepare_guidance(prompt)
    return torch.stack(out)[:, :config.n_action_steps, :width].float()


KERNEL_COMPONENT = "molmoact2"


def attach(policy, frontend=None, **options):
    """Make ``policy.predict_action_chunk`` run on the native pipeline; returns ``policy``. Options: ``precision`` (one
    of :data:`TIERS`), ``calibration``, ``sample_batch``, ``offload_policy`` and those of :func:`build_frontend`."""
    import sys

    policy = _attach.merged(policy, check_supported)
    check_supported(policy)
    if hasattr(policy.model, "get_base_model"):         # train_mode_vlm="lora": the policy wraps its own model
        policy.model = _attach.merge_adapter(policy.model)
    # The policy captures its flow in a CUDA graph at the first chunk and replays it from then on. The graph holds the
    # addresses of the weights, which move to the host now and to other addresses when they come back.
    for owner, manager, graph in ((policy._backbone(), "action_cuda_graph_manager", "action_flow_graph"),
                                  (policy._hf_model(), "depth_decode_cuda_graph_manager", "graph")):
        if getattr(owner, manager, None) is not None:
            setattr(getattr(owner, manager), graph, None)
    return _attach.attach(sys.modules[__name__], policy, frontend, **options)
