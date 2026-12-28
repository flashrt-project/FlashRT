"""LeRobot GR00T N1.7 on the native GR00T N1.7 pipeline.

The policy stays the object LeRobot's scripts hold. :func:`attach` replaces
its ``predict_action_chunk`` with one computed by the native frontend;
:func:`detach` puts the policy's own method back.

The inputs are LeRobot's, unchanged: the token ids, pixel values and image
grid its processor wrote, the normalized state, and the starting noise. The
M-RoPE tables and the image positions are computed here from the token ids
and the grid, as the policy's backbone computes them. The output is what the
policy's method returns: normalized actions, cut to its prediction horizon
and action dimension; the decoding stays in the policy's postprocessor.

A frontend's graphs are built for one prompt layout (its length and where
the images sit). The first frontend, built from the policy's weights, holds
the calibration; a row whose layout is new gets a fork of it (same weights,
same calibration, its own buffers and graphs, about 100 MiB) the first time
it appears, and a prompt of a known layout runs on that layout's frontend
with its own token ids.

Each row is computed at its real length, as LeRobot computes it in a batch
of one. In a batch whose prompts differ in length LeRobot pads them, and its
VL self-attention (which takes no mask) then also reads the padding rows, so
its rows there differ from the same rows alone.

Rows that share an image layout (where the images sit in the prompt and
their grids; LeRobot's processor puts the views before the task text, so a
batch's rows usually do) run as one batched pass, a single row too
(:mod:`flash_rt.hosts.lerobot._groot_batch`), their prompt
lengths as data. The pass computes a row in one arithmetic whatever the
call: a row's actions are the same bits alone, in any batch, at any place
in it, next to any other prompts. That arithmetic is the layout frontend's
but for a few choices that would follow the number of rows (the FP8 GEMMs'
algorithms and those over prompt rows, the LLM attention's key splits, the
NVFP4 DiT's tile configuration), so it is close to the frontend's and not
its bits. ``batching="rows"`` runs every row on its own frontend instead.

The calibration is one artifact: loaded from a file, measured on the
samples the caller gives, or, failing both, measured on the first batch;
with a file path it is written there and every later process computes with
the same scales.
"""

from __future__ import annotations

import gc
import sys

import torch

from flash_rt.hosts.lerobot import _attach, _rtc
from flash_rt.hosts.lerobot._groot_frontend import host_frontend_class
from flash_rt.hosts.lerobot._attach import (
    Unsupported,
    calibrate_on_first_batch,
    detach,
    read_calibration,
    write_calibration,
)


__all__ = ["Unsupported", "attach", "build_frontend", "calibrate", "check_supported", "detach",
           "predict_chunk", "read_calibration", "write_calibration"]

ACTION = "action"
ACTION_HORIZON = 40
ACTION_WIDTH = 132

# Per hardware: the tiers offered, the default, and whether this binding has
# been checked against LeRobot on that hardware.
HARDWARE = {
    "rtx_sm120": {"tiers": ("fp8", "nvfp4", "fused"), "default": "fp8", "verified": True},
    "rtx_sm89": {"tiers": ("fp8", "fused"), "default": "fp8", "verified": ("fp8",)},
    "thor": {"tiers": ("fp8", "nvfp4"), "default": "fp8", "verified": True},
}

# Each tier as the frontend class computing it. Both have the FP8 backbone (the
# image path's ViT in FP16); "fp8" runs the DiT in bf16 with FP8 FFN and
# self-attention QKV, "nvfp4" runs the DiT and its cross K/V on NVFP4. "fused" is another pipeline: the whole policy
# in kernels made for two 256 x 256 views and up to 32 text tokens, a row at a time.
TIERS = {
    "fp8": ("flash_rt.frontends.torch.groot_n17_rtx_fp8", "GrootN17TorchFrontendRtxFP8"),
    "nvfp4": ("flash_rt.frontends.torch.groot_n17_rtx_fp4", "GrootN17TorchFrontendRtxFP4"),
}
# Thor's own frontends: the same split, its ViT in FP8 on the image path too.
THOR_TIERS = {
    "fp8": ("flash_rt.frontends.torch.groot_n17_thor_fp8", "GrootN17TorchFrontendThorFP8"),
    "nvfp4": ("flash_rt.frontends.torch.groot_n17_thor_fp4", "GrootN17TorchFrontendThorFP4"),
}

# The model the pipeline computes, as read from the policy's model config;
# a policy whose model differs is refused with the first difference.
_MODEL = {
    "action_horizon": ACTION_HORIZON, "max_action_dim": ACTION_WIDTH, "max_state_dim": ACTION_WIDTH,
    "state_history_length": 1, "num_timestep_buckets": 1000,
    "use_alternate_vl_dit": True, "attend_text_every_n_blocks": 2,
    "add_pos_embed": True, "use_vlln": True, "reproject_vision": False, "backbone_embedding_dim": 2048,
    "dit": (32, 32, 48, True, 1024), "vl_self_attention": (4, 32, 64),
    "llm": (16, 2048, 16, 8, 128), "mrope": ((24, 20, 20), 5_000_000.0, True),
    "vit": (24, (5, 11, 17), 16, 2, 2, 1024, 2048),
}

FUSED = {
    "rtx_sm120": ("flash_rt.frontends.torch.groot_n17_rtx_fused", "GrootN17TorchFrontendRtxFused"),
    "rtx_sm89": ("flash_rt.frontends.torch.groot_n17_rtx_fused_sm89", "GrootN17TorchFrontendRtxFusedSm89"),
}

PREFIX = "_groot_model."

BATCHING = ("auto", "rows")
BATCH_ROWS_MAX = 16          # rows of one batched pass; a larger batch runs in several
BATCH_PROMPT_ROWS = 256      # prompt rows a batched pass holds at first (grows past a longer prompt)


class _ModelNames:
    """A read-only view of the policy's state dict under the model's own names (without ``_groot_model.``)."""

    def __init__(self, state_dict):
        self._sd = state_dict

    def keys(self):
        return [k[len(PREFIX):] for k in self._sd if k.startswith(PREFIX)]

    def __getitem__(self, name):
        return self._sd[PREFIX + name]

    def __contains__(self, name):
        return PREFIX + name in self._sd


def _model_facts(policy) -> dict:
    model = policy._groot_model
    head = model.action_head
    c = head.config
    qc = model.backbone.model.config
    tc, vc = qc.text_config, qc.vision_config
    rope = getattr(tc, "rope_parameters", None) or getattr(tc, "rope_scaling", None) or {}
    dit = c.diffusion_model_cfg or {}
    vlsa = getattr(c, "vl_self_attention_cfg", None) or {}
    return {
        "action_horizon": c.action_horizon, "max_action_dim": c.max_action_dim, "max_state_dim": c.max_state_dim,
        "state_history_length": c.state_history_length, "num_timestep_buckets": head.num_timestep_buckets,
        "use_alternate_vl_dit": c.use_alternate_vl_dit, "attend_text_every_n_blocks": c.attend_text_every_n_blocks,
        "add_pos_embed": c.add_pos_embed, "use_vlln": c.use_vlln, "reproject_vision": c.reproject_vision,
        "backbone_embedding_dim": c.backbone_embedding_dim,
        "dit": (dit.get("num_layers"), dit.get("num_attention_heads"), dit.get("attention_head_dim"),
                dit.get("interleave_self_attention"), dit.get("output_dim")),
        "vl_self_attention": (vlsa.get("num_layers"), vlsa.get("num_attention_heads"),
                              vlsa.get("attention_head_dim")),
        "llm": (len(model.backbone.language_model.layers), tc.hidden_size, tc.num_attention_heads,
                tc.num_key_value_heads, tc.head_dim),
        "mrope": (tuple(rope.get("mrope_section") or ()), float(rope.get("rope_theta", 0.0)),
                  rope.get("mrope_interleaved")),
        "vit": (vc.depth, tuple(vc.deepstack_visual_indexes), vc.patch_size, vc.spatial_merge_size,
                vc.temporal_patch_size, vc.hidden_size, vc.out_hidden_size),
    }


def check_supported(policy) -> None:
    """Raise :class:`Unsupported` naming the first thing the pipeline does not compute."""
    from flash_rt.models.groot_n17.embodiments import EMBODIMENT_TAG_TO_INDEX

    _attach.refuse_adapter(policy)
    config = policy.config
    if getattr(config, "type", "groot") != "groot":
        raise Unsupported(f"policy type {config.type!r}; this binding computes groot")
    if not hasattr(policy, "_groot_model") or type(policy._groot_model).__name__ != "GR00TN17":
        raise Unsupported("a GR00T model other than N1.7; this binding computes N1.7")
    if config.embodiment_tag not in EMBODIMENT_TAG_TO_INDEX:
        raise Unsupported(f"embodiment {config.embodiment_tag!r}; the pipeline has {sorted(EMBODIMENT_TAG_TO_INDEX)}")
    facts = _model_facts(policy)
    for name, expected in _MODEL.items():
        if facts[name] != expected:
            raise Unsupported(f"model {name} {facts[name]!r}; the pipeline computes {expected!r}")


def resolve_tier(precision: str | None, hardware: str) -> str:
    """The tier to run: ``precision`` or the hardware's default, refused where it is not offered."""
    return _attach.resolve_tier(HARDWARE, precision, hardware)


def check_tier(policy, tier: str, hardware: str) -> None:
    """Refuse the policy or the device ``tier`` does not run; asked before its kernels are downloaded or built."""
    if tier != "fused":
        return
    from flash_rt.hosts.lerobot._groot_fused import P

    cameras = len(policy.config.image_features)
    if cameras != P.VIEWS:
        raise Unsupported(f"{cameras} cameras; the fused pipeline takes {P.VIEWS}")
    if hardware == "rtx_sm89":
        from flash_rt.frontends.torch._fused_sm89_device import check_device

        try:
            check_device("GR00T N1.7", torch.cuda.current_device())
        except RuntimeError as exc:
            raise Unsupported(str(exc)) from None


class Frontends:
    """What the binding computes with: the frontend built from the policy's
    weights (it holds the calibration) and a fork of it per prompt layout."""

    def __init__(self, base, *, tier: str, image_token_id: int, horizon: int, steps: int):
        self.base = base
        self.lerobot_tier = tier
        self.image_token_id = int(image_token_id)
        self.horizon = int(horizon)
        self.steps = int(steps)
        self.layouts: dict = {}         # layout key -> its frontend (a fork of base)
        self.tables: dict = {}          # layout key -> its M-RoPE tables and image positions
        self.batches: dict = {}         # image layout -> its batched pass
        self.lerobot_calibration_path = None
        self.calibration_provisional = False    # measured on blank warm-up images only
        self.lerobot_batching = "auto"

    @property
    def holds_calibration(self) -> bool:
        return self.base.holds_calibration

    def calibration_state(self) -> dict:
        if self.calibration_provisional:
            raise RuntimeError("only blank images have been seen: no calibration on a real observation yet")
        return self.base.calibration_state()

    def _drop_layouts(self) -> None:
        self.batches.clear()
        self.layouts.clear()
        gc.collect()

    def load_calibration_state(self, state: dict) -> None:
        self._drop_layouts()
        self.base.load_calibration_state(state)
        self.calibration_provisional = False

    def _rng_kept(self):
        """The frontend seeds its warm-ups and measurements; the caller's
        generators come back as they were."""
        device = torch.device(self.base.device)
        return torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])

    def calibrate_samples(self, samples, *, percentile: float = 99.9) -> None:
        self._drop_layouts()
        with self._rng_kept():
            self.base.calibrate_samples([s["aux"] for s in samples], percentile=percentile,
                                        num_inference_timesteps=self.steps)
        self.calibration_provisional = False

    def for_row(self, row: dict):
        """The frontend of this row's layout (a fork built the first time the layout appears)."""
        entry = self.layouts.get(row["key"])
        if entry is None:
            if self.lerobot_tier == "fused":
                from flash_rt.hosts.lerobot._groot_fused import refusal

                why = refusal(row)
                if why is not None:
                    raise Unsupported(f'{why}; the other precisions take it')
            frontend = self.base.fork()
            with self._rng_kept():
                frontend.set_prompt(aux=row["aux"])
            entry = self.layouts[row["key"]] = frontend
        return entry

    def _with_action_head(self, frontend, row: dict) -> None:
        """The action head is built at a frontend's first inference (the fused one's with its prompt)."""
        if self.lerobot_tier == "fused" or hasattr(frontend, "_k_dit_graph"):
            return
        with self._rng_kept():
            frontend.infer(row["state"], aux=row["aux"], initial_noise=torch.zeros(1, ACTION_HORIZON, ACTION_WIDTH),
                           num_inference_timesteps=self.steps)

    def prepare_guidance(self, row: dict) -> None:
        """Have the frontend of this row's layout ready for a chunk that continues another."""
        frontend = self.for_row(row)
        self._with_action_head(frontend, row)
        frontend.prepare_guidance()

    def batch_for(self, rows: list):
        """The batched pass for ``rows`` (one image layout), or None where
        the build or the frontend does not offer one."""
        from flash_rt.hosts.lerobot import _groot_batch as batched

        image = rows[0]["key"][1:]
        longest = max(r["key"][0] for r in rows)
        entry = self.batches.get(image)
        if entry is not None and entry.capacity >= len(rows) and entry.rows_max >= longest:
            return entry
        ref = self.for_row(rows[0])
        if batched.refusal(ref, ran=False) is not None:
            return None
        self._with_action_head(ref, rows[0])
        if batched.refusal(ref) is not None:
            return None
        capacity = len(rows) if entry is None else min(BATCH_ROWS_MAX, max(len(rows), 2 * entry.capacity))
        rows_max = BATCH_PROMPT_ROWS if entry is None else entry.rows_max
        while rows_max < longest:
            rows_max *= 2
        entry = None                       # the old pass's buffers and graphs go before the new ones come
        self.batches.pop(image, None)
        gc.collect()
        torch.cuda.empty_cache()
        entry = self.batches[image] = batched.for_frontend(ref, capacity, rows_max)
        return entry


def build_frontend(policy, *, precision=None, hardware=None, allow_unverified=False, batching="auto",
                   **frontend_kwargs):
    """The native frontends computing ``policy``'s chunks, in a named precision tier.

    The weights are the policy's own (``policy.state_dict()``, what it holds
    now: a fine-tuned model included). ``batching`` is how rows run:
    "auto" (the rows of one image layout in one batched pass, a row's
    result the same whatever the batch) or "rows" (one after another, each
    on its layout's frontend).
    """
    if batching not in BATCHING:
        raise Unsupported(f"batching is one of {BATCHING}, got {batching!r}")
    import importlib

    from flash_rt.hardware import detect_arch

    check_supported(policy)
    hardware = hardware or detect_arch()
    tier = resolve_tier(precision, hardware)
    check_tier(policy, tier, hardware)
    if not allow_unverified:
        _attach.warn_unverified(HARDWARE, tier, hardware)
    on_thor, fused = hardware == "thor", tier == "fused"
    module, name = FUSED[hardware] if fused else (THOR_TIERS if on_thor else TIERS)[tier]
    native = getattr(importlib.import_module(module), name)
    config = policy.config
    model = policy._groot_model
    frontend_kwargs = dict(frontend_kwargs)
    if fused:
        from flash_rt.hosts.lerobot import _groot_fused

        cls = _groot_fused.host_frontend_class(native)
        frontend_kwargs["steps"] = model.action_head.num_inference_timesteps
    else:
        cls = host_frontend_class(native)
        if not on_thor:         # its frontends have no such option: they always take pixel values here
            frontend_kwargs.setdefault("image_embeds_from_pixels", True)    # LeRobot's processor gives pixel values
    base = cls(None, weights=_ModelNames(policy.state_dict()), num_views=len(config.image_features),
               embodiment_tag=config.embodiment_tag, device=f"cuda:{torch.cuda.current_device()}",
               **frontend_kwargs)
    frontends = Frontends(base, tier=tier, image_token_id=model.backbone.model.config.image_token_id,
                          horizon=policy._bound_prediction_horizon(ACTION_HORIZON),
                          steps=model.action_head.num_inference_timesteps)
    frontends.lerobot_batching = batching
    return frontends


# ── inputs ────────────────────────────────────────────────────────────

_INV_FREQ: dict = {}


def _layout_tables(ids, grids, image_token_id: int, device) -> dict:
    """A prompt layout's M-RoPE tables and image positions, as Qwen3-VL's
    ``get_rope_index`` and rotary embedding make them (inverse frequencies
    on the host, products and cos/sin on the device: bitwise the policy's)."""
    from flash_rt.models.groot_n17.mrope_table import (
        RopeConfig, apply_interleaved_mrope, build_position_ids_for_segments, compute_inv_freq,
    )

    is_image = ids == image_token_id
    lengths, kinds, segment_grids, i, view = [], [], [], 0, 0
    n = ids.numel()
    while i < n:
        j = i
        while j < n and bool(is_image[j]) == bool(is_image[i]):
            j += 1
        image = bool(is_image[i])
        if image and view >= len(grids):
            raise Unsupported("more image runs in the prompt than images in the batch row")
        lengths.append(j - i)
        kinds.append("image" if image else "text")
        segment_grids.append(tuple(grids[view]) if image else None)
        view += int(image)
        i = j
    if view != len(grids):
        raise Unsupported(f"{len(grids)} images in the batch row, {view} image runs in its prompt")
    cfg = RopeConfig()
    position_ids = build_position_ids_for_segments(
        segment_lengths=lengths, segment_kinds=kinds, segment_grids=segment_grids, cfg=cfg)
    key = str(device)
    if key not in _INV_FREQ:
        _INV_FREQ[key] = compute_inv_freq(cfg).to(device)
    freqs = _INV_FREQ[key][None, None, None, :] * position_ids.to(device)[..., None].float()
    emb = torch.cat([apply_interleaved_mrope(freqs, cfg.mrope_section)] * 2, dim=-1)
    return {"grid_thw": torch.tensor(grids, dtype=torch.long), "visual_pos_masks": is_image[None].clone(),
            "rope_cos": (emb.cos() * cfg.attention_scaling)[0][None].contiguous(),
            "rope_sin": (emb.sin() * cfg.attention_scaling)[0][None].contiguous()}


def model_rows(frontends: Frontends, batch) -> list:
    """Per batch row: its layout key and the frontend's inputs (token ids at
    their real length, the row's pixel values, the layout's tables) and the
    row's normalized state."""
    for key in ("pixel_values_videos", "video_grid_thw"):
        if batch.get(key) is not None:
            raise Unsupported("video inputs")
    ids = batch["input_ids"]
    pixels = batch["pixel_values"]
    state = batch["state"]
    rows = ids.shape[0]
    ids_host = ids.cpu()
    mask = batch.get("attention_mask")
    mask_host = None if mask is None else mask.cpu().bool()
    grid_host = batch["image_grid_thw"].cpu()
    if grid_host.shape[0] % rows:
        raise Unsupported(f"{grid_host.shape[0]} images for {rows} rows")
    views = grid_host.shape[0] // rows
    if bool((grid_host[:, 0] != 1).any()):
        raise Unsupported("images with more than one temporal patch (video frames)")
    sizes = (grid_host[:, 0] * grid_host[:, 1] * grid_host[:, 2]).tolist()
    if sum(sizes) != pixels.shape[0]:
        raise Unsupported(f"pixel_values has {pixels.shape[0]} patches, the grid {sum(sizes)}")
    device = torch.device(frontends.base.device)
    out, offset = [], 0
    for b in range(rows):
        valid = torch.ones(ids.shape[1], dtype=torch.bool) if mask_host is None else mask_host[b]
        where = torch.nonzero(valid).flatten()
        start, end = int(where[0]), int(where[-1]) + 1
        if end - start != where.numel():
            raise Unsupported("an attention mask with holes inside the prompt")
        row_ids = ids_host[b, start:end]
        grids = [tuple(int(x) for x in g) for g in grid_host[b * views:(b + 1) * views].tolist()]
        n_patches = sum(sizes[b * views:(b + 1) * views])
        is_image = (row_ids == frontends.image_token_id)
        key = (end - start, tuple(torch.nonzero(is_image).flatten().tolist()), tuple(grids))
        tables = frontends.tables.get(key)
        if tables is None:
            tables = frontends.tables[key] = _layout_tables(row_ids, grids, frontends.image_token_id, device)
        out.append({"key": key,
                    "aux": {"input_ids": ids[b:b + 1, start:end], **tables,
                            "pixel_values": pixels[offset:offset + n_patches]},
                    "state": state[b:b + 1]})
        offset += n_patches
    return out


def calibration_samples(frontends: Frontends, batches) -> list:
    """The rows of one batch or a list of batches as calibration samples."""
    if isinstance(batches, dict):
        batches = [batches]
    samples = []
    for batch in batches:
        samples += model_rows(frontends, batch)
    return samples


# ── calibration ───────────────────────────────────────────────────────

def calibrate(frontends, policy, batches, *, percentile=99.9, save_to=None) -> dict:
    """Measure the calibration on the rows of ``batches``; returns it (and writes it to ``save_to``)."""
    frontends.calibrate_samples(calibration_samples(frontends, batches), percentile=percentile)
    state = frontends.calibration_state()
    if save_to is not None:
        write_calibration(state, save_to)
    return state


def _constant_image(pixel_values) -> bool:
    """All patches of the row's images equal: a blank (warm-up) frame."""
    return bool((pixel_values == pixel_values[:1]).all())


@torch.no_grad()
def predict_chunk(frontends, policy, batch, noise=None, **kwargs):
    """``policy.predict_action_chunk(batch, noise=noise)`` computed by ``frontends``.

    Returns ``(B, horizon, action_dim)`` float32 on the compute device.
    ``noise`` is ``(B, 40, 132)``; without it a standard normal draw from
    the global generator (as the policy's own sampler). Each row is computed
    at its real prompt length; with ``batching`` "auto" the rows of one image
    layout run as one batched pass (at most ``BATCH_ROWS_MAX`` a pass; a row
    whose layout's pass is refused runs on its frontend), with "rows" one
    after another. With ``prev_chunk_left_over`` (and ``inference_delay``)
    the chunks continue it as the policy's own do (real-time chunking), the
    rows one after another.
    """
    given = _rtc.split(kwargs)
    config = policy.config
    rows = model_rows(frontends, batch)
    device = torch.device(frontends.base.device)
    shape = (len(rows), ACTION_HORIZON, ACTION_WIDTH)
    if noise is None:
        noise = torch.randn(shape, device=device)
    if tuple(noise.shape) != shape:
        raise Unsupported(f"noise shaped {tuple(noise.shape)}, expected {shape}")
    noise = noise.to(device=device, dtype=torch.float32)

    if not frontends.holds_calibration or frontends.calibration_provisional:
        calibrate_on_first_batch(frontends, rows, blank=all(_constant_image(r["aux"]["pixel_values"]) for r in rows))

    action_dim = config.output_features[ACTION].shape[0]
    horizon = frontends.horizon
    out = torch.empty((len(rows), horizon, action_dim), dtype=torch.float32, device=device)
    alone = list(range(len(rows)))
    guidance = _rtc.overlapped(policy, given, batch["state"], noise, steps=frontends.steps)
    if guidance is not None:
        noise = torch.stack([guide.chunk for guide in guidance])        # what overlaps starts from the chunk before
    elif getattr(frontends, "lerobot_batching", "auto") == "auto":
        groups: dict = {}
        for b, row in enumerate(rows):
            groups.setdefault(row["key"][1:], []).append(b)
        alone = []
        for members in groups.values():
            for start in range(0, len(members), BATCH_ROWS_MAX):
                part = members[start:start + BATCH_ROWS_MAX]
                batch_pass = frontends.batch_for([rows[b] for b in part])
                if batch_pass is None:
                    alone += part
                    continue
                actions = batch_pass.run([(rows[b]["aux"], rows[b]["state"]) for b in part], noise[part])
                out[part] = actions[:, :horizon, :action_dim]
    for b in sorted(alone):
        row = rows[b]
        frontend = frontends.for_row(row)
        more = {}
        if guidance is not None:
            frontends.prepare_guidance(row)
            more["guidance"] = guidance[b]
        actions = frontend.infer(row["state"], aux=row["aux"], initial_noise=noise[b:b + 1],
                                 num_inference_timesteps=frontends.steps, **more)
        out[b] = actions[0, :horizon, :action_dim]
        if guidance is not None:
            guidance[b].settle(out[b])
    if guidance is None and _rtc.enabled(policy) and not getattr(config, "use_relative_actions", False):
        for row in rows:                # now, not in the call that continues these chunks
            frontends.prepare_guidance(row)
    return out


# ── attach / detach ───────────────────────────────────────────────────

KERNEL_COMPONENT = "groot_n17"
TIER_COMPONENTS = {"fused": "groot_n17-fused"}


def attach(policy, frontend=None, **options):
    """Make ``policy.predict_action_chunk`` run on the native pipeline; returns ``policy``.

    ``frontend`` (a :class:`Frontends`) is reused when given, else built by
    :func:`build_frontend` with the build options (``precision``,
    ``hardware``, ``allow_unverified``). The calibration options
    (``calibration``, ``sample_batch``, ``calibration_percentile``) and
    ``offload_policy`` are :func:`flash_rt.hosts.lerobot._attach.attach`'s.
    A given frontend takes ``batching`` and no other build option.
    """
    if frontend is not None and "batching" in options:
        batching = options.pop("batching")
        if batching not in BATCHING:
            raise Unsupported(f"batching is one of {BATCHING}, got {batching!r}")
        frontend.lerobot_batching = batching
    return _attach.attach(sys.modules[__name__], policy, frontend, **options)
