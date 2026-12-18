"""Mixed Fast-RUA target checkpoint. Validate on the host before allocating CUDA memory."""

from __future__ import annotations

import json
import math
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

from flash_rt.models.fast_rua.pipeline_rtx import (
    DEPTH,
    FP4,
    FP8,
    ConvBlock,
    DenseBlock,
    H,
    I,
    Layer,
    V,
    Weights,
)

LM = "model.language_model."
TYPES = ("linear_attention",) * 3 + ("full_attention",)
BF, E4 = "BF16", "F8_E4M3"


class TensorSpec(NamedTuple):
    dtype: str
    shape: tuple[int, ...]


def build_spec():
    """The text target owns the embedding and untied head. The vision tower stays on disk."""
    spec = {}

    def put(key, *shape, dtype=BF):
        spec[key] = TensorSpec(dtype, shape)

    def linear(key, n, k, *, nvfp4=False):
        put(key + ".input_scale", dtype="F32")
        if nvfp4:
            put(key + ".weight", n, k // 2, dtype="U8")
            put(key + ".weight_scale", n, k // 16, dtype=E4)
            put(key + ".weight_scale_2", dtype="F32")
        else:
            put(key + ".weight", n, k, dtype=E4)
            put(key + ".weight_scale", dtype="F32")

    put(LM + "embed_tokens.weight", V, H)
    put(LM + "norm.weight", H)
    linear("lm_head", V, H, nvfp4=True)
    for idx in range(DEPTH):
        p = f"{LM}layers.{idx}."
        put(p + "input_layernorm.weight", H)
        put(p + "post_attention_layernorm.weight", H)
        for name, n, k in (("gate", I, H), ("up", I, H), ("down", H, I)):
            linear(p + "mlp." + name + "_proj", n, k, nvfp4=True)
        if idx % 4 == 3:
            s = p + "self_attn."
            for name, n, k in (("q", 12288, H), ("k", 1024, H), ("v", 1024, H), ("o", H, 6144)):
                linear(s + name + "_proj", n, k)
            put(s + "q_norm.weight", 256)
            put(s + "k_norm.weight", 256)
        else:
            s = p + "linear_attn."
            linear(s + "in_proj_qkv", 10240, H)
            linear(s + "in_proj_z", 6144, H)
            linear(s + "out_proj", H, 6144)
            put(s + "in_proj_a.weight", 48, H)
            put(s + "in_proj_b.weight", 48, H)
            put(s + "conv1d.weight", 10240, 1, 4)
            put(s + "norm.weight", 128)
            put(s + "A_log", 48)
            put(s + "dt_bias", 48)
    return spec


WEIGHT_SPEC = build_spec()


def validate_config(cfg):
    if cfg.get("model_type") != "qwen3_5" or (
        cfg.get("image_token_id"),
        cfg.get("video_token_id"),
    ) != (248056, 248057):
        raise ValueError("Expected Fast-RUA 27B mixed checkpoint with Qwen3.5 vocabulary")
    text = cfg["text_config"]
    expected = dict(
        model_type="qwen3_5_text",
        hidden_size=H,
        intermediate_size=I,
        num_hidden_layers=DEPTH,
        layer_types=list(TYPES * 16),
        vocab_size=V,
        head_dim=256,
        num_attention_heads=24,
        num_key_value_heads=4,
        attn_output_gate=True,
        output_gate_type="swish",
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=False,
        tie_word_embeddings=False,
        mtp_num_hidden_layers=0,
        mamba_ssm_dtype="float32",
    )
    for key, want in expected.items():
        if text.get(key) != want:
            raise ValueError(f"Unsupported Fast-RUA text_config.{key}")
    rope = text["rope_parameters"]
    if (rope["rope_type"], rope["rope_theta"], rope["partial_rotary_factor"]) != (
        "default",
        10_000_000,
        0.25,
    ):
        raise ValueError("Expected default 64-channel partial RoPE")


def inspect_checkpoint(root):
    from safetensors import safe_open

    root = Path(root).resolve()
    cfg = json.loads((root / "config.json").read_text())
    validate_config(cfg)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    actual = {key for key in index if not key.startswith("model.visual.")}
    if actual != WEIGHT_SPEC.keys():
        raise ValueError(
            f"Unexpected or missing target keys: {sorted(actual ^ WEIGHT_SPEC.keys())[:3]}"
        )
    shards = {}
    for key in WEIGHT_SPEC:
        path = (root / index[key]).resolve()
        if path.parent != root or path.suffix != ".safetensors":
            raise ValueError(f"Invalid checkpoint shard for {key}")
        shards.setdefault(path, []).append(key)
    scales = {}
    for path, keys in shards.items():
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            for key in keys:
                src = sf.get_slice(key)
                spec = TensorSpec(src.get_dtype(), tuple(src.get_shape()))
                if spec != WEIGHT_SPEC[key]:
                    raise ValueError(f"{key}: {spec}, expected {WEIGHT_SPEC[key]}")
                if not spec.shape:
                    value = sf.get_tensor(key).item()
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError(f"Invalid quantization scale at {key}")
                    scales[key] = value
    for idx in range(DEPTH):
        p = f"{LM}layers.{idx}.mlp."
        if scales[p + "gate_proj.weight_scale_2"] != scales[p + "up_proj.weight_scale_2"]:
            raise ValueError(f"Cannot merge gate/up with different NVFP4 global scales at {idx}")
    return shards, scales


def upload(shards, scales, fvk, stream, owners):
    """Anchor device tensors for the frontend lifetime. NVFP4 alpha multiplies the block scales."""
    import torch
    from safetensors import safe_open

    def keep(tensor):
        owners.append(tensor)
        return tensor.data_ptr()

    with ExitStack() as stack:
        reader = {}
        for path, keys in shards.items():
            handle = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            reader.update(dict.fromkeys(keys, handle))

        def cpu(key):
            return reader[key].get_tensor(key)

        def ptr(key):
            return keep(cpu(key).cuda().contiguous())

        def norm(key):
            return keep((1.0 + cpu(key + ".weight").float()).bfloat16().cuda())

        def fp8(name):
            return FP8(
                ptr(name + ".weight"), ptr(name + ".input_scale"), ptr(name + ".weight_scale")
            )

        def fp4(*names):
            def cat(suffix):
                # Concatenate storage bytes directly, including E4M3 scales.
                rows = [cpu(n + suffix).view(torch.uint8).cuda() for n in names]
                return rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)

            packed = cat(".weight")
            sf = cat(".weight_scale")
            rows, half = packed.shape
            size = fvk.nvfp4_sf_swizzled_bytes(rows, 2 * half)
            swz = torch.zeros(size, dtype=torch.uint8, device="cuda")
            status = fvk.nvfp4_sf_linear_to_swizzled(
                sf.data_ptr(), swz.data_ptr(), rows, 2 * half, True, stream
            )
            if status != 0:
                raise RuntimeError(f"NVFP4 SFB reshape failed for {names}: {status}")
            return FP4(keep(packed), keep(swz), scales[names[0] + ".weight_scale_2"])

        layers = []
        for i in range(DEPTH):
            p = f"{LM}layers.{i}."
            if i % 4 == 3:
                s = p + "self_attn."
                block = DenseBlock(
                    fp8(s + "q_proj"),
                    fp8(s + "k_proj"),
                    fp8(s + "v_proj"),
                    fp8(s + "o_proj"),
                    norm(s + "q_norm"),
                    norm(s + "k_norm"),
                )
            else:
                s = p + "linear_attn."
                block = ConvBlock(
                    fp8(s + "in_proj_qkv"),
                    fp8(s + "in_proj_z"),
                    fp8(s + "out_proj"),
                    keep(
                        torch.cat([cpu(s + "in_proj_a.weight"), cpu(s + "in_proj_b.weight")]).cuda()
                    ),
                    ptr(s + "conv1d.weight"),
                    ptr(s + "norm.weight"),
                    keep((-cpu(s + "A_log").float().exp()).cuda()),
                    keep(cpu(s + "dt_bias").float().cuda()),
                )
            layers.append(
                Layer(
                    norm(p + "input_layernorm"),
                    block,
                    norm(p + "post_attention_layernorm"),
                    fp4(p + "mlp.gate_proj", p + "mlp.up_proj"),
                    fp4(p + "mlp.down_proj"),
                )
            )
        return Weights(
            ptr(LM + "embed_tokens.weight"), tuple(layers), norm(LM + "norm"), fp4("lm_head")
        )
