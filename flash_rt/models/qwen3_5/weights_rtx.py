"""Qwen3.5-family decoder weights on RTX SM120: checkpoint (BF16 / FP8 / NVFP4 per linear) -> device tensors.

Linears that read the same input are fused along N (one launch, per-segment scales): DeltaNet qkv + z and a + b,
attention q + k + v, MLP gate + up. Every quantized linear is repacked into rows-GEMM units
(flash_rt.hardware.blackwell.hybrid_sm120); the checkpoint's per-tensor scales become segment scales of the FP32 accumulator.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.models.qwen3_5.reference_torch import Checkpoint

BF16, F32 = torch.bfloat16, torch.float32


@dataclass(frozen=True)
class Geometry:
    hidden: int
    layers: int
    layer_types: tuple
    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    mrope_section: tuple
    lin_k_heads: int
    lin_v_heads: int
    lin_k_dim: int
    lin_v_dim: int
    conv_k: int
    inter: int
    vocab: int
    eps: float

    @property
    def lin_qkv(self) -> int:  # DeltaNet conv channels (q, k, v)
        return 2 * self.lin_k_heads * self.lin_k_dim + self.lin_v_heads * self.lin_v_dim

    @property
    def lin_v(self) -> int:
        return self.lin_v_heads * self.lin_v_dim

    @property
    def attn_q(self) -> int:  # q projection rows (q and gate per head)
        return 2 * self.heads * self.head_dim

    @property
    def attn_kv(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def gdn_layers(self) -> list:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def attn_layers(self) -> list:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]

    @staticmethod
    def from_dir(path) -> "Geometry":
        cfg = json.loads((Path(path) / "config.json").read_text())
        c = cfg.get("text_config", cfg)
        rp = c.get("rope_parameters") or {}
        prf = rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0))
        g = Geometry(
            hidden=c["hidden_size"], layers=c["num_hidden_layers"], layer_types=tuple(c["layer_types"]),
            heads=c["num_attention_heads"], kv_heads=c["num_key_value_heads"], head_dim=c["head_dim"],
            rotary_dim=int(c["head_dim"] * prf), rope_theta=float(rp.get("rope_theta", c.get("rope_theta"))),
            mrope_section=tuple(rp.get("mrope_section", [11, 11, 10])),
            lin_k_heads=c["linear_num_key_heads"], lin_v_heads=c["linear_num_value_heads"],
            lin_k_dim=c["linear_key_head_dim"], lin_v_dim=c["linear_value_head_dim"],
            conv_k=c["linear_conv_kernel_dim"], inter=c["intermediate_size"], vocab=c["vocab_size"],
            eps=c["rms_norm_eps"])
        if not c.get("attn_output_gate", True):
            raise ValueError("qwen3_5 pipeline: attn_output_gate=False not supported")
        if g.head_dim != 256 or g.lin_k_dim != 128 or g.lin_v_dim != 128 or g.conv_k != 4:
            raise ValueError(f"qwen3_5 pipeline: kernels are built for head_dim 256, DeltaNet 128 / 128, conv 4; got {g}")
        if g.lin_v_heads % g.lin_k_heads:
            raise ValueError("DeltaNet value heads must be a multiple of key heads")
        return g




def _part(ck: Checkpoint, name: str, dev):
    """(raw weight as uint8 / bf16, block scales or None, per-tensor scale, format) of linear ``name``."""
    w = ck.get(name + ".weight", dev)
    if w.dtype == torch.uint8:
        return w, ck.get(name + ".weight_scale", dev).view(torch.uint8), float(ck.get(name + ".weight_scale_2", "cpu")), hy.NVFP4
    if w.dtype == torch.float8_e4m3fn:
        if ck.has(name + ".row_scale"):        # one FP32 scale per output row (Ora)
            return w.view(torch.uint8), None, ck.get(name + ".row_scale", dev).float(), hy.FP8
        return w.view(torch.uint8), None, float(ck.get(name + ".weight_scale", "cpu")), hy.FP8
    return w.to(BF16), None, 1.0, hy.BF16


def fused(ck: Checkpoint, names: list, dev) -> list:
    """Pack linears sharing an input. Consecutive same-format linears share one packed weight (segments);
    returns a list of PackedWeight covering the outputs in order."""
    parts = [_part(ck, n, dev) for n in names]
    out, run = [], []
    for p in parts:
        if run and (run[-1][3] != p[3] or len(run) == 4):
            out.append(hy.pack_segments(run[0][3], [(w, sf, s) for w, sf, s, _ in run]))
            run = []
        run.append(p)
    out.append(hy.pack_segments(run[0][3], [(w, sf, s) for w, sf, s, _ in run]))
    return out


def bf16_ab_packed() -> bool:
    """FRT_ORA_BF16_AB_PACKED=1: a BF16 checkpoint's four DeltaNet input projections are one weight [q k v | z | a | b], as
    the quantized ones are, instead of [q k v | z] and [a | b]: one product a layer instead of two (B200, kernels alone:
    9 us a layer on decode rows, 8 in a prefill). VALUE-CHANGING in a and b alone, off by default: their 64 columns take
    the partial sums of the wide product (two tiles a block on the rows path, no split of K on the long rows); q, k, v
    and z keep their bits."""
    return bool(int(os.environ.get("FRT_ORA_BF16_AB_PACKED", "0")))


def qkvz_ab(ck: Checkpoint, a: str, dev, bf16_packed: bool | None = None) -> tuple:
    """DeltaNet input projections as one FP8 weight. Returns (packed list, number of a / b terms).
    Checkpoint with every projection FP8 per row (Ora): [q k v (C) | z (Vd) | a (vh) | b (vh)], one term.
    Else qkv | z (FP8, per-tensor scales) | a, b as two-term FP8 (hi rows then lo rows, per-row scales; a = hi + lo to
    BF16 accuracy): [q k v (C) | z (Vd) | a_hi b_hi (2 vh) | a_lo b_lo (2 vh)]."""
    four = [_part(ck, a + n, dev) for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")]
    if all(p[3] == hy.FP8 and isinstance(p[2], torch.Tensor) for p in four):
        return [hy.pack_segments(hy.FP8, [(w, sf, sc) for w, sf, sc, _ in four])], 1
    parts = four[:2]
    if all(p[3] == hy.BF16 for p in four) and (bf16_ab_packed() if bf16_packed is None else bf16_packed):
        return [hy.pack_segments(hy.BF16, [(w, sf, sc) for w, sf, sc, _ in four])], 1
    if any(p[3] != hy.FP8 for p in parts):
        return fused(ck, [a + "in_proj_qkv", a + "in_proj_z"], dev) + fused(ck, [a + "in_proj_a", a + "in_proj_b"], dev), 1
    ab = torch.cat([ck.get(a + "in_proj_a.weight", dev), ck.get(a + "in_proj_b.weight", dev)], 0).to(BF16)
    hi, lo, s_hi, s_lo = hy.fp8_two_term(ab)
    w = torch.cat([parts[0][0], parts[1][0], hi.view(torch.uint8), lo.view(torch.uint8)], 0)
    nq, nz = parts[0][0].shape[0], parts[1][0].shape[0]
    rs = torch.cat([torch.full((nq,), parts[0][2], device=dev), torch.full((nz,), parts[1][2], device=dev),
                    s_hi, s_lo]).float()
    segs = [(nq, parts[0][2]), (nq + nz, parts[1][2]), (w.shape[0], None)]
    pw = hy.PackedWeight(hy.FP8, hy._flat(w), None, w.shape[0], w.shape[1], segs, row_scale=rs)
    pw.dense_rows = (nq + nz, ab.contiguous())   # long rows: a, b from BF16 (hi rows), lo rows zero
    return [pw], 2


def _act_scale(ck: Checkpoint, packed: list, names: list, dev):
    """Attach the calibrated activation global scale (NVFP4 ``input_scale``) to a single packed NVFP4 weight; fused
    linears must agree on it (as the W4A4 export does)."""
    if len(packed) != 1 or packed[0].fmt != hy.NVFP4 or not all(ck.has(n + ".input_scale") for n in names):
        return
    vals = [float(ck.get(n + ".input_scale", "cpu")) for n in names]
    if max(vals) - min(vals) > 1e-6 * max(abs(v) for v in vals):
        raise ValueError(f"{names}: fused NVFP4 linears with different input scales {vals}")
    packed[0].act_scale = torch.tensor([vals[0]], dtype=torch.float32, device=dev)


@dataclass
class LayerWeights:
    kind: str
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    gu: list          # [PackedWeight] gate + up
    down: list
    down_pqs: torch.Tensor | None = None   # AWQ per-channel input scale of down (BF16 [inter]), applied after SwiGLU
    ab_terms: int = 2                      # DeltaNet a / b columns: 1 (a | b) or 2 (a_hi b_hi | a_lo b_lo)
    # DeltaNet
    qkvz: list = field(default_factory=list)
    ab: list = field(default_factory=list)
    conv_w: torch.Tensor | None = None   # [C, 4]
    norm_w: torch.Tensor | None = None   # [Dv]
    neg_exp_a: torch.Tensor | None = None
    dt_bias: torch.Tensor | None = None
    out: list = field(default_factory=list)
    # attention
    qkv: list = field(default_factory=list)
    q_norm: torch.Tensor | None = None
    k_norm: torch.Tensor | None = None
    o: list = field(default_factory=list)


@dataclass
class DecoderWeights:
    geo: Geometry
    embed: torch.Tensor
    layers: list
    final_norm: torch.Tensor
    head: list
    inv_freq: torch.Tensor

    @property
    def nbytes(self) -> int:
        n = self.embed.numel() * 2
        for L in self.layers:
            for grp in (L.gu, L.down, L.qkvz, L.ab, L.out, L.qkv, L.o):
                n += sum(p.nbytes for p in grp)
        return n + sum(p.nbytes for p in self.head)


def load_decoder(ckpt_dir, device="cuda", progress=None, fp4_proj_src=None, ab_packed=None) -> DecoderWeights:
    """fp4_proj_src: an unquantized (BF16) checkpoint of the same model: the DeltaNet and attention projections
    (FP8 in the mixed checkpoint) are quantized from it to NVFP4 instead (a / b stay BF16).
    ab_packed: a BF16 checkpoint's a | b projections in the qkv | z weight (bf16_ab_packed; None: its environment
    variable)."""
    geo = Geometry.from_dir(ckpt_dir)
    ck = Checkpoint(ckpt_dir)
    dev = torch.device(device)
    p = ck.prefix
    src = Checkpoint(fp4_proj_src) if fp4_proj_src else None
    fp4 = lambda names: [hy.pack_nvfp4_segments([src.get(n + ".weight", dev).to(BF16) for n in names])]
    layers = []
    for i in range(geo.layers):
        lp = f"{p}layers.{i}."
        L = LayerWeights(kind=geo.layer_types[i], in_norm=ck.get(lp + "input_layernorm.weight", dev),
                         post_norm=ck.get(lp + "post_attention_layernorm.weight", dev),
                         gu=fused(ck, [lp + "mlp.gate_proj", lp + "mlp.up_proj"], dev),
                         down=fused(ck, [lp + "mlp.down_proj"], dev))
        for n in ("gate_proj", "up_proj"):
            if ck.has(lp + f"mlp.{n}.pre_quant_scale"):
                raise ValueError(f"{lp}mlp.{n}: input pre_quant_scale not supported (expected folded into the norm)")
        _act_scale(ck, L.gu, [lp + "mlp.gate_proj", lp + "mlp.up_proj"], dev)
        _act_scale(ck, L.down, [lp + "mlp.down_proj"], dev)
        if ck.has(lp + "mlp.down_proj.pre_quant_scale"):
            L.down_pqs = ck.get(lp + "mlp.down_proj.pre_quant_scale", dev).to(BF16).contiguous()
        if L.kind == "linear_attention" and src is not None:
            a = lp + "linear_attn."
            L.qkvz = fp4([a + "in_proj_qkv", a + "in_proj_z"])
            L.ab = fused(ck, [a + "in_proj_a", a + "in_proj_b"], dev)
            L.conv_w = ck.get(a + "conv1d.weight", dev).reshape(geo.lin_qkv, geo.conv_k).contiguous()
            L.norm_w = ck.get(a + "norm.weight", dev)
            L.neg_exp_a = (-ck.get(a + "A_log", dev).float().exp()).contiguous()
            L.dt_bias = ck.get(a + "dt_bias", dev).float().contiguous()
            L.out = fp4([a + "out_proj"])
        elif L.kind == "linear_attention":
            a = lp + "linear_attn."
            L.qkvz, L.ab_terms = qkvz_ab(ck, a, dev, ab_packed)
            L.ab = []
            L.conv_w = ck.get(a + "conv1d.weight", dev).reshape(geo.lin_qkv, geo.conv_k).contiguous()
            nw = ck.get(a + "norm.weight", dev)          # kernels read BF16; Ora stores FP32 (BF16-exact values)
            if nw.dtype != BF16 and not torch.equal(nw.to(BF16).to(nw.dtype), nw):
                raise ValueError(f"{a}norm.weight is not exactly representable in BF16")
            L.norm_w = nw.to(BF16).contiguous()
            L.neg_exp_a = (-ck.get(a + "A_log", dev).float().exp()).contiguous()
            L.dt_bias = ck.get(a + "dt_bias", dev).float().contiguous()
            L.out = fused(ck, [a + "out_proj"], dev)
        else:
            a = lp + "self_attn."
            L.qkv = fp4([a + "q_proj", a + "k_proj", a + "v_proj"]) if src is not None else \
                fused(ck, [a + "q_proj", a + "k_proj", a + "v_proj"], dev)
            L.q_norm = ck.get(a + "q_norm.weight", dev)
            L.k_norm = ck.get(a + "k_norm.weight", dev)
            L.o = fp4([a + "o_proj"]) if src is not None else fused(ck, [a + "o_proj"], dev)
        layers.append(L)
        if progress:
            progress(i)
        torch.cuda.empty_cache()
    dim = geo.rotary_dim
    inv_freq = (1.0 / (geo.rope_theta ** (torch.arange(0, dim, 2, dtype=F32) / dim))).to(dev)
    return DecoderWeights(geo=geo, embed=ck.get(p + "embed_tokens.weight", dev), layers=layers,
                          final_norm=ck.get(p + "norm.weight", dev), head=fused(ck, ["lm_head"], dev),
                          inv_freq=inv_freq)
