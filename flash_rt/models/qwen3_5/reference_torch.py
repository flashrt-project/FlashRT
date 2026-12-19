"""Qwen3.5-family hybrid decoder (gated DeltaNet + gated attention) in plain PyTorch: the precision oracle.

The arithmetic follows ``transformers.models.qwen3_5.modeling_qwen3_5`` operation for operation (BF16 storage,
FP32 inside norms / rotary / the recurrence, residual stream in BF16). Quantized checkpoints are dequantized
exactly (NVFP4: E2M1 x E4M3 per 16 x FP32 global; FP8: E4M3 x FP32 per tensor) and multiplied in BF16, i.e. the
weight-only (A16) reading of the checkpoint. Layers are streamed from the safetensors shards one at a time, so the
oracle needs about one layer of device memory beyond the activations.

Not a serving path: no graphs, no fused kernels. Used to check the native pipeline layer by layer and to produce
teacher-forced logits.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

BF16, F32 = torch.bfloat16, torch.float32

# E2M1 code -> value (sign in bit 3)
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def dequant_nvfp4(packed: torch.Tensor, block_scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """[N, K/2] uint8 (low nibble = even column) x [N, K/16] E4M3 x scalar -> [N, K] FP32 (exact)."""
    lut = _E2M1.to(packed.device)
    lo = lut[(packed & 0xF).long()]
    hi = lut[(packed >> 4).long()]
    w = torch.stack([lo, hi], -1).reshape(packed.shape[0], -1)
    s = block_scale.float().repeat_interleave(16, dim=1)
    return w * s * global_scale.float()


def dequant_fp8(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return w.float() * scale.float()


@dataclass
class TextConfig:
    hidden: int
    layers: int
    layer_types: list
    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    mrope_section: list
    lin_k_heads: int
    lin_v_heads: int
    lin_k_dim: int
    lin_v_dim: int
    conv_k: int
    inter: int
    vocab: int
    eps: float

    @staticmethod
    def from_dir(path) -> "TextConfig":
        c = json.loads((Path(path) / "config.json").read_text())["text_config"]
        rp = c["rope_parameters"]
        return TextConfig(
            hidden=c["hidden_size"], layers=c["num_hidden_layers"], layer_types=c["layer_types"],
            heads=c["num_attention_heads"], kv_heads=c["num_key_value_heads"], head_dim=c["head_dim"],
            rotary_dim=int(c["head_dim"] * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0))),
            rope_theta=float(rp["rope_theta"]), mrope_section=list(rp.get("mrope_section", [11, 11, 10])),
            lin_k_heads=c["linear_num_key_heads"], lin_v_heads=c["linear_num_value_heads"],
            lin_k_dim=c["linear_key_head_dim"], lin_v_dim=c["linear_value_head_dim"],
            conv_k=c["linear_conv_kernel_dim"], inter=c["intermediate_size"], vocab=c["vocab_size"],
            eps=c["rms_norm_eps"])


class Checkpoint:
    """Tensor access over sharded safetensors (index or single file), one tensor at a time."""

    def __init__(self, path, prefix="model.language_model."):
        from safetensors import safe_open
        self.path = Path(path)
        idx = self.path / "model.safetensors.index.json"
        if idx.is_file():
            self.map = json.loads(idx.read_text())["weight_map"]
        else:
            with safe_open(str(self.path / "model.safetensors"), "pt") as f:
                self.map = {k: "model.safetensors" for k in f.keys()}
        self.prefix = prefix
        self._open = {}
        self._safe_open = safe_open

    def has(self, name) -> bool:
        return name in self.map

    def get(self, name, device) -> torch.Tensor:
        f = self.map[name]
        if f not in self._open:
            self._open[f] = self._safe_open(str(self.path / f), "pt")
        return self._open[f].get_tensor(name).to(device)

    def linear(self, name, device) -> tuple[torch.Tensor, float]:
        """Linear ``name`` (without .weight): (exactly representable BF16 part [out, in], per-tensor FP32 scale).
        NVFP4: E2M1 x E4M3 block scale, scale = weight_scale_2; FP8: E4M3, scale = weight_scale; BF16: (w, 1)."""
        w = self.get(name + ".weight", device)
        if w.dtype == torch.uint8:
            one = torch.tensor(1.0)
            return (dequant_nvfp4(w, self.get(name + ".weight_scale", device), one).to(BF16),
                    float(self.get(name + ".weight_scale_2", "cpu")))
        if w.dtype == torch.float8_e4m3fn:
            if self.has(name + ".row_scale"):          # one FP32 scale per output row (Ora)
                return w.to(BF16), self.get(name + ".row_scale", device).float()
            return w.to(BF16), float(self.get(name + ".weight_scale", "cpu"))
        return w.to(BF16), 1.0

    def apply_chunked(self, x: torch.Tensor, name: str, device, rows: int = 32768) -> torch.Tensor:
        """FP32 [S, out] of a large linear, dequantized in chunks of output rows."""
        w = self.get(name + ".weight", device)
        N = w.shape[0]
        out = torch.empty(x.shape[0], N, dtype=F32, device=x.device)
        if w.dtype == torch.uint8:
            sf = self.get(name + ".weight_scale", device)
            sc = float(self.get(name + ".weight_scale_2", "cpu"))
            one = torch.tensor(1.0)
            for a in range(0, N, rows):
                wc = dequant_nvfp4(w[a:a + rows], sf[a:a + rows], one).to(BF16)
                out[:, a:a + rows] = (x.float() @ wc.float().t()) * sc
        else:
            sc = float(self.get(name + ".weight_scale", "cpu")) if w.dtype == torch.float8_e4m3fn else 1.0
            for a in range(0, N, rows):
                out[:, a:a + rows] = (x.float() @ w[a:a + rows].float().t()) * sc
        return out

    def apply(self, x: torch.Tensor, name: str, device) -> torch.Tensor:
        """x [S, in] BF16 -> BF16 [S, out]: FP32-accumulated product scaled by the per-tensor scale, rounded once."""
        if self.has(name + ".pre_quant_scale"):     # AWQ: the input is scaled per channel (BF16) first
            x = x * self.get(name + ".pre_quant_scale", device).to(x.dtype)
        w, s = self.linear(name, device)
        if isinstance(s, torch.Tensor):              # per-row scales: FP32 product, scaled, rounded once
            return ((x.float() @ w.float().t()) * s).to(BF16)
        return torch.addmm(torch.zeros((), dtype=BF16, device=x.device), x, w.t(), beta=0.0, alpha=s)


def rms_norm_offset(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3_5RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w), FP32 inside, cast to the input dtype."""
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return (y * (1.0 + w.float())).to(x.dtype)


def rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3_5RMSNormGated: weight * norm(x) (cast to the input dtype first), times silu(gate) in FP32."""
    dt = x.dtype
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    y = w * y.to(dt)
    y = y * F.silu(gate.float())
    return y.to(dt)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def mrope_cos_sin(cfg: TextConfig, pos3: torch.Tensor, dtype=BF16):
    """pos3 [3, S] (T, H, W) -> cos, sin [S, rotary_dim] (interleaved M-RoPE), as Qwen3_5TextRotaryEmbedding."""
    dim = cfg.rotary_dim
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=F32, device=pos3.device) / dim))
    freqs = pos3.float()[:, :, None] * inv[None, None, :]          # [3, S, dim/2]
    ft = freqs[0].clone()
    for d, off in ((1, 1), (2, 2)):
        length = cfg.mrope_section[d] * 3
        ft[:, off:length:3] = freqs[d][:, off:length:3]
    emb = torch.cat([ft, ft], -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [S, H, D] (BF16); rotate the first cos.shape[-1] dims (rotate_half), in x's dtype as HF does."""
    r = cos.shape[-1]
    c, s = cos[:, None, :], sin[:, None, :]
    xr, xp = x[..., :r], x[..., r:]
    h = r // 2
    rot = torch.cat([-xr[..., h:], xr[..., :h]], -1)
    return torch.cat([xr * c + rot * s, xp], -1)


@dataclass
class State:
    """Per-sequence decoding state: KV of the attention layers, conv and recurrent state of the DeltaNet layers."""
    k: dict
    v: dict
    conv: dict
    rec: dict
    length: int = 0


class Qwen35Reference:
    """Streams the decoder over the checkpoint. ``forward(embeds, pos3, state)`` appends len(embeds) rows."""

    def __init__(self, ckpt_dir, device="cuda", taps=()):
        self.cfg = TextConfig.from_dir(ckpt_dir)
        self.ck = Checkpoint(ckpt_dir)
        self.dev = torch.device(device)
        self.taps = tuple(taps)        # layer indices whose outputs are returned (DFlash features)

    def new_state(self) -> State:
        return State({}, {}, {}, {})

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_embed", None) is None:
            self._embed = self.ck.get(self.ck.prefix + "embed_tokens.weight", "cpu")
        return self._embed[ids.cpu()].to(self.dev, BF16)

    @torch.no_grad()
    def forward(self, h: torch.Tensor, pos3: torch.Tensor, st: State, want=("logits",), hook=None):
        """h [S, hidden] BF16 input embeddings; pos3 [3, S] rope positions. Returns dict of requested outputs:
        logits [S, vocab] FP32, last_hidden (final norm) [S, hidden], taps {layer: [S, hidden]}.
        ``hook(layer, name, tensor)`` sees intermediate tensors (for layer-by-layer comparisons)."""
        cfg, ck, dev, p = self.cfg, self.ck, self.dev, self.ck.prefix
        S = h.shape[0]
        cos, sin = mrope_cos_sin(cfg, pos3.to(dev))
        taps = {}
        for i in range(cfg.layers):
            lp = f"{p}layers.{i}."
            x = rms_norm_offset(h, ck.get(lp + "input_layernorm.weight", dev), cfg.eps)
            if cfg.layer_types[i] == "linear_attention":
                a = self._gdn(i, lp + "linear_attn.", x, st)
            else:
                a = self._attn(i, lp + "self_attn.", x, cos, sin, st)
            if hook:
                hook(i, "mixer", a)
            h = h + a
            x = rms_norm_offset(h, ck.get(lp + "post_attention_layernorm.weight", dev), cfg.eps)
            g = ck.apply(x, lp + "mlp.gate_proj", dev)
            u = ck.apply(x, lp + "mlp.up_proj", dev)
            m = ck.apply(F.silu(g) * u, lp + "mlp.down_proj", dev)
            if hook:
                hook(i, "mlp", m)
            h = h + m
            if hook:
                hook(i, "out", h)
            if i in self.taps:
                taps[i] = h
        st.length += S
        out = {"taps": taps}
        hn = rms_norm_offset(h, ck.get(p + "norm.weight", dev), cfg.eps)
        out["last_hidden"] = hn
        if "logits" in want:
            out["logits"] = ck.apply_chunked(hn, "lm_head", dev)
        return out

    def _gdn(self, i, lp, x, st: State):
        cfg, ck, dev = self.cfg, self.ck, self.dev
        S = x.shape[0]
        kd, vd = cfg.lin_k_heads * cfg.lin_k_dim, cfg.lin_v_heads * cfg.lin_v_dim
        qkv = ck.apply(x, lp + "in_proj_qkv", dev)           # [S, 2kd+vd]
        z = ck.apply(x, lp + "in_proj_z", dev).view(S, cfg.lin_v_heads, cfg.lin_v_dim)
        b = ck.apply(x, lp + "in_proj_b", dev)
        a = ck.apply(x, lp + "in_proj_a", dev)
        convw = ck.get(lp + "conv1d.weight", dev).squeeze(1)          # [C, K]
        K = cfg.conv_k
        prev = st.conv.get(i)
        if prev is None:
            prev = torch.zeros(qkv.shape[1], K - 1, dtype=BF16, device=dev)
        seq = torch.cat([prev, qkv.t()], -1)                           # [C, K-1+S]
        st.conv[i] = seq[:, -(K - 1):].clone()
        y = F.conv1d(seq[None], convw[:, None, :], groups=seq.shape[0])[0]   # [C, S]
        y = F.silu(y).t()                                              # [S, C] BF16
        q, k, v = torch.split(y, [kd, kd, vd], -1)
        q = q.reshape(S, cfg.lin_k_heads, cfg.lin_k_dim)
        k = k.reshape(S, cfg.lin_k_heads, cfg.lin_k_dim)
        v = v.reshape(S, cfg.lin_v_heads, cfg.lin_v_dim)
        beta = b.sigmoid()
        A_log = ck.get(lp + "A_log", dev)
        dt_bias = ck.get(lp + "dt_bias", dev)
        g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
        rep = cfg.lin_v_heads // cfg.lin_k_heads
        q = q.repeat_interleave(rep, 1)
        k = k.repeat_interleave(rep, 1)
        o, st.rec[i] = recurrent_gated_delta(q, k, v, g, beta, st.rec.get(i))
        o = rms_norm_gated(o.reshape(-1, cfg.lin_v_dim), z.reshape(-1, cfg.lin_v_dim),
                           ck.get(lp + "norm.weight", dev), cfg.eps).reshape(S, -1)
        return ck.apply(o, lp + "out_proj", dev)

    def _attn(self, i, lp, x, cos, sin, st: State):
        cfg, ck, dev = self.cfg, self.ck, self.dev
        S, H, KV, D = x.shape[0], cfg.heads, cfg.kv_heads, cfg.head_dim
        qg = ck.apply(x, lp + "q_proj", dev).view(S, H, 2 * D)
        q, gate = qg[..., :D], qg[..., D:].reshape(S, H * D)
        q = rms_norm_offset(q, ck.get(lp + "q_norm.weight", dev), cfg.eps)
        k = rms_norm_offset(ck.apply(x, lp + "k_proj", dev).view(S, KV, D),
                            ck.get(lp + "k_norm.weight", dev), cfg.eps)
        v = ck.apply(x, lp + "v_proj", dev).view(S, KV, D)
        q = apply_partial_rope(q, cos, sin)
        k = apply_partial_rope(k, cos, sin)
        if i in st.k:
            k = torch.cat([st.k[i], k], 0)
            v = torch.cat([st.v[i], v], 0)
        st.k[i], st.v[i] = k, v
        T = k.shape[0]
        # eager attention as HF (BF16 matmuls, FP32 softmax cast back), causal with the new rows at the end
        qh = q.transpose(0, 1)                                         # [H, S, D]
        kh = k.transpose(0, 1).repeat_interleave(H // KV, 0)          # [H, T, D]
        vh = v.transpose(0, 1).repeat_interleave(H // KV, 0)
        s = torch.matmul(qh, kh.transpose(1, 2)) * (D ** -0.5)
        mask = torch.ones(S, T, dtype=torch.bool, device=dev).tril(T - S)
        s = s.masked_fill(~mask, float("-inf"))
        pr = torch.softmax(s, -1, dtype=F32).to(BF16)
        o = torch.matmul(pr, vh).transpose(0, 1).reshape(S, H * D)
        o = o * torch.sigmoid(gate)
        return ck.apply(o, lp + "o_proj", dev)


def recurrent_gated_delta(q, k, v, g, beta, state=None):
    """torch_recurrent_gated_delta_rule with use_qk_l2norm_in_kernel=True, one sequence.
    q, k [S, H, Dk], v [S, H, Dv] BF16; g, beta [S, H]. Returns out [S, H, Dv] (BF16), final state [H, Dk, Dv] FP32."""
    q = l2norm(q.float())
    k = l2norm(k.float())
    v, g, beta = v.float(), g.float(), beta.float()
    S, H, Dk = k.shape
    Dv = v.shape[-1]
    q = q * (Dk ** -0.5)
    st = torch.zeros(H, Dk, Dv, dtype=F32, device=q.device) if state is None else state.float().clone()
    out = torch.empty(S, H, Dv, dtype=F32, device=q.device)
    for t in range(S):
        st = st * g[t].exp()[:, None, None]
        kv = (st * k[t][:, :, None]).sum(1)
        delta = (v[t] - kv) * beta[t][:, None]
        st = st + k[t][:, :, None] * delta[:, None, :]
        out[t] = (st * q[t][:, :, None]).sum(1)
    return out.to(BF16), st
