"""RDT2-FM SM90 first-light: spec, routing, style math, launch order.

No GPU, checkpoint or kernel build is needed. What this file protects:

  * the weight spec covers every flow-expert tensor of the RDT2-FM
    checkpoint that the KV-cache inference path reads, keeps GEMM
    weights as stored for ``bf16_nt_bias`` (no transposes), splits the
    interleaved ``wkv`` projection exactly like upstream
    ``view(bs, seq, n_kv_heads, head_size, 2).unbind(-1)``, reorders the
    adaLN chunks into the kernel's ``[scale | shift | gate]`` order and
    zero-pads the FinalLayer style to the same triple layout;
  * the only checkpoint tensors left unread are the ones the KV-cache
    path never touches (``cond_norm``, ``cross_attn.wkv``,
    ``cross_attn.norm_k``);
  * routing: ``(rdt2, torch, rtx_sm90)`` resolves to the binding, and
    no other hardware resolves for rdt2;
  * the attention decomposition: 2 sites (28-token self, 28 x ctx
    cross), 8 Q / 4 KV heads of dim 128, and the FA2 GQA head mapping
    is the upstream ``repeat_kv`` grouping;
  * the pointer pipeline's launch order (stub fvk/gemm/attn): per layer
    3 adaLN style GEMMs + 3 styled RMS norms + 3 gated residuals +
    2 attention calls, SwiGLU FFN, and a single Euler step at the end;
  * the bf16 timestep schedule and sinusoidal embedding replicate
    upstream ``RDTRunner.conditional_sample`` / ``TimestepEmbedder``;
  * the frontend config gate accepts the RDT2-FM deploy contract and
    refuses drift before any weight is read.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from flash_rt.frontends.torch._rdt2_sm90_spec import (  # noqa: E402
    NUM_LAYERS,
    build_spec,
)
from flash_rt.models.rdt2.pipeline_sm90 import (  # noqa: E402
    ACT,
    D,
    FF,
    H,
    T,
    rdt2_step_forward,
)

RDT2_KEY = ("rdt2", "torch", "rtx_sm90")
RDT2_TARGET = ("flash_rt.frontends.torch.rdt2_sm90",
               "Rdt2TorchFrontendRtxSm90")


# ── weight spec ──────────────────────────────────────────────────────


def _spec_items():
    spec = build_spec()
    for block in spec.blocks:
        for i in range(block.num_layers):
            for item in block.items:
                yield item, i
    for item in spec.singletons:
        yield item, None


def _expected_expert_keys() -> set[str]:
    """Every expert tensor the KV-cache inference path reads."""
    keys: set[str] = set()
    b = "model.blocks.{}"
    for i in range(NUM_LAYERS):
        lp = b.format(i)
        keys.add(f"{lp}.attn_norm.weight")
        for proj in ("wq", "wkv", "wo"):
            keys.add(f"{lp}.attn.{proj}.weight")
        for nk in ("q", "k"):
            keys.add(f"{lp}.attn.norm_{nk}.weight")
        keys.add(f"{lp}.cross_norm.weight")
        for proj in ("wq", "wo"):
            keys.add(f"{lp}.cross_attn.{proj}.weight")
        keys.add(f"{lp}.cross_attn.norm_q.weight")
        keys.add(f"{lp}.ffn_norm.weight")
        for w in ("w1", "w2", "w3"):
            keys.add(f"{lp}.ffn.{w}.weight")
        keys.add(f"{lp}.adaLN_modulation.1.weight")
        keys.add(f"{lp}.adaLN_modulation.1.bias")
    for stem in ("t_embedder.mlp.0", "t_embedder.mlp.2",
                 "final_layer.ffn.fc1", "final_layer.ffn.fc2",
                 "final_layer.adaLN_modulation.1"):
        keys.add(f"model.{stem}.weight")
        keys.add(f"model.{stem}.bias")
    keys.add("model.final_layer.ffn_norm.weight")
    keys.add("model.register_tokens")
    keys.add("model.x_pos_emb")
    keys.add("model.state_pos_emb")
    for adaptor in ("act_adaptor", "state_adaptor"):
        for layer in (0, 2, 4):
            keys.add(f"{adaptor}.{layer}.weight")
            keys.add(f"{adaptor}.{layer}.bias")
    return keys


def test_spec_covers_every_read_expert_tensor_exactly():
    got = {item.key.format(i=i) if i is not None else item.key
           for item, i in _spec_items()}
    assert got == _expected_expert_keys()
    # 16 distinct tensors/block x 14 layers + 26 singletons; the wkv
    # tensor feeds two sinks, so the spec has 17 items per block.
    assert len(got) == 16 * NUM_LAYERS + 26
    assert sum(1 for _ in _spec_items()) == 17 * NUM_LAYERS + 26


def test_spec_excludes_only_the_unused_kv_path_tensors():
    """The ck/cv path skips wkv/norm_k/cond_norm; nothing else is dropped."""
    covered = {item.key.format(i=i) if i is not None else item.key
               for item, i in _spec_items()}
    unused = {f"model.blocks.{i}.{name}"
              for i in range(NUM_LAYERS)
              for name in ("cond_norm.weight", "cross_attn.wkv.weight",
                           "cross_attn.norm_k.weight")}
    full_upstream = _expected_expert_keys() | unused
    assert full_upstream - covered == unused
    assert len(unused) == 3 * NUM_LAYERS


def test_spec_keeps_gemm_weights_as_stored():
    from flash_rt.executors.torch_weights import T, tT

    for item, _ in _spec_items():
        for tr in item.transforms:
            assert not isinstance(tr, (T, tT)), item.key


def test_wkv_split_matches_upstream_unbind():
    from flash_rt.frontends.torch._rdt2_sm90_spec import _WkvSplit

    torch.manual_seed(0)
    nkv, hd, dim = 2, 4, 8
    w = torch.randn(2 * nkv * hd, dim)
    x = torch.randn(1, 3, dim)
    # Upstream: xkv.view(bs, seq, n_kv_heads, head_size, 2).unbind(-1)
    ref_k, ref_v = (x @ w.t()).view(1, 3, nkv, hd, 2).unbind(-1)
    for which, ref in ((0, ref_k), (1, ref_v)):
        ws = _WkvSplit(which, nkv=nkv, hd=hd).apply(w, None)
        assert ws.shape == (nkv * hd, dim)
        got = (x @ ws.t()).view(1, 3, nkv, hd)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_adaln_style_order_matches_modulate():
    from flash_rt.frontends.torch._rdt2_sm90_spec import _AdaLNStyleOrder

    torch.manual_seed(0)
    dim, cond = 4, 6
    w = torch.randn(9 * dim, cond)
    b = torch.randn(9 * dim)
    t = torch.randn(1, cond)
    x = torch.randn(1, 5, dim)
    # Upstream chunk order: shift, scale, gate per site.
    chunks = (t @ w.t() + b).chunk(9, dim=1)
    wp = _AdaLNStyleOrder().apply(w, None)
    bp = _AdaLNStyleOrder().apply(b, None)
    style = (t @ wp.t() + bp).reshape(1, 3, 3 * dim)
    for site in range(3):
        shift, scale, gate = chunks[3 * site:3 * site + 3]
        ref = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        sc = style[:, site, 0:dim]
        sh = style[:, site, dim:2 * dim]
        gt = style[:, site, 2 * dim:3 * dim]
        got = x * (1 + sc.unsqueeze(1)) + sh.unsqueeze(1)
        assert torch.equal(got, ref)
        assert torch.equal(gt, gate)


def test_final_style_pad_matches_final_modulate():
    from flash_rt.frontends.torch._rdt2_sm90_spec import _FinalStylePad

    torch.manual_seed(0)
    dim, cond = 4, 6
    w = torch.randn(2 * dim, cond)
    b = torch.randn(2 * dim)
    t = torch.randn(1, cond)
    x = torch.randn(1, 5, dim)
    shift, scale = (t @ w.t() + b).chunk(2, dim=1)
    ref = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    wp = _FinalStylePad().apply(w, None)
    bp = _FinalStylePad().apply(b, None)
    assert wp.shape == (3 * dim, cond)
    assert bp.shape == (3 * dim,)
    style = t @ wp.t() + bp
    got = x * (1 + style[:, :dim].unsqueeze(1)) + style[:, dim:2 * dim].unsqueeze(1)
    assert torch.equal(got, ref)
    assert torch.count_nonzero(style[:, 2 * dim:]) == 0


# ── routing ──────────────────────────────────────────────────────────


def test_routing_resolves_rdt2_sm90():
    from flash_rt.hardware import _PIPELINE_MAP, resolve_pipeline_class

    assert _PIPELINE_MAP[RDT2_KEY] == RDT2_TARGET
    cls = resolve_pipeline_class(*RDT2_KEY)
    assert cls.__name__ == "Rdt2TorchFrontendRtxSm90"
    assert cls.HARDWARE == "rtx_sm90"


@pytest.mark.parametrize("arch", ["rtx_sm120", "rtx_sm89", "rtx_sm87",
                                  "rtx_sm80", "thor"])
def test_rdt2_refuses_other_hardware(arch):
    from flash_rt.hardware import resolve_pipeline_class

    with pytest.raises(RuntimeError):
        resolve_pipeline_class("rdt2", "torch", arch)


# ── attention spec / GQA parity ──────────────────────────────────────


def test_attention_spec_matches_site_decomposition():
    from flash_rt.hardware.rtx.attn_backend_rdt2 import make_rdt2_attention_spec

    spec = make_rdt2_attention_spec(max_ctx=1024)
    assert set(spec.sites) == {"rdt_self", "rdt_cross"}
    sa = spec.site("rdt_self")
    assert (sa.max_q_seq, sa.max_kv_seq) == (T, T)
    ca = spec.site("rdt_cross")
    assert (ca.max_q_seq, ca.max_kv_seq) == (T, 1024)
    for s in spec.sites.values():
        assert s.num_layers == NUM_LAYERS
        assert s.num_q_heads == 8
        assert s.num_kv_heads == 4
        assert s.head_dim == 128


def test_gqa_head_mapping_matches_upstream_repeat_kv():
    """FA2 maps q head h to kv head h // (nq/nkv); upstream repeat_kv
    expands each kv head to n_rep consecutive q heads. Same grouping."""
    torch.manual_seed(0)
    nq, nkv, hd, tl, cl = 4, 2, 8, 6, 5
    q = torch.randn(1, nq, tl, hd)
    k = torch.randn(1, nkv, cl, hd)
    v = torch.randn(1, nkv, cl, hd)

    def repeat_kv(x, n_rep):
        bs, slen, nk, d = x.shape
        return (x[:, :, :, None, :]
                .expand(bs, slen, nk, n_rep, d)
                .reshape(bs, slen, nk * n_rep, d))

    n_rep = nq // nkv
    kr = repeat_kv(k.transpose(1, 2), n_rep).transpose(1, 2)
    vr = repeat_kv(v.transpose(1, 2), n_rep).transpose(1, 2)
    ref = torch.nn.functional.scaled_dot_product_attention(q, kr, vr)
    got = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, enable_gqa=True)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


# ── pipeline launch order (stub kernels) ─────────────────────────────


class _Recorder:
    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []

    def __getattr__(self, name):
        def rec(*args, **kwargs):
            self.calls.append((name, args))
            return 0
        return rec


class _StubAttn:
    num_layers = NUM_LAYERS

    def __init__(self):
        self.runs: list[tuple[str, int, int, int]] = []

    def get_slot_ptrs(self, site, li):
        base = 1 << 20
        return {"Q": base, "K": base + 8, "V": base + 16, "O": base + 24}

    def run(self, site, li, q_seq, *, kv_seq=None, stream=0):
        self.runs.append((site, li, q_seq, kv_seq if kv_seq is not None else q_seq))
        return 0


_LAYER_SINKS = ("n1_w", "sa_q_w", "sa_k_w", "sa_v_w", "sa_o_w", "sa_nq",
                "sa_nk", "n2_w", "ca_q_w", "ca_o_w", "ca_nq", "n3_w",
                "ff1_w", "ff2_w", "ff3_w", "ada_w", "ada_b")


def _stub_dicts():
    fvk, gemm, attn = _Recorder(), _Recorder(), _StubAttn()
    bufs = {k: 1 << 24 for k in (
        "act", "act_tmp", "act_proj", "x", "tmp", "proj", "ff1", "ff3",
        "c28", "t28", "state28", "sty_a", "sty_c", "sty_m", "sty_f",
        "gate", "ffin", "vel", "zero_bias")}
    w: dict = {name: [1 << 28] * NUM_LAYERS for name in _LAYER_SINKS}
    for name in ("fn_w", "f1_w", "f1_b", "f2_w", "f2_b", "fada_w",
                 "fada_b", "reg", "xpos", "a0_w", "a0_b", "a2_w", "a2_b",
                 "a4_w", "a4_b"):
        w[name] = 1 << 28
    return fvk, gemm, bufs, w, attn


def test_step_forward_launch_order():
    fvk, gemm, bufs, w, attn = _stub_dicts()
    rdt2_step_forward(fvk, gemm, bufs, w, attn,
                      dt=0.2, ctx_len=77, stream=0)
    # 2 attention calls per layer: 28-token self, 28 x ctx cross.
    assert len(attn.runs) == 2 * NUM_LAYERS
    for li in range(NUM_LAYERS):
        assert attn.runs[2 * li] == ("rdt_self", li, T, T)
        assert attn.runs[2 * li + 1] == ("rdt_cross", li, T, 77)
    names = [n for n, _ in fvk.calls]
    # entry: act_adaptor SiLUs, register copy, pos-emb add, condition
    # concat + SiLU.
    assert names[:6] == ["silu_bf16", "silu_bf16", "gpu_copy",
                         "residual_add", "concat2_bf16", "silu_bf16"]
    assert names.count("ada_rms_norm_style") == 3 * NUM_LAYERS + 1
    assert names.count("rms_norm") == 3 * NUM_LAYERS
    assert names.count("gate_mul_residual_out_bf16_g1d") == 3 * NUM_LAYERS
    assert names.count("silu_mul_hf_bf16") == NUM_LAYERS
    assert names.count("silu_bf16") == 4
    assert names.count("residual_add") == 1
    assert names[-1] == "euler_step_bf16_out"
    assert fvk.calls[-1][1] == (bufs["act"], bufs["vel"], bufs["act"],
                                0.2, H * ACT, 0)
    # GEMMs: 3 entry + 12/layer + 3 tail.
    assert len(gemm.calls) == 3 + 12 * NUM_LAYERS + 3
    assert all(n == "bf16_nt_bias" for n, _ in gemm.calls)
    # entry adaptor shapes: 20 -> 1024 -> 1024 -> 1024 on 24 rows.
    assert gemm.calls[0][1][4:7] == (H, D, ACT)
    # per layer: 3 adaLN style GEMMs sliced out of the reordered weight.
    for li in range(NUM_LAYERS):
        base = 3 + 12 * li
        for j in range(3):
            args = gemm.calls[base + j][1]
            assert args[1] == w["ada_w"][li] + j * 3 * D * (2 * D) * 2
            assert args[3] == w["ada_b"][li] + j * 3 * D * 2
            assert args[4:7] == (T, 3 * D, 2 * D)
        # bias-free projections all share the zero-bias buffer.
        for j in (3, 4, 5, 6, 7, 8, 9, 10, 11):
            assert gemm.calls[base + j][1][3] == bufs["zero_bias"]
    # tail: final style (28, 3072, 2048), fc1 (28, 4096, 1024),
    # fc2 (28, 20, 4096).
    assert gemm.calls[-3][1][4:7] == (T, 3 * D, 2 * D)
    assert gemm.calls[-2][1][4:7] == (T, 4096, D)
    assert gemm.calls[-1][1][4:7] == (T, ACT, 4096)


def test_step_forward_ffn_shapes():
    fvk, gemm, bufs, w, attn = _stub_dicts()
    rdt2_step_forward(fvk, gemm, bufs, w, attn,
                      dt=0.2, ctx_len=77, stream=0)
    # SwiGLU: w1/w3 (28, 2816, 1024), w2 (28, 1024, 2816).
    base = 3
    assert gemm.calls[base + 9][1][4:7] == (T, FF, D)
    assert gemm.calls[base + 10][1][4:7] == (T, FF, D)
    assert gemm.calls[base + 11][1][4:7] == (T, D, FF)
    # self q/k/v: (28, 1024/512/512, 1024); cross q: (28, 1024, 1024).
    assert gemm.calls[base + 3][1][4:7] == (T, D, D)
    assert gemm.calls[base + 4][1][4:7] == (T, D // 2, D)
    assert gemm.calls[base + 5][1][4:7] == (T, D // 2, D)
    assert gemm.calls[base + 7][1][4:7] == (T, D, D)


# ── timestep schedule / embedding ────────────────────────────────────


def test_step_timesteps_match_upstream_bf16_accumulation():
    from flash_rt.frontends.torch.rdt2_sm90 import _step_timesteps

    # Upstream: timestep = tensor([0.0], bf16); timestep += 1/5 in bf16.
    t = torch.tensor([0.0], dtype=torch.bfloat16)
    expected = []
    for _ in range(5):
        expected.append(t.item())
        t += 1.0 / 5
    assert _step_timesteps(5) == expected


def test_timestep_embedding_matches_upstream_sinusoidal():
    from flash_rt.frontends.torch.rdt2_sm90 import _timestep_embedding

    import math

    def upstream(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(
                start=0, end=half, dtype=torch.float32) / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(torch.bfloat16)

    for dim in (16, 256):
        t = 0.400390625
        ref = upstream(torch.tensor([t]), dim)[0]
        got = _timestep_embedding(t, dim)
        assert got.dtype == torch.bfloat16
        assert torch.equal(got, ref)


# ── frontend config gate ─────────────────────────────────────────────


def _fm_cfg():
    from omegaconf import OmegaConf

    return OmegaConf.create({
        "common": {
            "img_history_size": 1, "action_chunk_size": H,
            "num_cameras": 2, "action_dim": ACT, "state_dim": ACT,
        },
        "model": {
            "rdt": {
                "hidden_size": D, "depth": NUM_LAYERS, "num_heads": 8,
                "num_kv_heads": 4, "num_register_tokens": T - H,
                "norm_eps": 1e-5, "multiple_of": 256,
                "ffn_dim_multiplier": None, "use_flash_attn": True,
            },
            "selected_layers": list(range(NUM_LAYERS)),
            "act_adaptor": "mlp3x_silu", "state_adaptor": "mlp3x_silu",
            "noise_scheduler": {"num_inference_timesteps": 5},
        },
        "dataset": {
            "camera_names": ["left_stereo", "right_stereo"],
            "use_jpeg": False,
        },
    })


def test_config_gate_accepts_fm_contract():
    from flash_rt.frontends.torch.rdt2_sm90 import Rdt2TorchFrontendRtxSm90

    Rdt2TorchFrontendRtxSm90._validate_config(_fm_cfg())


@pytest.mark.parametrize("path, value", [
    ("common.action_chunk_size", 32),
    ("common.img_history_size", 2),
    ("common.action_dim", 14),
    ("model.rdt.depth", 28),
    ("model.rdt.num_kv_heads", 8),
    ("model.rdt.num_register_tokens", 8),
    ("model.rdt.multiple_of", 128),
    ("model.rdt.ffn_dim_multiplier", 1.5),
    ("model.selected_layers", list(range(0, 28, 2))),
    ("model.act_adaptor", "linear"),
    ("model.noise_scheduler.num_inference_timesteps", 1),
])
def test_config_gate_refuses_drift(path, value):
    from omegaconf import OmegaConf

    from flash_rt.frontends.torch.rdt2_sm90 import Rdt2TorchFrontendRtxSm90

    cfg = _fm_cfg()
    OmegaConf.update(cfg, path, value)
    with pytest.raises(ValueError):
        Rdt2TorchFrontendRtxSm90._validate_config(cfg)


def test_config_gate_refuses_condition_adaptors():
    from omegaconf import OmegaConf

    from flash_rt.frontends.torch.rdt2_sm90 import Rdt2TorchFrontendRtxSm90

    cfg = _fm_cfg()
    OmegaConf.update(cfg, "model.img_adaptor", "mlp2x_silu")
    with pytest.raises(ValueError):
        Rdt2TorchFrontendRtxSm90._validate_config(cfg)