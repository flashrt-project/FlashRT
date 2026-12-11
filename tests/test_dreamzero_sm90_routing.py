"""DreamZero SM90 first-light: spec, routing, AR cache math, launch order.

No GPU, checkpoint or kernel build is needed. What this file protects:

  * the weight spec covers every DiT tensor of the DreamZero-AgiBot
    checkpoint (40 causal Wan blocks + singletons), keeps nn.Linear GEMM
    weights as stored for ``bf16_nt_bias``, permutes the Conv3d patch
    weight into the head's ``(ph, pw, c)`` token order, and folds the
    CategorySpecificLinear ``bmm`` weights into ``F.linear`` layout;
  * the token-layout latent helpers are the exact inverse of upstream
    ``CausalWanModel.unpatchify`` (``b (f h w) (x y z c)``);
  * routing: ``(dreamzero, torch, rtx_sm90)`` resolves to the binding,
    and no other hardware resolves for dreamzero;
  * the KV-cache attention decomposition: ONE unmasked self-attention
    per layer over [cached video K/V, new video K/V, register K/V] plus
    two cross-attentions (text 512, CLIP 257);
  * the autoregressive cache schedule: start frames 1/3/5/7 with cache
    rows 880/2640/4400/6160, reset at local_attn_size 9;
  * the pointer pipeline's launch order (stub fvk/gemm/attn): per layer
    1 self-attn + 2 cross-attn calls, gated residuals on self-attn/FFN
    and plain residuals on cross-attn, head + action decoder at the end;
    the context forward caches 4 GEMMs + 2 RMS norms per layer;
  * the frontend checkpoint gate accepts the AgiBot Apache-2.0 deploy
    contract and refuses the non-commercial DROID checkpoint (and any
    config drift) before any weight is read.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from flash_rt.frontends.torch._dreamzero_sm90_spec import (  # noqa: E402
    NUM_LAYERS,
    build_spec,
)
from flash_rt.models.dreamzero.pipeline_sm90 import (  # noqa: E402
    ACT,
    DIM,
    FT,
    HD,
    NH,
    NL,
    PATCH_FLAT,
    QT,
    REG,
    ST,
    VT,
    dreamzero_context_forward,
    dreamzero_step_forward,
)

DREAMZERO_KEY = ("dreamzero", "torch", "rtx_sm90")
DREAMZERO_TARGET = ("flash_rt.frontends.torch.dreamzero_sm90",
                    "DreamzeroTorchFrontendRtxSm90")


# ── weight spec ──────────────────────────────────────────────────────


def _spec_items():
    spec = build_spec()
    for block in spec.blocks:
        for i in range(block.num_layers):
            for item in block.items:
                yield item, i
    for item in spec.singletons:
        yield item, None


def _expected_dit_keys() -> set[str]:
    """Every DiT tensor key of the DreamZero-AgiBot checkpoint structure."""
    keys: set[str] = set()
    lp = "action_head.model.blocks.{}"
    for i in range(NUM_LAYERS):
        b = lp.format(i)
        for proj in ("q", "k", "v", "o"):
            keys.add(f"{b}.self_attn.{proj}.weight")
            keys.add(f"{b}.self_attn.{proj}.bias")
        for nk in ("q", "k"):
            keys.add(f"{b}.self_attn.norm_{nk}.weight")
        for proj in ("q", "k", "v", "o", "k_img", "v_img"):
            keys.add(f"{b}.cross_attn.{proj}.weight")
            keys.add(f"{b}.cross_attn.{proj}.bias")
        for nk in ("q", "k", "k_img"):
            keys.add(f"{b}.cross_attn.norm_{nk}.weight")
        keys.add(f"{b}.norm3.weight")
        keys.add(f"{b}.norm3.bias")
        keys.add(f"{b}.ffn.0.weight")
        keys.add(f"{b}.ffn.0.bias")
        keys.add(f"{b}.ffn.2.weight")
        keys.add(f"{b}.ffn.2.bias")
        keys.add(f"{b}.modulation")
    d = "action_head.model"
    keys.add(f"{d}.patch_embedding.weight")
    keys.add(f"{d}.patch_embedding.bias")
    for stem in ("text_embedding.0", "text_embedding.2",
                 "time_embedding.0", "time_embedding.2",
                 "time_projection.1", "head.head"):
        keys.add(f"{d}.{stem}.weight")
        keys.add(f"{d}.{stem}.bias")
    keys.add(f"{d}.head.modulation")
    for i in (0, 1, 3, 4):
        keys.add(f"{d}.img_emb.proj.{i}.weight")
        keys.add(f"{d}.img_emb.proj.{i}.bias")
    for stem in ("state_encoder.layer1", "state_encoder.layer2",
                 "action_encoder.W1", "action_encoder.W2", "action_encoder.W3",
                 "action_decoder.layer1", "action_decoder.layer2"):
        keys.add(f"{d}.{stem}.W")
        keys.add(f"{d}.{stem}.b")
    return keys


def test_spec_covers_every_dit_tensor_exactly():
    got = {item.key.format(i=i) if i is not None else item.key
           for item, i in _spec_items()}
    assert got == _expected_dit_keys()
    # 32 tensors/block x 40 layers + 37 singletons.
    assert len(got) == 32 * 40 + 37


def test_spec_transforms_are_documented():
    from flash_rt.executors.torch_weights import T, tT

    from flash_rt.frontends.torch._dreamzero_sm90_spec import (
        _CSLinearB,
        _CSLinearW,
        _PatchifyLayout,
    )

    allowed = (_PatchifyLayout, _CSLinearW, _CSLinearB)
    for item, _ in _spec_items():
        for tr in item.transforms:
            assert not isinstance(tr, (T, tT)), item.key
            assert isinstance(tr, allowed) or type(tr).__name__ == "ToBf16", \
                item.key


def test_cslinear_transform_matches_bmm():
    """CategorySpecificLinear bmm(x, W[0]) + b[0] == F.linear(x, W', b')."""
    from flash_rt.frontends.torch._dreamzero_sm90_spec import (
        _CSLinearB,
        _CSLinearW,
    )

    torch.manual_seed(0)
    w = torch.randn(1, 32, 5120)
    b = torch.randn(1, 5120)
    x = torch.randn(1, 48, 32)
    ref = torch.bmm(x, w) + b.unsqueeze(1)
    wp = _CSLinearW().apply(w, None)
    bp = _CSLinearB().apply(b, None)
    assert wp.shape == (5120, 32)
    assert bp.shape == (5120,)
    got = torch.nn.functional.linear(x, wp, bp)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_patchify_layout_matches_conv3d():
    """The permuted-weight token GEMM IS the upstream Conv3d patchify.

    Exercises the real pipeline path: the noisy (16ch) and conditioning
    (20ch) latents are tokenized separately and concatenated as
    ``[noise | cond]`` (``concat2_bf16``), which is NOT the same feature
    order as tokenizing the pre-concatenated 36-channel latent.
    """
    from flash_rt.frontends.torch._dreamzero_sm90_spec import (
        NOISE_IN,
        COND_IN,
        _PatchifyLayout,
    )
    from flash_rt.frontends.torch.dreamzero_sm90 import _latent_to_tokens

    torch.manual_seed(0)
    w = torch.randn(DIM, NOISE_IN + COND_IN, 1, 2, 2)
    b = torch.randn(DIM)
    x_noise = torch.randn(1, NOISE_IN, 2, 44, 80)
    y_cond = torch.randn(1, COND_IN, 2, 44, 80)
    ref = torch.nn.functional.conv3d(
        torch.cat([x_noise, y_cond], dim=1), w, b, stride=(1, 2, 2))
    ref = ref.reshape(1, DIM, -1).transpose(1, 2)        # (1,1760,5120)
    wp = _PatchifyLayout().apply(w, None)
    # pipeline: tokenize separately, then concat2_bf16([x_tok | y_tok])
    vid_in = torch.cat([_latent_to_tokens(x_noise),
                        _latent_to_tokens(y_cond)], dim=-1)
    got = vid_in @ wp.t() + b
    assert torch.allclose(got, ref, atol=2e-3, rtol=2e-3)


def test_token_layout_roundtrip():
    from flash_rt.frontends.torch.dreamzero_sm90 import (
        _latent_to_tokens,
        _tokens_to_latent,
    )

    x = torch.arange(1 * 16 * 2 * 44 * 80, dtype=torch.float32).reshape(
        1, 16, 2, 44, 80)
    tok = _latent_to_tokens(x)
    assert tok.shape == (1, VT, 64)
    assert torch.equal(_tokens_to_latent(tok, 2), x)
    # head feature order (ph, pw, c): token 0 feature (ph*2+pw)*16+c is
    # latent[0, c, 0, ph, pw].
    for ph in range(2):
        for pw in range(2):
            for c in (0, 7, 15):
                assert tok[0, 0, (ph * 2 + pw) * 16 + c] == x[0, c, 0, ph, pw]


# ── routing ──────────────────────────────────────────────────────────


def test_routing_resolves_dreamzero_sm90():
    from flash_rt.hardware import _PIPELINE_MAP, resolve_pipeline_class

    assert _PIPELINE_MAP[DREAMZERO_KEY] == DREAMZERO_TARGET
    cls = resolve_pipeline_class(*DREAMZERO_KEY)
    assert cls.__name__ == "DreamzeroTorchFrontendRtxSm90"
    assert cls.HARDWARE == "rtx_sm90"


@pytest.mark.parametrize("arch", ["rtx_sm120", "rtx_sm89", "rtx_sm87",
                                  "rtx_sm80", "thor"])
def test_dreamzero_refuses_other_hardware(arch):
    from flash_rt.hardware import resolve_pipeline_class

    with pytest.raises(RuntimeError):
        resolve_pipeline_class("dreamzero", "torch", arch)


# ── attention spec / AR cache schedule ───────────────────────────────


def test_attention_spec_matches_kv_cache_decomposition():
    from flash_rt.hardware.rtx.attn_backend_dreamzero import (
        make_dreamzero_attention_spec,
    )

    spec = make_dreamzero_attention_spec()
    assert set(spec.sites) == {"dz_self", "dz_cross_txt", "dz_cross_img"}
    sa = spec.site("dz_self")
    assert (sa.max_q_seq, sa.max_kv_seq) == (QT, 6160 + QT)
    tc = spec.site("dz_cross_txt")
    assert (tc.max_q_seq, tc.max_kv_seq) == (QT, 512)
    ic = spec.site("dz_cross_img")
    assert (ic.max_q_seq, ic.max_kv_seq) == (QT, 257)
    for s in spec.sites.values():
        assert s.num_layers == NL
        assert s.num_q_heads == s.num_kv_heads == NH
        assert s.head_dim == HD


def test_ar_cache_schedule():
    """The AgiBot AR cycle: 4 chunks then reset (local_attn_size 9)."""
    from flash_rt.frontends.torch.dreamzero_sm90 import _ar_cache_rows

    # denoise start frames 1, 3, 5, 7 -> cached observation frames 1,3,5,7
    assert [_ar_cache_rows(s) for s in (1, 3, 5, 7)] == [880, 2640, 4400, 6160]
    # kv_seq = cache + new video + register, never exceeds the slab
    for s in (1, 3, 5, 7):
        assert _ar_cache_rows(s) + VT + REG <= 6160 + QT
    # prefill cache rows: first call 0 (1 frame), later start-2 (2 frames)
    assert _ar_cache_rows(0) == 0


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
    num_layers = NL
    row_bytes = DIM * 2

    def __init__(self):
        self.runs: list[tuple[str, int, int, int, int]] = []

    def get_slot_ptrs(self, site, li, branch=0):
        base = 1 << 20
        return {"Q": base, "K": base + 8, "V": base + 16, "O": base + 24,
                "O2": base + 32}

    def run(self, site, li, q_seq, *, kv_seq=None, stream=0, branch=0):
        self.runs.append((site, li, q_seq,
                          kv_seq if kv_seq is not None else q_seq, branch))
        return 0


def _stub_dicts():
    fvk, gemm, attn = _Recorder(), _Recorder(), _StubAttn()
    bufs = {k: 1 << 24 for k in (
        "x", "tmp", "ff", "proj", "vid_in", "x_tok", "y_tok", "adec_tmp",
        "ctx_txt", "ctx_img", "rope_re", "rope_im", "head_ss")}
    bufs["vel_v"] = [1 << 24, 1 << 25]
    bufs["vel_a"] = [1 << 24, 1 << 25]
    bufs["mod"] = [(1 << 24) + i for i in range(NL)]
    w: dict = {}
    for proj in ("q", "k", "v", "o"):
        w[f"sa_{proj}_w"] = [1 << 28] * NL
        w[f"sa_{proj}_b"] = [1 << 28] * NL
    for nk in ("q", "k"):
        w[f"sa_n{nk}"] = [1 << 28] * NL
    for proj in ("q", "k", "v", "o", "k_img", "v_img"):
        w[f"ca_{proj}_w"] = [1 << 28] * NL
        w[f"ca_{proj}_b"] = [1 << 28] * NL
    for nk in ("q", "k", "k_img"):
        w[f"ca_n{nk}"] = [1 << 28] * NL
    for name in ("n3_w", "n3_b", "ffn1_w", "ffn1_b", "ffn2_w", "ffn2_b"):
        w[name] = [1 << 28] * NL
    for name in ("patch_w", "patch_b", "head_w", "head_b",
                 "ad1_w", "ad1_b", "ad2_w", "ad2_b"):
        w[name] = 1 << 28
    return fvk, gemm, bufs, w, attn


def test_step_forward_launch_order_denoise():
    fvk, gemm, bufs, w, attn = _stub_dicts()
    dreamzero_step_forward(fvk, gemm, bufs, w, attn,
                           vid_rows=VT, cache_rows=2640, reg_rows=REG,
                           branch=0, stream=0)
    # 3 attention calls per layer: self, cross text, cross image.
    assert len(attn.runs) == 3 * NL
    for li in range(NL):
        assert attn.runs[3 * li] == ("dz_self", li, QT, 2640 + QT, 0)
        assert attn.runs[3 * li + 1] == ("dz_cross_txt", li, QT, 512, 0)
        assert attn.runs[3 * li + 2] == ("dz_cross_img", li, QT, 257, 0)
    names = [n for n, _ in fvk.calls]
    assert names[0] == "concat2_bf16"
    assert gemm.calls[0][0] == "bf16_nt_bias"      # patchify
    # per layer: 6 adaLN (3 ranges x norm1/norm2) + 1 head adaLN
    assert names.count("ada_layer_norm_bf16") == 6 * NL + 1
    assert names.count("gate_mul_residual_out_bf16_g1d") == 6 * NL
    # cross: O_txt += O_img, then x += o_proj(cross)
    assert names.count("residual_add") == 2 * NL
    assert names.count("gelu_inplace") == NL
    assert names.count("rope_apply_bf16_to_bf16") == 2 * NL
    assert names.count("rms_norm") == 3 * NL
    assert names.count("layer_norm") == NL
    assert names.count("relu_inplace_bf16") == 1   # action decoder
    # GEMMs: patchify + 8/layer (qkv, o, cross q, cross o, ffn x2)
    # + head + action decoder x2
    assert len(gemm.calls) == 1 + 8 * NL + 1 + 2


def test_step_forward_launch_order_prefill():
    fvk, gemm, bufs, w, attn = _stub_dicts()
    dreamzero_step_forward(fvk, gemm, bufs, w, attn,
                           vid_rows=FT, cache_rows=0, reg_rows=0,
                           branch=1, stream=0)
    assert len(attn.runs) == 3 * NL
    for li in range(NL):
        assert attn.runs[3 * li] == ("dz_self", li, FT, FT, 1)
    names = [n for n, _ in fvk.calls]
    # no register: 2 adaLN/layer (video only) + head, no action decoder
    assert names.count("ada_layer_norm_bf16") == 2 * NL + 1
    assert names.count("gate_mul_residual_out_bf16_g1d") == 2 * NL
    assert names.count("relu_inplace_bf16") == 0
    assert len(gemm.calls) == 1 + 8 * NL + 1


def test_context_forward_caches_kv_per_layer():
    fvk, gemm, bufs, w, attn = _stub_dicts()
    dreamzero_context_forward(fvk, gemm, bufs, w, attn, branch=0, stream=0)
    assert len(gemm.calls) == 4 * NL
    assert [n for n, _ in fvk.calls] == ["rms_norm"] * (2 * NL)
    assert attn.runs == []


# ── frontend checkpoint gate ─────────────────────────────────────────


def _agibot_config():
    return {
        "action_head_cfg": {"config": {
            "action_dim": 32, "action_horizon": 48,
            "max_state_dim": 64, "num_frames": 33,
            "num_frame_per_block": 2,
            "diffusion_model_cfg": {
                "dim": DIM, "ffn_dim": 13824, "num_layers": NL,
                "num_heads": NH, "in_dim": 36, "out_dim": 16,
                "frame_seqlen": FT, "model_type": "i2v",
                "max_chunk_size": 4, "num_frame_per_block": 2,
                "num_action_per_block": ACT, "num_state_per_block": ST,
            },
        }},
    }


def _agibot_metadata():
    return {"agibot": {
        "embodiment_tag": "agibot",
        "modalities": {"video": {
            "top_head": {"resolution": [640, 480]},
            "hand_left": {"resolution": [640, 480]},
            "hand_right": {"resolution": [640, 480]},
        }},
    }}


def test_gate_accepts_agibot_contract():
    from flash_rt.frontends.torch.dreamzero_sm90 import (
        DreamzeroTorchFrontendRtxSm90,
    )

    DreamzeroTorchFrontendRtxSm90._validate_checkpoint(
        _agibot_config(), _agibot_metadata())


def test_gate_refuses_droid_checkpoint():
    """DROID weights are CC-BY-NC-4.0 — the port must refuse them."""
    from flash_rt.frontends.torch.dreamzero_sm90 import (
        DreamzeroTorchFrontendRtxSm90,
    )

    droid = _agibot_metadata()
    droid["droid"] = {"embodiment_tag": "droid"}
    with pytest.raises(ValueError, match="[Dd][Rr][Oo][Ii][Dd]|licen"):
        DreamzeroTorchFrontendRtxSm90._validate_checkpoint(
            _agibot_config(), droid)
    # mixed co-training checkpoint is also refused
    with pytest.raises(ValueError):
        DreamzeroTorchFrontendRtxSm90._validate_checkpoint(
            _agibot_config(), {**_agibot_metadata(),
                               "oxe": {"embodiment_tag": "oxe"}})


@pytest.mark.parametrize("path, value", [
    (("diffusion_model_cfg", "dim"), 3072),
    (("diffusion_model_cfg", "num_layers"), 30),
    (("diffusion_model_cfg", "frame_seqlen"), 1560),
    (("diffusion_model_cfg", "max_chunk_size"), 8),
    (("diffusion_model_cfg", "model_type"), "t2v"),
    (("diffusion_model_cfg", "num_action_per_block"), 32),
    (("action_horizon",), 32),
])
def test_gate_refuses_config_drift(path, value):
    from flash_rt.frontends.torch.dreamzero_sm90 import (
        DreamzeroTorchFrontendRtxSm90,
    )

    cfg = _agibot_config()
    node = cfg["action_head_cfg"]["config"]
    for p in path[:-1]:
        node = node[p]
    node[path[-1]] = value
    with pytest.raises(ValueError):
        DreamzeroTorchFrontendRtxSm90._validate_checkpoint(
            cfg, _agibot_metadata())