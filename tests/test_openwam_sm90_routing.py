"""OpenWAM-alpha SM90 first-light: spec, routing, mask math, launch order.

No GPU, checkpoint or kernel build is needed. What this file protects:

  * the weight spec covers every DiT tensor of the OpenWAM-alpha
    checkpoint (video blocks + action blocks + singletons), keeps GEMM
    weights as stored for ``bf16_nt_bias`` (no transposes), and permutes
    the Conv3d patch weight into the head's ``(ph, pw, c)`` token order;
  * the token-layout latent helpers are the exact inverse of upstream
    ``dit.unpatchify`` (``b (f h w) (x y z c)``);
  * routing: ``(openwam, torch, rtx_sm90)`` resolves to the binding, and
    no other hardware resolves for openwam;
  * the deploy mask decomposition: 4 attention sites with the LIBERO
    shapes (120x120 first-frame, 992x1112 joint, 1080/32 x ctx cross);
  * the pointer pipeline's launch order (stub fvk/gemm/attn): per layer
    2 unmasked self-attn calls + 2 cross-attn calls, gated residuals on
    self-attn/FFN and plain residuals on cross-attn, Euler + clamp at
    the end; the context forward caches 4 GEMMs + 2 RMS norms per layer;
  * the frontend config gate accepts the LIBERO deploy contract and
    refuses drift before any weight is read.
"""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from flash_rt.frontends.torch._openwam_sm90_spec import (  # noqa: E402
    NUM_LAYERS,
    build_spec,
)
from flash_rt.models.openwam.pipeline_sm90 import (  # noqa: E402
    ACT_RAW,
    ACT_UNIFIED,
    AD,
    AT,
    FF,
    VD,
    VT,
    openwam_context_forward,
    openwam_step_forward,
)

OPENWAM_KEY = ("openwam", "torch", "rtx_sm90")
OPENWAM_TARGET = ("flash_rt.frontends.torch.openwam_sm90",
                  "OpenwamTorchFrontendRtxSm90")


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
    """Every DiT tensor key of the OpenWAM-alpha checkpoint structure."""
    keys: set[str] = set()
    v = "video_backbone.dit.blocks.{}"
    a = "action_backbone.blocks.{}"
    for i in range(NUM_LAYERS):
        for lp in (v.format(i), a.format(i)):
            for group in ("self_attn", "cross_attn"):
                for proj in ("q", "k", "v", "o"):
                    keys.add(f"{lp}.{group}.{proj}.weight")
                    keys.add(f"{lp}.{group}.{proj}.bias")
                for nk in ("q", "k"):
                    keys.add(f"{lp}.{group}.norm_{nk}.weight")
            keys.add(f"{lp}.ffn.0.weight")
            keys.add(f"{lp}.ffn.0.bias")
            keys.add(f"{lp}.ffn.2.weight")
            keys.add(f"{lp}.ffn.2.bias")
            keys.add(f"{lp}.modulation")
        keys.add(f"{v.format(i)}.norm3.weight")
        keys.add(f"{v.format(i)}.norm3.bias")
        keys.add(f"{a.format(i)}.context_attn_norm.weight")
        keys.add(f"{a.format(i)}.context_attn_norm.bias")
    d = "video_backbone.dit"
    keys.add(f"{d}.patch_embedding.weight")
    keys.add(f"{d}.patch_embedding.bias")
    for stem in ("time_embedding.0", "time_embedding.2", "time_projection.1",
                 "text_embedding.0", "text_embedding.2", "head.head"):
        keys.add(f"{d}.{stem}.weight")
        keys.add(f"{d}.{stem}.bias")
    keys.add(f"{d}.head.modulation")
    ab = "action_backbone"
    for stem in ("action_encoder", "action_decoder", "text_embedding.0",
                 "text_embedding.2", "time_embedding.mlp.0",
                 "time_embedding.mlp.2", "time_projection.proj.1"):
        keys.add(f"{ab}.{stem}.weight")
        keys.add(f"{ab}.{stem}.bias")
    keys.add("proprio_encoder.weight")
    keys.add("proprio_encoder.bias")
    return keys


def test_spec_covers_every_dit_tensor_exactly():
    got = {item.key.format(i=i) if i is not None else item.key
           for item, i in _spec_items()}
    assert got == _expected_dit_keys()
    # 27 tensors/block x 30 layers x 2 streams + 31 singletons.
    assert len(got) == 27 * 30 * 2 + 31


def test_spec_keeps_gemm_weights_as_stored():
    from flash_rt.executors.torch_weights import T, tT

    for item, _ in _spec_items():
        for tr in item.transforms:
            assert not isinstance(tr, (T, tT)), item.key


def test_patchify_layout_matches_conv3d():
    """The permuted-weight token GEMM IS the upstream Conv3d patchify."""
    from flash_rt.frontends.torch._openwam_sm90_spec import _PatchifyLayout
    from flash_rt.frontends.torch.openwam_sm90 import _latent_to_tokens

    torch.manual_seed(0)
    w = torch.randn(VD, 48, 1, 2, 2)
    b = torch.randn(VD)
    x = torch.randn(1, 48, 2, 24, 20)
    ref = torch.nn.functional.conv3d(x, w, b, stride=(1, 2, 2))
    ref = ref.reshape(1, VD, -1).transpose(1, 2)        # (1,240,3072)
    wp = _PatchifyLayout().apply(w, None)
    got = _latent_to_tokens(x) @ wp.t() + b
    assert torch.allclose(got, ref, atol=2e-3, rtol=2e-3)


def test_token_layout_roundtrip():
    from flash_rt.frontends.torch.openwam_sm90 import (
        _latent_to_tokens,
        _tokens_to_latent,
    )

    x = torch.arange(1 * 48 * 9 * 24 * 20, dtype=torch.float32).reshape(
        1, 48, 9, 24, 20)
    tok = _latent_to_tokens(x)
    assert tok.shape == (1, VT, 192)
    assert torch.equal(_tokens_to_latent(tok, 9), x)
    # head feature order (ph, pw, c): token 0 feature (ph*2+pw)*48+c is
    # latent[0, c, 0, ph, pw].
    for ph in range(2):
        for pw in range(2):
            for c in (0, 17, 47):
                assert tok[0, 0, (ph * 2 + pw) * 48 + c] == x[0, c, 0, ph, pw]


# ── routing ──────────────────────────────────────────────────────────


def test_routing_resolves_openwam_sm90():
    from flash_rt.hardware import _PIPELINE_MAP, resolve_pipeline_class

    assert _PIPELINE_MAP[OPENWAM_KEY] == OPENWAM_TARGET
    cls = resolve_pipeline_class(*OPENWAM_KEY)
    assert cls.__name__ == "OpenwamTorchFrontendRtxSm90"
    assert cls.HARDWARE == "rtx_sm90"


@pytest.mark.parametrize("arch", ["rtx_sm120", "rtx_sm89", "rtx_sm87",
                                  "rtx_sm80", "thor"])
def test_openwam_refuses_other_hardware(arch):
    from flash_rt.hardware import resolve_pipeline_class

    with pytest.raises(RuntimeError):
        resolve_pipeline_class("openwam", "torch", arch)


# ── mask decomposition / attention spec ──────────────────────────────


def test_attention_spec_matches_mask_decomposition():
    from flash_rt.hardware.rtx.attn_backend_openwam import (
        make_openwam_attention_spec,
    )

    spec = make_openwam_attention_spec()
    assert set(spec.sites) == {"owam_ff", "owam_joint", "wan_cross", "act_cross"}
    ff = spec.site("owam_ff")
    assert (ff.max_q_seq, ff.max_kv_seq) == (FF, FF)
    joint = spec.site("owam_joint")
    assert (joint.max_q_seq, joint.max_kv_seq) == (VT - FF + AT, VT + AT)
    vc = spec.site("wan_cross")
    assert (vc.max_q_seq, vc.max_kv_seq) == (VT, 513)
    ac = spec.site("act_cross")
    assert (ac.max_q_seq, ac.max_kv_seq) == (AT, 513)
    for s in spec.sites.values():
        assert s.num_layers == NUM_LAYERS
        assert s.num_q_heads == s.num_kv_heads == 24
        assert s.head_dim == 128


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
    row_bytes = VD * 2

    def __init__(self):
        self.runs: list[tuple[str, int, int, int]] = []

    def get_slot_ptrs(self, site, li):
        base = 1 << 20
        return {"Q": base, "K": base + 8, "V": base + 16, "O": base + 24}

    def run(self, site, li, q_seq, *, kv_seq=None, stream=0, state_nk=None):
        self.runs.append((site, li, q_seq, kv_seq if kv_seq is not None else q_seq))
        return 0


def _stub_dicts():
    fvk, gemm, attn = _Recorder(), _Recorder(), _StubAttn()
    bufs = {k: 1 << 24 for k in (
        "vid_lat", "cond_tok", "vel_v", "vid_x", "vid_tmp", "vid_proj",
        "vid_ff", "act_a", "act_i", "act_in", "act_noise_i", "zeros_i",
        "act_x", "act_tmp", "act_proj", "act_ff", "vel_a", "vctx", "actx",
        "rope_re", "rope_im", "arope_re", "arope_im", "head_ss")}
    bufs["mod_v"] = [(1 << 24) + i for i in range(NUM_LAYERS)]
    bufs["mod_a"] = [(1 << 24) + i for i in range(NUM_LAYERS)]
    w: dict = {}
    for side in ("v", "a"):
        for group in ("sa", "ca"):
            for proj in ("q", "k", "v", "o"):
                w[f"{side}_{group}_{proj}_w"] = [1 << 28] * NUM_LAYERS
                w[f"{side}_{group}_{proj}_b"] = [1 << 28] * NUM_LAYERS
            for nk in ("q", "k"):
                w[f"{side}_{group}_n{nk}"] = [1 << 28] * NUM_LAYERS
        for name in ("n3_w", "n3_b", "ffn1_w", "ffn1_b", "ffn2_w", "ffn2_b"):
            w[f"{side}_{name}"] = [1 << 28] * NUM_LAYERS
    for name in ("patch_w", "patch_b", "head_w", "head_b", "act_enc_w",
                 "act_enc_b", "act_dec_w", "act_dec_b"):
        w[name] = 1 << 28
    return fvk, gemm, bufs, w, attn


def test_step_forward_launch_order():
    fvk, gemm, bufs, w, attn = _stub_dicts()
    openwam_step_forward(fvk, gemm, bufs, w, attn,
                         dt=-0.1, sigma_next=0.9, ctx_len=20, stream=0)
    # 4 attention calls per layer: ff, joint, video cross, action cross.
    assert len(attn.runs) == 4 * NUM_LAYERS
    for li in range(NUM_LAYERS):
        assert attn.runs[4 * li] == ("owam_ff", li, FF, FF)
        assert attn.runs[4 * li + 1] == ("owam_joint", li, VT - FF + AT, VT + AT)
        assert attn.runs[4 * li + 2] == ("wan_cross", li, VT, 20)
        assert attn.runs[4 * li + 3] == ("act_cross", li, AT, 20)
    names = [n for n, _ in fvk.calls]
    # entry: action concat + (encoder/patchify GEMMs on the gemm recorder)
    assert names[0] == "concat2_bf16"
    assert gemm.calls[0][0] == "bf16_nt_bias"
    assert gemm.calls[1][0] == "bf16_nt_bias"
    # per layer: 6 adaLN (2 video x2 ranges + action x2), 4 gate residuals
    # (2 video x2 ranges... video gate = 2 calls, action gate = 1, x2 sites)
    assert names.count("ada_layer_norm_bf16") == 6 * NUM_LAYERS + 2  # + head
    assert names.count("gate_mul_residual_out_bf16_g1d") == 6 * NUM_LAYERS
    assert names.count("residual_add") == 2 * NUM_LAYERS  # cross: plain
    assert names.count("gelu_inplace") == 2 * NUM_LAYERS
    assert names.count("rope_apply_bf16_to_bf16") == 4 * NUM_LAYERS
    # tail: video Euler + first-frame clamp + action Euler + inactive noise
    assert names[-4:] == ["euler_step_bf16_out", "gpu_copy",
                          "euler_step_bf16_out", "euler_step_bf16_out"]
    # GEMM count: 2 entry + per layer (3+3 sa qkv + 2 o + 2 cross q + 2 cross o
    # + 2 ffn) x2 streams + head + action decoder
    per_layer = (3 + 1 + 1 + 1 + 2) * 2
    assert len(gemm.calls) == 2 + per_layer * NUM_LAYERS + 2


def test_context_forward_caches_kv_per_layer():
    fvk, gemm, bufs, w, attn = _stub_dicts()
    openwam_context_forward(fvk, gemm, bufs, w, attn, ctx_len=20, stream=0)
    assert len(gemm.calls) == 4 * NUM_LAYERS
    assert [n for n, _ in fvk.calls] == ["rms_norm"] * (2 * NUM_LAYERS)
    assert attn.runs == []


# ── frontend config gate ─────────────────────────────────────────────


def _libero_cfg():
    from omegaconf import OmegaConf

    return OmegaConf.create({
        "model": {
            "video_backbone": {
                "name": "wan22_ti2v_5b",
                "components": [{"attr": "dit", "extra_kwargs": {
                    "dim": VD, "ffn_dim": 14336, "num_layers": 30,
                    "num_heads": 24, "in_dim": 48, "out_dim": 48,
                    "freq_dim": 256, "text_dim": 4096, "eps": 1e-6,
                    "patch_size": [1, 2, 2],
                    "fuse_vae_embedding_in_latents": True,
                    "seperated_timestep": True, "has_image_input": False,
                }}],
            },
            "architecture": {
                "framework": "dual_system", "variant": "joint_self_attn",
                "attention_mask_mode": "mutual",
                "video_attention_mask_mode": "first_frame_causal",
                "action_dim": ACT_UNIFIED, "state_dim": ACT_UNIFIED,
                "use_proprioception": True,
            },
            "action_backbone": {"dim": AD, "ffn_dim": 4096},
        },
        "dataloader": {
            "action_mode": "eef", "unify_action": True,
            "unify_action_map": ["0-9"], "normalize_mode": "min-max",
            "multiview": True, "num_frames": 33, "height": 384, "width": 320,
        },
    })


def _stub_arch():
    return types.SimpleNamespace(
        video_backbone=types.SimpleNamespace(shift_video=5.0),
        action_backbone=types.SimpleNamespace(shift_action=5.0))


def test_config_gate_accepts_libero_contract():
    from flash_rt.frontends.torch.openwam_sm90 import OpenwamTorchFrontendRtxSm90

    OpenwamTorchFrontendRtxSm90._validate_config(_libero_cfg(), _stub_arch())


@pytest.mark.parametrize("path, value", [
    ("model.architecture.attention_mask_mode", "full"),
    ("model.architecture.video_attention_mask_mode", "causal"),
    ("dataloader.unify_action_map", ["0-6"]),
    ("dataloader.num_frames", 49),
    ("model.architecture.action_dim", 32),
])
def test_config_gate_refuses_drift(path, value):
    from omegaconf import OmegaConf

    from flash_rt.frontends.torch.openwam_sm90 import OpenwamTorchFrontendRtxSm90

    cfg = _libero_cfg()
    OmegaConf.update(cfg, path, value)
    with pytest.raises(ValueError):
        OpenwamTorchFrontendRtxSm90._validate_config(cfg, _stub_arch())


def test_prompt_cache_reencodes_evicted_prompt(monkeypatch):
    import sys
    import weakref

    from flash_rt.frontends.torch.openwam_sm90 import OpenwamTorchFrontendRtxSm90

    calls = []

    def encode(prompt, **kwargs):
        calls.append(prompt)
        return [torch.full((1, 4), len(prompt), dtype=torch.bfloat16)], [1]

    wan = types.ModuleType("openwam.model.video_backbone.wan")
    wan.encode = types.SimpleNamespace(encode_text_for_inference=encode)
    monkeypatch.setitem(sys.modules, wan.__name__, wan)
    stream = types.SimpleNamespace(wait_event=lambda event: None, record_event=object)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    frontend = OpenwamTorchFrontendRtxSm90.__new__(OpenwamTorchFrontendRtxSm90)
    frontend.device = torch.device("cpu")
    frontend.prompt = frontend._text_ctx = None
    frontend._init_ready = object()
    frontend._arch = types.SimpleNamespace(
        video_backbone=types.SimpleNamespace(_tokenizer=None, text_encoder=None))

    refs = []
    for prompt in ("first", "second", "third", "fourth", "fifth", "sixth"):
        frontend.set_prompt(prompt)
        refs.append(weakref.ref(frontend._text_ctx))
        assert sum(ref() is not None for ref in refs) == 1
    frontend.set_prompt("sixth")
    frontend.set_prompt("first")
    assert calls == ["first", "second", "third", "fourth", "fifth", "sixth", "first"]
    assert all(ref() is None for ref in refs)
    torch.testing.assert_close(frontend._text_ctx, torch.full((1, 4), 5, dtype=torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA stream")
def test_encode_context_projects_staged_values_on_current_stream(monkeypatch):
    from flash_rt.frontends.torch import openwam_sm90 as binding

    frontend = binding.OpenwamTorchFrontendRtxSm90.__new__(
        binding.OpenwamTorchFrontendRtxSm90)
    frontend.device = torch.device("cuda")
    frontend._seq_len = 1
    frontend.max_ctx = 2
    frontend._arch = types.SimpleNamespace(normalize_deploy_proprio=lambda state: state)
    opts = {"device": frontend.device, "dtype": torch.bfloat16}
    frontend._text_ctx = torch.zeros((1, 4), **opts)
    frontend._proprio_w = torch.zeros((4, ACT_UNIFIED), **opts)
    frontend._proprio_w[:, 0] = 1
    frontend._proprio_b = torch.zeros(4, **opts)
    for name in ("vctx1", "vctx2", "actx1", "actx2"):
        setattr(frontend, f"_{name}_w", torch.eye(4, **opts))
        setattr(frontend, f"_{name}_b", torch.zeros(4, **opts))
    frontend._vctx = torch.empty((2, 4), **opts)
    frontend._actx = torch.empty((2, 4), **opts)
    frontend._fvk = frontend._gemm = frontend._bufs = frontend._w = frontend.attn = None
    projected = torch.empty_like(frontend._vctx)

    def project(*args, ctx_len, stream):
        assert stream == torch.cuda.current_stream(frontend.device).cuda_stream
        assert ctx_len == 2
        projected.copy_(frontend._vctx)

    monkeypatch.setattr(binding, "openwam_context_forward", project)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for value in (1, 2, 1):
            state = torch.full((ACT_UNIFIED,), value, **opts)
            frontend._encode_context(state)
            expected = torch.nn.functional.gelu(state[:4], approximate="tanh")
            torch.testing.assert_close(projected[1], expected, rtol=0, atol=0)
