"""FlashRT — OpenWAM-alpha torch frontend bound to Hopper (SM90, H100).

One formal ``(model, hardware)`` integration: OpenWAM-alpha
(Wan2.2-TI2V-5B video DiT + ActionDiT, MoT joint self-attention) on
H100 / SM90, BF16. The 10-step x 30-layer joint denoise loop runs as a
native pointer pipeline (``flash_rt.models.openwam.pipeline_sm90``)
captured into 10 CUDA graphs (one per denoise step; the sigma schedule
is deterministic, so every per-step constant is baked at capture time).

Scope split (see ``docs/openwam_sm90.md``):

* upstream OpenWAM modules (Apache-2.0, imported via
  ``FLASH_RT_OPENWAM_ROOT`` / ``OPENWAM_ROOT``) own the one-shot work per
  call: umT5-xxl text encode, VAE encode of the composite first frame,
  proprio normalize/encode, LIBERO L-shape compositing and action
  unnormalize;
* FlashRT owns the hot loop: joint self-attention (2 unmasked FA2 calls
  per layer, exact decomposition of the ``mutual`` +
  ``first_frame_causal`` deploy mask), both cross-attentions into the
  cached compact (text + proprio) context, adaLN FFNs, Euler updates,
  first-frame clamp and the analytic inactive-action noise path.

Weight loading is single-copy: the upstream architecture is loaded once
(``load_from_checkpoint_dir``), then the FlashRT spec extracts the DiT
tensors from ``arch.state_dict()`` via ``DictSource`` (``ToBf16`` is a
no-op on the BF16 checkpoint, so both sides share storage).
``keep_reference=False`` (default) drops the upstream DiT block
ModuleLists after extraction — the tensors stay alive through the
frontend's spec lists — while umT5 / VAE / tokenizer / normalizer remain
owned by the upstream modules.

Usage::

    fe = OpenwamTorchFrontendRtxSm90(checkpoint_dir)
    fe.set_prompt("pick up the black bowl and place it on the plate")
    out = fe.infer({"images": {"head_camera": head_pil,
                               "left_wrist_camera": wrist_pil},
                    "state": state_10})
    actions = out["actions"]          # (32, 10) unnormalized LIBERO eef

Numerics deltas vs the upstream BF16 reference (quantified in
``docs/openwam_sm90.md``): RoPE fp32 kernel vs float64
complex multiply, fused adaLN/Euler single-rounding vs upstream bf16
intermediate roundings, cuBLASLt patchify GEMM vs cuDNN Conv3d, FA2 vs
SDPA accumulation order.
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from flash_rt.executors.torch_weights import DictSource
from flash_rt.executors.weight_loader import WeightLoader
from flash_rt.frontends.torch._openwam_sm90_spec import build_spec
from flash_rt.hardware.rtx.attn_backend_openwam import (
    OpenwamAttnBackend,
    make_openwam_attention_spec,
)
from flash_rt.models.openwam.pipeline_sm90 import (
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

logger = logging.getLogger(__name__)

HARDWARE = "rtx_sm90"
TARGET_NAME = "SM90 (H100)"

_BF16 = torch.bfloat16
_FP32 = torch.float32

# LIBERO deploy shapes (checkpoint config.yaml, verified):
# 384x320 composite, 33 frames -> VAE (4,16,16) -> latent (1,48,9,24,20)
# -> patch (1,2,2) -> grid 9x12x10 = 1080 tokens; 32 action tokens.
_HEIGHT = 384
_WIDTH = 320
_NUM_FRAMES = 33
_LAT_F, _LAT_H, _LAT_W = 9, 24, 20
_GRID_F, _GRID_H, _GRID_W = 9, 12, 10
_ZDIM = 48
_TEXT_LEN = 512
_CTX_DIM = 4096


def _ensure_openwam_importable() -> None:
    """Make ``openwam`` importable (installed package or env-named root)."""
    try:
        import openwam  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        if exc.name != "openwam":
            raise
    for key in ("FLASH_RT_OPENWAM_ROOT", "OPENWAM_ROOT"):
        value = os.environ.get(key)
        if not value:
            continue
        root = pathlib.Path(value).expanduser()
        if (root / "openwam").is_dir():
            root_s = str(root)
            if root_s not in sys.path:
                sys.path.insert(0, root_s)
            try:
                import openwam  # noqa: F401
                return
            except ModuleNotFoundError as exc:
                if exc.name != "openwam":
                    raise
    raise ModuleNotFoundError(
        "Cannot import the OpenWAM source package. Install it, add it to "
        "PYTHONPATH, or set FLASH_RT_OPENWAM_ROOT to a checkout containing "
        "the 'openwam' package (Apache-2.0).")


def _latent_to_tokens(x: torch.Tensor) -> torch.Tensor:
    """(1,48,F,24,20) latent -> (F*120,192) tokens, head feature order.

    ``b c (f x) (h y) (w z) -> b (f h w) (x y z c)`` with patch (1,2,2) —
    the exact inverse of upstream ``dit.unpatchify``.
    """
    b, c, f, h, w = x.shape
    return (x.reshape(b, c, f, _GRID_H, 2, _GRID_W, 2)
            .permute(0, 2, 3, 5, 4, 6, 1)
            .reshape(b, f * _GRID_H * _GRID_W, 2 * 2 * c))


def _tokens_to_latent(x: torch.Tensor, f: int) -> torch.Tensor:
    """(1,F*120,192) tokens -> (1,48,F,24,20) latent (upstream unpatchify)."""
    b, s, _ = x.shape
    return (x.reshape(b, f, _GRID_H, _GRID_W, 1, 2, 2, _ZDIM)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .reshape(b, _ZDIM, f, _LAT_H, _LAT_W))


class OpenwamTorchFrontendRtxSm90:
    """OpenWAM-alpha on Hopper (SM90): BF16 joint DiT, 10 captured graphs.

    Args:
        checkpoint_dir: self-contained OpenWAM checkpoint directory
            (``config.yaml`` + ``checkpoint_step_*.safetensors`` +
            ``normalization_stats.npy`` + ``tokenizer/``).
        denoise_steps: sync denoise steps (deploy default 10).
        shift: sigma alpha-shift for both streams (deploy default 5.0).
        seed: noise seed (deploy default 42); per-call override in infer.
        keep_reference: keep the upstream DiT modules alive (debug /
            reference comparisons). Default False frees ~12 GB of module
            refs; the spec-loaded tensors are unaffected.
        use_cuda_graph: capture the 10 per-step graphs (default True).
            False runs the identical pointer pipeline eagerly.
        max_ctx: cross-attention context slab rows (512 text + 1 proprio).
    """

    HARDWARE = HARDWARE
    TARGET_NAME = TARGET_NAME

    def __init__(
        self,
        checkpoint_dir: str,
        *,
        denoise_steps: int = 10,
        shift: float = 5.0,
        seed: int = 42,
        keep_reference: bool = False,
        use_cuda_graph: bool = True,
        max_ctx: int = _TEXT_LEN + 1,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("OpenwamTorchFrontendRtxSm90 requires CUDA")
        cc = torch.cuda.get_device_capability()
        if cc != (9, 0):
            raise RuntimeError(
                f"OpenwamTorchFrontendRtxSm90 is validated on SM90 (H100) "
                f"only; this device reports compute capability {cc}.")
        self.checkpoint_dir = pathlib.Path(checkpoint_dir).expanduser()
        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(f"checkpoint dir not found: {self.checkpoint_dir}")
        self.denoise_steps = int(denoise_steps)
        self.shift = float(shift)
        self.seed = int(seed)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.max_ctx = int(max_ctx)
        if not 1 <= self.max_ctx <= _TEXT_LEN + 1:
            raise ValueError(f"max_ctx must be in [1, {_TEXT_LEN + 1}]")
        self.device = torch.device("cuda")
        self.prompt: Optional[str] = None
        self._text_ctx: Optional[torch.Tensor] = None
        self._seq_len: int = 0
        self._prompt_ready: Optional[torch.cuda.Event] = None
        self._graphs: list = []
        self._graph_ctx_len: Optional[int] = None
        self._timing: dict[str, float] = {}

        t0 = time.perf_counter()
        _ensure_openwam_importable()
        from openwam.deploy.model_loader import load_from_checkpoint_dir
        from openwam.deploy.obs_preprocess import ObsPreprocessor

        cfg, arch = load_from_checkpoint_dir(str(self.checkpoint_dir), device="cuda")
        self._cfg = cfg
        self._arch = arch
        self._validate_config(cfg, arch)
        self._obs = ObsPreprocessor.from_cfg(cfg)
        self._normalizer = arch.normalizer
        if self._normalizer is None:
            raise RuntimeError("checkpoint normalizer missing (normalization_stats.npy)")

        # ── FlashRT weight extraction (shares storage with the modules) ──
        WeightLoader(DictSource(arch.state_dict()), target=self,
                     spec=build_spec()).run()
        # The decoder GEMM emits only the 10 active unified dims; rows
        # 0:10 of the (80,1024) weight are a contiguous view.
        self._act_dec_w_active = self._act_dec_w[:ACT_RAW]

        self._build_rope_tables(arch)
        self._allocate_buffers()

        import flash_rt.flash_rt_kernels as fvk
        self._fvk = fvk
        self._gemm = fvk.GemmRunner()
        spec = make_openwam_attention_spec(max_ctx=self.max_ctx)
        self.attn = OpenwamAttnBackend(spec)

        self._build_step_constants()
        self._w = self._weight_ptrs()
        self._bufs = self._buf_ptrs()

        if not keep_reference:
            # Free the upstream DiT block modules (~12 GB of refs); the
            # extracted tensors stay alive through self._v_* / self._a_*.
            vb = arch.video_backbone
            del vb.dit.blocks
            del arch.action_backbone.blocks
            torch.cuda.empty_cache()
        self._init_ready = torch.cuda.current_stream(self.device).record_event()
        self._load_seconds = time.perf_counter() - t0
        logger.info("OpenwamTorchFrontendRtxSm90 ready in %.1fs "
                    "(steps=%d shift=%.1f seed=%d graphs=%s)",
                    self._load_seconds, self.denoise_steps, self.shift,
                    self.seed, self.use_cuda_graph)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_config(cfg, arch) -> None:
        """Hard-assert the LIBERO deploy contract this pipeline encodes."""
        from omegaconf import OmegaConf

        def sel(path, default=None):
            return OmegaConf.select(cfg, path, default=default)

        checks = {
            "model.video_backbone.name": "wan22_ti2v_5b",
            "model.architecture.framework": "dual_system",
            "model.architecture.variant": "joint_self_attn",
            "model.architecture.attention_mask_mode": "mutual",
            "model.architecture.video_attention_mask_mode": "first_frame_causal",
            "model.architecture.action_dim": ACT_UNIFIED,
            "model.architecture.state_dim": ACT_UNIFIED,
            "model.architecture.use_proprioception": True,
            "model.action_backbone.dim": AD,
            "model.action_backbone.ffn_dim": 4096,
            "dataloader.action_mode": "eef",
            "dataloader.unify_action": True,
            "dataloader.normalize_mode": "min-max",
            "dataloader.multiview": True,
            "dataloader.num_frames": _NUM_FRAMES,
            "dataloader.height": _HEIGHT,
            "dataloader.width": _WIDTH,
        }
        for path, want in checks.items():
            got = sel(path)
            if got != want:
                raise ValueError(
                    f"OpenWAM SM90 pipeline encodes {path}={want!r}; "
                    f"checkpoint has {got!r}.")
        dit_kw = sel("model.video_backbone.components.0.extra_kwargs")
        if dit_kw is None:
            raise ValueError("checkpoint config lacks the DiT component kwargs")
        for key, want in (("dim", VD), ("ffn_dim", 14336), ("num_layers", 30),
                          ("num_heads", 24), ("in_dim", _ZDIM),
                          ("out_dim", _ZDIM), ("freq_dim", 256),
                          ("text_dim", _CTX_DIM), ("eps", 1e-6),
                          ("fuse_vae_embedding_in_latents", True),
                          ("seperated_timestep", True),
                          ("has_image_input", False)):
            got = dit_kw.get(key)
            if got != want:
                raise ValueError(f"DiT {key}={got!r}, pipeline requires {want!r}")
        if list(dit_kw.get("patch_size", [])) != [1, 2, 2]:
            raise ValueError("pipeline requires patch_size [1,2,2]")
        unify = sel("dataloader.unify_action_map")
        if list(unify or []) != ["0-9"]:
            raise ValueError(
                f"pipeline encodes unify_action_map ['0-9'] (LIBERO eef); "
                f"checkpoint has {unify!r}")
        vb = arch.video_backbone
        if float(getattr(vb, "shift_video", 5.0)) != 5.0:
            raise ValueError("pipeline schedule is baked for shift_video 5.0")
        if float(getattr(arch.action_backbone, "shift_action", 5.0)) != 5.0:
            raise ValueError("pipeline schedule is baked for shift_action 5.0")

    def _build_rope_tables(self, arch) -> None:
        """fp32 re/im tables from the upstream complex freqs (exact freqs).

        Video 3D: cat([f[:9], h[:12], w[:10]]) per token -> (1080,64);
        action 1D: freqs[:32] -> (32,64). The kernel multiplies in fp32
        (upstream: float64 complex — a quantified numerics delta).
        """
        f_f, h_f, w_f = arch.video_backbone.dit.freqs
        freqs = torch.cat(
            [f_f[:_GRID_F].view(_GRID_F, 1, 1, -1).expand(_GRID_F, _GRID_H, _GRID_W, -1),
             h_f[:_GRID_H].view(1, _GRID_H, 1, -1).expand(_GRID_F, _GRID_H, _GRID_W, -1),
             w_f[:_GRID_W].view(1, 1, _GRID_W, -1).expand(_GRID_F, _GRID_H, _GRID_W, -1)],
            dim=-1).reshape(VT, -1)
        self._rope_re = freqs.real.to(_FP32).contiguous().cuda()
        self._rope_im = freqs.imag.to(_FP32).contiguous().cuda()
        af = arch.action_backbone.freqs[:AT]
        self._arope_re = af.real.to(_FP32).contiguous().cuda()
        self._arope_im = af.imag.to(_FP32).contiguous().cuda()

    def _allocate_buffers(self) -> None:
        def bf16(*shape):
            return torch.zeros(*shape, dtype=_BF16, device=self.device)

        self._vid_lat = bf16(VT, 192)
        self._cond_tok = bf16(FF, 192)
        self._vel_v = bf16(VT, 192)
        self._vid_x = bf16(VT, VD)
        self._vid_tmp = bf16(VT, VD)
        self._vid_proj = bf16(VT, VD)
        self._vid_ff = bf16(VT, 14336)
        self._act_a = bf16(AT, ACT_RAW)
        self._act_i = bf16(AT, ACT_UNIFIED - ACT_RAW)
        self._act_in = bf16(AT, ACT_UNIFIED)
        self._act_noise_i = bf16(AT, ACT_UNIFIED - ACT_RAW)
        self._zeros_i = bf16(AT, ACT_UNIFIED - ACT_RAW)
        self._act_x = bf16(AT, AD)
        self._act_tmp = bf16(AT, AD)
        self._act_proj = bf16(AT, AD)
        self._act_ff = bf16(AT, 4096)
        self._vel_a = bf16(AT, ACT_RAW)
        self._vctx = bf16(self.max_ctx, VD)
        self._actx = bf16(self.max_ctx, AD)

    def _build_step_constants(self) -> None:
        """Per-step modulation / head / Euler constants (torch BF16, eager).

        Mirrors the upstream op order exactly: bf16 timestep ->
        sinusoidal_embedding_1d (float64 outer, cos first) -> bf16 MLPs ->
        modulation adds. The video MLP runs on all 1080 token rows (same
        GEMM shape as upstream), then rows 0 / 120 are extracted — only 2
        distinct token timesteps exist per step (TI2V per-token
        conditioning: frame 0 = 0, others = t).
        """
        from openwam.model.video_backbone.wan.models.dit import (
            sinusoidal_embedding_1d,
        )

        steps, shift = self.denoise_steps, self.shift
        s = torch.linspace(1.0, 0.0, steps + 1)[:-1]
        sigmas = (shift * s / (1 + (shift - 1) * s)).tolist() + [0.0]
        ts = [v * 1000.0 for v in sigmas]
        self._sigmas = sigmas
        self._step_consts: list[dict] = []
        dev = self.device
        for k in range(steps):
            t_bf = torch.tensor([ts[k]], dtype=_BF16, device=dev)
            # video: (1080,) token timesteps, frame 0 = 0
            tok_t = torch.ones(1, _GRID_F, _GRID_H * _GRID_W,
                               dtype=_BF16, device=dev) * t_bf.view(1, 1, 1)
            tok_t[:, 0, :] = 0
            emb = sinusoidal_embedding_1d(256, tok_t.reshape(-1))
            e = F.linear(F.silu(F.linear(emb, self._vt_e1_w, self._vt_e1_b)),
                         self._vt_e2_w, self._vt_e2_b)          # (1080,3072)
            t_mod = F.linear(F.silu(e), self._vt_proj_w,
                             self._vt_proj_b).view(VT, 6, VD)
            rows = torch.tensor([0, FF], device=dev)
            e2 = e.index_select(0, rows)                       # (2,3072)
            tm2 = t_mod.index_select(0, rows)                  # (2,6,3072)
            mod_v = [(self._v_mod[i].view(6, VD).unsqueeze(0) + tm2).contiguous()
                     for i in range(30)]
            head_ss = (self._head_mod.view(2, VD).unsqueeze(0)
                       + e2.unsqueeze(1)).contiguous()         # (2,2,3072)
            # action: 1-row timestep
            emb_a = sinusoidal_embedding_1d(256, t_bf)
            e_a = F.linear(F.silu(F.linear(emb_a, self._at_e1_w, self._at_e1_b)),
                           self._at_e2_w, self._at_e2_b)
            tm_a = F.linear(F.silu(e_a), self._at_proj_w,
                            self._at_proj_b).view(1, 6, AD)
            mod_a = [(self._a_mod[i].view(1, 6, AD) + tm_a).view(6, AD).contiguous()
                     for i in range(30)]
            self._step_consts.append({
                "mod_v": mod_v, "mod_a": mod_a, "head_ss": head_ss,
                "dt": sigmas[k + 1] - sigmas[k],
                "sigma_next": sigmas[k + 1],
            })
        torch.cuda.synchronize()

    def _weight_ptrs(self) -> dict:
        w: dict = {}
        for side in ("v", "a"):
            for group in ("sa", "ca"):
                for proj in ("q", "k", "v", "o"):
                    w[f"{side}_{group}_{proj}_w"] = [
                        t.data_ptr() for t in getattr(self, f"_{side}_{group}_{proj}_w")]
                    w[f"{side}_{group}_{proj}_b"] = [
                        t.data_ptr() for t in getattr(self, f"_{side}_{group}_{proj}_b")]
                for nk in ("q", "k"):
                    w[f"{side}_{group}_n{nk}"] = [
                        t.data_ptr() for t in getattr(self, f"_{side}_{group}_n{nk}")]
            for name in ("n3_w", "n3_b", "ffn1_w", "ffn1_b", "ffn2_w", "ffn2_b"):
                w[f"{side}_{name}"] = [
                    t.data_ptr() for t in getattr(self, f"_{side}_{name}")]
        for name in ("patch_w", "patch_b", "head_w", "head_b",
                     "act_enc_w", "act_enc_b", "act_dec_b"):
            w[name] = getattr(self, f"_{name}").data_ptr()
        w["act_dec_w"] = self._act_dec_w_active.data_ptr()
        return w

    def _buf_ptrs(self) -> dict:
        return {
            "vid_lat": self._vid_lat.data_ptr(),
            "cond_tok": self._cond_tok.data_ptr(),
            "vel_v": self._vel_v.data_ptr(),
            "vid_x": self._vid_x.data_ptr(),
            "vid_tmp": self._vid_tmp.data_ptr(),
            "vid_proj": self._vid_proj.data_ptr(),
            "vid_ff": self._vid_ff.data_ptr(),
            "act_a": self._act_a.data_ptr(),
            "act_i": self._act_i.data_ptr(),
            "act_in": self._act_in.data_ptr(),
            "act_noise_i": self._act_noise_i.data_ptr(),
            "zeros_i": self._zeros_i.data_ptr(),
            "act_x": self._act_x.data_ptr(),
            "act_tmp": self._act_tmp.data_ptr(),
            "act_proj": self._act_proj.data_ptr(),
            "act_ff": self._act_ff.data_ptr(),
            "vel_a": self._vel_a.data_ptr(),
            "vctx": self._vctx.data_ptr(),
            "actx": self._actx.data_ptr(),
            "rope_re": self._rope_re.data_ptr(),
            "rope_im": self._rope_im.data_ptr(),
            "arope_re": self._arope_re.data_ptr(),
            "arope_im": self._arope_im.data_ptr(),
        }

    def _step_bufs(self, k: int) -> dict:
        c = self._step_consts[k]
        b = dict(self._bufs)
        b["mod_v"] = [t.data_ptr() for t in c["mod_v"]]
        b["mod_a"] = [t.data_ptr() for t in c["mod_a"]]
        b["head_ss"] = c["head_ss"].data_ptr()
        return b

    # ------------------------------------------------------------------
    # Prompt / context
    # ------------------------------------------------------------------

    @torch.no_grad()
    def set_prompt(self, prompt: str) -> None:
        """Encode the prompt with upstream umT5, retaining only the latest."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if prompt == self.prompt and self._text_ctx is not None:
            return

        from openwam.model.video_backbone.wan import encode as wan_encode

        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(self._init_ready)
        vb = self._arch.video_backbone
        context, seq_lens = wan_encode.encode_text_for_inference(
            prompt, vace_cache=None, prompt_embed_cache=None,
            tokenizer=vb._tokenizer, text_encoder=vb.text_encoder,
            device=self.device)
        ctx = context[0].to(dtype=_BF16, device=self.device)
        seq_len = int(seq_lens[0])
        ready = stream.record_event()
        self.prompt = prompt
        self._text_ctx, self._seq_len = ctx, seq_len
        self._prompt_ready = ready

    def _require_prompt(self) -> None:
        if self._text_ctx is None:
            raise RuntimeError("call set_prompt() before infer()")

    @torch.no_grad()
    def _encode_context(self, proprio_raw) -> int:
        """Build the compact (text prefix + proprio) context and cache K/V.

        Returns ctx_len. Runs eagerly once per infer(): the proprio token
        changes every call, so the per-layer cross K/V slabs are rewritten
        every call (the captured graphs read them through stable pointers).
        """
        proprio = self._arch.normalize_deploy_proprio(proprio_raw)
        if proprio is None:
            raise ValueError("OpenWAM-alpha requires obs['state'] (proprio)")
        p = proprio.to(device=self.device, dtype=_BF16).view(1, ACT_UNIFIED)
        token = F.linear(p, self._proprio_w, self._proprio_b)   # (1,4096)
        ctx = torch.cat([self._text_ctx[:self._seq_len], token], dim=0)
        ctx_len = int(ctx.shape[0])
        if ctx_len > self.max_ctx:
            raise ValueError(f"compact context {ctx_len} > max_ctx {self.max_ctx}")
        # Both text-embedding MLPs: Linear -> GELU(tanh) -> Linear (bf16).
        v = F.linear(F.gelu(F.linear(ctx, self._vctx1_w, self._vctx1_b),
                            approximate="tanh"), self._vctx2_w, self._vctx2_b)
        a = F.linear(F.gelu(F.linear(ctx, self._actx1_w, self._actx1_b),
                            approximate="tanh"), self._actx2_w, self._actx2_b)
        self._vctx[:ctx_len].copy_(v)
        self._actx[:ctx_len].copy_(a)
        openwam_context_forward(self._fvk, self._gemm, self._bufs, self._w,
                                self.attn, ctx_len=ctx_len,
                                stream=torch.cuda.current_stream(self.device).cuda_stream)
        return ctx_len

    # ------------------------------------------------------------------
    # Graph capture
    # ------------------------------------------------------------------

    def _ensure_graphs(self, ctx_len: int) -> None:
        """Capture the 10 per-step graphs for this context length.

        Cross K/V live in shared slabs rewritten per infer(), so a graph
        is only valid for the ctx_len baked into its FA2 calls: a new
        ctx_len evicts the previous capture (pi05 ``state_prompt_mode=
        'exact'`` precedent). Capture records without executing; the
        eager warmup runs on the side stream first so cuBLASLt/FA2 lazy
        state exists before capture.
        """
        if not self.use_cuda_graph:
            return
        if self._graph_ctx_len == ctx_len and self._graphs:
            return
        self._graphs = []
        self._graph_ctx_len = None
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        sh = side.cuda_stream
        with torch.cuda.stream(side):
            for _ in range(2):
                openwam_step_forward(
                    self._fvk, self._gemm, self._step_bufs(0), self._w,
                    self.attn, dt=self._step_consts[0]["dt"],
                    sigma_next=self._step_consts[0]["sigma_next"],
                    ctx_len=ctx_len, stream=sh)
        side.synchronize()
        graphs = []
        for k in range(self.denoise_steps):
            c = self._step_consts[k]
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=side):
                openwam_step_forward(
                    self._fvk, self._gemm, self._step_bufs(k), self._w,
                    self.attn, dt=c["dt"], sigma_next=c["sigma_next"],
                    ctx_len=ctx_len, stream=sh)
            graphs.append(g)
        self._graphs = graphs
        self._graph_ctx_len = ctx_len
        torch.cuda.synchronize()
        logger.info("captured %d denoise graphs (ctx_len=%d)", len(graphs), ctx_len)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def calibrate(self, observation: dict) -> dict:
        """Warm the kernels and capture the graphs: one full infer()."""
        return self.infer(observation)

    @torch.no_grad()
    def infer(self, observation: dict, *, seed: Optional[int] = None,
              decode_video: bool = False, return_metadata: bool = False) -> dict:
        """One joint generation: (32,10) unnormalized LIBERO eef actions.

        Args:
            observation: ``{"images": {"head_camera": PIL/bytes/base64,
                "left_wrist_camera": ...|None, "right_wrist_camera": ...|None},
                "state": array-like(10), "prompt": optional override}``.
            seed: noise seed override (default: the frontend's seed).
            decode_video: also VAE-decode the generated video (upstream).
            return_metadata: attach ``_timing`` (prep/context/denoise ms).
        """
        self._require_prompt()
        obs = dict(observation)
        if obs.get("prompt"):
            if obs["prompt"] != self.prompt:
                self.set_prompt(obs["prompt"])
        request_stream = torch.cuda.current_stream(self.device)
        request_stream.wait_event(self._prompt_ready)
        t0 = time.perf_counter()
        self._obs.preprocess(obs)
        if "state" not in obs or obs["state"] is None:
            raise ValueError("OpenWAM-alpha requires obs['state'] (proprio)")
        image = obs["image"]

        # ── first-frame VAE encode (upstream) -> cond tokens ──
        from openwam.model.video_backbone.wan import encode as wan_encode
        vb = self._arch.video_backbone
        ref = wan_encode.preprocess_video([image], encoder=vb.video_encoder,
                                          dtype=_BF16, device=self.device)
        ref_lat = wan_encode.encode_video(ref, vae=vb.vae,
                                          encoder=vb.video_encoder)
        ref_lat = ref_lat.to(dtype=_BF16, device=self.device)
        self._cond_tok.copy_(_latent_to_tokens(ref_lat)[0])

        # ── compact context + per-layer cross K/V (eager) ──
        t1 = time.perf_counter()
        ctx_len = self._encode_context(obs["state"])
        self._ensure_graphs(ctx_len)
        t2 = time.perf_counter()

        # ── noise init (upstream generate order) ──
        sd = self.seed if seed is None else int(seed)
        gen_cpu = torch.Generator("cpu").manual_seed(sd)
        noise = torch.randn(1, _ZDIM, _LAT_F, _LAT_H, _LAT_W,
                            generator=gen_cpu, device="cpu", dtype=_FP32)
        noise = noise.to(dtype=_BF16, device=self.device)
        self._vid_lat.copy_(_latent_to_tokens(noise)[0])
        self._vid_lat[:FF].copy_(self._cond_tok)
        gen_cuda = torch.Generator(device=self.device).manual_seed(sd)
        act = torch.randn(1, AT, ACT_UNIFIED, device=self.device, dtype=_BF16,
                          generator=gen_cuda)
        self._act_a.copy_(act[0, :, :ACT_RAW])
        self._act_i.copy_(act[0, :, ACT_RAW:])
        # sigma_0 == 1 exactly: inactive noise = initial inactive latents.
        self._act_noise_i.copy_(self._act_i)
        request_stream.synchronize()
        t3 = time.perf_counter()

        # ── the hot loop: 10 graph replays (or eager) ──
        if self._graphs:
            # Replay launches on the current stream, after this call's inputs.
            for g in self._graphs:
                g.replay()
        else:
            for k in range(self.denoise_steps):
                c = self._step_consts[k]
                openwam_step_forward(
                    self._fvk, self._gemm, self._step_bufs(k), self._w,
                    self.attn, dt=c["dt"], sigma_next=c["sigma_next"],
                    ctx_len=ctx_len, stream=request_stream.cuda_stream)
        request_stream.synchronize()
        t4 = time.perf_counter()

        # Upstream readout: unified (32,80) -> gather raw 10 -> unnormalize.
        # Inactive dims end at noise*sigma_next with sigma_next=0 (zeros).
        unified = np.zeros((AT, ACT_UNIFIED), dtype=np.float32)
        unified[:, :ACT_RAW] = self._act_a.float().cpu().numpy()
        actions = self._normalizer.unnormalize(unified)
        video = None
        if decode_video:
            lat = _tokens_to_latent(self._vid_lat.unsqueeze(0), _LAT_F)
            video = vb.decode_video(lat, tiled=True)
        self._timing = {
            "prep_ms": (t1 - t0) * 1e3,
            "context_ms": (t2 - t1) * 1e3,
            "noise_ms": (t3 - t2) * 1e3,
            "denoise_ms": (t4 - t3) * 1e3,
            "total_ms": (time.perf_counter() - t0) * 1e3,
        }
        out = {"actions": actions, "video": video}
        if return_metadata:
            out["_timing"] = dict(self._timing)
            out["ctx_len"] = ctx_len
        return out


__all__ = ["OpenwamTorchFrontendRtxSm90", "HARDWARE", "TARGET_NAME"]