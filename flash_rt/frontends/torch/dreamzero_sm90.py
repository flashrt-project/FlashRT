"""FlashRT — DreamZero torch frontend bound to Hopper (SM90, H100).

One formal ``(model, hardware)`` integration: DreamZero-AgiBot (causal
Wan2.1-I2V 14B joint video+action WAM, autoregressive chunked denoising)
on H100 / SM90, BF16. The 16-step UniPC loop runs 8 DiT forwards per
chunk as a native pointer pipeline
(``flash_rt.models.dreamzero.pipeline_sm90``) captured into 8 CUDA graphs
(4 AR cache positions x 2 CFG branches); prefills run eagerly through
the same function.

Licensing (hard gate, see ``docs/dreamzero_sm90.md``): this port loads
ONLY the Apache-2.0 ``GEAR-Dreams/DreamZero-AgiBot`` checkpoint. The
DROID checkpoint is CC-BY-NC-4.0 (non-commercial) and is REFUSED by
``_validate_checkpoint`` before any weight is read — the gate requires
the metadata to contain exactly the ``agibot`` embodiment and the
config to match the AgiBot deploy contract. No differently licensed
checkpoint is silently substituted.

Scope split:

* upstream DreamZero modules (Apache-2.0, imported via
  ``FLASH_RT_DREAMZERO_ROOT`` / ``DREAMZERO_ROOT``) own the one-shot work
  per call: the eval transform chain (3-camera 2x2 grid compositing,
  q99 state/action normalization, AgiBot multi-view prompt template),
  umT5-xxl text encode, CLIP image encode, Wan2.1 VAE encode, and the
  FlowUniPCMultistepScheduler. All component weights (umT5 / CLIP / VAE)
  are loaded from the SAME AgiBot shards — the upstream Wan-AI component
  download is bypassed entirely;
* FlashRT owns the hot loop: the causal KV-cache self-attention (ONE
  unmasked FA2 call per layer over [cached video, new video, register]),
  both I2V cross-attentions (text 512 + CLIP 257, summed), adaLN FFNs,
  the video head and the action decoder. CFG combine and the UniPC step
  run eagerly between graph replays (the scheduler math is elementwise,
  so the token layout is carried through it).

Weight loading is direct: the DiT tensors are extracted from the AgiBot
safetensors shards via ``MultiSafetensorsSource`` + the FlashRT spec —
the upstream 14B DiT module is never instantiated (no 65 GB fp32
random-init). The tokenizer files come from ``google/umt5-xxl``
(Apache-2.0); point ``tokenizer_dir`` at a local copy.

Usage::

    fe = DreamzeroTorchFrontendRtxSm90(checkpoint_dir,
                                       tokenizer_dir="/path/to/umt5-xxl")
    out = fe.infer(obs)                 # obs = sim-style raw observation
    actions = out["actions"]            # (48, 32) normalized action chunk

Numerics deltas vs the upstream BF16 reference (quantified in
``docs/dreamzero_sm90.md``): RoPE fp32 kernel vs float64 complex
multiply, fused adaLN single-rounding vs upstream bf16 intermediates,
cuBLASLt patchify GEMM vs cuDNN Conv3d, FA2 vs SDPA accumulation order,
3-row time-MLP GEMM vs the full-token GEMM (same per-row math).
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from flash_rt.executors.torch_weights import MultiSafetensorsSource
from flash_rt.executors.weight_loader import WeightLoader
from flash_rt.frontends.torch._dreamzero_sm90_spec import build_spec
from flash_rt.hardware.rtx.attn_backend_dreamzero import (
    DreamzeroAttnBackend,
    make_dreamzero_attention_spec,
)
from flash_rt.models.dreamzero.pipeline_sm90 import (
    ACT,
    DIM,
    FT,
    IMG,
    NH,
    NL,
    QT,
    REG,
    ST,
    TXT,
    VT,
    dreamzero_context_forward,
    dreamzero_step_forward,
)

logger = logging.getLogger(__name__)

HARDWARE = "rtx_sm90"
TARGET_NAME = "SM90 (H100)"

_BF16 = torch.bfloat16
_FP32 = torch.float32

# AgiBot deploy shapes (config.json + metadata.json, verified):
# 3 cameras 640x480 -> 176x320 each -> 2x2 grid 352x640 -> VAE (8x) ->
# latent 44x80 -> patch (1,2,2) -> 22x40 = 880 tokens/frame.
_LAT_H, _LAT_W = 44, 80
_GRID_H, _GRID_W = 22, 40
_ZDIM = 16
_YDIM = 20                     # 4 mask + 16 first-frame concat channels
_NUM_FRAMES = 33               # raw frames -> 9 latent frames
_LOCAL_ATTN_FRAMES = 9         # max_chunk_size 4 -> 4*2+1
_MAX_CACHE = 6160              # cached video rows before reset
_NEGATIVE_PROMPT = (
    "Vibrant colors, overexposed, static, blurry details, text, subtitles, "
    "style, artwork, painting, image, still, grayscale, dull, worst quality, "
    "low quality, JPEG artifacts, ugly, mutilated, extra fingers, bad hands, "
    "bad face, deformed, disfigured, mutated limbs, fused fingers, stagnant "
    "image, cluttered background, three legs, many people in the background, "
    "walking backwards.")
# Default 8-of-16 DiT step mask (upstream NUM_DIT_STEPS=8).
_DIT_STEP_MASK = [True, True, True, False, False, False, True, False,
                  False, False, True, False, False, True, True, True]


def _ensure_dreamzero_importable() -> None:
    """Make ``groot`` importable (installed package or env-named root)."""
    try:
        import groot  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        if exc.name != "groot":
            raise
    for key in ("FLASH_RT_DREAMZERO_ROOT", "DREAMZERO_ROOT"):
        value = os.environ.get(key)
        if not value:
            continue
        root = pathlib.Path(value).expanduser()
        if (root / "groot").is_dir():
            root_s = str(root)
            if root_s not in sys.path:
                sys.path.insert(0, root_s)
            try:
                import groot  # noqa: F401
                return
            except ModuleNotFoundError as exc:
                if exc.name != "groot":
                    raise
    raise ModuleNotFoundError(
        "Cannot import the DreamZero source package. Install it, add it to "
        "PYTHONPATH, or set FLASH_RT_DREAMZERO_ROOT to a checkout containing "
        "the 'groot' package (Apache-2.0, dreamzero0/dreamzero).")


def _latent_to_tokens(x: torch.Tensor) -> torch.Tensor:
    """(1,C,F,44,80) latent -> (F*880, C*4) tokens, head feature order.

    ``b c (f x) (h y) (w z) -> b (f h w) (x y z c)`` with patch (1,2,2) —
    the exact inverse of upstream ``CausalWanModel.unpatchify``.
    """
    b, c, f, h, w = x.shape
    return (x.reshape(b, c, f, _GRID_H, 2, _GRID_W, 2)
            .permute(0, 2, 3, 5, 4, 6, 1)
            .reshape(b, f * _GRID_H * _GRID_W, 4 * c))


def _tokens_to_latent(x: torch.Tensor, f: int) -> torch.Tensor:
    """(1,F*880,64) tokens -> (1,16,F,44,80) latent (upstream unpatchify)."""
    b, s, _ = x.shape
    return (x.reshape(b, f, _GRID_H, _GRID_W, 1, 2, 2, _ZDIM)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .reshape(b, _ZDIM, f, _LAT_H, _LAT_W))


def _ar_cache_rows(start_frame: int) -> int:
    """Cached observation video rows for a denoise at ``start_frame``.

    AR cycle: start 0 (first prefill, 1 frame) -> denoise at 1, 3, 5, 7
    with cache 880/2640/4400/6160 -> reset at local_attn_size 9.
    """
    if start_frame == 0:
        return 0
    return FT + ((start_frame - 1) // 2) * VT


class DreamzeroTorchFrontendRtxSm90:
    """DreamZero-AgiBot on Hopper (SM90): BF16 causal WAM, 8 captured graphs.

    Args:
        checkpoint_dir: ``GEAR-Dreams/DreamZero-AgiBot`` directory
            (``config.json`` + ``experiment_cfg/{conf.yaml,metadata.json}``
            + 10 safetensors shards + index).
        tokenizer_dir: local ``google/umt5-xxl`` tokenizer directory
            (Apache-2.0). Defaults to the HF repo id (needs network).
        use_cuda_graph: capture the 8 position/branch graphs (default
            True). False runs the identical pointer pipeline eagerly.
        seed: noise seed (upstream deploy default 1140).
        num_inference_steps: UniPC steps (upstream default 16).
        cfg_scale / sigma_shift: upstream deploy defaults 5.0 / 5.0.
    """

    HARDWARE = HARDWARE
    TARGET_NAME = TARGET_NAME

    def __init__(
        self,
        checkpoint_dir: str,
        *,
        tokenizer_dir: Optional[str] = None,
        use_cuda_graph: bool = True,
        seed: int = 1140,
        num_inference_steps: int = 16,
        cfg_scale: float = 5.0,
        sigma_shift: float = 5.0,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("DreamzeroTorchFrontendRtxSm90 requires CUDA")
        cc = torch.cuda.get_device_capability()
        if cc != (9, 0):
            raise RuntimeError(
                f"DreamzeroTorchFrontendRtxSm90 is validated on SM90 (H100) "
                f"only; this device reports compute capability {cc}.")
        self.checkpoint_dir = pathlib.Path(checkpoint_dir).expanduser()
        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(f"checkpoint dir not found: {self.checkpoint_dir}")
        self.use_cuda_graph = bool(use_cuda_graph)
        self.seed = int(seed)
        self.num_inference_steps = int(num_inference_steps)
        self.cfg_scale = float(cfg_scale)
        self.sigma_shift = float(sigma_shift)
        self.device = torch.device("cuda")
        # Upstream (groot/vla/experiment/base.py) raises the dynamo cache so the
        # @torch.compile'd UniPC update can specialize per timestep without
        # hitting FailOnRecompileLimitHit across the 16-step schedule.
        torch._dynamo.config.cache_size_limit = 1000
        self._graphs: dict = {}
        self._timing: dict[str, float] = {}
        # AR state (mirrors upstream WANPolicyHead).
        self.current_start_frame = 0
        self._language: Optional[torch.Tensor] = None
        self._cache_rows = [0, 0]
        self._clip_feas: Optional[torch.Tensor] = None
        self._ys: Optional[torch.Tensor] = None
        self._first_latent: Optional[torch.Tensor] = None

        t0 = time.perf_counter()
        config = json.loads((self.checkpoint_dir / "config.json").read_text())
        meta_path = self.checkpoint_dir / "experiment_cfg" / "metadata.json"
        metadata = json.loads(meta_path.read_text())
        self._validate_checkpoint(config, metadata)

        _ensure_dreamzero_importable()
        index = json.loads(
            (self.checkpoint_dir / "model.safetensors.index.json").read_text())
        shards = sorted({(self.checkpoint_dir / f).resolve()
                         for f in index["weight_map"].values()})
        self._shards = [str(p) for p in shards]

        self._build_eval_transform(metadata, tokenizer_dir)
        self._load_components(tokenizer_dir)

        # ── FlashRT DiT weight extraction (direct from shards) ──
        WeightLoader(MultiSafetensorsSource(self._shards, device="cuda",
                                            strip_prefix=""),
                     target=self, spec=build_spec()).run()
        self._mod_base = torch.stack(self._mod_base).view(NL, 6, DIM)

        self._build_rope_freqs()
        self._allocate_buffers()

        import flash_rt.flash_rt_kernels as fvk
        self._fvk = fvk
        self._gemm = fvk.GemmRunner()
        self.attn = DreamzeroAttnBackend(make_dreamzero_attention_spec())
        self._w = self._weight_ptrs()
        self._bufs = self._buf_ptrs()
        self._init_ready = torch.cuda.current_stream(self.device).record_event()
        self._load_seconds = time.perf_counter() - t0
        logger.info("DreamzeroTorchFrontendRtxSm90 ready in %.1fs "
                    "(steps=%d seed=%d graphs=%s)",
                    self._load_seconds, self.num_inference_steps, self.seed,
                    self.use_cuda_graph)

    # ------------------------------------------------------------------
    # Checkpoint gate (licensing + deploy contract)
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_checkpoint(config: dict, metadata: dict) -> None:
        """Hard-assert the AgiBot Apache-2.0 deploy contract.

        REFUSES the DROID checkpoint (CC-BY-NC-4.0, non-commercial) and
        any co-training / other-embodiment checkpoint: the metadata must
        contain exactly the ``agibot`` embodiment. This gate runs before
        any weight is read; no differently licensed checkpoint is
        silently substituted.
        """
        tags = set(metadata.keys())
        if tags != {"agibot"}:
            raise ValueError(
                f"DreamZero SM90 port is licensed for the Apache-2.0 AgiBot "
                f"checkpoint only (metadata embodiments {sorted(tags)}). "
                f"The DROID checkpoint is CC-BY-NC-4.0 (non-commercial) and "
                f"is refused; co-training checkpoints are not supported.")
        if metadata["agibot"].get("embodiment_tag") != "agibot":
            raise ValueError("metadata embodiment_tag must be 'agibot'")
        cams = metadata["agibot"].get("modalities", {}).get("video", {})
        if set(cams.keys()) != {"top_head", "hand_left", "hand_right"}:
            raise ValueError(
                f"AgiBot deploy requires 3 cameras (top_head/hand_left/"
                f"hand_right); got {sorted(cams.keys())}")

        head = config.get("action_head_cfg", {}).get("config", {})
        dit = head.get("diffusion_model_cfg", {})
        checks = {
            "action_dim": 32, "action_horizon": ACT, "max_state_dim": 64,
            "num_frames": _NUM_FRAMES, "num_frame_per_block": 2,
        }
        for key, want in checks.items():
            got = head.get(key)
            if got != want:
                raise ValueError(
                    f"DreamZero SM90 pipeline encodes {key}={want!r}; "
                    f"checkpoint has {got!r}.")
        dit_checks = {
            "dim": DIM, "ffn_dim": 13824, "num_layers": NL, "num_heads": NH,
            "in_dim": 36, "out_dim": _ZDIM, "frame_seqlen": FT,
            "model_type": "i2v", "max_chunk_size": 4, "num_frame_per_block": 2,
            "num_action_per_block": ACT, "num_state_per_block": ST,
        }
        for key, want in dit_checks.items():
            got = dit.get(key)
            if got != want:
                raise ValueError(
                    f"DreamZero SM90 pipeline encodes DiT {key}={want!r}; "
                    f"checkpoint has {got!r}.")

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _build_eval_transform(self, metadata: dict,
                              tokenizer_dir: Optional[str]) -> None:
        """Build the upstream AgiBot eval transform chain from conf.yaml."""
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        from groot.vla.data.schema import DatasetMetadata

        conf = OmegaConf.load(
            str(self.checkpoint_dir / "experiment_cfg" / "conf.yaml"))
        if "agibot" not in conf.transforms:
            raise ValueError("conf.yaml lacks transforms.agibot")
        # The shipped tokenizer_path is a training-cluster absolute path;
        # point the DreamTransform tokenizer at the local umt5-xxl copy.
        if tokenizer_dir:
            for node in conf.transforms.agibot.transforms:
                if "tokenizer_path" in node:
                    node.tokenizer_path = tokenizer_dir
        md = DatasetMetadata.model_validate(metadata["agibot"])
        transform = instantiate(conf.transforms.agibot)
        transform.set_metadata(md)
        transform.eval()
        self._eval_transform = transform
        self._train_cfg = conf

    def _load_components(self, tokenizer_dir: Optional[str]) -> None:
        """Load umT5 / CLIP / VAE from the AgiBot shards (no Wan-AI download)."""
        from safetensors import safe_open

        from groot.vla.model.dreamzero.modules.wan_video_text_encoder import (
            WanTextEncoder,
        )
        from groot.vla.model.dreamzero.modules.wan_video_image_encoder import (
            WanImageEncoder,
        )
        from groot.vla.model.dreamzero.modules.wan_video_vae import WanVideoVAE
        from groot.vla.model.dreamzero.transform.dreamzero_cotrain import (
            HuggingfaceTokenizer,
        )

        prefixes = {
            "action_head.text_encoder.": "text",
            "action_head.image_encoder.model.": "img",
            "action_head.vae.model.": "vae",
        }
        dicts: dict[str, dict] = {"text": {}, "img": {}, "vae": {}}
        for shard in self._shards:
            with safe_open(shard, framework="pt", device="cpu") as h:
                for key in h.keys():
                    for pref, name in prefixes.items():
                        if key.startswith(pref):
                            dicts[name][key[len(pref):]] = h.get_tensor(key)
        text_encoder = WanTextEncoder()
        text_encoder.load_state_dict(dicts["text"])
        image_encoder = WanImageEncoder()
        image_encoder.model.load_state_dict(dicts["img"], strict=False)
        vae = WanVideoVAE(z_dim=_ZDIM)
        vae.model.load_state_dict(dicts["vae"])
        self._text_encoder = text_encoder.to(self.device, _BF16).eval()
        self._image_encoder = image_encoder.to(self.device, _BF16).eval()
        self._vae = vae.to(self.device, _BF16).eval()
        self._tokenizer = HuggingfaceTokenizer(
            name=tokenizer_dir or "google/umt5-xxl", seq_len=TXT,
            clean="whitespace")

    def _build_rope_freqs(self) -> None:
        """Upstream complex freqs (float64 polar); tables staged per forward."""
        from groot.vla.model.dreamzero.modules.wan2_1_submodule import (
            rope_params_polar,
        )

        d = 128
        self._freqs = [rope_params_polar(1024, d - 4 * (d // 6)),
                       rope_params_polar(1024, 2 * (d // 6)),
                       rope_params_polar(1024, 2 * (d // 6))]
        self._freqs_action = rope_params_polar(1024 * 10, d)
        self._freqs_state = rope_params_polar(1024, d)

    def _allocate_buffers(self) -> None:
        def bf16(*shape):
            return torch.zeros(*shape, dtype=_BF16, device=self.device)

        self._x = bf16(QT, DIM)
        self._tmp = bf16(QT, DIM)
        self._ff = bf16(QT, 13824)
        self._proj = bf16(QT, DIM)
        self._vid_in = bf16(VT, 144)
        self._x_tok = bf16(VT, 64)
        self._y_tok = bf16(VT, 80)
        self._adec_tmp = bf16(ACT, 1024)
        self._vel_v = [bf16(VT, 64), bf16(VT, 64)]
        self._vel_a = [bf16(ACT, 32), bf16(ACT, 32)]
        self._ctx_txt = [bf16(TXT, DIM), bf16(TXT, DIM)]
        self._ctx_img = [bf16(IMG, DIM), bf16(IMG, DIM)]
        self._rope_re = torch.zeros(QT, 64, dtype=_FP32, device=self.device)
        self._rope_im = torch.zeros(QT, 64, dtype=_FP32, device=self.device)
        self._head_ss = bf16(2, DIM)
        self._mod = bf16(NL, 3, 6, DIM)

    def _weight_ptrs(self) -> dict:
        w: dict = {}
        for proj in ("q", "k", "v", "o"):
            w[f"sa_{proj}_w"] = [t.data_ptr() for t in getattr(self, f"_sa_{proj}_w")]
            w[f"sa_{proj}_b"] = [t.data_ptr() for t in getattr(self, f"_sa_{proj}_b")]
        for nk in ("q", "k"):
            w[f"sa_n{nk}"] = [t.data_ptr() for t in getattr(self, f"_sa_n{nk}")]
        for proj in ("q", "k", "v", "o", "k_img", "v_img"):
            w[f"ca_{proj}_w"] = [t.data_ptr() for t in getattr(self, f"_ca_{proj}_w")]
            w[f"ca_{proj}_b"] = [t.data_ptr() for t in getattr(self, f"_ca_{proj}_b")]
        for nk in ("q", "k", "k_img"):
            w[f"ca_n{nk}"] = [t.data_ptr() for t in getattr(self, f"_ca_n{nk}")]
        for name in ("n3_w", "n3_b", "ffn1_w", "ffn1_b", "ffn2_w", "ffn2_b"):
            w[name] = [t.data_ptr() for t in getattr(self, f"_{name}")]
        for name in ("patch_w", "patch_b", "head_w", "head_b",
                     "ad1_w", "ad1_b", "ad2_w", "ad2_b"):
            w[name] = getattr(self, f"_{name}").data_ptr()
        return w

    def _buf_ptrs(self) -> dict:
        return {
            "x": self._x.data_ptr(),
            "tmp": self._tmp.data_ptr(),
            "ff": self._ff.data_ptr(),
            "proj": self._proj.data_ptr(),
            "vid_in": self._vid_in.data_ptr(),
            "x_tok": self._x_tok.data_ptr(),
            "y_tok": self._y_tok.data_ptr(),
            "adec_tmp": self._adec_tmp.data_ptr(),
            "vel_v": [t.data_ptr() for t in self._vel_v],
            "vel_a": [t.data_ptr() for t in self._vel_a],
            "rope_re": self._rope_re.data_ptr(),
            "rope_im": self._rope_im.data_ptr(),
            "head_ss": self._head_ss.data_ptr(),
            "mod": [self._mod[i].data_ptr() for i in range(NL)],
        }

    def _ctx_bufs(self, branch: int) -> dict:
        b = dict(self._bufs)
        b["ctx_txt"] = self._ctx_txt[branch].data_ptr()
        b["ctx_img"] = self._ctx_img[branch].data_ptr()
        return b

    # ------------------------------------------------------------------
    # Eager prologue (upstream op order on the spec weights)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _encode_prompt(self, input_ids, attention_mask) -> torch.Tensor:
        seq_lens = attention_mask.gt(0).sum(dim=1).long()
        emb = self._text_encoder(input_ids.to(self.device),
                                 attention_mask.to(self.device))
        emb = emb.clone().to(_BF16)
        for i, v in enumerate(seq_lens):
            emb[:, v:] = 0
        return emb[0]                                   # (512, 4096)

    @torch.no_grad()
    def _stage_context(self, prompt_embs: list) -> None:
        """Text/img MLPs + per-layer cross K/V for both CFG branches."""
        stream = torch.cuda.current_stream(self.device).cuda_stream
        for branch, emb in enumerate(prompt_embs):
            ctx = emb.to(self.device, _BF16)
            txt = F.linear(F.gelu(F.linear(ctx, self._txt1_w, self._txt1_b),
                                  approximate="tanh"), self._txt2_w, self._txt2_b)
            self._ctx_txt[branch].copy_(txt)
            clip = self._clip_feas[0].to(self.device, _BF16)
            img = F.layer_norm(clip, (1280,), self._imgproj0_w, self._imgproj0_b)
            img = F.linear(img, self._imgproj1_w, self._imgproj1_b)
            img = F.gelu(img)                            # erf (upstream GELU())
            img = F.linear(img, self._imgproj3_w, self._imgproj3_b)
            img = F.layer_norm(img, (DIM,), self._imgproj4_w, self._imgproj4_b)
            self._ctx_img[branch].copy_(img)
            dreamzero_context_forward(
                self._fvk, self._gemm, self._ctx_bufs(branch), self._w,
                self.attn, branch=branch, stream=stream)

    def _stage_constants(self, video_t: float, action_t: float,
                         start_frame: int, vid_rows: int, reg_rows: int) -> None:
        """Modulation / head / RoPE constants for one forward (eager)."""
        from groot.vla.model.dreamzero.modules.wan2_1_submodule import (
            sinusoidal_embedding_1d,
        )

        rows = torch.tensor([video_t, action_t, action_t], dtype=_FP32,
                            device=self.device)
        emb = sinusoidal_embedding_1d(256, rows).to(_BF16)
        e = F.linear(F.silu(F.linear(emb, self._te1_w, self._te1_b)),
                     self._te2_w, self._te2_b)           # (3, 5120)
        t_mod = F.linear(F.silu(e), self._tproj_w,
                         self._tproj_b).view(3, 6, DIM)
        self._mod.copy_(self._mod_base.unsqueeze(1) + t_mod.unsqueeze(0))
        self._head_ss.copy_(self._head_mod.view(2, DIM) + e[0])
        # RoPE table: video 3D freqs at start_frame, then register 1D.
        f = vid_rows // FT
        f_f, h_f, w_f = self._freqs
        freqs = torch.cat(
            [f_f[start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, _GRID_H, _GRID_W, -1),
             h_f[:_GRID_H].view(1, _GRID_H, 1, -1).expand(f, _GRID_H, _GRID_W, -1),
             w_f[:_GRID_W].view(1, 1, _GRID_W, -1).expand(f, _GRID_H, _GRID_W, -1)],
            dim=-1).reshape(vid_rows, -1)
        if reg_rows:
            idx = (start_frame - 1) // 2
            reg = torch.cat([self._freqs_action[idx * ACT:(idx + 1) * ACT],
                             self._freqs_state[idx:idx + 1]], dim=0)
            freqs = torch.cat([freqs, reg], dim=0)
        self._rope_re[:vid_rows + reg_rows].copy_(freqs.real.to(_FP32))
        self._rope_im[:vid_rows + reg_rows].copy_(freqs.imag.to(_FP32))

    def _stage_register(self, action: torch.Tensor, state: torch.Tensor,
                        action_t: float, vid_rows: int) -> None:
        """Action/state encoders -> register rows of the residual slab."""
        from groot.vla.model.n1_5.modules.action_encoder import (
            SinusoidalPositionalEncoding,
        )

        a_emb = F.linear(action, self._ae1_w, self._ae1_b)   # (48, 5120)
        ts = torch.full((1, ACT), action_t, dtype=_FP32, device=self.device)
        tau = SinusoidalPositionalEncoding(DIM)(ts).to(_BF16)[0]
        h = torch.cat([a_emb, tau], dim=-1)
        h = F.linear(h, self._ae2_w, self._ae2_b)
        h = h * torch.sigmoid(h)                          # swish
        a_reg = F.linear(h, self._ae3_w, self._ae3_b)
        s = F.linear(state, self._st1_w, self._st1_b)
        s = F.relu(s)
        s_reg = F.linear(s, self._st2_w, self._st2_b)
        self._x[vid_rows:vid_rows + ACT].copy_(a_reg)
        self._x[vid_rows + ACT:vid_rows + REG].copy_(s_reg)

    # ------------------------------------------------------------------
    # Graph capture / forward dispatch
    # ------------------------------------------------------------------

    def _ensure_graphs(self, cache_rows: int) -> None:
        """Capture the 2 branch graphs for this AR cache position (lazy)."""
        if not self.use_cuda_graph or cache_rows in self._graphs:
            return
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        sh = side.cuda_stream
        with torch.cuda.stream(side):
            for _ in range(2):
                for branch in (0, 1):
                    dreamzero_step_forward(
                        self._fvk, self._gemm, self._bufs, self._w, self.attn,
                        vid_rows=VT, cache_rows=cache_rows, reg_rows=REG,
                        branch=branch, stream=sh)
        side.synchronize()
        graphs = []
        for branch in (0, 1):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=side):
                dreamzero_step_forward(
                    self._fvk, self._gemm, self._bufs, self._w, self.attn,
                    vid_rows=VT, cache_rows=cache_rows, reg_rows=REG,
                    branch=branch, stream=sh)
            graphs.append(g)
        self._graphs[cache_rows] = graphs
        torch.cuda.synchronize()
        logger.info("captured 2 denoise graphs (cache_rows=%d)", cache_rows)

    def _run_forward(self, vid_rows: int, cache_rows: int, reg_rows: int,
                     branch: int, graph=None) -> None:
        if graph is not None:
            graph.replay()
        else:
            dreamzero_step_forward(
                self._fvk, self._gemm, self._bufs, self._w, self.attn,
                vid_rows=vid_rows, cache_rows=cache_rows, reg_rows=reg_rows,
                branch=branch,
                stream=torch.cuda.current_stream(self.device).cuda_stream)

    # ------------------------------------------------------------------
    # Inference (mirrors upstream lazy_joint_video_action)
    # ------------------------------------------------------------------

    @staticmethod
    def _batch_obs(obs: dict) -> dict:
        """Upstream sim_policy: add a leading batch dim when state is unbatched.

        Mirrors ``_check_state_is_batched`` (any ``state.*`` with ndim < 3)
        and ``unsqueeze_dict_values`` so the eval transform's ``apply_batch``
        indexes a real batch axis rather than collapsing the state time axis.
        """
        if not any("state" in k and getattr(v, "ndim", 0) < 3
                   for k, v in obs.items()):
            return obs
        out = {}
        for k, v in obs.items():
            if isinstance(v, np.ndarray):
                out[k] = np.expand_dims(v, axis=0)
            elif isinstance(v, str):
                out[k] = np.array([v])
            elif torch.is_tensor(v):
                out[k] = v.unsqueeze(0)
            else:
                out[k] = v
        return out

    @torch.no_grad()
    def calibrate(self, observation: dict) -> dict:
        """Warm the kernels and capture the graphs: one full infer()."""
        return self.infer(observation)

    @torch.no_grad()
    def infer(self, observation: dict, *, seed: Optional[int] = None,
              return_metadata: bool = False) -> dict:
        """One AR chunk: (48, 32) normalized actions (+ video latents).

        Args:
            observation: sim-style raw obs dict consumed by the upstream
                AgiBot eval transform (``video.top_head`` etc. uint8
                (T,480,640,3), ``state.*`` arrays, ``language`` str).
            seed: noise seed override (default 1140).
            return_metadata: attach ``_timing`` and AR state.
        """
        from einops import rearrange

        from groot.vla.model.dreamzero.modules.flow_unipc_multistep_scheduler import (
            FlowUniPCMultistepScheduler,
        )

        torch.cuda.current_stream(self.device).wait_event(self._init_ready)
        t0 = time.perf_counter()
        batch = self._eval_transform(self._batch_obs(observation))
        videos = batch["images"]
        if not torch.is_tensor(videos):
            videos = torch.from_numpy(np.asarray(videos))
        videos = videos.to(self.device)
        videos = rearrange(videos, "b t h w c -> b c t h w")
        if videos.dtype == torch.uint8:
            videos = (videos.float() / 255.0).to(_BF16)
            videos = videos.sub_(0.5).div_(0.5)   # upstream Normalize in bf16
        videos = videos.to(_BF16)
        state = batch["state"].to(self.device, _BF16)
        text = batch["text"].to(self.device)
        text_mask = batch["text_attention_mask"].to(self.device)
        text_neg = batch["text_negative"].to(self.device)
        text_neg_mask = batch["text_attention_mask_negative"].to(self.device)

        # ── AR reset conditions (upstream) ──
        if self._language is None or not torch.equal(self._language, text):
            self.current_start_frame = 0
            self._language = text.clone()
        elif videos.shape[2] == 1:
            self.current_start_frame = 0
        elif self.current_start_frame >= _LOCAL_ATTN_FRAMES:
            self.current_start_frame = 0
        start = self.current_start_frame

        prompt_embs = [self._encode_prompt(text, text_mask),
                       self._encode_prompt(text_neg, text_neg_mask)]
        _, _, num_frames, height, width = videos.shape
        image = (videos[:, :, -1:] if num_frames in (4, 9)
                 else videos[:, :, :1]).transpose(1, 2)
        if start == 0:
            self._clip_feas, self._ys, self._first_latent = self._encode_image(
                image, height, width)
            self._cache_rows = [0, 0]
        self._stage_context(prompt_embs)
        t1 = time.perf_counter()

        # ── observation VAE encode (later calls) ──
        if start == 0:
            ref = self._first_latent                      # (1,16,1,44,80)
        else:
            t = videos.shape[2]
            if (t - 1) // 4 == 2:
                pass                                      # 9 frames: encode as-is
            elif t // 4 != 2:
                videos = torch.repeat_interleave(videos, 2 // (t // 4), dim=2)
                videos = torch.cat([videos[:, :, 0:1], videos], dim=2)
            else:
                videos = torch.cat([videos[:, :, 0:1], videos], dim=2)
            ref = self._vae.encode(videos, tiled=False)   # (1,16,3,44,80)
        sd = self.seed if seed is None else int(seed)
        # Upstream generate_noise() seeds a FRESH generator per tensor, so
        # the video and action noise both start from the same RNG state.
        # A single shared generator would instead continue the stream, so
        # noise_action would differ from upstream and the action register
        # (and everything attending to it) would diverge.
        noise_obs = torch.randn(
            1, _ZDIM, 2, _LAT_H, _LAT_W,
            generator=torch.Generator(self.device).manual_seed(sd),
            device=self.device, dtype=_BF16)
        noise_action = torch.randn(
            1, ACT, 32, generator=torch.Generator(self.device).manual_seed(sd),
            device=self.device, dtype=_BF16)

        # ── prefills (eager, both branches; cache grows in the slab) ──
        if start == 0:
            self._prefill(ref, self._ys[:, :, 0:1], 0, 1)
            start = 1
            self.current_start_frame = 1
        if start != 1:
            self._prefill(ref[:, :, -2:],
                          self._ys[:, :, start - 2:start], start - 2, 2)
        t2 = time.perf_counter()

        # ── 16-step UniPC loop (8 DiT forwards, CFG on video only) ──
        sched_v = FlowUniPCMultistepScheduler(num_train_timesteps=1000,
                                              shift=1, use_dynamic_shifting=False)
        sched_a = FlowUniPCMultistepScheduler(num_train_timesteps=1000,
                                              shift=1, use_dynamic_shifting=False)
        sched_v.set_timesteps(self.num_inference_steps, device=self.device,
                              shift=self.sigma_shift)
        sched_a.set_timesteps(self.num_inference_steps, device=self.device,
                              shift=self.sigma_shift)
        noisy = _latent_to_tokens(noise_obs)              # (1,1760,64)
        noisy_a = noise_action                            # (1,48,32)
        self._ensure_graphs(_ar_cache_rows(start))
        graphs = self._graphs.get(_ar_cache_rows(start))
        y = self._ys[:, :, start:start + 2] if start + 2 <= self._ys.shape[2] \
            else self._ys[:, :, -2:]
        self._y_tok.copy_(_latent_to_tokens(y)[0])
        prev = None
        mask = _DIT_STEP_MASK if self.num_inference_steps == 16 else \
            [True] * self.num_inference_steps
        for index in range(self.num_inference_steps):
            vt = float(sched_v.timesteps[index])
            at = float(sched_a.timesteps[index])
            if mask[index]:
                self._x_tok.copy_(noisy[0])
                self._stage_constants(vt, at, start, VT, REG)
                # The action/state register rows live in the shared ``_x``
                # residual slab, and each branch's forward overwrites them
                # in place (the transformer transforms the register too).
                # Upstream re-encodes the register inside every
                # ``_forward_inference`` call, so each CFG branch sees the
                # RAW encoder output; re-stage it before every branch.
                for branch in (0, 1):
                    self._stage_register(noisy_a[0], state[0], at, VT)
                    self._run_forward(VT, _ar_cache_rows(start), REG, branch,
                                      graph=graphs[branch] if graphs else None)
                cond_v = self._vel_v[0].unsqueeze(0)
                uncond_v = self._vel_v[1].unsqueeze(0)
                flow_v = uncond_v + self.cfg_scale * (cond_v - uncond_v)
                flow_a = self._vel_a[0].unsqueeze(0)
                prev = (flow_v, flow_a)
            else:
                flow_v, flow_a = prev
            noisy = sched_v.step(model_output=flow_v, timestep=vt,
                                 sample=noisy, step_index=index,
                                 return_dict=False)[0]
            noisy_a = sched_a.step(model_output=flow_a, timestep=at,
                                   sample=noisy_a, step_index=index,
                                   return_dict=False)[0]
        t3 = time.perf_counter()

        actions = noisy_a[0].float().cpu().numpy()        # (48, 32) normalized
        video_lat = _tokens_to_latent(noisy, 2)
        if start == 1:
            video_lat = torch.cat([self._first_latent, video_lat], dim=2)
        self.current_start_frame = start + 2
        self._timing = {
            "prep_ms": (t1 - t0) * 1e3,
            "prefill_ms": (t2 - t1) * 1e3,
            "denoise_ms": (t3 - t2) * 1e3,
            "total_ms": (time.perf_counter() - t0) * 1e3,
        }
        out = {"actions": actions, "video_latents": video_lat}
        if return_metadata:
            out["_timing"] = dict(self._timing)
            out["start_frame"] = start
            out["cache_rows"] = _ar_cache_rows(start)
        return out

    @torch.no_grad()
    def _encode_image(self, image, height, width):
        """Upstream CLIP + VAE first-frame encode -> (clip, ys, first_latent)."""
        clip = self._image_encoder.encode_image(image)
        image_input = image.transpose(1, 2)
        zeros = torch.zeros(1, 3, _NUM_FRAMES - 1, height, width,
                            dtype=_BF16, device=self.device)
        y = self._vae.encode(torch.cat([image_input, zeros], dim=2), tiled=False)
        num_t, h_lat, w_lat = y.shape[2], y.shape[3], y.shape[4]
        msk = torch.zeros(1, 4, num_t, h_lat, w_lat, dtype=y.dtype,
                          device=self.device)
        msk[:, :, 0:1] = 1
        first = y[:, :, 0:1]
        ys = torch.cat([msk, y], dim=1)
        return clip.to(_BF16), ys.to(_BF16), first.to(_BF16)

    @torch.no_grad()
    def _prefill(self, ref, y, start_frame, f) -> None:
        """Eager t=0 prefill of ``f`` observation frames, both branches."""
        vid_rows = f * FT
        self._x_tok[:vid_rows].copy_(_latent_to_tokens(ref)[0])
        self._y_tok[:vid_rows].copy_(_latent_to_tokens(y)[0])
        self._stage_constants(0.0, 0.0, start_frame, vid_rows, 0)
        for branch in (0, 1):
            self._run_forward(vid_rows, self._cache_rows[branch], 0, branch)
            self._cache_rows[branch] += vid_rows


__all__ = ["DreamzeroTorchFrontendRtxSm90", "HARDWARE", "TARGET_NAME",
           "_latent_to_tokens", "_tokens_to_latent", "_ar_cache_rows"]