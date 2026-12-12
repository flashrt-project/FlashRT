"""FlashRT — RDT2-FM torch frontend bound to Hopper (SM90, H100).

One formal ``(model, hardware)`` integration: RDT2-FM (Qwen2.5-VL-7B
backbone + 14-layer flow-matching action expert) on H100 / SM90, BF16.
The 5-step x 14-layer Euler denoise loop runs as a native pointer
pipeline (``flash_rt.models.rdt2.pipeline_sm90``) captured into 5 CUDA
graphs (one per denoise step; the timestep schedule is deterministic,
so the per-step timestep embedding is baked at capture time).

Scope split (see ``docs/rdt2_sm90.md``):

* upstream RDT2 modules (Apache-2.0, thu-ml/RDT2, imported via
  ``FLASH_RT_RDT2_ROOT`` / ``RDT2_ROOT``) own the one-shot work per
  call: image/instruction preprocessing, the Qwen2.5-VL-7B prefill that
  produces the per-layer K/V cache, and action unnormalize;
* FlashRT owns the hot loop: the flow expert's self-attention,
  cross-attention into the staged VLM K/V cache, adaLN SwiGLU FFNs and
  the Euler updates.

Weight loading is single-copy: the upstream ``RDTInferencer`` is
constructed once, then the FlashRT spec extracts the expert tensors
from ``policy.state_dict()`` via ``DictSource`` (``ToBf16`` is a no-op
on the BF16 checkpoint, so both sides share storage).
``keep_reference=False`` (default) drops the upstream expert blocks
after extraction — the tensors stay alive through the frontend's spec
lists — while the VLM / processor / normalizer remain owned by the
upstream inferencer.

Usage::

    fe = Rdt2TorchFrontendRtxSm90(
        checkpoint_dir, vlm_checkpoint=vlm_dir,
        normalizer_path=normalizer_pt, model_config=cfg_yaml)
    out = fe.infer({"images": {"left_stereo": left, "right_stereo": right},
                    "state": state_20}, "fold the clothes")
    actions = out["actions"]      # (24, 20) unnormalized, cpu fp32

Numerics deltas vs the upstream BF16 reference (quantified in
``docs/rdt2_sm90.md``): fused styled-RMSNorm / gate-residual / Euler
single-rounding vs upstream bf16 intermediate roundings, FA2 vs SDPA
accumulation order, cuBLASLt vs torch GEMM algorithm choice. The
initial noise is seeded per call (upstream draws from the global RNG);
pass the same noise to both paths for parity comparisons.
"""

from __future__ import annotations

import logging
import math
import os
import pathlib
import sys
import time
from typing import Optional

import torch
import torch.nn.functional as F

from flash_rt.executors.torch_weights import DictSource
from flash_rt.executors.weight_loader import WeightLoader
from flash_rt.frontends.torch._rdt2_sm90_spec import build_spec
from flash_rt.hardware.rtx.attn_backend_rdt2 import (
    Rdt2AttnBackend,
    make_rdt2_attention_spec,
)
from flash_rt.models.rdt2.pipeline_sm90 import (
    ACT,
    D,
    H,
    NKV,
    HD,
    NUM_LAYERS,
    T,
    rdt2_step_forward,
)

logger = logging.getLogger(__name__)

HARDWARE = "rtx_sm90"
TARGET_NAME = "SM90 (H100)"

_BF16 = torch.bfloat16

_NUM_STEPS = 5
_FREQ_DIM = 256


def _ensure_rdt2_importable() -> None:
    """Make the RDT2 ``models`` package importable (env-named checkout)."""
    try:
        import models.rdt_inferencer  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        if exc.name != "models":
            raise
    for key in ("FLASH_RT_RDT2_ROOT", "RDT2_ROOT"):
        value = os.environ.get(key)
        if not value:
            continue
        root = pathlib.Path(value).expanduser()
        if (root / "models" / "rdt_inferencer.py").is_file():
            root_s = str(root)
            if root_s not in sys.path:
                sys.path.insert(0, root_s)
            try:
                import models.rdt_inferencer  # noqa: F401
                return
            except ModuleNotFoundError as exc:
                if exc.name != "models":
                    raise
    raise ModuleNotFoundError(
        "Cannot import the RDT2 source package. Add the checkout to "
        "PYTHONPATH or set FLASH_RT_RDT2_ROOT to a thu-ml/RDT2 checkout "
        "containing 'models/rdt_inferencer.py' (Apache-2.0).")


def _step_timesteps(num_steps: int) -> list[float]:
    """Upstream ``conditional_sample`` schedule: bf16 t accumulates 1/N.

    ``timestep = tensor([0.0], bf16); timestep += step_size`` rounds to
    bf16 after every add, so the embedder sees slightly drifted values.
    """
    t = torch.tensor([0.0], dtype=_BF16)
    out = []
    for _ in range(num_steps):
        out.append(float(t.item()))
        t += 1.0 / num_steps
    return out


def _timestep_embedding(t: float, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Upstream ``TimestepEmbedder.timestep_embedding`` for one scalar.

    fp32 sinusoidal (cos first), then a single bf16 round — the exact
    upstream op order. Returns (dim,) bf16 on CPU.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(
            start=0, end=half, dtype=torch.float32) / half)
    args = torch.tensor([t], dtype=torch.float32)[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding.to(_BF16)[0]


def _spec_keys() -> set[str]:
    spec = build_spec()
    keys: set[str] = set()
    for block in spec.blocks:
        for i in range(block.num_layers):
            for item in block.items:
                keys.add(item.key.format(i=i))
    for item in spec.singletons:
        keys.add(item.key)
    return keys


class Rdt2TorchFrontendRtxSm90:
    """RDT2-FM on Hopper (SM90): BF16 flow expert, 5 captured graphs.

    Args:
        checkpoint_dir: RDT2-FM checkpoint directory (the flow expert,
            ``robotics-diffusion-transformer/RDT2-FM``).
        vlm_checkpoint: Qwen2.5-VL-7B backbone checkpoint directory
            (``robotics-diffusion-transformer/RDT2-VQ`` ships the
            fine-tuned VLM used by both RDT2 variants).
        normalizer_path: action normalizer ``.pt``
            (``robotics-diffusion-transformer/RVQActionTokenizer``).
        model_config: the RDT2 deploy config (yaml path or dict), e.g.
            ``configs/rdt/post_train.yaml`` from the RDT2 checkout.
        seed: initial-noise seed (default 42); per-call override in infer.
        keep_reference: keep the upstream expert modules alive (debug /
            reference comparisons). Default False frees the block refs;
            the spec-loaded tensors are unaffected.
        use_cuda_graph: capture the 5 per-step graphs (default True).
            False runs the identical pointer pipeline eagerly.
        max_ctx: VLM K/V slab rows per layer (default 2048).
    """

    HARDWARE = HARDWARE
    TARGET_NAME = TARGET_NAME

    def __init__(
        self,
        checkpoint_dir: str,
        *,
        vlm_checkpoint: str,
        normalizer_path: str,
        model_config,
        seed: int = 42,
        keep_reference: bool = False,
        use_cuda_graph: bool = True,
        max_ctx: int = 2048,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("Rdt2TorchFrontendRtxSm90 requires CUDA")
        cc = torch.cuda.get_device_capability()
        if cc != (9, 0):
            raise RuntimeError(
                f"Rdt2TorchFrontendRtxSm90 is validated on SM90 (H100) "
                f"only; this device reports compute capability {cc}.")
        self.checkpoint_dir = pathlib.Path(checkpoint_dir).expanduser()
        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(f"checkpoint dir not found: {self.checkpoint_dir}")
        self.seed = int(seed)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.max_ctx = int(max_ctx)
        if self.max_ctx < 1:
            raise ValueError("max_ctx must be positive")
        self.device = torch.device("cuda")
        self._graphs: list = []
        self._graph_ctx_len: Optional[int] = None
        self._timing: dict[str, float] = {}

        if isinstance(model_config, (str, pathlib.Path)):
            import yaml
            with open(model_config) as f:
                cfg = yaml.safe_load(f)
        else:
            cfg = dict(model_config)
        self._validate_config(cfg)
        self._cfg = cfg
        self._camera_names = list(cfg["dataset"]["camera_names"])

        t0 = time.perf_counter()
        _ensure_rdt2_importable()
        from models.rdt_inferencer import RDTInferencer

        self._inferencer = RDTInferencer(
            config=cfg,
            pretrained_path=str(self.checkpoint_dir),
            normalizer_path=str(normalizer_path),
            pretrained_vision_language_model_name_or_path=str(vlm_checkpoint),
            device="cuda",
            dtype=_BF16,
        )
        if self._inferencer.policy is None:
            raise RuntimeError(
                "RDTRunner.from_pretrained failed for the RDT2-FM checkpoint")
        self._normalizer = self._inferencer.normalizer

        # ── FlashRT weight extraction (shares storage with the modules) ──
        # reset() wraps the policy in torch.compile; unwrap before reading
        # state_dict so the keys carry no ``_orig_mod.`` prefix.
        policy = self._inferencer.policy
        if hasattr(policy, "_orig_mod"):
            policy = policy._orig_mod
        sd = policy.state_dict()
        covered = _spec_keys()
        expected_unused = {
            f"model.blocks.{i}.{name}"
            for i in range(NUM_LAYERS)
            for name in ("cond_norm.weight", "cross_attn.wkv.weight",
                         "cross_attn.norm_k.weight")}
        unused = set(sd) - covered
        if unused != expected_unused:
            raise ValueError(
                f"RDT2-FM checkpoint structure drift: unexpected keys "
                f"{sorted(unused - expected_unused)}, missing unused keys "
                f"{sorted(expected_unused - unused)}")
        WeightLoader(DictSource(sd), target=self, spec=build_spec()).run()

        self._allocate_buffers()

        import flash_rt.flash_rt_kernels as fvk
        self._fvk = fvk
        self._gemm = fvk.GemmRunner()
        spec = make_rdt2_attention_spec(max_ctx=self.max_ctx)
        self.attn = Rdt2AttnBackend(spec)

        self._build_step_constants()
        self._w = self._weight_ptrs()
        self._bufs = self._buf_ptrs()

        if not keep_reference:
            # Free the upstream expert block modules; the extracted
            # tensors stay alive through self._* spec lists.
            del policy.model.blocks
            self._inferencer.policy = None
            del policy
            torch.cuda.empty_cache()
        self._init_ready = torch.cuda.current_stream(self.device).record_event()
        self._load_seconds = time.perf_counter() - t0
        logger.info("Rdt2TorchFrontendRtxSm90 ready in %.1fs "
                    "(steps=%d seed=%d graphs=%s)",
                    self._load_seconds, _NUM_STEPS, self.seed, self.use_cuda_graph)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_config(cfg) -> None:
        """Hard-assert the RDT2-FM deploy contract this pipeline encodes."""
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(cfg)

        def sel(path, default=None):
            return OmegaConf.select(cfg, path, default=default)

        checks = {
            "common.img_history_size": 1,
            "common.action_chunk_size": H,
            "common.num_cameras": 2,
            "common.action_dim": ACT,
            "common.state_dim": ACT,
            "model.rdt.hidden_size": D,
            "model.rdt.depth": NUM_LAYERS,
            "model.rdt.num_heads": 8,
            "model.rdt.num_kv_heads": NKV,
            "model.rdt.num_register_tokens": T - H,
            "model.rdt.norm_eps": 1e-5,
            "model.rdt.multiple_of": 256,
            "model.rdt.ffn_dim_multiplier": None,
            "model.rdt.use_flash_attn": True,
            "model.act_adaptor": "mlp3x_silu",
            "model.state_adaptor": "mlp3x_silu",
            "model.noise_scheduler.num_inference_timesteps": _NUM_STEPS,
        }
        for path, want in checks.items():
            got = sel(path)
            if got != want:
                raise ValueError(
                    f"RDT2 SM90 pipeline encodes {path}={want!r}; "
                    f"config has {got!r}.")
        selected = sel("model.selected_layers")
        if list(selected or []) != list(range(NUM_LAYERS)):
            raise ValueError(
                f"pipeline encodes selected_layers {list(range(NUM_LAYERS))} "
                f"(expert layer i <-> VLM layer i); config has {selected!r}")
        for key in ("lang_adaptor", "img_adaptor"):
            if sel(f"model.{key}") is not None:
                raise ValueError(
                    f"RDT2-FM consumes the VLM K/V cache directly; "
                    f"model.{key} must be absent, got {sel(f'model.{key}')!r}")

    def _allocate_buffers(self) -> None:
        def bf16(*shape):
            return torch.zeros(*shape, dtype=_BF16, device=self.device)

        self._act = bf16(H, ACT)
        self._act_tmp = bf16(H, D)
        self._act_proj = bf16(H, D)
        self._x = bf16(T, D)
        self._tmp = bf16(T, D)
        self._proj = bf16(T, D)
        self._ff1 = bf16(T, 2816)
        self._ff3 = bf16(T, 2816)
        self._c28 = bf16(T, 2 * D)
        self._state28 = bf16(T, D)
        self._sty_a = bf16(T, 3 * D)
        self._sty_c = bf16(T, 3 * D)
        self._sty_m = bf16(T, 3 * D)
        self._sty_f = bf16(T, 3 * D)
        self._gate = bf16(T, D)
        self._ffin = bf16(T, 4096)
        self._vel = bf16(T, ACT)
        # Bias-free expert linears run through bf16_nt_bias; adding 0.0
        # in the fp32 epilogue is exact identity.
        self._zero_bias = bf16(9 * D)

    def _build_step_constants(self) -> None:
        """Per-step timestep embeddings (torch BF16, eager, upstream order).

        bf16-accumulated t -> fp32 sinusoidal (cos first) -> bf16 ->
        the two-layer embedder MLP, expanded over the 28 sequence rows.
        """
        self._step_consts: list[dict] = []
        for t in _step_timesteps(_NUM_STEPS):
            emb = _timestep_embedding(t, _FREQ_DIM).to(self.device).unsqueeze(0)
            e = F.linear(F.silu(F.linear(emb, self._t0_w, self._t0_b)),
                         self._t2_w, self._t2_b)              # (1, 1024)
            self._step_consts.append({
                "t28": e.expand(T, D).contiguous(),
                "dt": 1.0 / _NUM_STEPS,
            })
        torch.cuda.synchronize()

    def _weight_ptrs(self) -> dict:
        w: dict = {}
        for name in ("n1_w", "sa_q_w", "sa_k_w", "sa_v_w", "sa_o_w",
                     "sa_nq", "sa_nk", "n2_w", "ca_q_w", "ca_o_w", "ca_nq",
                     "n3_w", "ff1_w", "ff2_w", "ff3_w", "ada_w", "ada_b"):
            w[name] = [t.data_ptr() for t in getattr(self, f"_{name}")]
        for name in ("fn_w", "f1_w", "f1_b", "f2_w", "f2_b", "fada_w",
                     "fada_b", "reg", "xpos", "a0_w", "a0_b", "a2_w",
                     "a2_b", "a4_w", "a4_b"):
            w[name] = getattr(self, f"_{name}").data_ptr()
        return w

    def _buf_ptrs(self) -> dict:
        return {name: getattr(self, f"_{name}").data_ptr()
                for name in ("act", "act_tmp", "act_proj", "x", "tmp",
                             "proj", "ff1", "ff3", "c28", "state28",
                             "sty_a", "sty_c", "sty_m", "sty_f", "gate",
                             "ffin", "vel", "zero_bias")}

    def _step_bufs(self, k: int) -> dict:
        b = dict(self._bufs)
        b["t28"] = self._step_consts[k]["t28"].data_ptr()
        return b

    # ------------------------------------------------------------------
    # Context staging
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _encode_context(self, images: list, instruction: str) -> int:
        """Upstream VLM prefill + stage the per-layer K/V cache slabs.

        Returns the cache length. Runs eagerly once per infer(): the
        cache is constant across the 5 denoise steps, and the captured
        graphs read it through the backend's stable slab pointers.
        """
        kv_list, mask = self._inferencer.encode_image_and_instruction(
            images, instruction)
        if not bool(mask.all()):
            raise ValueError(
                "padded VLM attention masks are not supported (batch-1 "
                "deploy contract); got a mask with invalid tokens")
        if len(kv_list) != NUM_LAYERS:
            raise ValueError(
                f"expected {NUM_LAYERS} VLM cache layers, got {len(kv_list)}")
        ctx_len = int(kv_list[0][0].shape[2])
        if ctx_len > self.max_ctx:
            raise ValueError(f"VLM cache length {ctx_len} > max_ctx {self.max_ctx}")
        for i, (k, v) in enumerate(kv_list):
            # (1, n_kv_heads, L, hd) -> (L, n_kv_heads*hd)
            self.attn.cross_k[i, :ctx_len].copy_(
                k[0].transpose(0, 1).reshape(ctx_len, NKV * HD))
            self.attn.cross_v[i, :ctx_len].copy_(
                v[0].transpose(0, 1).reshape(ctx_len, NKV * HD))
        return ctx_len

    @torch.no_grad()
    def _stage_state(self, state) -> None:
        """state_adaptor (mlp3x_silu) + state pos emb, broadcast to 28 rows."""
        proprio = torch.as_tensor(state).reshape(1, 1, ACT).to(
            self.device, dtype=_BF16)
        s = F.linear(proprio, self._s0_w, self._s0_b)
        s = F.linear(F.silu(s), self._s2_w, self._s2_b)
        s = F.linear(F.silu(s), self._s4_w, self._s4_b)
        s = s + self._spos                                  # (1, 1, 1024)
        self._state28.copy_(s.reshape(1, D).expand(T, D))

    # ------------------------------------------------------------------
    # Graph capture
    # ------------------------------------------------------------------

    def _ensure_graphs(self, ctx_len: int) -> None:
        """Capture the 5 per-step graphs for this VLM cache length.

        The K/V slabs are rewritten per infer(), so a graph is only
        valid for the ctx_len baked into its FA2 calls: a new ctx_len
        evicts the previous capture. Capture records without executing;
        the eager warmup runs on the side stream first so cuBLASLt/FA2
        lazy state exists before capture.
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
                rdt2_step_forward(
                    self._fvk, self._gemm, self._step_bufs(0), self._w,
                    self.attn, dt=self._step_consts[0]["dt"],
                    ctx_len=ctx_len, stream=sh)
        side.synchronize()
        graphs = []
        for k in range(_NUM_STEPS):
            c = self._step_consts[k]
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=side):
                rdt2_step_forward(
                    self._fvk, self._gemm, self._step_bufs(k), self._w,
                    self.attn, dt=c["dt"], ctx_len=ctx_len, stream=sh)
            graphs.append(g)
        self._graphs = graphs
        self._graph_ctx_len = ctx_len
        torch.cuda.synchronize()
        logger.info("captured %d denoise graphs (ctx_len=%d)", len(graphs), ctx_len)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def calibrate(self, observation: dict, instruction: str) -> dict:
        """Warm the kernels and capture the graphs: one full infer()."""
        return self.infer(observation, instruction)

    @torch.no_grad()
    def infer(self, observation: dict, instruction: str, *,
              seed: Optional[int] = None,
              return_metadata: bool = False) -> dict:
        """One action chunk: (24, 20) unnormalized actions (cpu fp32).

        Args:
            observation: ``{"images": {cam_name: RGB array (H,W,3)},
                "state": array-like(20)}`` — cameras keyed by the
                config's ``camera_names`` order.
            instruction: language instruction string.
            seed: initial-noise seed override (default: frontend seed).
            return_metadata: attach ``_timing`` (context/noise/denoise ms).
        """
        if set(observation["images"].keys()) != set(self._camera_names):
            raise ValueError(
                f"expected cameras {self._camera_names}, "
                f"got {sorted(observation['images'].keys())}")
        images = [observation["images"][c] for c in self._camera_names]
        request_stream = torch.cuda.current_stream(self.device)
        request_stream.wait_event(self._init_ready)
        t0 = time.perf_counter()

        # ── VLM prefill + K/V staging + state (eager, upstream) ──
        ctx_len = self._encode_context(images, instruction)
        self._stage_state(observation["state"])
        self._ensure_graphs(ctx_len)
        t1 = time.perf_counter()

        # ── seeded initial noise (upstream draws from the global RNG) ──
        sd = self.seed if seed is None else int(seed)
        gen = torch.Generator(device=self.device).manual_seed(sd)
        act = torch.randn(1, H, ACT, device=self.device, dtype=_BF16,
                          generator=gen)
        self._act.copy_(act[0])
        request_stream.synchronize()
        t2 = time.perf_counter()

        # ── the hot loop: 5 graph replays (or eager) ──
        if self._graphs:
            for g in self._graphs:
                g.replay()
        else:
            for k in range(_NUM_STEPS):
                rdt2_step_forward(
                    self._fvk, self._gemm, self._step_bufs(k), self._w,
                    self.attn, dt=self._step_consts[k]["dt"],
                    ctx_len=ctx_len, stream=request_stream.cuda_stream)
        request_stream.synchronize()
        t3 = time.perf_counter()

        # Upstream readout: fp32 cpu, then action unnormalize.
        nsample = self._act.float().cpu().unsqueeze(0)
        trajectory = self._normalizer["action"].unnormalize(nsample)
        self._timing = {
            "context_ms": (t1 - t0) * 1e3,
            "noise_ms": (t2 - t1) * 1e3,
            "denoise_ms": (t3 - t2) * 1e3,
            "total_ms": (time.perf_counter() - t0) * 1e3,
        }
        out = {"actions": trajectory.squeeze(0)}
        if return_metadata:
            out["_timing"] = dict(self._timing)
            out["ctx_len"] = ctx_len
        return out


__all__ = ["Rdt2TorchFrontendRtxSm90", "HARDWARE", "TARGET_NAME"]