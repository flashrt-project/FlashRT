"""FlashRT -- GROOT N1.7 FP8 torch frontend for RTX (SM120 / SM89).

Framework-conforming FP8 path for GROOT N1.7 on RTX. The whole VLM backbone
(ViT / DeepStack / LLM / VL self-attn) runs through FlashRT FP8 kernels via the
SM120-safe descale pattern in :mod:`flash_rt.models.groot_n17.pipeline_rtx_fp8`
(``fp8_descale_fp16`` + separate bias/GELU — the fused cuBLAS FP8 epilogue is
unsupported on SM120). No PyTorch matmul touches the serving feature path.

Activation scales follow the FlashRT calibration convention (docs/calibration.md):
weight scales are baked at load; activation scales are calibrated once and
cached to disk (``~/.flash_rt/calibration/<hash>_n17_Se<N>.json``). On a warm
``set_prompt`` the cache is loaded and the backbone runs FP8 kernels only — the
torch reference shadow runs only on a cold cache miss (or an explicit
``calibrate()``), purely to extract activation amax, never as the inference
backbone.

The action head (state/action encoders, the 32-layer DiT, output proj, decoder)
is never FP8-quantized; its dtype is inherited from the base frontend. Two thin
classes pair the shared FP8 backbone with the two action-head dtypes:

  * :class:`GrootN17TorchFrontendRtxFP8`       — bf16 DiT (Thor-parity dtype)
  * :class:`GrootN17TorchFrontendRtxFP8FP16DiT` — fp16 DiT (RTX-native dtype)

Additive: this module only adds new classes; it does not modify the bf16 or
full-FP16 frontends, the calibration shadow, or any kernel.
"""

from __future__ import annotations

import os
import warnings

import torch

from flash_rt.frontends._fp8_layout import fp8_runner, out_slice, select_fp8_layout, to_nk
from flash_rt.frontends.torch.groot_n17_rtx import GrootN17TorchFrontendRtx
from flash_rt.frontends.torch.groot_n17_rtx_fp16 import GrootN17TorchFrontendRtxFP16

_FP16 = torch.float16
_U8 = torch.uint8


def _fused_backbone_available(fvk) -> bool:
    """SM120 builds carry the fused FP8 prefill producers (fp8_* bindings) and
    the FA2 causal GQA entry; FLASHRT_GROOT_N17_BB_FUSED=0 keeps the unfused
    reference sequence."""
    if os.environ.get("FLASHRT_GROOT_N17_BB_FUSED", "1") == "0":
        return False
    if not hasattr(fvk, "fp8_residual_norm_quant"):
        return False
    try:
        from flash_rt import flash_rt_fa2 as fa2
    except ImportError:
        return False
    return hasattr(fa2, "fwd_bf16_causal")


def _amax_keys():
    """The backbone's calibration maxima by name (imported where needed, as the calibration is)."""
    from flash_rt.models.groot_n17.calibration import AMAX_KEYS

    return AMAX_KEYS


def _signature_with_options(cls):
    """The constructor signature of ``cls``: its base frontend's (the first
    class after the mixin that defines ``__init__``) and the mixin's
    keyword-only options."""
    import inspect

    mro = cls.__mro__
    base = next(k for k in mro[mro.index(_GrootN17FP8BackboneMixin) + 1:] if "__init__" in vars(k))
    params = list(inspect.signature(base.__init__).parameters.values())[1:]
    own = [p for p in inspect.signature(_GrootN17FP8BackboneMixin.__init__).parameters.values()
           if p.kind is p.KEYWORD_ONLY]
    rest = [p for p in params if p.kind is p.VAR_KEYWORD]
    params = [p for p in params if p.kind is not p.VAR_KEYWORD]
    return inspect.Signature(params + [p for p in own if p.name not in {q.name for q in params}] + rest)


def _on_sm120(hardware) -> bool:
    if hardware is not None:
        return str(hardware).startswith("rtx_sm12")
    try:
        return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12
    except Exception:
        return False


class _GrootN17FP8BackboneMixin:
    """set_prompt + FP8 kernel backbone + disk-cached activation scales.

    Mixed in front of a DiT-bearing base frontend (bf16 or fp16). Overrides
    ``set_prompt`` to (1) resolve activation scales from the calibration cache
    or a one-time shadow calibration, then (2) produce ``_backbone_features``
    through FP8 kernels. Everything downstream (DiT cross-KV, graph capture,
    infer) is inherited from the base.
    """

    # The backbone's FP8 weights (loaded [K, N]); on the "nk" layout they are
    # kept [N, K] (flash_rt.frontends._fp8_layout).
    _FP8_BACKBONE_LISTS = ("_vit_qkv_w", "_vit_o_w", "_vit_fc1_w", "_vit_fc2_w", "_llm_qkv_w", "_llm_o_w",
                           "_llm_gate_w", "_llm_up_w", "_llm_down_w", "_vlsa_q_w", "_vlsa_k_w", "_vlsa_v_w",
                           "_vlsa_o_w", "_vlsa_fc1_w", "_vlsa_fc2_w")

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # A class constructed through this mixin's __init__ shows the base
        # frontend's parameters and this mixin's options: callers that
        # forward options by the signature (flash_rt.load_model) pass
        # embodiment_tag and the rest as they do to the base. A class with an
        # __init__ of its own keeps its own signature.
        if cls.__init__ is _GrootN17FP8BackboneMixin.__init__:
            cls.__signature__ = _signature_with_options(cls)
        else:
            cls.__signature__ = None

    def __init__(self, *args, fp8_layout=None, image_embeds_from_pixels=False, **kwargs):
        super().__init__(*args, **kwargs)
        # Opt-in: a frame's image embeddings made in the backbone graph from
        # its pixel_values (the ViT and the merger in the graph); otherwise
        # pixel_values in a frame is not read and the image rows come with
        # it (pixel_features, llm_input_embeds).
        self._image_embeds_from_pixels = bool(image_embeds_from_pixels)
        # The FP8 weight layout: "kn" (weights [K, N]) unless asked for "nk" or
        # on SM120 with a cuBLASLt that has no FP8 kernels for [K, N] weights
        # (cuBLASLt 12, the CUDA 12.8 wheels); on "nk" the backbone's and the
        # DiT's FFN-up FP8 weights are kept [N, K] and the GEMM runner runs
        # the [N, K] entry for them (the _gemm property).
        hardware = getattr(self, "hardware", None)
        kernels = None
        if fp8_layout is None and _on_sm120(hardware):
            import flash_rt.flash_rt_kernels as kernels
        self.fp8_layout = select_fp8_layout(hardware, fp8_layout, kernels=kernels)
        self._fp8_backbone_nk = self.fp8_layout == "nk"
        if self._fp8_backbone_nk:
            import flash_rt.flash_rt_kernels as kernels
            if not hasattr(kernels.GemmRunner, "fp8_nt_dev_fp16"):
                raise RuntimeError("the FP8 'nk' layout needs GemmRunner.fp8_nt_dev_fp16, which this build has not")
            for name in self._FP8_BACKBONE_LISTS:
                weights = getattr(self, name)
                for i, w in enumerate(weights):
                    weights[i] = to_nk(w)
            for j in range(3):
                for part in ("fc1", "fc2"):
                    name = f"_dsm{j}_{part}_w"
                    setattr(self, name, to_nk(getattr(self, name)))
        # What is derived from the weights once loaded, made on first use
        # (the merger's and the ViT's FP16 weights).
        self._derived = {}
        # The ViT that makes the image rows runs FP16: on FP8 its 24 layers
        # put the merged rows ~15% (relative) off an FP32 tower, against
        # ~0.5% on FP16. FLASHRT_GROOT_N17_IMAGE_PATH=fp8 keeps the FP8 ViT.
        self._image_path_fp16 = os.environ.get("FLASHRT_GROOT_N17_IMAGE_PATH", "fp16") != "fp8"

    @property
    def _gemm(self):
        """The GEMM runner, as the FP8 weight layout has it (a plain runner on
        "kn"; on "nk" its [K, N] FP8 entries run their [N, K] twins)."""
        runner = self.__dict__.get("_gemm_runner")
        if runner is None:
            raise AttributeError("_gemm")
        return fp8_runner(runner, getattr(self, "fp8_layout", "kn"))

    @_gemm.setter
    def _gemm(self, runner):
        self.__dict__["_gemm_runner"] = getattr(runner, "runner", runner)

    # ── Calibration cache (load side; save side is inherited from Thor) ──
    def _load_calibration_cache(self) -> "dict | None":
        if getattr(self, "_weights_mapping", None) is not None:
            return None                     # the cache is keyed by the checkpoint's files, not by these weights
        import json
        from flash_rt.core.quant.calibrator import _checkpoint_hash, CACHE_DIR

        try:
            ckpt_hash = _checkpoint_hash(self.checkpoint_path)
        except Exception:
            return None
        cache_path = CACHE_DIR / f"{ckpt_hash}_n17_Se{self.Se}.json"
        if not cache_path.exists():
            return None
        try:
            with open(cache_path) as f:
                data = json.load(f)
        except Exception:
            return None
        if data.get("ckpt_hash") != ckpt_hash:
            return None
        if int(data.get("Se", -1)) != int(self.Se):
            return None
        if int(data.get("embodiment_id", -1)) != int(self._embodiment_id):
            return None
        return data

    @staticmethod
    def _cache_to_stage_dicts(data: dict):
        out_vit = {k: data[k] for k in
                   ("vit_act_qkv", "vit_act_o", "vit_act_fc1", "vit_act_fc2")}
        out_ds = {k: data[k] for k in
                  ("deepstack_act_fc1", "deepstack_act_fc2")}
        out_llm = {k: data[k] for k in
                   ("llm_act_qkv", "llm_act_o", "llm_act_gateup", "llm_act_down")}
        out_vlsa = {k: data[k] for k in
                    ("vlsa_act_qkv", "vlsa_act_o", "vlsa_act_fc1", "vlsa_act_fc2")}
        return out_vit, out_ds, out_llm, out_vlsa

    def _ensure_act_scales(self, aux: dict) -> None:
        """Populate ``self._<stage>_act_<point>_dev`` device scalars.

        Warm path (cache hit): bake from disk, no torch. Cold path (miss):
        run the torch shadow ONCE to extract amax, bake, and persist — this
        is one-time calibration, not the serving feature path.

        With the image embeddings made here (``pixel_values`` in ``aux``) the
        shadow runs on what the graph computes: the patch embedding of the
        pixels, the whole ViT, and an LLM input whose image rows are the
        merger's output; the disk cache, which does not know which input a
        set of scales came from, is neither read nor written.
        """
        if getattr(self, "_own_image_embeds", False):
            self._calibrate_own_image_embeds(aux)
            return
        cached = self._load_calibration_cache()
        if cached is not None:
            self._bake_calibration(*self._cache_to_stage_dicts(cached))
            # Warm path: the FP8 backbone runs on FP8 weights, so the fp16
            # shadow weights (loaded at construction for cold calibration)
            # are dead — free them.
            if hasattr(self, "_fp16_shadow_weights"):
                del self._fp16_shadow_weights
                torch.cuda.empty_cache()
            return

        from flash_rt.models.groot_n17 import calibration as cal

        if not hasattr(self, "_fp16_shadow_weights"):
            self._load_fp16_shadow_weights()
        device = self.device
        out_vit = cal.calibrate_vit(
            self, aux["pixel_features"].to(device).float(),
            self._vit_cos.float(), self._vit_sin.float(),
            num_views=self._num_vit_views)
        out_ds = cal.calibrate_deepstack(self, out_vit["deepstack_taps"])
        out_llm = cal.calibrate_llm(
            self, aux["llm_input_embeds"].to(device).float(),
            self._mrope_cos.float(), self._mrope_sin.float(),
            self._visual_pos_masks, out_ds["features"])
        out_vlsa = cal.calibrate_vlsa(self, out_llm["llm_final"])
        self._bake_calibration(out_vit, out_ds, out_llm, out_vlsa)
        self._save_calibration_cache(out_vit, out_ds, out_llm, out_vlsa)
        if hasattr(self, "_fp16_shadow_weights"):
            del self._fp16_shadow_weights
            torch.cuda.empty_cache()

    def _calibrate_own_image_embeds(self, aux: dict) -> None:
        self._bake_calibration(*self._cache_to_stage_dicts(self._measure_own_amax(aux)))
        self._settle_shadow()

    def _measure_own_amax(self, aux: dict) -> dict:
        """The backbone's FP8 activation maxima on one frame whose image rows
        are made here: the shadow (FP16 weights, FP32 math) over the patch
        embedding of the pixels, the ViT, the merger's rows in the LLM input,
        the LLM and the VL self-attention. Reads no prompt state, so it can
        run on any layout."""
        from flash_rt.models.groot_n17 import calibration as cal

        lay = self._layout(aux)
        if not hasattr(self, "_fp16_shadow_weights"):
            self._load_fp16_shadow_weights()
        self._use_merger_fp16()
        pe_w, pe_b = self._patch_embed_fp16()
        pv = torch.as_tensor(aux["pixel_values"]).to(self.device).reshape(lay["S_vit"], 1536).to(_FP16)
        features = (pv @ pe_w + pe_b) + lay["pe_pos"]
        out_vit = cal.calibrate_vit(
            self, features.float(), lay["vit_cos"].float(), lay["vit_sin"].float(),
            num_views=lay["num_vit_views"])
        out_ds = cal.calibrate_deepstack(self, out_vit["deepstack_taps"])
        llm_input = lay["llm_base"].float().clone()
        llm_input[lay["visual_pos_masks"]] = self._merge_image_rows(out_vit["vit_final"]).float()
        out_llm = cal.calibrate_llm(
            self, llm_input[None], lay["mrope_cos"].float(), lay["mrope_sin"].float(),
            lay["visual_pos_masks"], out_ds["features"])
        out_vlsa = cal.calibrate_vlsa(self, out_llm["llm_final"])
        merged = {**out_vit, **out_ds, **out_llm, **out_vlsa}
        return {k: [float(v) for v in merged[k]] for k in _amax_keys()}

    def _settle_shadow(self) -> None:
        """Once the backbone is calibrated: keep the ViT's FP16 weights for
        the image path and free the rest of the calibration shadow."""
        shadow = self.__dict__.pop("_fp16_shadow_weights", None)
        if shadow is None:
            return
        if self._image_path_fp16 and "vit_fp16" not in self._derived:
            self._derived["vit_fp16"] = {k: v for k, v in shadow.items() if k[0] == "vit"}
        del shadow
        torch.cuda.empty_cache()

    def _vit_fp16(self) -> dict:
        if "vit_fp16" not in self._derived:
            self._load_fp16_shadow_weights()
            self._settle_shadow()
        return self._derived["vit_fp16"]

    # ── The image embeddings, made here ───────────────────────────────────
    def _patch_embed_fp16(self):
        if "patch_embed" not in self._derived:
            self._derived["patch_embed"] = (
                self._patch_embed_w.reshape(1024, 1536).t().contiguous().to(_FP16),
                self._patch_embed_b.to(_FP16).contiguous())
        return self._derived["patch_embed"]

    def _use_merger_fp16(self) -> None:
        """The merger's FP16 weights on this frontend (loaded once)."""
        from flash_rt.frontends.torch.groot_n17_thor_fp8 import GrootN17TorchFrontendThorFP8 as _Thor

        names = ("_mg_fc1_w", "_mg_fc1_b", "_mg_fc2_w", "_mg_fc2_b")
        if "merger" not in self._derived:
            _Thor._load_merger_fp16(self)
            self._derived["merger"] = tuple(getattr(self, n) for n in names)
        for n, t in zip(names, self._derived["merger"]):
            setattr(self, n, t)

    def _layout(self, aux: dict) -> dict:
        """What a prompt fixes: its length, the M-RoPE and ViT rope tables,
        the image positions and the views' grid; with pixel values, the
        grid's position table and the LLM input's text rows (from
        ``input_ids`` through the embedding table, or the given
        ``llm_input_embeds``; the image rows are the merger's every frame)."""
        from flash_rt.frontends.torch.groot_n17_thor_fp8 import GrootN17TorchFrontendThorFP8 as _Thor
        from flash_rt.models.groot_n17.calibration import build_vit_rope_tables

        dev = self.device
        own = "pixel_values" in aux
        grid_thw = [tuple(int(x) for x in row) for row in aux["grid_thw"].tolist()]
        vit_cos, vit_sin = build_vit_rope_tables(
            grid_thw, head_dim=64, theta=10000.0, spatial_merge_size=2,
            device=dev)
        lay = {
            "own": own,
            "Se": int(aux["input_ids"].shape[-1] if own and "input_ids" in aux
                      else aux["llm_input_embeds"].shape[1]),
            "mrope_cos": aux["rope_cos"][0].to(dev).half().contiguous(),
            "mrope_sin": aux["rope_sin"][0].to(dev).half().contiguous(),
            "vit_cos": vit_cos, "vit_sin": vit_sin,
            "num_vit_views": len(grid_thw),
            "S_vit": sum(int(t * h * w) for t, h, w in grid_thw),
            "visual_pos_masks": aux["visual_pos_masks"][0].to(dev),
        }
        if own:
            lay["pe_pos"] = _Thor._fast_pos_embed_interpolate(
                self, aux["grid_thw"].tolist()).to(_FP16).contiguous()
            if "input_ids" in aux:
                ids = torch.as_tensor(aux["input_ids"]).reshape(-1).to(device=dev, dtype=torch.long)
                base = self._embed_tokens_w.to(dev)[ids]
            else:
                base = torch.as_tensor(aux["llm_input_embeds"]).to(dev).reshape(lay["Se"], 2048)
            lay["llm_base"] = base.to(_FP16).contiguous()
        return lay

    def _merge_image_rows(self, vit_final) -> "torch.Tensor":
        """The ViT's last hidden (S_vit, 1024) -> the image rows of the LLM
        input (S_vit / 4, 2048): LayerNorm over the ViT width, 4:1 spatial
        merge, fc1 + GELU, fc2 (FP32 math on the FP16 weights)."""
        x = torch.nn.functional.layer_norm(
            vit_final.float(), (1024,), self._merger_norm_w.float(), self._merger_norm_b.float(), 1e-6)
        x = x.reshape(-1, 4096)
        x = torch.nn.functional.gelu(x @ self._mg_fc1_w.float() + self._mg_fc1_b.float())
        return x @ self._mg_fc2_w.float() + self._mg_fc2_b.float()

    def calibrate(self, *args, **kwargs):
        if self._image_embeds_from_pixels:
            raise NotImplementedError(
                "calibrate() measures on frames' pixel_features and llm_input_embeds; with "
                "image_embeds_from_pixels=True the backbone is calibrated on the set_prompt frame")
        return super().calibrate(*args, **kwargs)

    # ── set_prompt: activation-scale calibration + FP8 kernel backbone ──
    def set_prompt(self, *, aux: dict, prompt: str | None = None) -> None:
        if hasattr(self, "_backbone_features"):
            raise RuntimeError(
                "set_prompt() after prompt init is not supported; construct a "
                "new frontend instance for a new prompt")
        if not self._image_embeds_from_pixels and "pixel_values" in aux:
            aux = {key: value for key, value in aux.items() if key != "pixel_values"}

        # Image embeddings made here when the frame arrives as pixel values
        # (image_embeds_from_pixels; the image rows of the LLM input are then
        # the merger's output, so a frame is pixel_values alone); else taken
        # from llm_input_embeds.
        own = "pixel_values" in aux
        if own:
            import flash_rt.flash_rt_kernels as _fvk_mod
            if not _fused_backbone_available(_fvk_mod):
                raise RuntimeError("pixel_values input needs the fused FP8 backbone kernels in this build")
            if getattr(self, "_BB_NVFP4_STAGES", ()):
                raise RuntimeError("the NVFP4 backbone stages (FLASHRT_GROOT_N17_BB_NVFP4) take image embeddings, "
                                   "not pixel values")
        lay = self._layout(aux)
        self._prompt = prompt
        self._own_image_embeds = own
        self.Se = lay["Se"]
        self._mrope_cos, self._mrope_sin = lay["mrope_cos"], lay["mrope_sin"]
        self._vit_cos, self._vit_sin = lay["vit_cos"], lay["vit_sin"]
        self._num_vit_views = lay["num_vit_views"]
        self._S_vit = lay["S_vit"]
        self._visual_pos_masks = lay["visual_pos_masks"]
        self._backbone_graph_contract = self._snapshot_backbone_graph_contract(aux)
        if own:
            self._pe_w, self._pe_b = self._patch_embed_fp16()
            self._pe_pos = lay["pe_pos"]
            self._use_merger_fp16()
            self._llm_base_embeds = lay["llm_base"]

        # ── Activation scales: warm cache load (no torch) or one-time shadow ──
        self._ensure_act_scales(aux)

        # ── FP8 KERNEL backbone (no torch matmul on the feature path) ──
        self._backbone_features = self._run_kernel_backbone_fp8(aux).half()

        try:
            self._warmup_infer()
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"set_prompt warmup failed (non-fatal): {e!r}")
        self.latency_records.clear()

    def infer(
        self,
        state_normalized: torch.Tensor,
        *,
        aux: dict | None = None,
        initial_noise: torch.Tensor | None = None,
        num_inference_timesteps: int = 4,
        action_horizon: int = 40,
        num_timestep_buckets: int = 1000,
        use_dit_graph: bool = True,
    ) -> torch.Tensor:
        """Run the backbone graph for fresh inputs, then the action graph.

        Omitting ``aux`` preserves the original set-prompt backbone path and
        does not capture or replay the optional backbone CUDA Graph.
        """
        if aux is not None:
            self._validate_backbone_graph_contract(aux)
            if not hasattr(self, "_kbb_graph"):
                self._capture_backbone_graph()
            self._backbone_features = self.run_backbone_graph(aux)
        return super().infer(
            state_normalized,
            initial_noise=initial_noise,
            num_inference_timesteps=num_inference_timesteps,
            action_horizon=action_horizon,
            num_timestep_buckets=num_timestep_buckets,
            use_dit_graph=use_dit_graph,
        )

    @staticmethod
    def _snapshot_backbone_graph_contract(aux: dict) -> dict:
        """Record metadata baked into the fixed-shape backbone graph."""
        if "pixel_values" in aux:
            # with input_ids the text rows are read per frame (any prompt of
            # the layout); else the llm_input_embeds' text rows are fixed
            per_frame = ("pixel_values", "input_ids") if "input_ids" in aux else ("pixel_values",)
            text = () if "input_ids" in aux else ("llm_input_embeds",)
        else:
            per_frame, text = ("pixel_features", "llm_input_embeds"), ()
        required = per_frame + text + ("grid_thw", "visual_pos_masks", "rope_cos", "rope_sin")
        missing = [name for name in required if name not in aux]
        if missing:
            raise ValueError(
                "backbone aux is missing required keys: " + ", ".join(missing))

        def snapshot(name):
            source = torch.as_tensor(aux[name])
            return {
                "value": source.detach().cpu().clone(),
                "source": source,
                "version": getattr(source, "_version", None),
                "validated_source": None,
                "validated_version": None,
            }

        return {
            "per_frame_shapes": {name: tuple(aux[name].shape) for name in per_frame},
            "grid_thw": snapshot("grid_thw"),
            "visual_pos_masks": snapshot("visual_pos_masks"),
            "rope_cos": snapshot("rope_cos"),
            "rope_sin": snapshot("rope_sin"),
        }

    def _validate_backbone_graph_contract(self, aux: dict) -> None:
        """Reject fresh inputs whose graph-owned metadata changed."""
        expected = self._backbone_graph_contract
        for name, shape in expected["per_frame_shapes"].items():
            if name not in aux:
                raise ValueError(f"backbone aux is missing required key: {name}")
            actual = tuple(aux[name].shape)
            if actual != shape:
                raise ValueError(
                    f"backbone graph requires {name} shape {shape}, got {actual}")

        for name in ("grid_thw", "visual_pos_masks", "rope_cos", "rope_sin"):
            if name not in aux:
                raise ValueError(f"backbone aux is missing required key: {name}")
            source = torch.as_tensor(aux[name])
            version = getattr(source, "_version", None)
            entry = expected[name]
            if ((source is entry["source"] and version == entry["version"])
                    or (source is entry["validated_source"]
                        and version == entry["validated_version"])):
                continue
            actual = source.detach().cpu()
            reference = entry["value"]
            if actual.dtype != reference.dtype or not torch.equal(actual, reference):
                raise ValueError(
                    f"backbone graph requires {name} to match the set_prompt() "
                    "metadata; construct a new frontend for a changed structure")
            # Keep the most recently validated metadata tensors alive. Repeated
            # observations normally reuse them, so identity + PyTorch's mutation
            # version avoids a host tensor comparison on the steady-state path.
            entry["validated_source"] = source
            entry["validated_version"] = version

    # ── FP8 kernel backbone: ViT → DeepStack → LLM → vlln → VL-self-attn ──
    def _run_kernel_backbone_fp8(self, aux: dict) -> "torch.Tensor":
        import flash_rt.flash_rt_kernels as fvk
        if _fused_backbone_available(fvk):
            return self._run_kernel_backbone_fp8_fused(aux)
        from flash_rt.models.groot_n17 import pipeline_rtx_fp8 as P
        from flash_rt.hardware.rtx.attn_backend_groot_n17_backbone import (
            RtxGrootN17BackboneAttn,
        )

        if not hasattr(self, "_gemm"):
            self._fvk = fvk
            self._gemm = fvk.GemmRunner()
        gemm, fvkm = self._gemm, self._fvk
        dev = self.device
        Sv, nv, Se = self._S_vit, self._num_vit_views, self.Se

        keep: list = []
        self._kbb_keep = keep

        def K(t):
            keep.append(t)
            return t

        def buf(*shape):
            return K(torch.empty(*shape, dtype=_FP16, device=dev))

        def buf8(*shape):
            return K(torch.empty(*shape, dtype=_U8, device=dev))

        def wsc(val):
            """Upload a host weight scale to a device fp32 scalar; keep ref."""
            t = K(torch.tensor([float(val)], dtype=torch.float32, device=dev))
            return t.data_ptr()

        def adv(dev_list):
            """Device act-scale scalar tensors → list of int ptrs."""
            return [t.data_ptr() for t in dev_list]

        attn = RtxGrootN17BackboneAttn(
            num_vit_views=nv, vit_seq=Sv, llm_seq=Se, vl_self_attn_seq=Se,
            device=dev)
        self._kbb_attn = attn

        # ═══ ViT (24L) ═══
        vit_h = buf(Sv, 1024)
        vit_h.copy_(aux["pixel_features"].to(dev).half().reshape(Sv, 1024))
        vit_bufs = {"h": vit_h.data_ptr(), "xn": buf(Sv, 1024).data_ptr(),
                    "xn_fp8": buf8(Sv, 1024).data_ptr(),
                    "o_proj_out": buf(Sv, 1024).data_ptr(),
                    "fc1_out": buf(Sv, 4096).data_ptr(),
                    "fc1_fp8": buf8(Sv, 4096).data_ptr()}
        vw = {k: [] for k in (
            "norm1_w", "norm1_b", "norm2_w", "norm2_b", "q_w", "q_b",
            "k_w", "k_b", "v_w", "v_b", "o_w", "o_b", "fc1_w", "fc1_b",
            "fc2_w", "fc2_b", "q_ws", "k_ws", "v_ws", "o_ws", "fc1_ws", "fc2_ws")}
        vw["cos"] = self._vit_cos.data_ptr()
        vw["sin"] = self._vit_sin.data_ptr()
        for li in range(24):
            qkv = self._vit_qkv_w[li]               # fp8 (1024, 3072) [K, 3N] ([3N, K] on nk)
            b = self._vit_qkv_b[li]                  # (3072,)
            q = K(out_slice(qkv, self.fp8_layout, 0, 1024)); kk = K(out_slice(qkv, self.fp8_layout, 1024, 2048))
            v = K(out_slice(qkv, self.fp8_layout, 2048, 3072))
            qb = K(b[:1024].contiguous()); kb = K(b[1024:2048].contiguous())
            vb = K(b[2048:].contiguous())
            qkv_ws = wsc(self._vit_alpha[li * 4 + 0])
            vw["norm1_w"].append(self._vit_ln1_w[li].data_ptr())
            vw["norm1_b"].append(self._vit_ln1_b[li].data_ptr())
            vw["norm2_w"].append(self._vit_ln2_w[li].data_ptr())
            vw["norm2_b"].append(self._vit_ln2_b[li].data_ptr())
            vw["q_w"].append(q.data_ptr()); vw["q_b"].append(qb.data_ptr())
            vw["k_w"].append(kk.data_ptr()); vw["k_b"].append(kb.data_ptr())
            vw["v_w"].append(v.data_ptr()); vw["v_b"].append(vb.data_ptr())
            vw["q_ws"].append(qkv_ws); vw["k_ws"].append(qkv_ws); vw["v_ws"].append(qkv_ws)
            vw["o_w"].append(self._vit_o_w[li].data_ptr())
            vw["o_b"].append(self._vit_o_b[li].data_ptr())
            vw["o_ws"].append(wsc(self._vit_alpha[li * 4 + 1]))
            vw["fc1_w"].append(self._vit_fc1_w[li].data_ptr())
            vw["fc1_b"].append(self._vit_fc1_b[li].data_ptr())
            vw["fc1_ws"].append(wsc(self._vit_alpha[li * 4 + 2]))
            vw["fc2_w"].append(self._vit_fc2_w[li].data_ptr())
            vw["fc2_b"].append(self._vit_fc2_b[li].data_ptr())
            vw["fc2_ws"].append(wsc(self._vit_alpha[li * 4 + 3]))
        vit_scales = {
            "act_qkv": adv(self._vit_act_qkv_dev), "act_o": adv(self._vit_act_o_dev),
            "act_fc1": adv(self._vit_act_fc1_dev), "act_fc2": adv(self._vit_act_fc2_dev)}

        tap_layers = (5, 11, 17)
        tap_bufs = {l: buf(Sv, 1024) for l in tap_layers}
        scell = [0]
        self._kbb_scell = scell

        def mk_cb(l):
            def cb(h_ptr):
                fvkm.gpu_copy(
                    tap_bufs[l].data_ptr(), int(h_ptr), Sv * 1024 * 2, scell[0])
            return cb
        dcap = [mk_cb(l) for l in tap_layers]

        # Only the DeepStack taps leave the ViT on this path (the LLM input
        # embeddings arrive in aux), so the layers after the last tap are
        # skipped: their output has no consumer.
        vit_layers = range(tap_layers[-1] + 1)
        P.qwen3vl_vit_forward(
            gemm=gemm, fvk=fvkm, bufs=vit_bufs, weights=vw, scales_dev=vit_scales,
            dims={"S": Sv, "D": 1024, "NH": 16, "HD": 64,
                  "ff_inner": 4096, "Sper_view": Sv // nv},
            attn=attn, layers_subset=vit_layers, deepstack_taps=tap_layers,
            deepstack_capture=dcap)

        # ═══ DeepStack (3 mergers) ═══
        Nout = Sv // 4
        ds_out = [buf(Nout, 2048) for _ in range(3)]
        dsw = {k: [] for k in ("norm_w", "norm_b", "fc1_w", "fc1_b",
                                "fc2_w", "fc2_b", "fc1_ws", "fc2_ws")}
        for j in range(3):
            dsw["norm_w"].append(getattr(self, f"_dsm{j}_norm_w").data_ptr())
            dsw["norm_b"].append(getattr(self, f"_dsm{j}_norm_b").data_ptr())
            dsw["fc1_w"].append(getattr(self, f"_dsm{j}_fc1_w").data_ptr())
            dsw["fc1_b"].append(getattr(self, f"_dsm{j}_fc1_b").data_ptr())
            dsw["fc1_ws"].append(wsc(self._dsm_alpha[j * 2 + 0]))
            dsw["fc2_w"].append(getattr(self, f"_dsm{j}_fc2_w").data_ptr())
            dsw["fc2_b"].append(getattr(self, f"_dsm{j}_fc2_b").data_ptr())
            dsw["fc2_ws"].append(wsc(self._dsm_alpha[j * 2 + 1]))
        ds_scales = {"act_fc1": adv(self._dsm_act_fc1_dev),
                     "act_fc2": adv(self._dsm_act_fc2_dev)}
        ds_bufs = {"in": [tap_bufs[l].data_ptr() for l in tap_layers],
                   "ln_out": buf(Nout, 4096).data_ptr(),
                   "fp8_scratch": buf8(Nout, 4096).data_ptr(),
                   "fc1_out": buf(Nout, 4096).data_ptr(),
                   "out": [t.data_ptr() for t in ds_out]}
        P.deepstack_merge_forward(
            gemm=gemm, fvk=fvkm, bufs=ds_bufs,
            weights=dsw, scales_dev=ds_scales,
            dims={"Nin": Sv, "Din": 1024, "Nout": Nout, "Dmid": 4096, "Dout": 2048})

        # DeepStack inject buffers (S, D) — zero except visual positions.
        mask = self._visual_pos_masks
        vis_idx = K(mask.reshape(-1).nonzero(as_tuple=True)[0].to(torch.long))
        inject = [0] * 16
        injb = []
        for j in range(3):
            ib = buf(Se, 2048)
            ib.zero_()
            ib.index_copy_(0, vis_idx, ds_out[j])
            inject[j] = ib.data_ptr()
            injb.append(ib)

        # ═══ LLM (16L, causal, GQA) ═══
        llm_h = buf(Se, 2048)
        llm_h.copy_(aux["llm_input_embeds"].to(dev).half().reshape(Se, 2048))
        lw = {k: [] for k in (
            "in_ln_w", "post_ln_w", "q_norm_w", "k_norm_w", "q_w", "k_w",
            "v_w", "o_w", "gate_w", "up_w", "down_w",
            "q_ws", "k_ws", "v_ws", "o_ws", "gate_ws", "up_ws", "down_ws")}
        lw["cos"] = self._mrope_cos.data_ptr()
        lw["sin"] = self._mrope_sin.data_ptr()
        lw["deepstack_inject"] = inject
        for li in range(16):
            qkv = self._llm_qkv_w[li]               # fp8 (2048, 4096) [K, NHQ·HD+2·NHKV·HD] (transposed on nk)
            q = K(out_slice(qkv, self.fp8_layout, 0, 2048))
            kk = K(out_slice(qkv, self.fp8_layout, 2048, 3072))
            v = K(out_slice(qkv, self.fp8_layout, 3072, 4096))
            qkv_ws = wsc(self._llm_alpha[li * 5 + 0])
            lw["in_ln_w"].append(self._llm_input_ln_w[li].data_ptr())
            lw["post_ln_w"].append(self._llm_post_ln_w[li].data_ptr())
            lw["q_norm_w"].append(self._llm_q_norm_w[li].data_ptr())
            lw["k_norm_w"].append(self._llm_k_norm_w[li].data_ptr())
            lw["q_w"].append(q.data_ptr()); lw["k_w"].append(kk.data_ptr())
            lw["v_w"].append(v.data_ptr())
            lw["q_ws"].append(qkv_ws); lw["k_ws"].append(qkv_ws); lw["v_ws"].append(qkv_ws)
            lw["o_w"].append(self._llm_o_w[li].data_ptr())
            lw["o_ws"].append(wsc(self._llm_alpha[li * 5 + 1]))
            lw["gate_w"].append(self._llm_gate_w[li].data_ptr())
            lw["gate_ws"].append(wsc(self._llm_alpha[li * 5 + 2]))
            lw["up_w"].append(self._llm_up_w[li].data_ptr())
            lw["up_ws"].append(wsc(self._llm_alpha[li * 5 + 3]))
            lw["down_w"].append(self._llm_down_w[li].data_ptr())
            lw["down_ws"].append(wsc(self._llm_alpha[li * 5 + 4]))
        llm_scales = {
            "act_qkv": adv(self._llm_act_qkv_dev), "act_o": adv(self._llm_act_o_dev),
            "act_gateup": adv(self._llm_act_gateup_dev),
            "act_down": adv(self._llm_act_down_dev)}
        slots = attn.get_slot_ptrs("llm")
        llm_bufs = {
            "h": llm_h.data_ptr(), "xn": buf(Se, 2048).data_ptr(),
            "xn_fp8": buf8(Se, 2048).data_ptr(),
            "Q": slots["Q"], "K": buf(Se, 1024).data_ptr(),
            "V": buf(Se, 1024).data_ptr(),
            "K_exp": slots["K"], "V_exp": slots["V"],
            "o_proj_out": buf(Se, 2048).data_ptr(),
            "gate_out": buf(Se, 6144).data_ptr(),
            "up_out": buf(Se, 6144).data_ptr(),
            "gu_fp8": buf8(Se, 6144).data_ptr()}
        P.qwen3vl_llm_forward(
            gemm=gemm, fvk=fvkm, bufs=llm_bufs, weights=lw, scales_dev=llm_scales,
            dims={"S": Se, "D": 2048, "NHQ": 16, "NHKV": 8, "HD": 128, "FF": 6144},
            attn=attn)

        # ═══ vlln + VL self-attn (4L) ═══
        vlsa_h = buf(Se, 2048)
        vlln_bufs = {"x": llm_h.data_ptr(), "out": vlsa_h.data_ptr()}
        vlln_weights = {"vlln_w": self._vlln_w.data_ptr(),
                        "vlln_b": self._vlln_b.data_ptr()}
        P.vlln_forward(
            gemm=gemm, fvk=fvkm, bufs=vlln_bufs, weights=vlln_weights,
            dims={"S": Se, "D": 2048})
        vsw = {k: [] for k in (
            "norm1_w", "norm1_b", "norm3_w", "norm3_b", "q_w", "q_b",
            "k_w", "k_b", "v_w", "v_b", "o_w", "o_b", "fc1_w", "fc1_b",
            "fc2_w", "fc2_b", "q_ws", "k_ws", "v_ws", "o_ws", "fc1_ws", "fc2_ws")}
        for li in range(4):
            vsw["norm1_w"].append(self._vlsa_norm1_w[li].data_ptr())
            vsw["norm1_b"].append(self._vlsa_norm1_b[li].data_ptr())
            vsw["norm3_w"].append(self._vlsa_norm3_w[li].data_ptr())
            vsw["norm3_b"].append(self._vlsa_norm3_b[li].data_ptr())
            vsw["q_w"].append(self._vlsa_q_w[li].data_ptr())
            vsw["q_b"].append(self._vlsa_q_b[li].data_ptr())
            vsw["q_ws"].append(wsc(self._vlsa_alpha[li * 6 + 0]))
            vsw["k_w"].append(self._vlsa_k_w[li].data_ptr())
            vsw["k_b"].append(self._vlsa_k_b[li].data_ptr())
            vsw["k_ws"].append(wsc(self._vlsa_alpha[li * 6 + 1]))
            vsw["v_w"].append(self._vlsa_v_w[li].data_ptr())
            vsw["v_b"].append(self._vlsa_v_b[li].data_ptr())
            vsw["v_ws"].append(wsc(self._vlsa_alpha[li * 6 + 2]))
            vsw["o_w"].append(self._vlsa_o_w[li].data_ptr())
            vsw["o_b"].append(self._vlsa_o_b[li].data_ptr())
            vsw["o_ws"].append(wsc(self._vlsa_alpha[li * 6 + 3]))
            vsw["fc1_w"].append(self._vlsa_fc1_w[li].data_ptr())
            vsw["fc1_b"].append(self._vlsa_fc1_b[li].data_ptr())
            vsw["fc1_ws"].append(wsc(self._vlsa_alpha[li * 6 + 4]))
            vsw["fc2_w"].append(self._vlsa_fc2_w[li].data_ptr())
            vsw["fc2_b"].append(self._vlsa_fc2_b[li].data_ptr())
            vsw["fc2_ws"].append(wsc(self._vlsa_alpha[li * 6 + 5]))
        vlsa_scales = {
            "act_qkv": adv(self._vlsa_act_qkv_dev), "act_o": adv(self._vlsa_act_o_dev),
            "act_fc1": adv(self._vlsa_act_fc1_dev), "act_fc2": adv(self._vlsa_act_fc2_dev)}
        fc2_rows = max(Se, P.VLSA_FC2_MIN_ROWS)
        vlsa_bufs = {"h": vlsa_h.data_ptr(), "xn": buf(Se, 2048).data_ptr(),
                     "xn_fp8": buf8(Se, 2048).data_ptr(),
                     "o_proj_out": buf(fc2_rows, 2048).data_ptr(),
                     "fc1_out": buf(Se, 8192).data_ptr(),
                     "fc1_fp8": buf8(fc2_rows, 8192).zero_().data_ptr()}
        P.vl_self_attn_forward(
            gemm=gemm, fvk=fvkm, bufs=vlsa_bufs,
            weights=vsw, scales_dev=vlsa_scales,
            dims={"T": Se, "D": 2048, "NH": 32, "HD": 64, "ff_inner": 8192},
            attn=attn)
        torch.cuda.synchronize()

        vit_dims = {"S": Sv, "D": 1024, "NH": 16, "HD": 64,
                    "ff_inner": 4096, "Sper_view": Sv // nv}
        ds_dims = {"Nin": Sv, "Din": 1024, "Nout": Nout,
                   "Dmid": 4096, "Dout": 2048}
        llm_dims = {"S": Se, "D": 2048, "NHQ": 16, "NHKV": 8,
                    "HD": 128, "FF": 6144}
        vlsa_dims = {"T": Se, "D": 2048, "NH": 32, "HD": 64,
                     "ff_inner": 8192}

        def _kbb_forward(stream=0):
            scell[0] = stream
            P.qwen3vl_vit_forward(
                gemm=gemm, fvk=fvkm, bufs=vit_bufs, weights=vw,
                scales_dev=vit_scales, dims=vit_dims, attn=attn,
                layers_subset=vit_layers, deepstack_taps=tap_layers,
                deepstack_capture=dcap, stream=stream)
            P.deepstack_merge_forward(
                gemm=gemm, fvk=fvkm, bufs=ds_bufs, weights=dsw,
                scales_dev=ds_scales, dims=ds_dims, stream=stream)
            for j in range(3):
                injb[j].zero_()
                injb[j].index_copy_(0, vis_idx, ds_out[j])
            P.qwen3vl_llm_forward(
                gemm=gemm, fvk=fvkm, bufs=llm_bufs, weights=lw,
                scales_dev=llm_scales, dims=llm_dims, attn=attn,
                stream=stream)
            P.vlln_forward(
                gemm=gemm, fvk=fvkm, bufs=vlln_bufs,
                weights=vlln_weights, dims={"S": Se, "D": 2048},
                stream=stream)
            P.vl_self_attn_forward(
                gemm=gemm, fvk=fvkm, bufs=vlsa_bufs, weights=vsw,
                scales_dev=vlsa_scales, dims=vlsa_dims, attn=attn,
                stream=stream)
            return vlsa_h

        self._kbb_forward = _kbb_forward
        self._kbb_vit_h = vit_h
        self._kbb_llm_h = llm_h
        self._kbb_vlsa_h = vlsa_h
        return vlsa_h.unsqueeze(0)

    def _fused_backbone_weights(self, wsc) -> dict:
        """The fused FP8 backbone's weight and activation-scale pointers, which
        no prompt layout changes: the ViT's (FP8, or FP16 on the image path),
        the DeepStack mergers', the LLM's and the VL self-attention's.
        ``wsc(value)`` makes a device scalar the caller keeps alive. The rope
        tables and the DeepStack injection buffers are the caller's."""
        def adv(dev_list):
            return [t.data_ptr() for t in dev_list]

        own = getattr(self, "_own_image_embeds", False)
        tap_layers = (5, 11, 17)
        vit_layers = range(len(self._vit_ln1_w)) if own else range(tap_layers[-1] + 1)
        vw = {k: [] for k in ("norm1_w", "norm1_b", "norm2_w", "norm2_b", "qkv_w", "qkv_b",
                              "qkv_ws", "o_w", "o_b", "o_ws", "fc1_w", "fc1_b", "fc1_ws",
                              "fc2_w", "fc2_b", "fc2_ws")}
        for li in vit_layers:
            vw["norm1_w"].append(self._vit_ln1_w[li].data_ptr())
            vw["norm1_b"].append(self._vit_ln1_b[li].data_ptr())
            vw["norm2_w"].append(self._vit_ln2_w[li].data_ptr())
            vw["norm2_b"].append(self._vit_ln2_b[li].data_ptr())
            vw["qkv_w"].append(self._vit_qkv_w[li].data_ptr())       # fp8 [1024, 3072] ([N, K] on the nk layout)
            vw["qkv_b"].append(self._vit_qkv_b[li].data_ptr())
            vw["qkv_ws"].append(wsc(self._vit_alpha[li * 4 + 0]))
            vw["o_w"].append(self._vit_o_w[li].data_ptr())
            vw["o_b"].append(self._vit_o_b[li].data_ptr())
            vw["o_ws"].append(wsc(self._vit_alpha[li * 4 + 1]))
            vw["fc1_w"].append(self._vit_fc1_w[li].data_ptr())
            vw["fc1_b"].append(self._vit_fc1_b[li].data_ptr())
            vw["fc1_ws"].append(wsc(self._vit_alpha[li * 4 + 2]))
            vw["fc2_w"].append(self._vit_fc2_w[li].data_ptr())
            vw["fc2_b"].append(self._vit_fc2_b[li].data_ptr())
            vw["fc2_ws"].append(wsc(self._vit_alpha[li * 4 + 3]))
        vit_scales = {
            "act_qkv": adv(self._vit_act_qkv_dev), "act_o": adv(self._vit_act_o_dev),
            "act_fc1": adv(self._vit_act_fc1_dev), "act_fc2": adv(self._vit_act_fc2_dev)}

        dsw = {k: [] for k in ("norm_w", "norm_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
                                "fc1_ws", "fc2_ws")}
        for j in range(3):
            dsw["norm_w"].append(getattr(self, f"_dsm{j}_norm_w").data_ptr())
            dsw["norm_b"].append(getattr(self, f"_dsm{j}_norm_b").data_ptr())
            dsw["fc1_w"].append(getattr(self, f"_dsm{j}_fc1_w").data_ptr())
            dsw["fc1_b"].append(getattr(self, f"_dsm{j}_fc1_b").data_ptr())
            dsw["fc1_ws"].append(wsc(self._dsm_alpha[j * 2 + 0]))
            dsw["fc2_w"].append(getattr(self, f"_dsm{j}_fc2_w").data_ptr())
            dsw["fc2_b"].append(getattr(self, f"_dsm{j}_fc2_b").data_ptr())
            dsw["fc2_ws"].append(wsc(self._dsm_alpha[j * 2 + 1]))
        ds_scales = {"act_fc1": adv(self._dsm_act_fc1_dev),
                     "act_fc2": adv(self._dsm_act_fc2_dev)}

        vit16 = own and getattr(self, "_image_path_fp16", False)
        vw16 = None
        if vit16:
            sh = self._vit_fp16()
            split = self._derived.setdefault("vit16_qkv", {})   # per layer
            vw16 = {k: [] for k in ("norm1_w", "norm1_b", "norm2_w", "norm2_b", "q_w", "q_b", "k_w", "k_b",
                                    "v_w", "v_b", "o_w", "o_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")}
            for li in range(len(self._vit_ln1_w)):
                qkv, b = sh[("vit", li, "qkv")], self._vit_qkv_b[li]
                for part, (lo, hi) in (("q", (0, 1024)), ("k", (1024, 2048)), ("v", (2048, 3072))):
                    if (li, part) not in split:
                        split[(li, part)] = (qkv[:, lo:hi].contiguous(), b[lo:hi].contiguous())
                    w_part, b_part = split[(li, part)]
                    vw16[f"{part}_w"].append(w_part.data_ptr())
                    vw16[f"{part}_b"].append(b_part.data_ptr())
                vw16["norm1_w"].append(self._vit_ln1_w[li].data_ptr())
                vw16["norm1_b"].append(self._vit_ln1_b[li].data_ptr())
                vw16["norm2_w"].append(self._vit_ln2_w[li].data_ptr())
                vw16["norm2_b"].append(self._vit_ln2_b[li].data_ptr())
                vw16["o_w"].append(sh[("vit", li, "o")].data_ptr())
                vw16["o_b"].append(self._vit_o_b[li].data_ptr())
                vw16["fc1_w"].append(sh[("vit", li, "fc1")].data_ptr())
                vw16["fc1_b"].append(self._vit_fc1_b[li].data_ptr())
                vw16["fc2_w"].append(sh[("vit", li, "fc2")].data_ptr())
                vw16["fc2_b"].append(self._vit_fc2_b[li].data_ptr())

        lw = {k: [] for k in ("in_ln_w", "post_ln_w", "q_norm_w", "k_norm_w", "qkv_w", "qkv_ws",
                              "o_w", "o_ws", "gate_w", "gate_ws", "up_w", "up_ws", "down_w",
                              "down_ws")}
        for li in range(16):
            lw["in_ln_w"].append(self._llm_input_ln_w[li].data_ptr())
            lw["post_ln_w"].append(self._llm_post_ln_w[li].data_ptr())
            lw["q_norm_w"].append(self._llm_q_norm_w[li].data_ptr())
            lw["k_norm_w"].append(self._llm_k_norm_w[li].data_ptr())
            lw["qkv_w"].append(self._llm_qkv_w[li].data_ptr())       # fp8 [2048, 4096] ([N, K] on the nk layout)
            lw["qkv_ws"].append(wsc(self._llm_alpha[li * 5 + 0]))
            lw["o_w"].append(self._llm_o_w[li].data_ptr())
            lw["o_ws"].append(wsc(self._llm_alpha[li * 5 + 1]))
            lw["gate_w"].append(self._llm_gate_w[li].data_ptr())
            lw["gate_ws"].append(wsc(self._llm_alpha[li * 5 + 2]))
            lw["up_w"].append(self._llm_up_w[li].data_ptr())
            lw["up_ws"].append(wsc(self._llm_alpha[li * 5 + 3]))
            lw["down_w"].append(self._llm_down_w[li].data_ptr())
            lw["down_ws"].append(wsc(self._llm_alpha[li * 5 + 4]))
        llm_scales = {
            "act_qkv": adv(self._llm_act_qkv_dev), "act_o": adv(self._llm_act_o_dev),
            "act_gateup": adv(self._llm_act_gateup_dev), "act_down": adv(self._llm_act_down_dev)}

        vsw = {k: [] for k in ("norm1_w", "norm1_b", "norm3_w", "norm3_b", "q_w", "q_b", "k_w",
                               "k_b", "v_w", "v_b", "o_w", "o_b", "fc1_w", "fc1_b", "fc2_w",
                               "fc2_b", "q_ws", "k_ws", "v_ws", "o_ws", "fc1_ws", "fc2_ws")}
        vsw["vlln_w"], vsw["vlln_b"] = self._vlln_w.data_ptr(), self._vlln_b.data_ptr()
        for li in range(4):
            for n in ("norm1_w", "norm1_b", "norm3_w", "norm3_b"):
                vsw[n].append(getattr(self, f"_vlsa_{n}")[li].data_ptr())
            for i, n in enumerate(("q", "k", "v", "o", "fc1", "fc2")):
                vsw[f"{n}_w"].append(getattr(self, f"_vlsa_{n}_w")[li].data_ptr())
                vsw[f"{n}_b"].append(getattr(self, f"_vlsa_{n}_b")[li].data_ptr())
                vsw[f"{n}_ws"].append(wsc(self._vlsa_alpha[li * 6 + i]))
        vlsa_scales = {
            "act_qkv": adv(self._vlsa_act_qkv_dev), "act_o": adv(self._vlsa_act_o_dev),
            "act_fc1": adv(self._vlsa_act_fc1_dev), "act_fc2": adv(self._vlsa_act_fc2_dev)}
        return {"own": own, "vit16": vit16, "tap_layers": tap_layers, "vit_layers": vit_layers,
                "vit": vw, "vit_scales": vit_scales, "vit16_w": vw16,
                "deepstack": dsw, "deepstack_scales": ds_scales,
                "llm": lw, "llm_scales": llm_scales, "vlsa": vsw, "vlsa_scales": vlsa_scales}

    def _run_kernel_backbone_fp8_fused(self, aux: dict) -> "torch.Tensor":
        """FP8 backbone with fused producers (pipeline_rtx_fp8_fused): same
        weights, scales and attention slots as the unfused sequence, about a
        third of the launches. Builds the buffers, runs once, and leaves
        ``_kbb_forward`` for graph capture."""
        import flash_rt.flash_rt_kernels as fvk
        from flash_rt import flash_rt_fa2 as fa2
        from flash_rt.models.groot_n17 import pipeline_rtx_fp8_fused as P
        from flash_rt.hardware.rtx.attn_backend_groot_n17_backbone import (
            RtxGrootN17BackboneAttn,
        )

        if not hasattr(self, "_gemm"):
            self._fvk = fvk
            self._gemm = fvk.GemmRunner()
        gemm, fvkm = self._gemm, self._fvk
        dev = self.device
        Sv, nv, Se = self._S_vit, self._num_vit_views, self.Se
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count

        keep: list = []
        self._kbb_keep = keep

        def K(t):
            keep.append(t)
            return t

        def buf(*shape, dtype=_FP16):
            return K(torch.empty(*shape, dtype=dtype, device=dev))

        def ptr(*shape, dtype=_FP16):
            return buf(*shape, dtype=dtype).data_ptr()

        def wsc(val):
            return K(torch.tensor([float(val)], dtype=torch.float32, device=dev)).data_ptr()

        attn = RtxGrootN17BackboneAttn(
            num_vit_views=nv, vit_seq=Sv, llm_seq=Se, vl_self_attn_seq=Se, device=dev)
        self._kbb_attn = attn

        W = self._fused_backbone_weights(wsc)
        own, vit16, tap_layers, vit_layers = W["own"], W["vit16"], W["tap_layers"], W["vit_layers"]
        # ═══ ViT (layers up to the last DeepStack tap; all of them when the
        # merger makes the image rows here) ═══
        vit_h = buf(Sv, 1024)
        if own:
            pv_buf = buf(Sv, 1536)
            pv_buf.copy_(torch.as_tensor(aux["pixel_values"]).to(dev).half().reshape(Sv, 1536))
            self._kbb_pv = pv_buf
        else:
            vit_h.copy_(aux["pixel_features"].to(dev).half().reshape(Sv, 1024))
        vit_bufs = {"h": vit_h.data_ptr(), "xn_fp8": ptr(Sv, 4096, dtype=_U8),
                    "qkv": ptr(Sv, 3072), "o_out": ptr(Sv, 1024),
                    "fc1_out": ptr(Sv, 4096), "fc1_fp8": ptr(Sv, 4096, dtype=_U8)}
        vw = W["vit"]
        vw["cos"], vw["sin"] = self._vit_cos.data_ptr(), self._vit_sin.data_ptr()
        vit_scales = W["vit_scales"]
        vit_dims = {"S": Sv, "D": 1024, "NH": 16, "HD": 64, "ff_inner": 4096,
                    "Sper_view": Sv // nv}

        # ═══ DeepStack mergers: run at their tap, straight off the ViT stream ═══
        Nout = Sv // 4
        ds_out = [buf(Nout, 2048) for _ in range(3)]
        dsw, ds_scales = W["deepstack"], W["deepstack_scales"]
        ds_bufs = {"fp8_scratch": ptr(Nout, 4096, dtype=_U8), "fc1_out": ptr(Nout, 4096)}
        ds_dims = {"Nout": Nout, "Dmid": 4096, "Dout": 2048}
        scell = [0]
        self._kbb_scell = scell

        def tap_hook(j, h_ptr):
            P.deepstack_merger_forward(gemm, fvkm, ds_bufs, dsw, ds_dims, ds_scales, j, h_ptr,
                                       ds_out[j].data_ptr(), stream=scell[0])

        if vit16:
            from flash_rt.models.groot_n17 import pipeline_rtx_fp16 as P16
            vit16_bufs = {"h": vit_h.data_ptr(), "xn": ptr(Sv, 1024), "o_proj_out": ptr(Sv, 1024),
                          "fc1_out": ptr(Sv, 4096)}
            vw16 = W["vit16_w"]
            vw16["cos"], vw16["sin"] = self._vit_cos.data_ptr(), self._vit_sin.data_ptr()
            vit16_dims = {"S": Sv, "D": 1024, "NH": 16, "HD": 64, "ff_inner": 4096, "Sper_view": Sv // nv}
            vit16_taps = [(lambda h_ptr, j=j: tap_hook(j, h_ptr)) for j in range(len(tap_layers))]

        # DeepStack inject buffers (S, D): zero except the visual positions.
        vis_idx = K(self._visual_pos_masks.reshape(-1).nonzero(as_tuple=True)[0].to(torch.long))
        injb = [buf(Se, 2048) for _ in range(3)]
        for ib in injb:
            ib.zero_()

        # ═══ LLM (16L, causal GQA) ═══
        llm_h = buf(Se, 2048)
        ids_buf = None
        if own:
            Nimg = Sv // 4
            mg_norm, mg_fc1, mg_img = buf(Sv, 1024), buf(Nimg, 4096), buf(Nimg, 2048)
            llm_base = K(self._llm_base_embeds)
            if "input_ids" in aux:
                # the text rows from the frame's token ids through the
                # embedding table: any prompt of this layout, per frame
                ids_buf = buf(Se, dtype=torch.long)
                ids_buf.copy_(torch.as_tensor(aux["input_ids"]).reshape(-1).to(dev))
                self._kbb_ids = ids_buf
        else:
            llm_h.copy_(aux["llm_input_embeds"].to(dev).half().reshape(Se, 2048))
        lw = W["llm"]
        lw["cos"], lw["sin"] = self._mrope_cos.data_ptr(), self._mrope_sin.data_ptr()
        lw["deepstack_inject"] = [ib.data_ptr() for ib in injb]
        llm_scales = W["llm_scales"]
        _BF16 = torch.bfloat16
        llm_bufs = {
            "h": llm_h.data_ptr(), "xn_fp8": ptr(Se, 6144, dtype=_U8), "qkv": ptr(Se, 4096),
            "Q": ptr(Se, 16, 128, dtype=_BF16), "K": ptr(Se, 8, 128, dtype=_BF16),
            "V": ptr(Se, 8, 128, dtype=_BF16), "O": ptr(Se, 16, 128, dtype=_BF16),
            "lse": ptr(1, 16, (Se + 127) // 128 * 128, dtype=torch.float32),
            "lse_accum": ptr((Se + 127) // 128, 1, 16, Se, dtype=torch.float32),
            "o_accum": ptr((Se + 127) // 128, 1, 16, Se, 128, dtype=torch.float32),
            "o_out": ptr(Se, 2048), "gate_out": ptr(Se, 6144), "up_out": ptr(Se, 6144),
            "gu_fp8": ptr(Se, 6144, dtype=_U8)}
        llm_dims = {"S": Se, "D": 2048, "NHQ": 16, "NHKV": 8, "HD": 128, "FF": 6144}

        # ═══ vlln + VL self-attn (4L) ═══
        vlsa_h = buf(Se, 2048)
        vsw, vlsa_scales = W["vlsa"], W["vlsa_scales"]
        fc2_rows = max(Se, P.VLSA_FC2_MIN_ROWS)
        vlsa_bufs = {"h": vlsa_h.data_ptr(), "xn_fp8": ptr(Se, 2048, dtype=_U8),
                     "o_out": ptr(fc2_rows, 2048), "fc1_out": ptr(Se, 8192),
                     "fc1_fp8": buf(fc2_rows, 8192, dtype=_U8).zero_().data_ptr()}
        vlsa_dims = {"T": Se, "D": 2048, "NH": 32, "HD": 64, "ff_inner": 8192}
        def _kbb_forward(stream=0):
            scell[0] = stream
            if own:
                # patch embedding + bias + position table -> the ViT's input
                gemm.fp16_nn(pv_buf.data_ptr(), self._pe_w.data_ptr(), vit_h.data_ptr(),
                             Sv, 1024, 1536, stream)
                fvkm.add_bias_fp16(vit_h.data_ptr(), self._pe_b.data_ptr(), Sv, 1024, stream)
                fvkm.residual_add_fp16(vit_h.data_ptr(), self._pe_pos.data_ptr(), Sv * 1024, stream)
            if vit16:
                P16.qwen3vl_vit_forward(gemm, fvkm, vit16_bufs, vw16, vit16_dims, attn=attn, stream=stream,
                                        deepstack_taps=tap_layers, deepstack_capture=vit16_taps)
            else:
                P.qwen3vl_vit_forward(
                    gemm, fvkm, vit_bufs, vw, vit_dims, vit_scales, attn=attn, stream=stream,
                    layers=vit_layers, taps=tap_layers, tap_hook=tap_hook)
            if own:
                # the merger: LayerNorm(1024) -> [Nimg, 4096] -> fc1 + GELU -> fc2,
                # then the LLM input: the prompt's text rows, the image rows replaced
                fvkm.layer_norm_fp16(vit_h.data_ptr(), self._merger_norm_w.data_ptr(),
                                     self._merger_norm_b.data_ptr(), mg_norm.data_ptr(),
                                     Sv, 1024, 1e-6, stream)
                gemm.fp16_nn(mg_norm.data_ptr(), self._mg_fc1_w.data_ptr(), mg_fc1.data_ptr(),
                             Nimg, 4096, 4096, stream)
                fvkm.add_bias_fp16(mg_fc1.data_ptr(), self._mg_fc1_b.data_ptr(), Nimg, 4096, stream)
                fvkm.gelu_inplace_fp16(mg_fc1.data_ptr(), Nimg * 4096, stream)
                gemm.fp16_nn(mg_fc1.data_ptr(), self._mg_fc2_w.data_ptr(), mg_img.data_ptr(),
                             Nimg, 2048, 4096, stream)
                fvkm.add_bias_fp16(mg_img.data_ptr(), self._mg_fc2_b.data_ptr(), Nimg, 2048, stream)
                if ids_buf is not None:
                    torch.index_select(self._embed_tokens_w, 0, ids_buf, out=llm_h)
                else:
                    llm_h.copy_(llm_base)
                llm_h.index_copy_(0, vis_idx, mg_img)
            # rows outside the visual positions stay zero from allocation
            for j in range(3):
                injb[j].index_copy_(0, vis_idx, ds_out[j])
            delta = P.qwen3vl_llm_forward(
                gemm, fvkm, fa2, llm_bufs, lw, llm_dims, llm_scales, stream=stream,
                num_sms=num_sms)
            P.vlln_vl_self_attn_forward(
                gemm, fvkm, vlsa_bufs, vsw, vlsa_dims, vlsa_scales, attn=attn,
                llm_h=llm_h.data_ptr(), llm_delta=delta, stream=stream)
            return vlsa_h

        _kbb_forward(0)
        torch.cuda.synchronize()
        self._kbb_forward = _kbb_forward
        self._kbb_vit_h = vit_h
        self._kbb_llm_h = llm_h
        self._kbb_vlsa_h = vlsa_h
        return vlsa_h.unsqueeze(0)

    def _capture_backbone_graph(self) -> None:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._kbb_forward(stream.cuda_stream)
        torch.cuda.synchronize()

        self._kbb_graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            self._kbb_graph.capture_begin()
            self._kbb_forward(stream.cuda_stream)
            self._kbb_graph.capture_end()
        torch.cuda.synchronize()
        self._kbb_scell[0] = 0

    def run_backbone_graph(self, aux: dict) -> "torch.Tensor":
        """Replay the captured backbone graph with a fresh observation."""
        self._validate_backbone_graph_contract(aux)
        if getattr(self, "_own_image_embeds", False):
            self._kbb_pv.copy_(torch.as_tensor(aux["pixel_values"]).to(self.device).half().reshape(
                self._S_vit, 1536))
            if hasattr(self, "_kbb_ids"):
                self._kbb_ids.copy_(torch.as_tensor(aux["input_ids"]).reshape(-1).to(self.device))
            self._kbb_graph.replay()
            return self._kbb_vlsa_h.unsqueeze(0)
        self._kbb_vit_h.copy_(
            aux["pixel_features"].to(self.device).half().reshape(
                self._S_vit, 1024))
        self._kbb_llm_h.copy_(
            aux["llm_input_embeds"].to(self.device).half().reshape(
                self.Se, 2048))
        self._kbb_graph.replay()
        return self._kbb_vlsa_h.unsqueeze(0)


class GrootN17TorchFrontendRtxFP8(_GrootN17FP8BackboneMixin, GrootN17TorchFrontendRtx):
    """N1.7 RTX FP8 frontend with a bf16 action head (Thor-parity dtype)."""

    _DIT_FP8_IMPL = "sm120_safe"


class GrootN17TorchFrontendRtxFP8FP16DiT(
        _GrootN17FP8BackboneMixin, GrootN17TorchFrontendRtxFP16):
    """N1.7 RTX FP8 frontend with a full-FP16 action head (RTX-native dtype)."""
