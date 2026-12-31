"""
FlashRT — Public API.

3 lines of code to run VLA inference:

    import flash_rt

    model = flash_rt.load_model(
        checkpoint="/path/to/checkpoint",
        framework="torch",
        autotune=3,
    )

    actions = model.predict(images=[base_img, wrist_img],
                            prompt="pick up the red block")
    # actions: np.ndarray (10, 7)
"""

import logging
import os

# Silence ``torch_xla``'s "Defaulting to PJRT_DEVICE=CPU" warning that
# fires when openpi (pulled in by the Pi0.5 torch frontend for the
# PaligemmaTokenizer) drags transformers→accelerate→torch_xla. We don't
# use XLA on the torch path, so the warning is pure noise. ``setdefault``
# preserves any value the user has already configured.
os.environ.setdefault("PJRT_DEVICE", "CUDA")

import numpy as np

logger = logging.getLogger(__name__)


# Precision tiers load_model() accepts. Ascend selects BF16/INT8, and Apple
# accepts BF16 only; see load_model for why a generic
# selector cannot simply be bolted on ahead of the other backends' routing.
_PRECISION_TIERS = ("auto", "bf16", "int8", "fp8")


class VLAModel:
    """Unified VLA inference model. Wraps ThorPipelineTorch or ThorPipelineJax."""

    def __init__(self, pipe, framework: str):
        self._pipe = pipe
        self._framework = framework
        self._current_prompt = None
        self._current_prompt_state = None
        # rtx Pi0.5 (RtxTorchPi05) requires an explicit
        # ``calibrate_with_real_data([obs])`` call before the first
        # ``infer()``; Thor / rtx GROOT lazy-calibrate inside ``infer()``.
        # Track whether we still need to bootstrap calibration so that
        # first predict() can call it exactly once.
        self._needs_real_data_calibration = (
            hasattr(pipe, "calibrate_with_real_data")
            and hasattr(pipe, "calibrated")
        )

    @property
    def pipeline(self):
        """The wrapped frontend instance.

        ``predict()`` is the supported inference entry point. This accessor
        exists for benchmarking and validation harnesses that need the
        frontend's own calibrate/infer surface while still constructing the
        model through ``load_model()``, so that measured configurations are
        by construction the ones the public API produces.
        """
        return self._pipe

    @staticmethod
    def _snapshot_prompt_state(state):
        if state is None:
            return None
        try:
            return np.asarray(state).copy()
        except Exception:
            return state

    @staticmethod
    def _prompt_state_equal(a, b) -> bool:
        if a is None or b is None:
            return a is b
        try:
            return np.array_equal(np.asarray(a), np.asarray(b))
        except Exception:
            return a is b

    def predict(self, images, prompt=None, state=None):
        """Run inference.

        Args:
            images: list of numpy arrays (224,224,3) uint8 or float16.
                    Or a dict with 'image'/'wrist_image' keys.
            prompt: text prompt. Only needed on first call or when changing prompt.
                    If None, reuses the last prompt.
            state: optional robot state array. It is forwarded to
                   set_prompt() for frontends that encode state in prompt
                   tokens, and attached to the observation for frontends that
                   consume state during infer().

        Returns:
            np.ndarray: actions
        """
        if prompt is None and self._current_prompt is None:
            raise ValueError("prompt is required on first call")

        prompt_for_call = self._current_prompt if prompt is None else prompt
        prompt_changed = prompt is not None and prompt != self._current_prompt
        prompt_state_changed = False

        if hasattr(self._pipe, 'set_prompt'):
            import inspect
            sig = inspect.signature(self._pipe.set_prompt)
            prompt_accepts_state = 'state' in sig.parameters
            if prompt_accepts_state:
                prompt_state_changed = not self._prompt_state_equal(
                    self._current_prompt_state, state)
        else:
            sig = None
            prompt_accepts_state = False

        if prompt_changed or prompt_state_changed:
            if hasattr(self._pipe, 'set_prompt'):
                if prompt_accepts_state:
                    self._pipe.set_prompt(prompt_for_call, state=state)
                else:
                    self._pipe.set_prompt(prompt_for_call)
            self._current_prompt = prompt_for_call
            self._current_prompt_state = self._snapshot_prompt_state(state)

        if isinstance(images, dict):
            obs = dict(images)
        elif isinstance(images, (list, tuple)):
            if len(images) == 0:
                raise ValueError("images list must have at least one frame")
            # Use the "images" list form so backends that support
            # variable num_views (rtx Pi0.5, etc.) don't choke on the
            # 1-view case. Also populate the legacy image / wrist_image
            # / wrist_image_right keys so Thor-style backends that only
            # read those still see the right frames.
            obs = {'images': list(images), 'image': images[0]}
            if len(images) >= 2:
                obs['wrist_image'] = images[1]
            if len(images) >= 3:
                obs['wrist_image_right'] = images[2]
        else:
            raise ValueError("images must be a list of numpy arrays or a dict")

        if state is not None and "state" not in obs:
            obs["state"] = state

        # RTX Pi0.5 can swap in a different cached pipeline when a changing
        # state prompt hits a new token length. Re-check that frontend's
        # calibration flag instead of relying only on the first-call latch.
        needs_real_data_calibration = self._needs_real_data_calibration
        if (hasattr(self._pipe, "_prompt_pipeline_cache")
                and not getattr(self._pipe, "calibrated", False)):
            needs_real_data_calibration = True
        if (needs_real_data_calibration
                and hasattr(self._pipe, "calibrate_with_real_data")):
            self._pipe.calibrate_with_real_data([obs])
            self._needs_real_data_calibration = False

        result = self._pipe.infer(obs)
        return result['actions']

    def warm_state_prompt_buckets(self, images, prompt, states):
        """Pre-build Pi0.5 state-prompt runtime buckets.

        Pi0.5 encodes robot state in the text prompt. Different state
        values can tokenize to different lengths; warming representative
        states up front prevents the control loop from paying graph
        capture/autotune the first time each length appears.
        """
        if not hasattr(self._pipe, "warm_state_prompt_buckets"):
            raise NotImplementedError(
                "This frontend does not expose state prompt bucket warmup.")

        if isinstance(images, dict):
            obs = dict(images)
        elif isinstance(images, (list, tuple)):
            if len(images) == 0:
                raise ValueError("images list must have at least one frame")
            obs = {"images": list(images), "image": images[0]}
            if len(images) >= 2:
                obs["wrist_image"] = images[1]
            if len(images) >= 3:
                obs["wrist_image_right"] = images[2]
        else:
            raise ValueError("images must be a list of numpy arrays or a dict")

        lengths = self._pipe.warm_state_prompt_buckets(prompt, states, obs)
        self._needs_real_data_calibration = False
        self._current_prompt = None
        self._current_prompt_state = None
        return lengths

    def set_prompt(self, *args, **kwargs):
        """Delegate prompt setup to the selected frontend."""
        if not hasattr(self._pipe, "set_prompt"):
            raise NotImplementedError(
                "This frontend does not expose set_prompt().")
        result = self._pipe.set_prompt(*args, **kwargs)
        if "prompt" in kwargs:
            self._current_prompt = kwargs["prompt"]
        elif args and isinstance(args[0], str):
            self._current_prompt = args[0]
        try:
            import inspect
            sig = inspect.signature(self._pipe.set_prompt)
            params = list(sig.parameters)
            if "state" in sig.parameters:
                state_pos = params.index("state")
                if "state" in kwargs:
                    state = kwargs["state"]
                elif len(args) > state_pos:
                    state = args[state_pos]
                else:
                    state = None
                self._current_prompt_state = self._snapshot_prompt_state(state)
        except (TypeError, ValueError):
            pass
        return result

    def infer(self, *args, **kwargs):
        """Delegate inference to the selected frontend."""
        if not hasattr(self._pipe, "infer"):
            raise NotImplementedError(
                "This frontend does not expose infer().")
        return self._pipe.infer(*args, **kwargs)

    def release_resident(self) -> int:
        """Release device memory a frontend holds between calls.

        Returns the bytes freed. A frontend that keeps nothing resident
        answers 0 rather than refusing: "nothing to release" is a true
        answer to this question, and a caller writing a serving loop should
        not have to know which frontends hold weights across calls to be
        able to ask.
        """
        release = getattr(self._pipe, "release_resident", None)
        return release() if callable(release) else 0

    def close(self) -> int:
        """Release everything the frontend holds. Idempotent.

        Frontends that implement it stay usable afterwards: the next call
        reloads what it needs. Frontends that do not implement it hold
        nothing to release, so this is 0 and the model is unchanged.
        """
        close = getattr(self._pipe, "close", None)
        return close() if callable(close) else 0

    def calibrate(
        self,
        observations,
        *,
        percentile: float = 99.9,
        max_samples: int | None = None,
        verbose: bool = False,
    ) -> None:
        """Unified calibration entry point.

        Args:
            observations: single dict or iterable of dicts. N=1 triggers
                the single-frame calibration path (back-compatible). Frontends
                that document N>=2 support run dataset calibration with
                percentile-clipped amax reduction; unsupported frontends raise
                a clear NotImplementedError from their calibrate() method.
            percentile: percentile for multi-sample amax reduction. 99.9
                by default; 100.0 == traditional max.
            max_samples: optional cap.
            verbose: log dispersion summary after reduction.

        See ``docs/calibration.md`` for full guidance.
        """
        if not hasattr(self._pipe, "calibrate"):
            raise NotImplementedError(
                "This frontend does not expose a public calibrate() API. "
                "Upgrade to a recent version of FlashRT that includes "
                "the unified calibration interface.")
        self._pipe.calibrate(
            observations,
            percentile=percentile,
            max_samples=max_samples,
            verbose=verbose,
        )
        # Any lazy-bootstrap was just handled explicitly — prevent
        # predict() from double-triggering it.
        self._needs_real_data_calibration = False

    @property
    def precision_spec(self):
        """Return the :class:`ModelPrecisionSpec` captured at calibration
        time, or None if the frontend does not surface it yet."""
        return getattr(self._pipe, "precision_spec", None)

    def recalibrate(self):
        """Force recalibration on next set_prompt().

        Use after fine-tuning or switching deployment domains.
        Clears calibration cache (and weight cache for JAX).
        """
        from flash_rt.core.quant.calibrator import clear_calibration
        clear_calibration(self._pipe._checkpoint_path)
        if self._framework == "jax":
            from flash_rt.core.weights.weight_cache import clear_weight_cache
            clear_weight_cache(self._pipe._checkpoint_path)
        self._pipe.calibrated = False
        self._pipe._real_data_calibrated = False
        # The NVFP4 tiers collect their AWQ statistics once per calibration.
        for collected in ("_awq_calibrated", "_sig_awq_calibrated"):
            if hasattr(self._pipe, collected):
                setattr(self._pipe, collected, False)
        self._current_prompt = None  # force re-set_prompt
        logger.info("Caches cleared. Next predict() will recalibrate.")

    @property
    def framework(self):
        return self._framework

    @property
    def prompt(self):
        return self._current_prompt


def load_model(checkpoint, framework="torch", num_views=2, autotune=3,
               recalibrate=False, weight_cache=True, config="pi05", device=None,
               decode_cuda_graph=False, decode_graph_steps=80,
               max_decode_steps=256,
               hardware="auto",
               embodiment_tag=None,
               action_horizon=None,
               use_fp4=False,
               use_fp4_decoder=False,
               use_fp4_encoder_attn=None,
               use_fp4_siglip_ffn=None,
               use_fa4=False,
               fp4_layers=None,
               use_awq=None,
               awq_alpha=None,
               use_p1_split_gu=None,
               num_steps=None,
               vision_pool_factor=None,
               vision_num_layers=None,
               cache_frames=None,
               use_fp16=False,
               use_fp8=True,
               state_prompt_mode="exact",
               state_prompt_fixed_max_len=None,
               precision="auto",
               xvla_precision="nvfp4",
               *,
               mmproj_path=None,
               backend="cpu",
               action_steps=None,
               action_dim=None,
               lib_path=None,
               n_ctx=0,
               n_threads=0,
               temp=0.8,
               top_k=40,
               top_p=0.9,
               seed=1,
               max_tokens=512,
               encoder_p1_combiner=None,
               encoder_down_variant=7,
               decoder_gate_up_variant=10,
               attention=None,
               fuse=None,
               compile_mode=None,
               fuse_image_embeds=None,
               use_backbone_graph=None,
               draft_checkpoint=None,
               pi05_lite=None):
    """Load a FlashRT model.

    Args:
        fuse_image_embeds: GR00T N1.7 on RDNA only. True builds image/text
            embeddings internally from raw patches or frames; False consumes
            projected aux. None preserves the RDNA default (False).
            Other routes reject an explicit value.
        use_backbone_graph: GR00T N1.7 on RDNA only. Optional backbone
            graph control, independent of infer(use_dit_graph=...). None keeps
            the frontend default.
        pi05_lite: directory with the calibrated Lite prefix and readouts.
            Selects adaptive NVFP4 on Pi0.5 torch SM120 or Jetson Thor. Omit num_steps.
            See docs/pi05_lite.md.
        draft_checkpoint: Ora only. The DFlash 2 drafter directory paired with
            the policy (text turns are verified by the policy, so the drafter
            changes speed, not the text). None: greedy text turns.
        checkpoint: path to checkpoint directory.
            - torch: safetensors directory
            - jax: Orbax checkpoint directory
        framework: "torch" or "jax"
        num_views: number of camera views (default 2)
        autotune: CUDA Graph autotune intensity.
            0 or False = off (fastest startup, ~2ms slower inference risk)
            3 = default (Torch finds fast graph on trial 0-1)
            5+ = thorough (JAX may need more trials for fast graph)
            True = same as 3
        recalibrate: if True, ignore cached calibration (and weight cache for JAX)
            and force fresh FP8 quantization + calibration.
        weight_cache: if True (default), cache FP8-quantized weights to disk
            after first load. Only affects JAX.
        config: model config name: "pi05", "pi0", "groot", "groot_n15", "groot_n17",
            "lingbot_vla_v2", "pi0fast", "motus", "dm05", "wan22_ti2v_5b", "cosmos3_video",
            "cosmos3_edge", "xvla", "ltx25", "lawam", "vla_jepa".
            "xvla" is lerobot/xvla-libero on RTX SM120/SM121 (torch only;
            see ``xvla_precision``).
            "vla_jepa" is registered for discovery only: load_model raises a
            redirect to VlaJepaTorchFrontendRtx (per-call state + real-data
            calibration; see docs/vla_jepa_rtx.md).
            "ltx25" is the LTX-2.5 22B distilled audio+video generator:
            drive it with set_prompt(...) + infer(...), not predict().
            "cosmos3_video" is a non-VLA text2video denoise model: drive it with
            set_prompt(ref=<reference dump>) + infer(...), not predict().
            "cosmos3_edge" is the official Cosmos Framework Thor baseline
            runner: drive it with set_prompt(sample=... or input_json=...) +
            infer(output_dir=..., vae_path=...).
        device: ignored (auto-detects GPU). Reserved for future multi-GPU.
        decode_cuda_graph: Pi0-FAST only. Capture action-phase decode as CUDA
            Graph for max throughput (trades startup time for per-token speed).
        decode_graph_steps: Pi0-FAST only. Number of action tokens to capture
            in the decode graph (default 80).
        hardware: GPU backend selection. ``"auto"`` (default) detects the
            current CUDA device via compute capability and picks the
            best-matching backend:
              SM110 (Jetson Thor)  → ``flash_rt.hardware.thor.*``
              SM120 (RTX 5090)     → ``flash_rt.hardware.rtx.*``
                                     (falls back to Thor classes for models
                                      without an rtx-specific implementation —
                                      those classes have SM120 runtime forks
                                      where needed, e.g. Pi0-FAST.)
              SM89  (RTX 4090)     → ``flash_rt.hardware.rtx.*``
              SM87  (Jetson Orin)  → ``flash_rt.hardware.rtx.*`` (experimental,
                                     Pi0.5 torch only; BF16 default, INT8
                                     via Orin env flags)
              SM90  (H100)         → ``flash_rt.hardware.rtx.*`` (Pi0.5 torch,
                                     BF16 only)
              SM80  (A100 / A800)  → ``flash_rt.hardware.rtx.*`` (Pi0.5 torch,
                                     BF16 only)
              gfx942 (MI300 series) → ``flash_rt.amd.*`` (CDNA3)
              gfx950 (MI350 series) → ``flash_rt.amd.*`` (CDNA4)
              gfx1100 (Radeon Pro W7900D) → ``flash_rt.amd.*`` (RDNA 3 BF16)
              gfx1151 (Radeon 8060S) → ``flash_rt.amd.*`` (RDNA 3.5 BF16)
              gfx1201 (Radeon AI PRO R9700) → ``flash_rt.amd.*`` (RDNA 4 BF16)
              Apple Silicon        → ``flash_rt.hardware.mps.*`` (experimental Pi0.5 BF16)
            Pass ``"thor"`` / ``"rtx_sm120"`` / ``"rtx_sm89"`` /
            ``"rtx_sm87"`` / ``"rtx_sm90"`` / ``"rtx_sm80"`` / ``"amd_cdna3"`` / ``"amd_cdna4"`` /
            ``"amd_rdna3"`` / ``"amd_rdna35"`` / ``"amd_rdna4"`` /
            ``"apple_mps"`` explicitly to
            force a backend (useful for cross-hardware debugging).
        action_dim: Explicit robot output dimension for the Apple/RDNA Pi0.5 and
            Jetson Pi frontends. RDNA may instead read output_action_dim from
            checkpoint config.json; normalization statistics are not a schema.
        embodiment_tag: GROOT only. Per-embodiment MLP slot to load. Passing
            ``None`` uses the backend default (``"new_embodiment"`` — unfit
            for the base 3B checkpoint demo; see below). The GR00T-N1.6-3B
            base checkpoint is only actually trained on a subset of its 32
            slots. For a working demo pick one of ``"gr1"``,
            ``"robocasa_panda_omron"``, or ``"behavior_r1_pro"``. Any other
            tag prints a warning and emits noise-like actions.
        action_horizon: Action rows per inference. For the full Torch Pi0.5
            NVFP4 preset on Thor, use 10 (default) or 50 with 10 denoising
            steps. GR00T defaults to 50 (``ACTION_HORIZON_MAX``), and accepts
            smaller values (e.g. 16 for LIBERO) to reduce DiT compute.
        use_fp4: Pi0.5 torch and JAX on Thor. If True, enable NVFP4
            quantization on the selected encoder FFN layers (Gate+Up + Down
            GEMMs). Requires SM100+ GPU (Thor SM110) and the flash_rt_fp4
            extension. Uses the FP8 route with a warning if the extension is
            unavailable. Default False (production FP8 baseline).
            Torch uses safetensors checkpoints; JAX uses Orbax checkpoints.
            Validated on LIBERO Spatial for the torch path: 491/500 = 98.2%
            (matches baseline). JAX FP4 has Thor precision / replay-latency
            validation against a same-origin PyTorch reference.
            HyVLA torch on RTX SM120/SM121 is also reached through this
            flag: the RTX default enables NVFP4 for the ViT + VLM prefill
            tower and keeps the expert denoise tower on FP8 block-128
            (action cosine 0.99977). Promoting the expert tower to NVFP4 is
            an opt-in frontend kwarg (``use_fp4_expert=True``), not a
            ``load_model`` argument.
        use_fp4_decoder: Pi0.5 torch on Thor only. Explicitly enable NVFP4 for
            all four action-expert decoder projections in addition to
            ``use_fp4=True``. Default False. Requires ``use_fp4=True`` and a
            working SM110 NVFP4 extension; unsupported configurations raise
            instead of selecting another precision path.
        use_fp4_encoder_attn: Pi0.5 torch on Thor only. NVFP4 encoder
            attention output projections. ``None`` resolves to the preset
            (True with ``use_fp4_decoder=True``, False otherwise); an
            explicit bool overrides it. Requires ``use_fp4=True``.
        use_fp4_siglip_ffn: Pi0.5 torch on Thor only. NVFP4 SigLIP FFN on
            all 27 vision layers. ``None`` resolves to the preset (True with
            ``use_fp4_decoder=True``, False otherwise); an explicit bool
            overrides it. Requires ``use_fp4=True``.
        use_fa4: Pi0.5 torch on Thor only. Require FA4 for SigLIP, encoder
            attention and the 50-row decoder. Ten-row decoding keeps its
            original attention kernel. Both exact and fixed state prompts
            support FA4. Missing runtime dependencies raise immediately.
        fp4_layers: Tuple of encoder layer indices to FP4-quantize (only
            applies when use_fp4=True). ``None`` resolves to the production
            preset, all 17 live encoder FFN layers with AWQ + P1 split-GU.
            Explicit tuples override the preset; `(7, 8, 9)` is the
            conservative middle-FFN subset.
        awq_alpha: AWQ activation scaling exponent. ``None`` selects 0.8 for
            the encoder-FP4 + decoder-FP4 preset and 0.5 otherwise.
        encoder_p1_combiner: FP4 encoder split-GU combiner. ``None`` resolves
            to the preset: ``"epilogue_hw"`` (fused GeGLU epilogue) with
            ``use_fp4_decoder=True``, ``"lut_native"`` otherwise.
            ``"direct"``, ``"lut"`` and ``"epilogue"`` remain available for
            explicit A/B runs.
        encoder_down_variant: Cutlass NVFP4 encoder Down GEMM variant
            (production default ``7``).
        decoder_gate_up_variant: Cutlass NVFP4 decoder Gate+Up GEMM variant
            (production default ``10``).
        precision: Execution tier, one of ``"auto"``, ``"bf16"``, ``"int8"``
            or ``"fp8"``. Apple MPS accepts ``"auto"`` / ``"bf16"``.
            Ascend accepts auto / bf16 / int8. AMD RDNA LingBot-VLA-v2
            accepts auto / bf16. On other architectures anything but auto
            raises, because those
            backends select their tier through ``use_fp8``/``use_fp4``/
            ``use_fp16`` while the frontend class is being chosen. On Ascend,
            ``"fp8"`` raises (910/A2 parts have no FP8 tensor hardware), and
            ``"int8"`` selects the frozen static INT8 tier whose scales are
            set at setup: give it real observations through
            :meth:`VLAModel.calibrate` before the first ``predict()``.
        xvla_precision: X-VLA torch RTX only. One of ``"nvfp4"`` (default),
            ``"fp8"`` or ``"bf16"``; selects the action-transformer and
            encoder weight/activation precision. The DaViT tower runs
            NVFP4 W4A4.
        use_fp8: Enable FP8 execution where the selected frontend supports
            an FP8/BF16 switch. Defaults to True to preserve existing
            performance-oriented behavior. On SM90 (H100) and SM80 (A100 /
            A800) only BF16 is validated, so the option is turned off there
            with a warning.
        use_fp16: Opt-in non-quantized full-FP16 path for Pi0.5 on Thor/RTX
            SM120/SM89, GROOT N1.6 on Thor/RTX SM120, and GROOT N1.7 on
            Thor/RTX SM120/SM89. Only valid with ``use_fp8=False``; an A/B
            reference against the quantized default. On GROOT N1.7 the
            default is FP8 (FP8 backbone + bf16 DiT), so ``use_fp8=False``
            without ``use_fp16=True`` raises.
        num_steps: Pi0/Pi0.5 and LingBot-VLA-v2 torch when supported. Number of
            flow-matching ODE steps. None uses the frontend default.
        vision_pool_factor: Pi0.5 torch RTX/Orin only. Spatial pooling factor
            for vision tokens; valid values are 1, 2, or 4. ``None`` keeps
            the frontend default.
        vision_num_layers: Pi0.5 torch RTX/Orin only. Number of SigLIP vision
            layers to execute; valid range is 1-27. ``None`` keeps the
            frontend default.
        cache_frames: Pi0.5 torch RTX/Orin and AMD CDNA4/RDNA only.
            Temporal K/V reuse period.
            1 runs the full vision+encoder+decoder path on every frame; 2
            alternates full and decoder-only frames. ``None`` keeps the
            frontend default.
        state_prompt_mode: Pi0.5 RTX/Thor only. How the variable-length
            state-in-prompt is mapped to CUDA graphs:
              ``"exact"`` (default) — graph shape tracks the exact prompt
                length. RTX caches recurring lengths and can front-load them
                with ``warm_state_prompt_buckets()``; Thor reuses same-length
                updates and recaptures when the exact length changes.
              ``"fixed"`` — ONE graph at the max prompt length serves every
                length (padded prefix masked by a device-side valid length +
                decoder K/V appended at the valid offset); a changing length
                never re-captures and no warmup is needed. RTX uses the
                vendored bf16 FA2 path; Thor uses its cuBLAS-decomposed
                attention path.
                Cost: every inference runs at the padded max length, so it is
                ~1 ms slower than a warmed ``"exact"`` graph (split-KV decoder
                joint-attention keeps the padding overhead small on RTX; Thor
                uses its cuBLAS-decomposed attention path with device-side
                valid-length masking). Prefer ``"fixed"`` when the state-token
                length drifts and you'd rather not enumerate/warm lengths;
                prefer ``"exact"`` + warmup for absolute peak latency at known
                lengths.
            Env override: ``FLASHRT_PI05_STATE_PROMPT_MODE``.
        state_prompt_fixed_max_len: Pi0.5 Thor fixed mode only. Padded
            state-prompt token capacity used when ``state_prompt_mode="fixed"``.
            ``None`` keeps the frontend default (200 tokens). Lower this when
            the serving stack can bound the live state prompt length; for
            example, a cap near the actual length (120 vs. 117 tokens) measured
            about a 1 ms normal overhead on Thor versus warmed exact mode.
            Env override: ``FLASHRT_PI05_STATE_PROMPT_FIXED_MAX_LEN``.

    Returns:
        VLAModel instance with .predict() method.
    """
    pi05_mode = os.environ.get("FLASHRT_PI05_KERNEL_MODE", "").lower()
    if config == "pi05" and pi05_mode == "lite" and pi05_lite is None:
        pi05_lite = os.path.join(checkpoint, "lite")
    if pi05_lite is not None:
        if (config, framework) != ("pi05", "torch") or use_fp16:
            raise ValueError("pi05_lite requires Pi0.5 torch fused NVFP4")
        if num_steps is not None:
            raise ValueError("Pi0.5 Lite uses adaptive denoising, omit num_steps")
        lite_preset_options = (
            any(v is not None for v in (fp4_layers, use_awq, awq_alpha, use_p1_split_gu, encoder_p1_combiner))
            or use_fp4_encoder_attn is False or use_fp4_siglip_ffn is False
            or encoder_down_variant != 7 or decoder_gate_up_variant != 10
        )
        use_fp4 = True
    for name, value in (("fuse_image_embeds", fuse_image_embeds),
                        ("use_backbone_graph", use_backbone_graph)):
        if value is not None:
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a bool or None")
            if (config, framework) != ("groot_n17", "torch"):
                raise ValueError(f"{name} only supports GR00T N1.7 torch on RDNA")
    # Qwen3-VL is a chat-style VLM, not a VLA predict(images, ...) model. It
    # is registered in _PIPELINE_MAP for resolve_pipeline_class/discovery, but
    # load_model's VLAModel wrapper would expose the wrong runtime surface.
    if config == "qwen3_vl":
        raise NotImplementedError(
            "config='qwen3_vl' is a chat-style VLM and is not served through "
            "load_model's VLA wrapper. Construct the target frontend directly:\n"
            "    from flash_rt.frontends.torch.qwen3_vl_fp8_sm89_multimodal "
            "import Qwen3VlFp8Sm89Frontend\n"
            "    from flash_rt.frontends.torch.qwen3_vl_rtx import "
            "Qwen3VlTorchFrontendRtx\n"
            "    from flash_rt.frontends.torch.qwen3_vl_thor import "
            "Qwen3VlTorchFrontendThor\n"
            "    from flash_rt.frontends.torch.qwen3_vl_rtx_bf16 import "
            "Qwen3VlTorchFrontendRtxBF16\n"
            "See docs/qwen3_vl_fp8_sm89.md, docs/qwen3_vl_nvfp4.md, "
            "docs/qwen3_vl_thor.md and docs/qwen3_vl_rtx_bf16.md.")

    # Alpamayo 1.5 takes multi-camera frames plus ego history and returns a
    # trajectory with reasoning text, not the VLAModel predict(images) surface.
    if config == "alpamayo15":
        raise NotImplementedError(
            "config='alpamayo15' is not served through load_model's VLA wrapper. "
            "Construct the Thor frontend directly:\n"
            "    from flash_rt.frontends.torch.alpamayo15_thor import "
            "Alpamayo15TorchFrontendThor\n"
            "See docs/alpamayo15.md.")
    if config == "alpamayo15_flashdrive":
        raise NotImplementedError(
            "config='alpamayo15_flashdrive' is a streaming rollout (one call per window) and is not "
            "served through load_model's VLA wrapper. Construct the Thor frontend directly:\n"
            "    from flash_rt.frontends.torch.alpamayo15_flashdrive_thor import "
            "Alpamayo15FlashDriveTorchFrontendThor\n"
            "See docs/alpamayo15.md.")

    if framework == "jetson_pi" and (use_fp4_decoder or use_fa4):
        raise ValueError(
            "use_fp4_decoder/use_fa4 are unsupported with framework="
            "'jetson_pi'; use the Thor torch FP4/FA4 frontend instead")

    # Chameleon-7B is a chat-style VLM, not a VLA: its frontends expose
    # set_prompt(...) + generate() rather than predict(images, ...), so
    # VLAModel's result['actions'] contract does not apply. Registered in
    # _PIPELINE_MAP for discoverability only.
    if config == "chameleon":
        raise NotImplementedError(
            "config='chameleon' is a chat-style VLM and is not served through "
            "load_model's VLA wrapper. Construct it directly:\n"
            "    from flash_rt.frontends.torch.chameleon_rtx_sm87 import "
            "ChameleonTorchFrontendRtxSm87  # Jetson Orin SM87\n"
            "    from flash_rt.frontends.torch.chameleon_thor import "
            "ChameleonTorchFrontendThor  # Jetson Thor SM110\n"
            "    f = ChameleonTorchFrontendRtxSm87('/path/to/Chameleon_7B_mGPT')\n"
            "    f.set_prompt('<image>Describe this image.', images=[img])\n"
            "    print(f.generate(max_new_tokens=32))\n"
             "See docs/chameleon7b_rtx_sm87.md, docs/chameleon_thor_sm110.md "
             "and docs/chameleon_usage.md.")

    if framework == "jetson_pi":
        if config not in ("pi0", "pi05", "llm", "mllm"):
            raise ValueError(
                f"Unknown Jetson-PI config: {config}. "
                "Supported: pi0, pi05, llm, mllm")
    elif config not in ("pi05", "groot", "groot_n15", "groot_n17", "pi0",
                      "pi0fast", "lingbot_vla_v2",
                      "motus", "wan22_ti2v_5b", "cosmos3_video",
                      "cosmos3_edge", "nexn2", "qwen36_moe", "spark_x25",
                      "flint", "inkling2", "hyvla", "xvla", "ltx25", "dm05", "qwen3_4b", "lawam",
                      "molmoact2", "vla_jepa", "ora"):
        raise ValueError(
            f"Unknown config: {config}. "
            f"Supported: pi05, groot, groot_n15, groot_n17, pi0, pi0fast, lingbot_vla_v2, motus, "
            f"wan22_ti2v_5b, cosmos3_video, cosmos3_edge, nexn2, "
            f"qwen36_moe, spark_x25, flint, inkling2, hyvla, xvla, ltx25, dm05, qwen3_4b, "
            f"lawam, molmoact2, vla_jepa, ora")
    if framework not in ("torch", "jax", "jetson_pi"):
        raise ValueError(
            f"Unknown framework: {framework}. Supported: torch, jax, jetson_pi")

    # VLA-JEPA (LeRobot) takes the 8-dim robot state on every call and its
    # NVFP4 block/layer selection is calibrated on real observations before
    # capture, so it does not fit load_model's predict(images, prompt)
    # wrapper. Registered in _PIPELINE_MAP for discoverability; constructed
    # directly. Checked before GPU detection so the redirect fires anywhere.
    if config == "vla_jepa":
        raise NotImplementedError(
            "config='vla_jepa' needs the robot state on every call and a "
            "real-observation NVFP4 calibration before graph capture, so it "
            "is not served through load_model's predict(images, prompt) "
            "wrapper. Construct it directly:\n"
            "    from flash_rt.frontends.torch.vla_jepa_rtx import "
            "VlaJepaTorchFrontendRtx\n"
            "    fe = VlaJepaTorchFrontendRtx(ckpt, llm_precision='nvfp4')\n"
            "    fe.set_prompt(task, observation_frame)\n"
            "    fe.calibrate(samples)      # real (frames, state) pairs\n"
            "    actions = fe.infer(frames, state)\n"
            "See docs/vla_jepa_rtx.md.")

    # Drives the Jetson-PI provider through frt_model_runtime_v1 via ctypes.
    # No torch/jax or GPU architecture detection is involved. The action chunk
    # shape is passed explicitly by the caller (the verified pi0_base is 50x32).
    if framework == "jetson_pi":
        if config == "llm":
            from flash_rt.frontends.jetson_pi.llm import LlmJetsonPiFrontend
            return LlmJetsonPiFrontend(
                checkpoint,
                backend=backend,
                n_ctx=n_ctx,
                n_threads=n_threads,
                temp=temp,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                max_tokens=max_tokens,
                lib_path=lib_path)
        if config == "mllm":
            from flash_rt.frontends.jetson_pi.mllm import MllmJetsonPiFrontend
            return MllmJetsonPiFrontend(
                checkpoint,
                mmproj_path=mmproj_path,
                backend=backend,
                n_ctx=n_ctx,
                n_threads=n_threads,
                temp=temp,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                max_tokens=max_tokens,
                lib_path=lib_path)
        # default / "pi0": VLA path
        from flash_rt.frontends.jetson_pi.pi0 import Pi0JetsonPiFrontend
        pipe = Pi0JetsonPiFrontend(
            checkpoint,
            mmproj_path=mmproj_path,
            backend=backend,
            num_views=num_views,
            action_steps=action_steps,
            action_dim=action_dim,
            lib_path=lib_path)
        return VLAModel(pipe, framework)

    # When use_fp4=True, the default resolves to the best-known production
    # FP4 config (all 17 live encoder FFN layers + AWQ + P1 split-GU). Adding
    # use_fp4_decoder=True selects the full Thor NVFP4 tier the published
    # latency table is measured with: NVFP4 encoder attention output
    # projections, NVFP4 SigLIP FFN, and the fused GeGLU epilogue combiner.
    # Passing any sub-flag explicitly overrides the preset; None means
    # "use preset".
    if use_fp4:
        if fp4_layers is None:
            fp4_layers = tuple(range(17))
        if use_awq is None:
            use_awq = True
        if use_p1_split_gu is None:
            use_p1_split_gu = True
        if awq_alpha is None:
            awq_alpha = 0.8 if use_fp4_decoder else 0.5
        if use_fp4_encoder_attn is None:
            use_fp4_encoder_attn = bool(use_fp4_decoder)
        if use_fp4_siglip_ffn is None:
            use_fp4_siglip_ffn = bool(use_fp4_decoder)
        if encoder_p1_combiner is None:
            encoder_p1_combiner = ("epilogue_hw" if use_fp4_decoder
                                   else "lut_native")
    else:
        if fp4_layers is None:
            fp4_layers = (7, 8, 9)
        if use_awq is None:
            use_awq = False
        if use_p1_split_gu is None:
            use_p1_split_gu = False
        if awq_alpha is None:
            awq_alpha = 0.5
        if use_fp4_encoder_attn is None:
            use_fp4_encoder_attn = False
        if use_fp4_siglip_ffn is None:
            use_fp4_siglip_ffn = False
        if encoder_p1_combiner is None:
            encoder_p1_combiner = "lut_native"

    # Nex-N2-mini (qwen3_5_moe) is a text LLM, not a VLA: its frontend exposes
    # infer()->logits / generate() rather than the predict(images, ...) surface
    # that load_model's VLAModel wraps. It is registered in _PIPELINE_MAP for
    # discoverability but constructed directly (checked before GPU detection so
    # the redirect fires on any machine).
    if config == "nexn2":
        raise NotImplementedError(
            "config='nexn2' is a text LLM and is not served through "
            "load_model's VLA wrapper. Construct it directly:\n"
            "    from flash_rt.frontends.torch.nexn2_rtx import "
            "Nexn2TorchFrontendRtx\n"
            "See docs/nexn2_usage.md.")
    # MolmoAct2 is a VLA, but its observation is (3 fixed views, 14-dim robot
    # state, optional flow noise) and its CUDA Graph must be calibrated on
    # real observations before capture, so it does not fit the predict(images,
    # prompt) wrapper. Registered in _PIPELINE_MAP for discoverability;
    # constructed directly (checked before GPU detection so the redirect
    # fires on any machine).
    if config == "molmoact2":
        raise NotImplementedError(
            "config='molmoact2' needs the robot state on every call and a "
            "real-observation calibration before graph capture, so it is not "
            "served through load_model's predict(images, prompt) wrapper. "
            "Construct it directly:\n"
            "    from flash_rt.frontends.torch.molmoact2_rtx import "
            "MolmoAct2TorchFrontendRtx\n"
            "    fe = MolmoAct2TorchFrontendRtx(ckpt, precision='nvfp4')\n"
            "    fe.set_prompt(task)\n"
            "    fe.calibrate(samples)       # real (images, state) pairs\n"
            "    fe.record_infer_graph()\n"
            "    actions = fe.infer(images, state)['actions']\n"
            "See docs/molmoact2_usage.md.")
    if config == "qwen36_moe":
        raise NotImplementedError(
            "config='qwen36_moe' is a text LLM and is not served through "
            "load_model's VLA wrapper. Construct it directly:\n"
            "    from flash_rt.frontends.torch.qwen36_moe import "
            "Qwen36MoeTextFrontend              # RTX 5090 / Thor, BF16 checkpoint\n"
            "    from flash_rt.frontends.torch.qwen36_moe_mps import "
            "Qwen36MoeTorchFrontendMps    # Apple Silicon, MLX int4\n"
            "See docs/qwen36_moe_usage.md.")
    if config == "flint":
        raise NotImplementedError(
            "config='flint' is a text LLM and is not served through "
            "load_model's VLA wrapper. Construct it directly:\n"
            "    from flash_rt.frontends.torch.flint_rtx import "
            "FlintTorchFrontendRtx            # RTX 5090, NVFP4 GGUF\n"
            "    from flash_rt.frontends.torch.flint_mps import "
            "FlintTorchFrontendMps            # Apple Silicon, MLX int4\n"
            "See docs/flint_usage.md.")
    if config == "inkling2":
        raise NotImplementedError(
            "config='inkling2' is a text LLM and is not served through "
            "load_model's VLA wrapper. Construct it directly:\n"
            "    from flash_rt.frontends.torch.inkling2_mps import "
            "Inkling2TorchFrontendMps         # Apple Silicon, NVFP4 / MXFP8\n"
            "See docs/inkling2_apple_usage.md.")
    if config == "spark_x25":
        raise NotImplementedError(
            "config='spark_x25' is a text LLM and is not served through "
            "load_model's VLA wrapper. Construct it directly:\n"
            "    from flash_rt.frontends.torch.spark_x25_rtx import "
            "SparkX25TorchFrontendRtx\n"
            "See docs/spark_x25_usage.md.")
    if config == "qwen3_4b":
        raise NotImplementedError(
            "config='qwen3_4b' is a text LLM and is not served through "
            "load_model's VLA wrapper. Construct it directly:\n"
            "    from flash_rt.frontends.torch.qwen3_4b_rtx import "
            "Qwen3_4BTorchFrontendRtx    # RTX SM120\n"
            "    # (Qwen3_4BTorchFrontendRtxSm89 from the same module on SM89)\n"
            "    from flash_rt.frontends.torch.qwen3_4b_thor import "
            "Qwen3_4BTorchFrontendThor   # Jetson Thor SM110\n"
            "See docs/qwen3_4b_bf16.md.")

    from flash_rt.hardware import detect_arch, resolve_pipeline_class
    arch = detect_arch() if hardware == "auto" else hardware
    if pi05_lite is not None and arch not in ("rtx_sm120", "thor"):
        raise ValueError("pi05_lite requires rtx_sm120 or thor")
    if pi05_lite is not None and arch == "thor":
        if lite_preset_options:
            raise ValueError("Pi0.5 Lite has fixed NVFP4 layers and kernels, omit Thor preset overrides")
        if (action_horizon not in (None, 10) or action_dim not in (None, 7)
                or state_prompt_fixed_max_len is not None or state_prompt_mode != "exact"):
            raise ValueError("Pi0.5 Lite requires exact prompt lengths and 10x7 LIBERO actions")
    if config == "groot_n17" and arch in ("amd_rdna3", "amd_rdna35", "amd_rdna4"):
        if use_fp4 or use_fp16:
            raise ValueError(
                "GR00T N1.7 on RDNA supports BF16 only; "
                "leave use_fp4/use_fp16 disabled")
    if (fuse_image_embeds is not None or use_backbone_graph is not None) and arch not in (
            "amd_rdna3", "amd_rdna35", "amd_rdna4"):
        raise ValueError("fuse_image_embeds/use_backbone_graph only support GR00T N1.7 on RDNA")

    if config == "ora":
        # Ora (docs/ora_thor_sm110.md): 3 cameras + 20-d state per step, the native program owns its numerics
        # (mixed NVFP4 / FP8 checkpoint as exported, no FP8 calibration) and its graphs.
        if (framework, arch) != ("torch", "thor"):
            raise ValueError("config='ora' through load_model supports framework='torch', hardware='thor'; on RTX "
                             "SM120 construct flash_rt.models.ora.program_rtx.OraRtx (docs/ora_rtx_sm120.md)")
        if use_fp4 or use_fp16 or use_fa4 or use_fp4_decoder:
            raise ValueError("Ora runs its checkpoint's own mixed NVFP4 / FP8 tier; leave the precision flags unset")
        pipe_cls = resolve_pipeline_class(config, framework, arch)
        kw = dict(num_views=num_views, draft_checkpoint=draft_checkpoint)
        if device is not None:
            kw["device"] = device
        return VLAModel(pipe_cls(checkpoint, **kw), framework)

    if config == "lawam" and (framework, arch) != ("torch", "rtx_sm120"):
        raise ValueError("LaWAM supports framework='torch', hardware='rtx_sm120' only")

    if config == "dm05":
        if (framework, arch) != ("torch", "rtx_sm120"):
            raise ValueError("DM05 supports framework='torch', hardware='rtx_sm120' only")
        if not use_fp4 or not use_fp8 or use_fp16:
            raise ValueError("DM05 requires its mixed tier: use_fp4=True, use_fp8=True, use_fp16=False")
        if action_dim not in (None, 7) or action_horizon not in (None, 10):
            raise ValueError("DM05-LIBERO emits 10-step, 7-component action chunks")

    # Precision tier, resolved before any backend import so an impossible
    # request fails the same way on every machine, including one with no
    # accelerator of that kind installed.
    #
    # Ascend and Apple interpret named precision tiers. Other backends choose
    # their tier through use_fp8 / use_fp4 / use_fp16, and those are consulted
    # while the frontend class is being chosen, well before this point: a
    # generic tier arriving afterwards could not change the routing it was
    # supposed to control, so precision="bf16" would still select an FP4 or FP8
    # frontend. Making precision= the real selector everywhere is a change to
    # those backends and belongs in its own change, with a routing matrix
    # behind it.
    if precision not in _PRECISION_TIERS:
        raise ValueError(
            f"precision must be one of {sorted(_PRECISION_TIERS)}, got {precision!r}")
    if config == "lingbot_vla_v2":
        if framework != "torch" or arch not in ("amd_rdna3", "amd_rdna35", "amd_rdna4"):
            raise ValueError("LingBot-VLA-v2 requires framework='torch' and AMD RDNA hardware")
        if precision not in ("auto", "bf16") or (
                use_fp4 or use_fp16 or use_fa4 or use_fp4_decoder
                or use_fp4_encoder_attn or use_fp4_siglip_ffn):
            raise ValueError("LingBot-VLA-v2 on RDNA supports BF16 only")
        if action_dim is not None:
            raise ValueError("LingBot-VLA-v2 returns the policy's padded action channels")
        if fuse_image_embeds is not None or use_backbone_graph is not None:
            raise ValueError("LingBot-VLA-v2 uses infer(use_graph=...) to control its inference graph")
        pipe_cls = resolve_pipeline_class(config, framework, arch)
        kwargs = dict(num_views=num_views, num_steps=num_steps, action_horizon=action_horizon,
                      hardware=arch, use_fp8=False)
        if device is not None:
            kwargs["device"] = device
        return VLAModel(pipe_cls(checkpoint, **kwargs), framework)
    if arch == "apple_mps":
        if precision not in ("auto", "bf16"):
            raise ValueError("Apple MPS currently supports precision='bf16' only")
        if (use_fp4 or use_fp16 or use_fa4 or use_fp4_decoder
                or use_fp4_encoder_attn or use_fp4_siglip_ffn):
            raise ValueError("Apple MPS supports BF16 only; FP4, FP16 and FA4 options are unavailable")
        if state_prompt_mode != "exact" or state_prompt_fixed_max_len is not None:
            raise ValueError("Apple MPS uses eager execution and exact prompt lengths")
        if cache_frames not in (None, 1):
            raise ValueError("Apple MPS currently requires cache_frames=1")
        if use_fp8:
            logger.warning("Apple MPS uses BF16; disabling the default use_fp8 option")
        pipe_cls = resolve_pipeline_class(config, framework, arch)
        kwargs = {"num_views": num_views, "action_dim": action_dim}
        if num_steps is not None:
            kwargs["num_steps"] = num_steps
        # MPS uses torch operators directly and needs no CUDA/HIP extension,
        # calibration, autotuning, or CUDA graph capture.
        return VLAModel(pipe_cls(checkpoint, **kwargs), framework)
    if (config, framework, arch, precision) == ("pi05", "torch", "thor", "bf16"):
        if (use_fp8 or use_fp4 or use_fp16 or use_fa4 or use_fp4_decoder
                or use_fp4_encoder_attn or use_fp4_siglip_ffn):
            raise ValueError("Pi0.5 Thor BF16 requires use_fp8=False and no FP4/FP16/FA4 options")
        if (num_views != 1 or num_steps not in (None, 10) or action_horizon not in (None, 10)
                or action_dim not in (None, 7) or state_prompt_mode != "exact"
                or state_prompt_fixed_max_len is not None or cache_frames not in (None, 1)):
            raise ValueError("Pi0.5 Thor BF16 requires one view, text-only input, and 10x7 LIBERO actions")
        from flash_rt.frontends.torch.pi05_thor_bf16 import Pi05TorchFrontendThorBf16

        return VLAModel(Pi05TorchFrontendThorBf16(checkpoint), framework)
    if arch in ("rtx_sm90", "rtx_sm80"):
        # H100 and A100 / A800: the BF16 Pi0.5 pipeline is the one tier
        # validated on these targets. An unsupported config is refused first,
        # by the resolver's own message. FP4, FP16 and FA4 are options
        # somebody passed, so they raise. use_fp8=True is load_model's default
        # on every target and cannot be told from a request, so it is turned
        # off with a warning rather than routed to FP8 kernels never validated
        # there.
        from flash_rt.hardware import _SM80_ALLOWED, _SM90_ALLOWED
        allowed, target_name = {
            "rtx_sm90": (_SM90_ALLOWED, "SM90 (H100)"),
            "rtx_sm80": (_SM80_ALLOWED, "SM80 (A100 / A800)"),
        }[arch]
        if (config, framework, arch) not in allowed:
            resolve_pipeline_class(config, framework, arch)
        if (use_fp4 or use_fp16 or use_fa4 or use_fp4_decoder
                or use_fp4_encoder_attn or use_fp4_siglip_ffn):
            raise ValueError(
                f"{target_name} supports BF16 only; FP4, FP16 and FA4 options "
                "are unavailable")
        if use_fp8:
            use_fp8 = False
            logger.warning(
                f"{target_name} runs the BF16 pipeline only; turning use_fp8 "
                "(load_model's default) off")
    if precision != "auto" and arch != "npu":
        raise ValueError(
            f"precision={precision!r} is unavailable for config={config!r}, "
            f"framework={framework!r}, arch={arch!r}. Other GPU tiers are selected by "
            "use_fp8 / use_fp4 / use_fp16. Pass precision='auto'.")
    if arch == "npu" and precision == "fp8":
        raise ValueError(
            "Ascend 910/A2 parts have no FP8 tensor hardware, so "
            "precision='fp8' cannot be served. Use 'bf16' or 'int8'.")

    # Refuse before the frontend import: a frontend that imports the
    # extension at module scope would otherwise fail as a bare
    # ModuleNotFoundError, which reads as a broken install rather than as
    # a build the user still has to run. The AMD backend has its own
    # self-contained module (the CUDA extensions are neither needed nor
    # expected on a ROCm box).
    if arch in ("amd_cdna3", "amd_cdna4"):
        try:
            import flash_rt.amd.flash_rt_amd_kernels  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "flash_rt.amd.flash_rt_amd_kernels is not built (the "
                "AMD/ROCm backend's core kernels). Build it with:\n"
                f"    bash scripts/amd/build_amd.sh "
                f"{'gfx942' if arch == 'amd_cdna3' else 'gfx950'}\n"
                "or: cmake -B build-amd -S csrc/amd "
                f"-DGPU_ARCH={'gfx942' if arch == 'amd_cdna3' else 'gfx950'} && "
                "cmake --build build-amd -j\n"
                "See docs/deployment_amd.md.") from exc
    elif arch in ("amd_rdna3", "amd_rdna35", "amd_rdna4"):
        rdna_gfx, rdna_label = {
            "amd_rdna3": ("gfx1100", "RDNA 3"),
            "amd_rdna35": ("gfx1151", "RDNA 3.5"),
            "amd_rdna4": ("gfx1201", "RDNA 4"),
        }[arch]
        import torch  # initialize ROCm wheel libraries before the HIP extension
        try:
            import flash_rt.amd.flash_rt_amd_kernels  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "flash_rt.amd.flash_rt_amd_kernels is not built for the "
                f"AMD {rdna_label} backend. Build it with:\n"
                f"    bash scripts/amd/build_amd.sh {rdna_gfx}\n"
                "See the RDNA sections in docs/deployment_amd_pi05.md."
            ) from exc
        # RDNA wave32 tiers are intentionally BF16. load_model's historical
        # default is use_fp8=True; coerce that default explicitly rather than
        # routing to the gfx950 FP8 kernels.
        if use_fp8:
            use_fp8 = False
            logger.warning(
                "AMD %s backend currently supports BF16 only; "
                "disabling use_fp8.", rdna_label)
    elif arch == "npu":
        # Ascend NPU backend runs on torch_npu ops (aclnn) plus this repo's own
        # CCE kernels. No root CMake target and no PyTorch C++ extension is
        # involved, but the standalone Ascend shared objects do have to be
        # built first with scripts/npu/build.sh. 910/A2+ parts have no FP8
        # tensor hardware, so the default use_fp8=True is coerced to the
        # BF16 tier with a warning rather than silently executing a
        # precision the part cannot honour.
        try:
            import torch_npu  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "the 'npu' backend requires the CANN/torch_npu runtime "
                "(import torch_npu failed). Install torch_npu matching "
                "the installed CANN toolkit before loading a model with "
                "hardware='npu'.") from exc
        # precision="fp8" was already refused above. What remains is the
        # default use_fp8=True, which no caller chose, so it is coerced with a
        # warning rather than raised on.
        if use_fp8:
            use_fp8 = False
            logger.warning(
                "Ascend NPU backend: FP8 is not available on 910/A2 parts "
                "(no FP8 tensor hardware); falling back to the BF16 tier.")
    else:
        from flash_rt import _extensions
        _extensions.require(config=config)

    if recalibrate:
        from flash_rt.core.quant.calibrator import clear_calibration
        try:
            clear_calibration(checkpoint)
        except FileNotFoundError:
            pass
        if framework == "jax":
            from flash_rt.core.weights.weight_cache import clear_weight_cache
            try:
                clear_weight_cache(checkpoint)
            except FileNotFoundError:
                pass
        logger.info("Caches cleared for %s", checkpoint)

    if framework == "jax":
        os.environ.setdefault(
            "XLA_FLAGS",
            "--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    if use_fp16:
        if use_fp8:
            raise ValueError("use_fp16=True requires use_fp8=False")
        if (config, framework, arch) not in {
            ("pi05", "torch", "thor"),
            ("pi05", "torch", "rtx_sm120"),
            ("pi05", "torch", "rtx_sm89"),
            ("groot", "torch", "thor"),
            ("groot", "torch", "rtx_sm120"),
            ("groot_n17", "torch", "thor"),
            ("groot_n17", "torch", "rtx_sm120"),
            ("groot_n17", "torch", "rtx_sm89"),
            ("groot_n17", "torch", "amd_cdna4"),
            ("groot_n17", "torch", "amd_cdna3"),
        }:
            raise ValueError(
                "use_fp16=True is currently experimental and only supports "
                "('pi05', 'torch', 'thor'/'rtx_sm120'/'rtx_sm89'), "
                "('groot', 'torch', 'thor'/'rtx_sm120'), and "
                "('groot_n17', 'torch', "
                "'thor'/'rtx_sm120'/'rtx_sm89'/'amd_cdna3'/'amd_cdna4')")

    # FA4 is an attention-backend choice, not part of the NVFP4 tier: both
    # the FP8 Pi0.5 Thor frontend and its NVFP4 subclass accept use_fa4, and
    # the published NVFP4 speedups are measured against an FA4 FP8 baseline.
    # It is therefore deliberately independent of use_fp4 and only gated on
    # config/framework/hardware.
    if use_fa4 and (
            config != "pi05" or framework != "torch" or arch != "thor"):
        raise ValueError(
            "use_fa4=True only supports config='pi05', framework='torch' "
            f"on Thor; got config={config!r}, framework={framework!r}, "
            f"hardware={arch!r}")

    for _name, _value in (("use_fp4_decoder", use_fp4_decoder),
                          ("use_fp4_encoder_attn", use_fp4_encoder_attn),
                          ("use_fp4_siglip_ffn", use_fp4_siglip_ffn)):
        if not _value:
            continue
        if not use_fp4:
            raise ValueError(f"{_name}=True requires use_fp4=True")
        if (config, framework, arch) != ("pi05", "torch", "thor"):
            raise ValueError(
                f"{_name}=True only supports config='pi05', "
                "framework='torch', hardware='thor'; got "
                f"config={config!r}, framework={framework!r}, hardware={arch!r}")

    if pi05_lite is not None and arch == "thor":
        from flash_rt.frontends.torch.pi05_thor_lite import Pi05TorchFrontendThorLite
        pipe_cls = Pi05TorchFrontendThorLite
        # Lite owns its NVFP4 projections. Never fall back to the FP8 preset.
        use_fp4 = False
    else:
        pipe_cls = resolve_pipeline_class(config, framework, arch)

    # GROOT N1.7 on RTX defaults to the framework-conforming FP8 frontend.
    # rtx_sm120 keeps the historical shared-base registration and is refined
    # here to the explicit FP8 production frontend. rtx_sm89 is already
    # registered directly to its dedicated FP8 frontend in _PIPELINE_MAP.
    if config == "groot_n17" and framework == "torch" \
            and arch in ("rtx_sm120", "rtx_sm89") and not use_fp16:
        if not use_fp8:
            raise ValueError(
                "GROOT N1.7 on RTX defaults to FP8; there is no separate "
                "non-FP16 BF16 fallback. For the non-quantized full-FP16 "
                "reference pass use_fp16=True, use_fp8=False.")
        groot_kernels = os.environ.get("FLASHRT_GROOT_N17_KERNEL_MODE") or "skinny"
        if (arch == "rtx_sm89" or use_fp4) and groot_kernels not in ("skinny", "fused"):
            raise ValueError(
                "FLASHRT_GROOT_N17_KERNEL_MODE must be skinny or fused, got "
                f"{groot_kernels!r}")
        if arch == "rtx_sm120" and use_fp4 and groot_kernels == "fused":
            # The whole call on fused kernels (INT8 backbone, NVFP4 DiT).
            from flash_rt.frontends.torch.groot_n17_rtx_fused import (
                GrootN17TorchFrontendRtxFused,
            )
            pipe_cls = GrootN17TorchFrontendRtxFused
        elif arch == "rtx_sm89" and groot_kernels == "fused":
            # The whole call on fused kernels (INT8 backbone, INT4 DiT weights).
            from flash_rt.frontends.torch.groot_n17_rtx_fused_sm89 import (
                GrootN17TorchFrontendRtxFusedSm89,
            )
            pipe_cls = GrootN17TorchFrontendRtxFusedSm89
            use_fp4 = False  # it has its own precisions
        elif arch == "rtx_sm120" and use_fp4:
            # NVFP4 DiT action head on the skinny W4A4 family (FP8 backbone).
            from flash_rt.frontends.torch.groot_n17_rtx_fp4 import (
                GrootN17TorchFrontendRtxFP4,
            )
            pipe_cls = GrootN17TorchFrontendRtxFP4
        elif arch == "rtx_sm120":
            from flash_rt.frontends.torch.groot_n17_rtx_fp8 import (
                GrootN17TorchFrontendRtxFP8,
            )
            pipe_cls = GrootN17TorchFrontendRtxFP8

    # Pi0.5 on SM89, opt-in: the whole call on fused kernels (INT8 prefix,
    # INT4 action expert weights).
    if (config, framework, arch) == ("pi05", "torch", "rtx_sm89") and not use_fp16 \
            and (os.environ.get("FLASHRT_PI05_KERNEL_MODE") or "").lower() == "fused":
        from flash_rt.frontends.torch.pi05_rtx_fused_sm89 import (
            Pi05TorchFrontendRtxFusedSm89,
        )
        no_counterpart = [name for name, given in (
            ("use_fp8=False", not use_fp8),
            ("cache_frames", cache_frames not in (None, 1)),
            ("vision_pool_factor", vision_pool_factor not in (None, 1)),
            ("vision_num_layers", vision_num_layers not in (None, 27)),
            ("state_prompt_mode", state_prompt_mode != "exact")) if given]
        if no_counterpart:
            raise ValueError(
                "FLASHRT_PI05_KERNEL_MODE=fused runs the whole model on every "
                f"call; it does not take {', '.join(no_counterpart)}")
        pipe_cls = Pi05TorchFrontendRtxFusedSm89
        use_fp4 = False  # it has its own precisions

    # GROOT N1.7 on AMD CDNA4 defaults to the FP8-backbone frontend
    # (bf16 DiT), mirroring the RTX FP8 production tier; _PIPELINE_MAP
    # already resolves amd_cdna4 to GrootN17TorchFrontendAmd. There is
    # no BF16-only fallback, and the full-FP16 reference is not yet
    # ported (use_fp16=True raises NotImplementedError below).
    if config == "groot_n17" and framework == "torch" \
            and arch in ("amd_cdna3", "amd_cdna4") \
            and not use_fp16 and not use_fp8:
        raise ValueError(
            f"GROOT N1.7 on {arch} defaults to FP8; there is no "
            "separate BF16-only fallback. The non-quantized full-FP16 "
            "reference (use_fp16=True, use_fp8=False) is not yet ported "
            "to AMD.")

    # GROOT N1.7 on Thor (SM110) runs the FP8 backbone (+ bf16 DiT) by
    # default. There is no BF16-only fallback; the non-quantized reference is
    # the explicit full-FP16 path (use_fp16=True with use_fp8=False), so a
    # bare use_fp8=False is rejected rather than silently ignored.
    if config == "groot_n17" and framework == "torch" and arch == "thor" \
            and not use_fp16 and not use_fp8:
        raise ValueError(
            "GROOT N1.7 on Thor defaults to FP8; there is no BF16-only "
            "fallback. For the non-quantized full-FP16 reference pass "
            "use_fp16=True together with use_fp8=False.")

    # GROOT N1.7 on Thor with use_fp4=True: NVFP4 DiT action head +
    # NVFP4 cross-KV + vectorized backbone tier on top of the FP8
    # backbone (fastest verified Thor config).
    _n17_thor_fp4 = (use_fp4 and config == "groot_n17"
                     and framework == "torch" and arch == "thor")
    if _n17_thor_fp4 and use_fp16:
        raise ValueError("use_fp4=True is incompatible with use_fp16=True "
                         "for GROOT N1.7 on Thor")

    if use_fp16:
        if config == "pi05" and framework == "torch" and arch == "thor":
            # Pi0.5 Thor keeps FP8 and full-FP16 in the same frontend; the
            # use_fp8=False kwarg below selects the FP16 kernel path.
            pass
        elif config == "groot" and framework == "torch" and arch == "thor":
            # GROOT N1.6 Thor full-FP16 reference: the same fully-kernelized,
            # CUDA-graph pipeline as the FP8 production frontend, with the
            # GEMMs run in FP16 instead of per-tensor FP8.
            from flash_rt.frontends.torch.groot_thor_fp16 import (
                GrootTorchFrontendThorFP16,
            )
            pipe_cls = GrootTorchFrontendThorFP16
        elif config == "groot_n17" and framework == "torch" and arch == "thor":
            # N1.7 Thor full-FP16 reference (no FP8): ViT / DeepStack / LLM /
            # VL-self-attn run fp16_nn on the shadow weights, and the DiT
            # action head runs the bf16 (non-FP8) graph (_DIT_USE_FP8=False).
            from flash_rt.frontends.torch.groot_n17_thor_fp16 import (
                GrootN17TorchFrontendThorFP16,
            )
            pipe_cls = GrootN17TorchFrontendThorFP16
        else:
            if config == "pi05":
                from flash_rt.frontends.torch.pi05_rtx_fp16 import (
                    Pi05TorchFrontendRtxFP16,
                )
                pipe_cls = Pi05TorchFrontendRtxFP16
            elif config == "groot":
                from flash_rt.frontends.torch.groot_rtx_fp16 import (
                    GrootTorchFrontendRtxFP16,
                )
                pipe_cls = GrootTorchFrontendRtxFP16
            else:  # config == "groot_n17"
                if arch in ("amd_cdna3", "amd_cdna4"):
                    raise NotImplementedError(
                        "the GROOT N1.7 full-FP16 reference is not yet "
                        f"ported to {arch}; use the default FP8 tier "
                        "(use_fp8=True, use_fp16=False)")
                if arch == "rtx_sm89":
                    from flash_rt.frontends.torch.groot_n17_rtx_sm89_fp16 import (
                        GrootN17TorchFrontendRtxSm89FP16,
                    )
                    pipe_cls = GrootN17TorchFrontendRtxSm89FP16
                else:
                    from flash_rt.frontends.torch.groot_n17_rtx_fp16 import (
                        GrootN17TorchFrontendRtxFP16,
                    )
                    pipe_cls = GrootN17TorchFrontendRtxFP16

    # ── FP4 routing (GROOT N1.7 torch on Thor) ──
    if _n17_thor_fp4:
        try:
            import flash_rt.flash_rt_fp4 as _fvk_fp4_n17
            if not _fvk_fp4_n17.has_nvfp4():
                logger.warning(
                    "flash_rt_fp4 loaded but has_nvfp4()=False (SM100+ "
                    "required). Falling back to the FP8 tier.")
                _n17_thor_fp4 = False
        except ImportError:
            logger.warning(
                "flash_rt_fp4 extension not available. Falling back to the "
                "FP8 tier.")
            _n17_thor_fp4 = False
        if _n17_thor_fp4:
            from flash_rt.frontends.torch.groot_n17_thor_fp4 import (
                GrootN17TorchFrontendThorFP4,
            )
            pipe_cls = GrootN17TorchFrontendThorFP4
            logger.info("GROOT N1.7 Thor NVFP4 tier enabled")
        use_fp4 = False  # do not fall through to the Pi0.5 FP4 routing

    # DM05 owns its explicit mixed tier; do not route through the Thor FP4 module.
    _dm05_fp4 = config == "dm05" and use_fp4
    if _dm05_fp4:
        use_fp4 = False

    # ── FP4 routing (Pi0.5 torch + Pi0.5 JAX on Thor, HyVLA torch on Thor) ──
    _hyvla_fp4 = False
    _rtx_nvfp4 = False
    if use_fp4 and framework == "torch" and arch == "rtx_sm120" \
            and config in ("pi05", "groot_n17"):
        # RTX SM120 NVFP4 tiers live in flash_rt_kernels (skinny W4A4 family
        # and the SM120 block-scaled GEMMs), not in the Thor flash_rt_fp4
        # extension. GROOT N1.7 was routed to its NVFP4 frontend above; Pi0.5
        # gets the NVFP4 prefix and decoder tiers on the RTX frontend, or,
        # with Fused or Lite, a frontend of its own that has
        # the whole call on fused NVFP4 kernels.
        _rtx_nvfp4 = True
        use_fp4 = False
        if config == "pi05" and not use_fp16 \
                and (pi05_lite is not None or pi05_mode == "fused"):
            from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import (
                Pi05TorchFrontendRtxFusedNvfp4,
            )
            pipe_cls = Pi05TorchFrontendRtxFusedNvfp4
            _rtx_nvfp4 = False
    if use_fp4:
        _fp4_ok = (
            (config == "pi05" and framework in ("torch", "jax") and arch == "thor")
            or (config == "hyvla" and framework == "torch" and arch == "thor")
        )
        # HyVLA on RTX SM120 provides its NVFP4 expert tier through
        # flash_rt_kernels (tcgen05 NVFP4), not the Thor flash_rt_fp4
        # extension, so route it explicitly and skip the _fvk_fp4 probe.
        if config == "hyvla" and framework == "torch" and arch == "rtx_sm120":
            _hyvla_fp4 = True
            logger.info("HyVLA RTX SM120 NVFP4 expert tier enabled")
            use_fp4 = False  # routed; skip the Pi0.5 path below
        elif not _fp4_ok:
            if config == "hyvla" and arch == "rtx_sm87":
                logger.warning(
                    "use_fp4=True is not supported for config='hyvla' on "
                    "Jetson Orin SM87 (no native FP4 tensor cores). "
                    "Falling back to the HyVLA INT8/BF16 path.")
            else:
                logger.warning(
                    "use_fp4=True is only supported for config='pi05' with "
                    "framework in ('torch', 'jax') on Thor, config='hyvla' "
                    "with framework='torch' on Thor, or config in ('pi05', "
                    "'groot_n17') with framework='torch' on RTX SM120; got "
                    "config='%s' framework='%s' hardware='%s'. Falling back "
                    "to FP8.", config, framework, arch)
            use_fp4 = False
        else:
            try:
                import flash_rt.flash_rt_fp4 as _fvk_fp4
                if not _fvk_fp4.has_nvfp4():
                    if use_fp4_decoder:
                        raise RuntimeError(
                            "use_fp4_decoder=True requires flash_rt_fp4 built "
                            "with SM110 NVFP4 support")
                    logger.warning(
                        "flash_rt_fp4 loaded but has_nvfp4()=False (SM100+ required). "
                        "Falling back to FP8.")
                    use_fp4 = False
            except ImportError as exc:
                if use_fp4_decoder:
                    raise RuntimeError(
                        "use_fp4_decoder=True requires the flash_rt_fp4 "
                        "extension") from exc
                logger.warning(
                    "flash_rt_fp4 extension not available. Falling back to FP8.")
                use_fp4 = False

            if use_fp4:
                if config == "hyvla":
                    from flash_rt.frontends.torch.hyvla_thor import (
                        HyVLATorchFrontendThor,
                    )
                    pipe_cls = HyVLATorchFrontendThor
                    _hyvla_fp4 = True
                    logger.info("HyVLA Thor FP4 tier enabled")
                    use_fp4 = False  # routed; skip Pi0.5 path below
                elif framework == "torch":
                    from flash_rt.frontends.torch.pi05_thor_fp4 import (
                        Pi05TorchFrontendThorFP4,
                        Pi05TorchFrontendThorFP4Optimized,
                    )
                    pipe_cls = (Pi05TorchFrontendThorFP4Optimized
                                if use_fp4_decoder else Pi05TorchFrontendThorFP4)
                else:  # framework == "jax"
                    from flash_rt.frontends.jax.pi05_thor_fp4 import (
                        Pi05JaxFrontendThorFP4,
                    )
                    pipe_cls = Pi05JaxFrontendThorFP4
                logger.info(
                    "FP4 enabled (framework=%s): encoder FFN layers %s, "
                    "decoder=%s",
                    framework, sorted(fp4_layers), use_fp4_decoder)

    # Build the kwarg set per-model so we only pass args the target class
    # actually accepts. Keeps the dispatch table simple while still letting
    # users specify groot/pi0fast knobs.
    import inspect
    sig = inspect.signature(pipe_cls)
    if config == "groot_n17" and arch == "thor":
        parameters = dict(sig.parameters)
        for base in pipe_cls.__mro__[1:]:
            for name, parameter in inspect.signature(base).parameters.items():
                parameters.setdefault(name, parameter)
        from types import SimpleNamespace
        sig = SimpleNamespace(parameters=parameters)
    kwargs: dict = {"num_views": num_views}
    if pi05_lite is not None:
        kwargs["pi05_lite"] = pi05_lite
    for name, value in (("fuse_image_embeds", fuse_image_embeds),
                        ("use_backbone_graph", use_backbone_graph)):
        if value is None:
            continue
        if config != "groot_n17" or framework != "torch" or name not in sig.parameters:
            raise ValueError(f"{name} is not supported by {pipe_cls.__name__}")
        kwargs[name] = value
    if config == "xvla":
        if xvla_precision not in ("bf16", "fp8", "nvfp4"):
            raise ValueError(
                f"xvla_precision must be one of bf16/fp8/nvfp4; got {xvla_precision!r}"
            )
        kwargs["precision"] = xvla_precision
    if (arch in ("amd_rdna3", "amd_rdna35", "amd_rdna4")
            and "action_dim" in sig.parameters and action_dim is not None):
        kwargs["action_dim"] = action_dim
    if "hardware" in sig.parameters:
        kwargs["hardware"] = arch
    if "use_fp8" in sig.parameters:
        kwargs["use_fp8"] = use_fp8
    if _rtx_nvfp4 and config == "pi05":
        if "decoder_precision" in sig.parameters and "prefix_precision" in sig.parameters:
            kwargs["prefix_precision"] = "nvfp4"
            kwargs["decoder_precision"] = "nvfp4"
        else:
            logger.warning(
                "use_fp4=True: %s has no NVFP4 tier; falling back to FP8.",
                pipe_cls.__name__)
    # A named tier reaches here only for the Ascend backend, and only as
    # "bf16" or "int8"; everything else was refused before the frontend was
    # chosen. A frontend that cannot take the tier is an error rather than a
    # silent downgrade, because an INT8 request that quietly ran BF16 would be
    # measured as a regression and reported as a win.
    if precision in ("int8", "bf16"):
        if "use_int8" not in sig.parameters:
            raise ValueError(
                f"{pipe_cls.__name__} (config={config}, arch={arch}) has no "
                f"selectable INT8 tier; pass precision='auto'")
        kwargs["use_int8"] = precision == "int8"
    if config == "pi05" and arch == "thor" and framework == "torch" and action_horizon is not None:
        if "action_horizon" in sig.parameters:
            kwargs["action_horizon"] = action_horizon
        elif action_horizon != 10:
            raise ValueError("This Thor Pi0.5 preset only supports 10 action rows")
    if use_fa4 and "use_fa4" in sig.parameters:
        kwargs["use_fa4"] = True
    if config == "pi0fast":
        kwargs.update(
            autotune=autotune,
            decode_cuda_graph=decode_cuda_graph,
            decode_graph_steps=decode_graph_steps,
            max_decode_steps=max_decode_steps,
        )
    elif config in ("groot", "groot_n15", "groot_n17"):
        # rtx-side GROOT accepts embodiment_tag + action_horizon; Thor-side
        # GROOT accepts embodiment_tag + autotune. Feature-detect via the
        # concrete class signature so one call site works for both.
        if "autotune" in sig.parameters:
            kwargs["autotune"] = autotune
        if "embodiment_tag" in sig.parameters and embodiment_tag is not None:
            kwargs["embodiment_tag"] = embodiment_tag
        if "action_horizon" in sig.parameters and action_horizon is not None:
            kwargs["action_horizon"] = action_horizon
    elif config == "wan22_ti2v_5b":
        if "autotune" in sig.parameters:
            kwargs["autotune"] = autotune
    elif config == "ltx25":
        # The execution assembly is the decision a caller of this model has
        # to make, so it belongs in the signature rather than in an
        # environment variable: which attention backend, whether the fused
        # FFN chain is installed, and whether the denoise loop is compiled
        # and captured. Each is forwarded only when the frontend declares
        # it, and only when the caller asked -- leaving the frontend's own
        # defaults in place otherwise.
        for name, value in (("attention", attention), ("fuse", fuse),
                            ("compile_mode", compile_mode)):
            if value is not None and name in sig.parameters:
                kwargs[name] = value
    elif config == "dm05":
        kwargs["use_fp4"] = _dm05_fp4
        if num_steps is not None:
            kwargs["num_steps"] = num_steps
    elif config == "hyvla":
        # The NVFP4 tier must reach the frontend explicitly; the generic
        # kwarg set never forwards use_fp4. It is the RTX SM120 default
        # (NVFP4 ViT + prefill, expert tower on FP8 block-128: cosine
        # 0.99977, ~55.6 ms) when the caller did not ask for the BF16
        # reference path, and it is selected by an explicit
        # load_model(use_fp4=True).
        if "use_fp4" in sig.parameters:
            if _hyvla_fp4 or (arch == "rtx_sm120" and use_fp8):
                kwargs["use_fp4"] = True
                # The expert denoise tower stays on FP8 unless the caller
                # opts into use_fp4_expert (frontend default False).
                if "use_fp4_expert" in sig.parameters:
                    kwargs["use_fp4_expert"] = False
        # FP8 tier = the validated production config (fp8 + fused
        # megakernels); select it explicitly when the frontend accepts it.
        if use_fp8 and "use_fused" in sig.parameters:
            kwargs["use_fused"] = True
        if "use_autotune" in sig.parameters:
            kwargs["use_autotune"] = bool(autotune)
    elif config == "cosmos3_edge":
        # Official Cosmos Framework baseline runner. Runtime knobs such as
        # output_dir, seed, benchmark, and local Wan VAE path are infer() args.
        pass
    else:
        # pi05, pi0 — both Thor and rtx variants take (checkpoint, num_views, autotune)
        # or (checkpoint, num_views). Feature-detect.
        if "autotune" in sig.parameters:
            kwargs["autotune"] = autotune
        if "weight_cache" in sig.parameters:
            kwargs["weight_cache"] = weight_cache
        # Orin-specific performance parameters (passed only when accepted and set).
        if num_steps is not None and "num_steps" in sig.parameters:
            kwargs["num_steps"] = num_steps
        if vision_pool_factor is not None and "vision_pool_factor" in sig.parameters:
            kwargs["vision_pool_factor"] = vision_pool_factor
        if vision_num_layers is not None and "vision_num_layers" in sig.parameters:
            kwargs["vision_num_layers"] = vision_num_layers
        if cache_frames is not None and "cache_frames" in sig.parameters:
            kwargs["cache_frames"] = cache_frames
        # Pi0.5 state-in-prompt graph strategy: "exact" (default, per-length
        # capture) / "fixed" (opt-in, one graph). Forwarded only if accepted.
        if "state_prompt_mode" in sig.parameters:
            kwargs["state_prompt_mode"] = state_prompt_mode
        if (state_prompt_fixed_max_len is not None and
                "state_prompt_fixed_max_len" in sig.parameters):
            kwargs["state_prompt_fixed_max_len"] = state_prompt_fixed_max_len
        # FP4 frontend accepts these extra kwargs (only set when the class
        # actually accepts them — base class ignores, FP4 subclass uses).
        if use_fp4 and "use_fp4_encoder_ffn" in sig.parameters:
            kwargs["use_fp4_encoder_ffn"] = True
            kwargs["fp4_layers"] = fp4_layers
            if use_fp4_decoder and "use_fp4_decoder" in sig.parameters:
                kwargs["use_fp4_decoder"] = True
            if "use_fp4_encoder_attn" in sig.parameters:
                kwargs["use_fp4_encoder_attn"] = bool(use_fp4_encoder_attn)
            if "use_fp4_siglip_ffn" in sig.parameters:
                kwargs["use_fp4_siglip_ffn"] = bool(use_fp4_siglip_ffn)
            if "use_awq" in sig.parameters:
                kwargs["use_awq"] = bool(use_awq)
                kwargs["awq_alpha"] = float(awq_alpha)
            if "use_p1_split_gu" in sig.parameters:
                kwargs["use_p1_split_gu"] = bool(use_p1_split_gu)
            if "encoder_p1_combiner" in sig.parameters:
                kwargs["encoder_p1_combiner"] = encoder_p1_combiner
            if "encoder_down_variant" in sig.parameters:
                kwargs["encoder_down_variant"] = int(encoder_down_variant)
            if "decoder_gate_up_variant" in sig.parameters:
                kwargs["decoder_gate_up_variant"] = int(
                    decoder_gate_up_variant)

    pipe = pipe_cls(checkpoint, **kwargs)

    logger.info(
        "Model loaded: config=%s, framework=%s, arch=%s, class=%s",
        config, framework, arch, pipe_cls.__name__)
    return VLAModel(pipe, framework)
