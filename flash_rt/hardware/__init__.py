"""FlashRT hardware-dispatch layer.

Detects the current GPU's compute capability and maps
``(config, framework, arch)`` triples to concrete frontend classes in
``flash_rt.frontends.*``.

``flash_rt.api.load_model`` calls ``resolve_pipeline_class`` so user
code doesn't need to know whether it's running on Jetson Thor (SM110),
an RTX 5090 (SM120), or an RTX 4090 (SM89).

Adding a new model
-------------------
External packages can register new models by mutating ``_PIPELINE_MAP``
at import time::

    from flash_rt.hardware import _PIPELINE_MAP
    _PIPELINE_MAP[("mymodel", "torch", "rtx_sm120")] = (
        "mymodel_plugin.frontend", "MyModelTorchFrontend"
    )

See ``docs/plugin_model_template.md`` for the full worked example.

Adding a new hardware target
-----------------------------
Extend ``detect_arch`` to return a new arch string, then add entries
to ``_PIPELINE_MAP`` for each (config, framework, new_arch) combination.
"""

from __future__ import annotations


def detect_arch() -> str:
    """Return a short string identifier for the current accelerator.

    Supported:
        ``"npu"``       — Huawei Ascend via torch_npu (CANN 7/8, 910/A2+)
        ``"thor"``      — Jetson AGX Thor, SM110 (cc 11.0)
        ``"rtx_sm120"`` — RTX 5090 / DGX Spark GB10 Blackwell, SM120/SM121
        ``"rtx_sm89"``  — RTX 4090 / Ada, SM89 (cc 8.9)
        ``"rtx_sm87"``  — Jetson Orin via RTX consumer backend, SM87 (cc 8.7)
        ``"rtx_sm90"``  — H100 (Hopper), SM90 (cc 9.0); Pi0.5 torch, BF16
        ``"rtx_sm80"``  — A100 / A800 (datacenter Ampere), SM80 (cc 8.0); Pi0.5 torch, BF16
        ``"amd_cdna3"`` — AMD Instinct MI300 series, ROCm (gfx942)
        ``"amd_cdna4"`` — AMD Instinct MI350 series, ROCm (gfx950)
        ``"amd_rdna3"``  — AMD RDNA 3 (gfx1100 / Radeon Pro W7900D)
        ``"amd_rdna35"`` — AMD RDNA 3.5 (gfx1151 / Radeon 8060S)
        ``"amd_rdna4"``  — AMD RDNA 4 (gfx1201 / Radeon AI PRO R9700)
        ``"apple_mps"`` — Apple Silicon (Pi0.5 BF16 via PyTorch MPS; Flint, Qwen3.6-35B-A3B and Inkling 2
                          Mini on the native Metal plan)

    Raises RuntimeError if no supported accelerator is available or the
    card has an unsupported SM level. Deliberately strict: silently
    falling back to the wrong backend would hide latency/correctness
    regressions.

    **Order matters and is visible to callers.** The Ascend probe runs
    before the CUDA one, because on a CANN box ``torch.cuda.is_available()``
    is False while the part is perfectly usable, so a CUDA-first order would
    reject a working machine. The consequence is that on a host carrying both
    a usable Ascend device and a CUDA GPU, ``hardware="auto"`` selects the
    NPU. Pass ``hardware="rtx_sm120"`` (or whichever applies) to pin the
    other one; an explicit choice is never overridden.
    """
    try:
        import torch
    except ImportError as e:
        raise RuntimeError(
            "FlashRT requires PyTorch for GPU detection") from e
    # Ascend NPU (torch_npu). Routed before CUDA because on a CANN box
    # ``torch.cuda.is_available()`` is False while ``torch.npu`` exists.
    # Importing torch_npu registers the ``torch.npu`` namespace; on a
    # non-Ascend machine the import simply fails and we fall through.
    try:
        import torch_npu  # noqa: F401
        npu_available = bool(torch.npu.is_available())
    except Exception:
        npu_available = False
    if npu_available:
        return "npu"
    if not torch.cuda.is_available():
        import platform
        mps = getattr(torch.backends, "mps", None)
        if (platform.system() == "Darwin" and platform.machine() == "arm64"
                and mps is not None and mps.is_available()):
            return "apple_mps"
        raise RuntimeError(
            "FlashRT requires a supported CUDA, ROCm, Ascend, or Apple Silicon "
            "MPS accelerator; none is available")
    if getattr(torch.version, "hip", None):
        # ROCm build: route by the gfx architecture name, not the CUDA
        # cc tuple (which ROCm fills with unrelated values).
        gcn = torch.cuda.get_device_properties(0).gcnArchName
        base_arch = gcn.split(":", 1)[0]
        if base_arch == "gfx942":
            return "amd_cdna3"
        if base_arch == "gfx950":
            return "amd_cdna4"
        if base_arch == "gfx1100":
            return "amd_rdna3"
        if base_arch == "gfx1151":
            return "amd_rdna35"
        if base_arch == "gfx1201":
            return "amd_rdna4"
        raise RuntimeError(
            f"FlashRT: unsupported ROCm GPU arch {gcn!r}. "
            "Supported: gfx942 (MI300 series / CDNA3), "
            "gfx950 (MI350 series / CDNA4), gfx1100 (W7900D / RDNA 3), gfx1151 "
            "(Radeon 8060S / Ryzen AI Max+ 395), or gfx1201 "
            "(Radeon AI PRO R9700 / RDNA 4).")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) == (11, 0):
        return "thor"
    if (major, minor) in ((12, 0), (12, 1)):
        return "rtx_sm120"
    if (major, minor) == (8, 7):
        return "rtx_sm87"
    if (major, minor) == (8, 9):
        return "rtx_sm89"
    if (major, minor) == (9, 0):
        return "rtx_sm90"
    if (major, minor) == (8, 0):
        return "rtx_sm80"
    raise RuntimeError(
        f"FlashRT: unsupported GPU SM {major}.{minor}. "
        f"Supported architectures: SM110 (Thor), SM120/SM121 (Blackwell), "
        f"SM89 (RTX 4090), SM87 (Jetson Orin experimental), "
        f"SM90 (H100, Pi0.5 BF16), SM80 (A100 / A800, Pi0.5 BF16)."
    )


# Dispatch table: (config, framework, arch) → (module_path, class_name).
# Resolved lazily at load_model time so importing ``flash_rt`` does not
# drag in every backend. External plugins may add entries to this dict
# to register new models — see ``docs/plugin_model_template.md``.
_PIPELINE_MAP: dict[tuple[str, str, str], tuple[str, str]] = {
    # Higgs is TTS, constructed directly through its factory rather than the
    # VLA wrapper. RDNA capabilities bind precision implementations at setup.
    ("higgs_audio_v3", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.higgs_audio_v3_rtx", "HiggsAudioV3TorchFrontendRtx"),
    ("higgs_audio_v3", "torch", "rtx_sm89"):
        ("flash_rt.frontends.torch.higgs_audio_v3_rtx", "HiggsAudioV3TorchFrontendRtx"),
    ("higgs_audio_v3", "torch", "amd_rdna3"):
        ("flash_rt.amd.frontends.torch.higgs_audio_v3_rdna", "HiggsAudioV3TorchFrontendAmdRdna"),
    ("higgs_audio_v3", "torch", "amd_rdna35"):
        ("flash_rt.amd.frontends.torch.higgs_audio_v3_rdna", "HiggsAudioV3TorchFrontendAmdRdna"),
    ("higgs_audio_v3", "torch", "amd_rdna4"):
        ("flash_rt.amd.frontends.torch.higgs_audio_v3_rdna", "HiggsAudioV3TorchFrontendAmdRdna"),
    # ── MolmoAct2 (allenai) VLA ──
    # Native-kernel RTX SM120 path: ViT + pooled adapter + Qwen2.5-style
    # VLM prefill + per-layer-KV flow-matching action expert, captured as
    # one CUDA Graph. See flash_rt/models/molmoact2/pipeline_rtx.py.
    ("molmoact2", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.molmoact2_rtx",
         "MolmoAct2TorchFrontendRtx"),

    # ── Spark-X2.5-4B ──
    # Discovery only, like qwen3_vl: this is a text decoder, not a VLA, so it is
    # constructed directly rather than through load_model's wrapper. SM120 only
    # -- the kernels build into a separate module gated on GPU_ARCH 120.
    ("spark_x25", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.spark_x25_rtx", "SparkX25TorchFrontendRtx"),
    # Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, NVFP4 / MXFP8 experts) with its DSpark drafter: text LLM,
    # constructed directly. SM120 kernels in the separate module flash_rt_inkling2 (FLASHRT_ENABLE_INKLING2).
    ("inkling2", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.inkling2_rtx", "Inkling2TorchFrontendRtx"),
    # Flint (RecursiveSI/flint) official NVFP4 GGUF: text LLM, constructed directly (see flash_rt/api.py).
    ("flint", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.flint_rtx", "FlintTorchFrontendRtx"),
    # Flint MLX affine int4 checkpoint (RecursiveSI/flint-int4) on Apple Silicon through the native Metal
    # plan (no torch at runtime): text LLM, constructed directly (see flash_rt/api.py).
    ("flint", "torch", "apple_mps"):
        ("flash_rt.frontends.torch.flint_mps", "FlintTorchFrontendMps"),
    # Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, NVFP4 / MXFP8 experts) on Apple Silicon through the native
    # Metal plan (no torch at runtime), with its DSpark drafter: text LLM, constructed directly (see flash_rt/api.py).
    ("inkling2", "torch", "apple_mps"):
        ("flash_rt.frontends.torch.inkling2_mps", "Inkling2TorchFrontendMps"),

    # DM05 uses its own Gemma3 prefix and action expert; it is not a Pi0.5 checkpoint.
    ("dm05", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.dm05_rtx", "Dm05TorchFrontendRtx"),

    # LaWAM (LeRobot checkpoint): Qwen3-VL + latent action model + flow DiT.
    ("lawam", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.lawam_rtx", "LawamTorchFrontendRtx"),

    # ── VLA-JEPA (LeRobot) ──
    # Registered for discovery. The policy takes the 8-dim robot state on every
    # call and needs a real-observation NVFP4 calibration before graph capture,
    # so load_model redirects to the direct frontend (docs/vla_jepa_rtx.md).
    ("vla_jepa", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.vla_jepa_rtx", "VlaJepaTorchFrontendRtx"),

    # ── Pi0.5 ──
    ("pi05", "torch", "thor"):
        ("flash_rt.frontends.torch.pi05_thor", "Pi05TorchFrontendThor"),
    ("pi05", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.pi05_rtx", "Pi05TorchFrontendRtx"),
    ("pi05", "torch", "rtx_sm87"):
        ("flash_rt.frontends.torch.pi05_rtx", "Pi05TorchFrontendRtx"),
    # H100 (SM90, Hopper): the RTX frontend bound to its BF16 pipeline. The
    # binding class refuses the FP8 / NVFP4 / INT8 tiers, none of which is
    # validated on SM90. See docs/pi05_sm90.md.
    ("pi05", "torch", "rtx_sm90"):
        ("flash_rt.frontends.torch.pi05_rtx_sm90", "Pi05TorchFrontendRtxSm90"),
    # A100 / A800 (SM80, datacenter Ampere): the same fused BF16 lowerings
    # without the cluster kernels, and the arithmetic option. See
    # docs/pi05_sm80.md.
    ("pi05", "torch", "rtx_sm80"):
        ("flash_rt.frontends.torch.pi05_rtx_sm80", "Pi05TorchFrontendRtxSm80"),
    ("pi05", "torch", "amd_cdna4"):
        ("flash_rt.amd.frontends.torch.pi05", "Pi05TorchFrontendAmd"),
    ("pi05", "torch", "amd_cdna3"):
        ("flash_rt.amd.frontends.torch.pi05", "Pi05TorchFrontendAmd"),
    ("pi05", "torch", "amd_rdna3"):
        ("flash_rt.amd.frontends.torch.pi05_rdna",
         "Pi05TorchFrontendAmdRdna"),
    ("pi05", "torch", "amd_rdna35"):
        ("flash_rt.amd.frontends.torch.pi05_rdna",
         "Pi05TorchFrontendAmdRdna"),
    ("pi05", "torch", "amd_rdna4"):
        ("flash_rt.amd.frontends.torch.pi05_rdna",
         "Pi05TorchFrontendAmdRdna"),
    ("pi05", "torch", "npu"):
        ("flash_rt.npu.frontends.torch.pi05", "Pi05TorchFrontendNpu"),
    ("pi05", "torch", "apple_mps"):
        ("flash_rt.frontends.torch.pi05_mps", "Pi05TorchFrontendMps"),
    ("pi05", "torch", "rtx_sm89"):
        ("flash_rt.frontends.torch.pi05_rtx", "Pi05TorchFrontendRtx"),
    ("pi05", "jax", "thor"):
        ("flash_rt.frontends.jax.pi05_thor", "Pi05JaxFrontendThor"),
    ("pi05", "jax", "rtx_sm120"):
        ("flash_rt.frontends.jax.pi05_rtx", "Pi05JaxFrontendRtx"),
    ("pi05", "jax", "rtx_sm89"):
        ("flash_rt.frontends.jax.pi05_rtx", "Pi05JaxFrontendRtx"),

    # ── Pi0 ── (Thor native + RTX consumer via pipeline_rtx.py.)
    ("pi0", "torch", "thor"):
        ("flash_rt.frontends.torch.pi0_thor", "Pi0TorchFrontendThor"),
    ("pi0", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.pi0_rtx", "Pi0TorchFrontendRtx"),
    ("pi0", "torch", "rtx_sm89"):
        ("flash_rt.frontends.torch.pi0_rtx", "Pi0TorchFrontendRtx"),
    ("pi0", "jax", "thor"):
        ("flash_rt.frontends.jax.pi0_thor", "Pi0JaxFrontendThor"),
    ("pi0", "jax", "rtx_sm120"):
        ("flash_rt.frontends.jax.pi0_rtx", "Pi0JaxFrontendRtx"),
    ("pi0", "jax", "rtx_sm89"):
        ("flash_rt.frontends.jax.pi0_rtx", "Pi0JaxFrontendRtx"),

    # ── X-VLA (Florence-2 DaViT + BART + soft-prompted flow matching) ──
    ("xvla", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.xvla_rtx", "XVLATorchFrontendRtx"),

    # ── Hy-Embodied-0.5-VLA (HunYuan MoT dual-tower + flow matching) ──
    ("hyvla", "torch", "thor"):
        ("flash_rt.frontends.torch.hyvla_thor", "HyVLATorchFrontendThor"),
    ("hyvla", "torch", "rtx_sm87"):
        ("flash_rt.frontends.torch.hyvla_orin", "HyVLATorchFrontendOrin"),
    ("hyvla", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.hyvla_rtx", "HyVLATorchFrontendRtx"),

    # ── GROOT N1.6 ──
    ("groot", "torch", "thor"):
        ("flash_rt.frontends.torch.groot_thor", "GrootTorchFrontendThor"),
    ("groot", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.groot_rtx", "GrootTorchFrontendRtx"),

    # ── GROOT N1.5 (RTX 4090; FP8 default, BF16 with use_fp8=False) ──
    ("groot_n15", "torch", "rtx_sm89"):
        ("flash_rt.frontends.torch.groot_n15_rtx_sm89",
         "GrootN15TorchFrontendRtxSm89"),

    # ── GROOT N1.7 ──
    ("groot_n17", "torch", "thor"):
        ("flash_rt.frontends.torch.groot_n17_thor_fp8",
         "GrootN17TorchFrontendThorFP8"),
    ("groot_n17", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.groot_n17_rtx",
         "GrootN17TorchFrontendRtx"),
    ("groot_n17", "torch", "rtx_sm89"):
        ("flash_rt.frontends.torch.groot_n17_rtx_sm89",
         "GrootN17TorchFrontendRtxSm89"),
    # Jetson Orin (SM87, Ampere): no FP8/FP4 tensor cores, so the Thor/RTX FP8
    # tiers have nothing to run on. BF16 backbone + BF16 DiT, with FA2
    # fwd_bf16_causal for the truncated LLM (native GQA, no head expansion).
    # See docs/groot_n17_orin_sm87.md.
    ("groot_n17", "torch", "rtx_sm87"):
        ("flash_rt.frontends.torch.groot_n17_orin",
         "GrootN17TorchFrontendOrin"),
    ("groot_n17", "torch", "npu"):
        ("flash_rt.npu.frontends.torch.groot_n17", "GrootN17TorchFrontendNpu"),
    ("groot_n17", "torch", "amd_rdna3"):
        ("flash_rt.amd.frontends.torch.groot_n17_rdna", "GrootN17TorchFrontendAmdRdna"),
    ("groot_n17", "torch", "amd_rdna35"):
        ("flash_rt.amd.frontends.torch.groot_n17_rdna", "GrootN17TorchFrontendAmdRdna"),
    ("groot_n17", "torch", "amd_rdna4"):
        ("flash_rt.amd.frontends.torch.groot_n17_rdna", "GrootN17TorchFrontendAmdRdna"),
    ("groot_n17", "torch", "amd_cdna4"):
        ("flash_rt.amd.frontends.torch.groot_n17",
         "GrootN17TorchFrontendAmd"),
    ("groot_n17", "torch", "amd_cdna3"):
        ("flash_rt.amd.frontends.torch.groot_n17",
         "GrootN17TorchFrontendAmd"),

    # ── LingBot-VLA-v2 (Qwen3-VL + MoE action expert) ──
    ("lingbot_vla_v2", "torch", "amd_rdna3"):
        ("flash_rt.amd.frontends.torch.lingbot_vla_v2_rdna", "LingbotVlaV2TorchFrontendAmdRdna"),
    ("lingbot_vla_v2", "torch", "amd_rdna35"):
        ("flash_rt.amd.frontends.torch.lingbot_vla_v2_rdna", "LingbotVlaV2TorchFrontendAmdRdna"),
    ("lingbot_vla_v2", "torch", "amd_rdna4"):
        ("flash_rt.amd.frontends.torch.lingbot_vla_v2_rdna", "LingbotVlaV2TorchFrontendAmdRdna"),

    # ── Motus (Wan2.2 + Qwen-VL + action/understanding experts) ──
    # RTX 5090 path only for now. Motus uses a bundle-based E2E contract
    # rather than the image-list VLA API used by Pi0/Pi0.5/GROOT.
    ("motus", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.motus_rtx", "MotusTorchFrontendRtx"),

    # ── OpenWAM-alpha (Wan2.2-TI2V-5B + ActionDiT, MoT joint self-attn) ──
    # H100 BF16 only: the joint denoise loop is a native pointer pipeline
    # with 10 per-step CUDA graphs; the deploy mask decomposes into two
    # unmasked FA2 calls per layer. See docs/openwam_sm90.md.
    ("openwam", "torch", "rtx_sm90"):
        ("flash_rt.frontends.torch.openwam_sm90", "OpenwamTorchFrontendRtxSm90"),

    # ── RDT2-FM (Qwen2.5-VL-7B + flow-matching action expert) ──
    # H100 BF16 only: the 5-step Euler denoise loop is a native pointer
    # pipeline with 5 per-step CUDA graphs; cross-attention reads the
    # staged Qwen2.5-VL per-layer K/V cache. See docs/rdt2_sm90.md.
    ("rdt2", "torch", "rtx_sm90"):
        ("flash_rt.frontends.torch.rdt2_sm90", "Rdt2TorchFrontendRtxSm90"),

    # ── Wan2.2 TI2V-5B official pipeline baseline ──
    ("wan22_ti2v_5b", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.wan22_rtx", "Wan22TorchFrontendRtx"),

    # ── LTX-2.5 22B distilled audio+video (RTX SM120 only) ──
    ("ltx25", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.ltx25_rtx", "Ltx25TorchFrontendRtx"),

    # ── Cosmos3-Nano text2video FP8 denoise (RTX SM120 only) ──
    ("cosmos3_video", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.cosmos3_video_rtx", "Cosmos3VideoTorchFrontendRtx"),

    # ── Qwen3-4B dense text (HuggingFace Qwen/Qwen3-4B, BF16) ──
    # Batch-1 prefill -> logits, not VLA: discovery only, constructed
    # directly. One layer sequence (models/qwen3/prefill_bf16.py), one
    # frontend per validated target: FA2 on SM120 and SM89, FA4 on Thor. See
    # docs/qwen3_4b_bf16.md.
    ("qwen3_4b", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.qwen3_4b_rtx", "Qwen3_4BTorchFrontendRtx"),
    ("qwen3_4b", "torch", "rtx_sm89"):
        ("flash_rt.frontends.torch.qwen3_4b_rtx", "Qwen3_4BTorchFrontendRtxSm89"),
    # Ora (Amazon FAR 9B hybrid VLA: Qwen3.5-family decoder + ViT + FSQ actions, DFlash 2 text). Compute in
    # flash_rt/models/ora/pipeline_thor.py; see docs/ora_thor_sm110.md.
    ("ora", "torch", "thor"):
        ("flash_rt.frontends.torch.ora_thor", "OraTorchFrontendThor"),
    ("qwen3_4b", "torch", "thor"):
        ("flash_rt.frontends.torch.qwen3_4b_thor", "Qwen3_4BTorchFrontendThor"),

    # ── Qwen3-VL (multimodal Qwen3-VL-8B, NVFP4 + FP8 paths) ──
    # VLM with chat-style API (generate(messages) -> str), not VLA
    # predict(images). Requires the gated kernel build
    # (-DFLASHRT_BUILD_QWEN3_VL=ON). Registered for resolver/direct frontend
    # discovery only; load_model(config="qwen3_vl") raises a redirect because
    # the frontend exposes a chat-style VLM surface rather than VLAModel.
    # See docs/qwen3_vl_nvfp4.md and docs/qwen3_vl_fp8_sm89.md.
    ("qwen3_vl", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.qwen3_vl_rtx", "Qwen3VlTorchFrontendRtx"),
    ("qwen3_vl", "torch", "rtx_sm89"):
        ("flash_rt.frontends.torch.qwen3_vl_fp8_sm89_multimodal",
         "Qwen3VlFp8Sm89Frontend"),
    # Jetson Thor (SM110): BF16 frontend. The vendored FA2 is not built on
    # sm_110, so attention runs through the Thor SDPA backend; dims come from
    # config.json. See docs/qwen3_vl_thor.md.
    ("qwen3_vl", "torch", "thor"):
        ("flash_rt.frontends.torch.qwen3_vl_thor",
         "Qwen3VlTorchFrontendThor"),
    # Jetson Orin (SM87, Ampere): no FP8/FP4 tensor cores, so neither the FP8
    # nor the NVFP4 Qwen3-VL path applies. BF16 language stack over the FA2
    # (sm_80 codegen) attention backend, with opt-in INT8/INT4 decode weight
    # quantization. See docs/qwen3_vl_rtx_bf16.md.
    ("qwen3_vl", "torch", "rtx_sm87"):
        ("flash_rt.frontends.torch.qwen3_vl_rtx_bf16",
         "Qwen3VlTorchFrontendRtxBF16"),

    # ── Chameleon-7B ──
    # Direct frontend (set_prompt/generate), not the VLA predict() surface.
    # Orin SM87: INT8/INT4+QuaRot-Hadamard path; compute in
    # flash_rt/models/chameleon/pipeline_rtx.py. Registered for resolver /
    # direct-construction discovery only; load_model(config="chameleon")
    # raises a redirect because this exposes set_prompt() + generate(),
    # not the VLA predict() surface. See docs/chameleon7b_rtx_sm87.md.
    ("chameleon", "torch", "rtx_sm87"):
        ("flash_rt.frontends.torch.chameleon_rtx_sm87",
         "ChameleonTorchFrontendRtxSm87"),
    # Thor SM110: dynamic-FP8 backbone (optional NVFP4 FFN), attention via
    # the dedicated Chameleon Thor backend (FA4 -> CUTLASS causal FMHA ->
    # cuBLAS fallback). Compute in flash_rt/models/chameleon/pipeline_thor.py.
    # See docs/chameleon_usage.md.
    ("chameleon", "torch", "thor"):
        ("flash_rt.frontends.torch.chameleon_thor",
         "ChameleonTorchFrontendThor"),

    # Cosmos3-Edge official Thor baseline.
    ("cosmos3_edge", "torch", "thor"):
        ("flash_rt.frontends.torch.cosmos3_edge_thor", "Cosmos3EdgeTorchFrontendThor"),

    # ── Alpamayo 1.5 (reasoning driving VLA, Thor only) ──
    # Multi-camera + ego-history inputs and trajectory + reasoning outputs, so
    # it is constructed directly rather than through load_model's VLAModel
    # wrapper. Requires -DFLASHRT_ENABLE_ALPAMAYO15=ON; see docs/alpamayo15_thor.md.
    ("alpamayo15", "torch", "thor"):
        ("flash_rt.frontends.torch.alpamayo15_thor", "Alpamayo15TorchFrontendThor"),
    # FlashDrive's streaming / DFlash / W4A8 rollout of Alpamayo 1.5 (z-lab checkpoints) on FlashRT kernels;
    # needs the flashdrive package. See docs/alpamayo15_flashdrive_thor.md.
    ("alpamayo15_flashdrive", "torch", "thor"):
        ("flash_rt.frontends.torch.alpamayo15_flashdrive_thor", "Alpamayo15FlashDriveTorchFrontendThor"),

    # ── Nex-N2-mini / Qwen3.6-35B-A3B (qwen3_5_moe) ──
    # Text LLM, not a VLA: GDN linear-attn + full-attn-every-4th + 256-expert
    # NVFP4 MoE. Registered here for discoverability / resolve_pipeline_class,
    # but the frontend exposes an LLM surface (infer()->logits,
    # generate_greedy) rather than the VLA predict(images) API, so these are
    # used via direct frontend construction rather than load_model's VLAModel
    # wrapper.
    #
    # Nex-N2 is RTX 5090 (SM120) and needs the full gated kernel build
    # (-DFLASHRT_ENABLE_QWEN35MOE=ON).
    ("nexn2", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.nexn2_rtx", "Nexn2TorchFrontendRtx"),
    # Qwen3.6 runs the same frontend on RTX SM120 and on Jetson AGX Thor
    # (SM110). The two differ only in which kernel tiers the build has:
    # SM120 takes the whole switch, Thor takes the two tiers its toolchain can
    # compile. See docs/qwen36_moe_usage.md for the exact command per target.
    ("qwen36_moe", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.qwen36_moe",
         "Qwen36MoeTextFrontend"),
    ("qwen36_moe", "torch", "thor"):
        ("flash_rt.frontends.torch.qwen36_moe",
         "Qwen36MoeTextFrontend"),
    # The MLX affine int4 export (mlx-community/Qwen3.6-35B-A3B-4bit) on Apple
    # Silicon through the native Metal plan (no torch at runtime): constructed
    # directly (see flash_rt/api.py and docs/qwen36_moe_apple_usage.md).
    ("qwen36_moe", "torch", "apple_mps"):
        ("flash_rt.frontends.torch.qwen36_moe_mps",
         "Qwen36MoeTorchFrontendMps"),

    # ── Pi0-FAST ── (SM120 runtime fork inside pipeline, no AttentionBackend protocol.)
    ("pi0fast", "torch", "thor"):
        ("flash_rt.frontends.torch.pi0fast", "Pi0FastTorchFrontend"),
    ("pi0fast", "torch", "rtx_sm120"):
        ("flash_rt.frontends.torch.pi0fast", "Pi0FastTorchFrontend"),
    ("pi0fast", "jax", "thor"):
        ("flash_rt.frontends.jax.pi0fast", "Pi0FastJaxFrontend"),
    ("pi0fast", "jax", "rtx_sm120"):
        ("flash_rt.frontends.jax.pi0fast", "Pi0FastJaxFrontend"),
}


# (config, framework, "rtx_sm87") keys supported on Jetson Orin. Ampere has no
# FP8/FP4 tensor cores, so each model needs an arch-specific INT8/BF16
# frontend; an explicit allowlist keeps an unrelated FP8 frontend from
# resolving here and crashing later at the first kernel launch.
_SM87_ALLOWED = {
    ("pi05", "torch", "rtx_sm87"),
    ("chameleon", "torch", "rtx_sm87"),
    ("qwen3_vl", "torch", "rtx_sm87"),
    ("hyvla", "torch", "rtx_sm87"),
    ("groot_n17", "torch", "rtx_sm87"),
}

# (config, framework, "rtx_sm90") keys supported on H100. Hopper reports
# compute capability 9.0, which every "SM >= 89" FP8 probe accepts, so a
# frontend written for Ada or Blackwell would start here and fail (or run
# unvalidated kernels) at its first FP8 launch. Only frontends with a
# pipeline validated on SM90 resolve.
_SM90_ALLOWED = {
    ("pi05", "torch", "rtx_sm90"),
    ("openwam", "torch", "rtx_sm90"),
    ("rdt2", "torch", "rtx_sm90"),
}

# SM80 (A100 / A800): the same rule, the frontends with a pipeline validated
# on SM80.
_SM80_ALLOWED = {
    ("pi05", "torch", "rtx_sm80"),
}


def resolve_pipeline_class(config: str, framework: str, arch: str):
    """Resolve (config, framework, arch) to a pipeline class object.

    Lazily imports the backend module — touching ``flash_rt.hardware``
    does not pull in torch/jax/rtx code until a load happens.
    """
    key = (config, framework, arch)
    if arch == "rtx_sm87" and key not in _SM87_ALLOWED:
        supported = sorted({c for (c, f, _) in _SM87_ALLOWED if f == framework})
        raise RuntimeError(
            "FlashRT: Jetson Orin SM87 supports the following configs with "
            f"framework={framework!r}: {supported}. "
            f"config={config!r} is not supported yet."
        )
    if arch == "rtx_sm90" and key not in _SM90_ALLOWED:
        supported = sorted({c for (c, f, _) in _SM90_ALLOWED if f == framework})
        raise RuntimeError(
            "FlashRT: SM90 (H100) supports the following configs with "
            f"framework={framework!r}: {supported}. "
            f"config={config!r} is not supported yet."
        )
    if arch == "rtx_sm80" and key not in _SM80_ALLOWED:
        supported = sorted({c for (c, f, _) in _SM80_ALLOWED if f == framework})
        raise RuntimeError(
            "FlashRT: SM80 (A100 / A800) supports the following configs with "
            f"framework={framework!r}: {supported}. "
            f"config={config!r} is not supported yet."
        )
    if key not in _PIPELINE_MAP:
        supported = sorted(
            (c, f, a) for (c, f, a) in _PIPELINE_MAP
            if c == config and f == framework
        )
        if supported:
            hint = (f"This model/framework combo is built for: "
                    f"{[a for (_, _, a) in supported]}")
        else:
            hint = (f"No backend for config={config!r} "
                    f"framework={framework!r} in any supported architecture.")
        raise RuntimeError(
            f"FlashRT: no pipeline for "
            f"config={config!r} framework={framework!r} arch={arch!r}. "
            f"{hint}"
        )
    module_path, cls_name = _PIPELINE_MAP[key]
    module = __import__(module_path, fromlist=[cls_name])
    return getattr(module, cls_name)
