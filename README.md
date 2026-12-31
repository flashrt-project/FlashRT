<p align="center">
  <img src="FlashRT.png" alt="FlashRT" width="640">
</p>

# FlashRT

**FlashRT is a high-performance realtime inference engine for small-batch, latency-sensitive AI workloads.**

<p align="center">
  | <a href="https://arxiv.org/abs/2610.24349"><b>Paper</b></a>
  | <a href="https://github.com/flashrt-project/FlashRT-HF-kernels"><b>HF Kernels</b></a>
  | <a href="https://github.com/LiangSu8899/FlashRT-Train"><b>FlashRT-Train</b></a>
  | <a href="https://github.com/LiangSu8899/FlashRT-Nexus"><b>Nexus</b></a>
  | <a href="docs/demos.md"><b>Demos</b></a> |
</p>

FlashRT combines model-specific dataflows, static execution, quantization and
calibration, cross-layer fusion, and highly tuned hand-written kernels for
small-batch realtime inference. Its hardware-independent architecture supports
NVIDIA GPUs, AMD GPUs, and Ascend NPUs, with CUDA, HIP, and AscendC backends.

FlashRT runs robot policies (π0, π0.5, π0-FAST, GR00T N1.6 and N1.7, LingBot-VLA, Hy-Embodied-0.5-VLA), the Alpamayo 1.5 driving VLA, world and video models (Cosmos3, Wan2.2, Motus), vision-language and language models (Qwen3, Qwen3-VL, Qwen3.6) and speech and audio models (Higgs Audio v3, OmniVoice, Mel-Band RoFormer) at batch size one, on Jetson AGX Thor and Orin, RTX 50- and 40-series GPUs, DGX Spark, AMD Instinct MI350X and MI300X, and Ascend 910B. The pattern is workload-shaped (small-batch realtime), not model-class-shaped.

## Demos

### VLA

**π0.5 on a Jetson AGX Thor.** LIBERO-spatial task 1, one flow-matching sample
held fixed. OpenPI and LeRobot hosts as shipped, plus FlashRT structures and
native inference. Median per-decision latency **266.0 / 303.6 → 36.1 → 22.2 ms**,
3.8 Hz to **45.1 Hz** of policy decisions. On the shared policy + 20 Hz control
timeline, the task completes at **5.4 s** versus 23.5 s; all four arms succeed.

<img src="https://github.com/flashrt-project/FlashRT-assets/raw/main/demo/gif/thor_pi05.gif" alt="thor_pi05" width="100%">

<sub>2× playback. <a href="https://github.com/flashrt-project/FlashRT-assets/blob/main/demo/mp4/thor_pi05.mp4">Real-time recording</a>.</sub>

| Workload | Watch |
|---|---|
| Real-robot deployment | [MindOn Mind-1 demo](https://www.youtube.com/watch?v=SsNYtZJZyLM) · [Blog](https://www.mindon.tech/blog/mind-1/index.html) |
| Robot policies | [π0.5 and GR00T](docs/demos.md#vla) |
| Vision-language models | [Qwen3-VL](docs/demos.md#vlm) |
| Language models and serving | [Qwen3.6, vLLM and SGLang](docs/demos.md#llm) |
| Video generation | [Wan2.2](docs/demos.md#video) |

More recordings and setup details: [demo gallery](docs/demos.md).

## News

**Dec 2026** — [FlashRT on Jetson AGX Thor](https://www.jetson-ai-lab.com/tutorials/flashrt_on_thor/) at [JAL](https://www.jetson-ai-lab.com/). The tutorial covers Docker setup, two-camera inference and LIBERO-10 evaluation for OpenPI π0.5 and Isaac GR00T N1.7. Thanks to [@adsahu-nv](https://github.com/adsahu-nv) for leading the effort and testing GR00T on Thor!

**Dec 2026** — RTX 5090 update: camera pictures to actions as one CUDA graph of fused kernels, [π0.5 in **3.87 ms**](docs/pi05_rtx_fused_nvfp4.md) with ten denoising steps and [GR00T N1.7 in **3.50 ms**](docs/groot_n17_rtx_nvfp4.md#the-fused-pipeline-camera-pictures-to-actions-in-one-graph) with four.

🎉 **[FlashRT-Train](https://github.com/LiangSu8899/FlashRT-Train)** is our native C++ engine for fast training and bitwise-consistent RL replay.

**Dec 2026** — π0.5 now supports bitwise-consistent RL replay on SM80 and SM90. [#272](https://github.com/flashrt-project/FlashRT/pull/272) · [#273](https://github.com/flashrt-project/FlashRT/pull/273) · [#274](https://github.com/flashrt-project/FlashRT/pull/274)

**October–November 2026**

- **Robot policies.** RTX gains [MolmoAct2](docs/molmoact2_usage.md), [VLA-JEPA](docs/vla_jepa_rtx.md), [X-VLA](docs/xvla_rtx_sm120.md), [LaWAM](docs/lawam_rtx.md) and [DM05](docs/dm05_sm120.md) paths. Two-camera [π0.5 on RTX 5090](docs/pi05_prefix_nvfp4.md#latest-verified-modes-2026-10-16) reaches **8.75 ms** with NVFP4. Thanks to [@xym808](https://github.com/xym808) for MolmoAct2 and LaWAM, [@tlitdc](https://github.com/tlitdc) for VLA-JEPA and X-VLA, and [@shideqin](https://github.com/shideqin) for DM05.
- **Language models.** [Inkling 2 Mini](docs/inkling2_rtx_usage.md) reaches **381 tok/s** on RTX 5090 with DFlash 2 and a 512-token prompt. RTX also gains [Flint NVFP4](docs/flint_usage.md), and [Qwen3-4B](docs/qwen3_4b_bf16.md) gains BF16 prefill on RTX and Thor. Thanks to [@gitarya](https://github.com/gitarya) and [wangxixi06](https://github.com/flashrt-project/FlashRT/pull/234) for the Qwen prefill path.
- **Apple Silicon.** Native Metal inference now covers [Flint](docs/flint_apple_usage.md), [Qwen3.6-35B-A3B](docs/qwen36_moe_apple_usage.md) and [Inkling 2 Mini](docs/inkling2_apple_usage.md). Experimental [π0.5](docs/deployment_apple.md) adds a fixed-shape Metal pipeline and an INT8 option. Thanks to [@Goo-Leo](https://github.com/Goo-Leo) and [lio](https://github.com/flashrt-project/FlashRT/pull/247) for the π0.5 port and its Metal and INT8 paths.
- **AMD Radeon.** Thanks to [@alexhegit](https://github.com/alexhegit) for [π0.5 on the R9700](https://github.com/flashrt-project/FlashRT/pull/237), [@LZ-QWQ](https://github.com/LZ-QWQ) for [π0.5 on gfx1100](docs/deployment_amd_pi05.md), [GR00T N1.7](docs/deployment_amd_groot_n17.md) and [Higgs Audio v3](docs/deployment_amd_higgs_audio_v3.md), and [@tangzzycc](https://github.com/tangzzycc) for [LingBot-VLA-v2](docs/deployment_amd_lingbot_vla_v2.md).
- **Jetson and driving.** Thanks to [@kikuchanjace](https://github.com/kikuchanjace) for [π0.5 BF16 on Thor](docs/pi05_thor_bf16.md), [@DXICM](https://github.com/DXICM) for [GR00T N1.7 on Orin](docs/groot_n17_orin_sm87.md), and [@cuihengrui35](https://github.com/cuihengrui35) for [π0.5 vision fusion](docs/pi05_sm87_strict_visual.md) and [INT8 gated GEMM](docs/pi05_sm87_gated_tile.md) on Orin. Thor also gains [Alpamayo 1.5 with FlashDrive streaming](docs/alpamayo15_flashdrive_thor.md).

<details>
<summary>More model, kernel and project updates</summary>

- **RTX models.** Thanks to [@limezc](https://github.com/limezc) for [GR00T N1.5 on SM89](docs/groot_n15_rtx_sm89.md) and [@shideqin](https://github.com/shideqin) for [LingBot-VA on SM89](docs/fa2_lingbot_slim.md) and [BF16 GEMM with fused bias](https://github.com/flashrt-project/FlashRT/pull/228). [GR00T N1.7](docs/groot_n17_rtx_nvfp4.md) also gains an NVFP4 tier on SM120.
- **Kernels and compatibility.** Thanks to [@Martin-Tx](https://github.com/Martin-Tx) for [FP8 GEMM tile selection](https://github.com/flashrt-project/FlashRT/pull/235), [@ZaneZhang-67](https://github.com/ZaneZhang-67) for [π0.5 JAX initialization](https://github.com/flashrt-project/FlashRT/pull/227), and [@Xgogu](https://github.com/Xgogu) for [Qwen3-VL image processing and EOS fixes](https://github.com/flashrt-project/FlashRT/pull/264).
- **Builds and docs.** Thanks to [@senlyu163](https://github.com/senlyu163) for the [π0.5 BF16 attention build fix](https://github.com/flashrt-project/FlashRT/pull/256) and [@XMZhangAI](https://github.com/XMZhangAI) for improving [README navigation](https://github.com/flashrt-project/FlashRT/pull/263).
- The [FlashRT-PAI paper](https://arxiv.org/abs/2610.24349) describes the pipeline design. Community sponsorship is open on [Open Collective](https://opencollective.com/flashrt).

</details>

<details>
<summary>Earlier news</summary>

- **Oct 2026** — Thor reproduction guides now cover [OpenPI π0.5](docs/thor/pi05.md), [GR00T N1.7](docs/thor/groot-n17.md), native builds and the [official Thor Docker image](docker/README.md#thor).
- **Oct 2026** — [AMD MI300X support](https://github.com/flashrt-project/FlashRT/pull/214) is merged. Thanks to [Yiannis](https://github.com/yiannisha) and Cybernetic Physics; see the [porting story](https://cyberneticphysics.com/blog/real-time-vla-inference-on-amd-hardware).
- **Oct 2026** — Thanks to [@tlitdc](https://github.com/tlitdc) for the [Hy-Embodied-0.5-VLA RTX SM120 backend](docs/hyvla05_rtx_sm120.md) ([#217](https://github.com/flashrt-project/FlashRT/pull/217)), extending the existing Thor model path to consumer Blackwell.
- **Sep 2026** — Congratulations to [MindOn on Mind-1](https://www.mindon.tech/blog/mind-1/index.html), and thank you for supporting the FlashRT community.
- **Aug 2026** — **AMD Instinct MI350X (CDNA4)** joins the VLA line: **Pi0.5 at 16.4 ms** (2.47× over `torch.compile` max-autotune, 7.1× over eager) and **GROOT N1.7 at 16.0 ms** full-frame (4.24× over eager). A standalone ROCm/HIP backend — hand-written HIP kernels, hipBLASLt FP8 GEMM, MFMA attention, HIP graph capture — arch-gated to gfx950 at both build and run time, carrying no CUDA assumptions. See [AMD deployment](docs/deployment_amd.md) and [Pi0.5 on MI350X](docs/deployment_amd_pi05.md).
- **Aug 2026** — **FlashRT Structures** ships: the kernel catalog attaches to an *unmodified* PyTorch host — `lerobot`, Isaac-GR00T, `openpi`, `transformers`, `diffusers`, and inside vLLM / SGLang — with no fork and no edit to the host. Measured on VLA, VLM, LLM and video models across RTX 5090 and Jetson AGX Thor. Now its own package: [FlashRT-Structures](https://github.com/flashrt-project/FlashRT-Structures). See also the [walkthrough with films](https://huggingface.co/spaces/liangsu9988/fast-kernels-are-not-fast-pipelines).
- **Jul 2026** — **Cosmos3-Edge on Jetson AGX Thor** reaches **6.60x** no-cache AV denoise speedup; its NVFP4 Reasoner decodes text/image/video at **104.3 / 112.6 / 108.7 tok/s**. The earlier **Cosmos3-Nano RTX 5090** path reaches **4.8 s E2E** with FP8 for a 480p, 49-frame, 10-step workload. See [Cosmos3-Edge](docs/cosmos3_edge_thor.md) and [Cosmos3-Nano](docs/cosmos3_video_usage.md).
- **Jul 2026** — **Native C++ PI0.5** now owns checkpoint loading, preprocessing, graph capture, FP8 calibration, and action postprocessing behind `frt_model_runtime_v1`. [FlashRT Nexus](https://github.com/LiangSu8899/FlashRT-Nexus) adopts that ABI for embedded robot loops, HTTP serving, and execution-state capsules.
- **Jun 2026** — **Qwen3-VL-8B on RTX 5090** adds an NVFP4 language stack, FP8 ViT, whole-prefill CUDA Graph, image/multi-image/video inputs, **~100 ms** full-resolution TTFT, and **~150 tok/s** decode. At 0.5 MP, TTFT is **~32 ms**. See [Qwen3-VL RTX 5090](docs/qwen3_vl_nvfp4.md).

- **Jun 2026** — **FlashRT HF Kernels** are published through the Hugging Face Kernel Hub under the `flashrt` namespace. See [source packages](https://github.com/flashrt-project/FlashRT-HF-kernels) and [huggingface.co/flashrt](https://huggingface.co/flashrt).
- **Jul 2026** — Thanks to [@chenping9999](https://github.com/chenping9999) for the [MiniMax-Remover FP8/NVFP4 pipeline](docs/minimax_remover_usage.md), including fused transformer and VAE kernels.
- **Jul 2026** — Thanks to [@diantoudedianshan](https://github.com/diantoudedianshan) for [RTC temporal fusion](docs/rtc_temporal_fusion.md) and the [VLASh projected-state asynchronous runner](docs/vlash.md).
- **Jul 2026** — Thanks to [@heiheiha798](https://github.com/heiheiha798) for Qwen3-VL SM89 FP8 decode optimization for 8B/2B, bounded graph caches, and GROOT N1.7 SM89 graph fixes. See [Qwen3-VL SM89](docs/qwen3_vl_fp8_sm89.md).
- **Jul 2026** — Thanks to [@strayberry](https://github.com/strayberry) for the Qwen3-VL Jetson Orin BF16 frontend.
- **Jun 2026** — **Higgs Audio v3 TTS-4B** adds a kernelized FP8/BF16 decode path, streaming-friendly generation, and FastAPI serving. See [usage](docs/higgs_audio_v3.md#3-quickstart), [performance](docs/higgs_audio_v3.md#performance), and [serving](serving/higgs_audio_agent/README.md).
- **Jun 2026** — The native `serving/` and runtime contracts were introduced for OpenAI-compatible LLM/audio hosts and robot execution-state hosts. See [serving](serving/README.md), [runtime architecture](docs/architecture.md), and [model-runtime API](docs/model_runtime_api.md).
- **Jun 2026** — Thanks to [@shideqin](https://github.com/shideqin) for the OmniVoice BF16/FP4 acceleration backend, Python pipeline, quickstart, and serving agent. See [OmniVoice serving](serving/omnivoice_agent/README.md).
- **Jun 2026** — Thanks to [@xym808](https://github.com/xym808) for the [MelBandRoformer FP8 audio source-separation pipeline](docs/melband_roformer_usage.md), measured at **3.1x** over PyTorch on RTX 5060 Ti.
- **Jun 2026** — Thanks to [@heiheiha798](https://github.com/heiheiha798) for validated GROOT N1.7 SM89 routing, Pi0.5 JAX FP4 validation on Thor, and deployment build isolation.
- **May 2026** — **Qwen3.6-27B NVFP4** supports 256 K context on one RTX 5090, OpenAI-compatible serving, FP8-KV long-context verify, and **145 tok/s** warm decode at 256 K. See [Qwen3.6 NVFP4](docs/qwen36_nvfp4.md).
- **May 2026** — **Qwen3-8B NVFP4** text serving reaches **9.1 ms TTFT at P=64** and **150 tok/s** warm decode on RTX 5090. See [Qwen3-8B NVFP4](docs/qwen3_8b_nvfp4.md).
- **May 2026** — **Wan2.2 TI2V-5B**, **LingBot-VLA**, and the **Motus RTX beta** were added. See [Wan2.2](docs/wan22_usage.md), [LingBot](docs/lingbot_usage.md), and [Motus](docs/motus_usage_beta.md).
- **May 2026** — Thanks to [@cuihengrui35](https://github.com/cuihengrui35) for RTX 5060 Ti Pi0.5 results (**41.4 ms / ~24 Hz**, LIBERO Spatial **344/350**) and [@wangerforcs](https://github.com/wangerforcs) for NVIDIA L40 results (**26.6 ms / 38 Hz**).
- **May 2026** — Thanks to [@gugudeshubao](https://github.com/gugudeshubao) for the Pi0.5 Jetson AGX Orin INT8 port, kernels, frame-cache inference, deployment guide, and benchmarks; thanks to [@strayberry](https://github.com/strayberry) for Orin BF16 validation. See [Orin deployment](docs/deployment_orin.md).

</details>

## Community highlights

**[NVIDIA Jetson AI Lab](https://www.jetson-ai-lab.com/)** publishes hands-on tutorials and benchmarks for running AI models on Jetson. Thanks to the Jetson AI Lab team for independently benchmarking FlashRT on GR00T N1.7 and helping refine the two-camera LIBERO-10 evaluation on Thor.

**Congratulations to the [MindOn](https://www.mindon.tech/) team on [Mind-1](https://www.mindon.tech/blog/mind-1/index.html).** Their work spans the model, training, control stack and real-robot deployment. Physical deployment is a full-system effort; we are happy to see FlashRT contribute one part of Mind-1's inference stack. Thank you to MindOn for supporting the FlashRT open-source community and helping move the project forward.

**Thanks to the [Cybernetic Physics](https://cyberneticphysics.com/) team** for extending FlashRT's AMD backend from MI350X/CDNA4 to MI300X/CDNA3, including CDNA3-specific kernel optimizations. Read our joint [technical write-up](https://cyberneticphysics.com/blog/real-time-vla-inference-on-amd-hardware), or start with the [AMD deployment guide](docs/deployment_amd.md).

**[EagleVLA-Edge](https://github.com/PKU-SEC-Lab/EagleVLA-Edge) from PKU-SEC-Lab** integrates a C API provider that lets FlashRT call its llama.cpp-based PI0/PI0.5 GGUF runtime directly from Python. Their work combines an onboard inference engine with EagleVLA's asynchronous robot-control framework; see their [README](https://github.com/PKU-SEC-Lab/EagleVLA-Edge#readme) for the integration and deployment details.

<a name="performance"></a>

## FlashRT is fast with:

- **Highly tuned hand-written kernels** for NVIDIA GPUs, AMD GPUs, and Ascend NPUs, covering attention, GEMM, normalization, quantization, and fused model operations
- **Static graph execution** over stable buffers, using CUDA Graphs, HIP graphs, or NPU graphs on supported model paths
- **FP8, NVFP4 and INT8 / W4A8 precision tiers** with static weights; activation scales are calibrated and cached to disk, or computed inside the kernels that produce the activations
- **No compile, no export**: direct safetensors / Orbax loading, first call ~3 s, every call after is graph replay
- Survives CUDA driver upgrades, GPU swaps, and prompt changes without rebuild
- **Serving hosts** for OpenAI-compatible LLM/audio endpoints and robot execution-state scenarios

## FlashRT is easy to use with:

- **3-line API**: `flash_rt.load_model(...).predict(images, prompt)`
- **Hardware dispatch**: a common model API with backend-specific kernels for NVIDIA, AMD, and Ascend
- **PyTorch and JAX frontends** share one kernel binary, equivalent results (cosine ≥ 0.999)
- **Plugin model registration** — add a new VLA via one frontend file + a declarative `WEIGHT_SPEC`, no fork required
- **LIBERO benchmark integration** out of the box; ~6 minutes from `git clone` to first inference
- **FlashRT Structures** — attach the kernel catalog onto an **unmodified** PyTorch host, no fork and no edit to its source; works on `lerobot`, Isaac-GR00T, `openpi`, `transformers`, `diffusers`, and inside vLLM / SGLang. Its own package and repository: [FlashRT-Structures](https://github.com/flashrt-project/FlashRT-Structures)

```python
import flashrt_structures as structures    # pip install flashrt-structures

plan = structures.attach(model, forward)   # discover → calibrate → gate → activate
print(structures.explain(plan))            # bound / routed / kept-at-host / refused, with reasons

loop = structures.decode_loop(model, max_len=4096)      # serving door
out  = loop.generate(input_ids, max_new_tokens=256)
```

Structures: [repository](https://github.com/flashrt-project/FlashRT-Structures) · [explicit pipeline examples](https://github.com/flashrt-project/FlashRT-Structures/tree/main/examples) · [walkthrough with films](https://huggingface.co/spaces/liangsu9988/fast-kernels-are-not-fast-pipelines)

See [Supported Models](#supported-models), [Hardware Support](#hardware-support), and [Benchmark](#benchmark) for the current map.

## Benchmark

Baseline comparisons and source methodology live in [Benchmark Comparison](docs/benchmark_comparison.md).

### Pi0.5

| Hardware | Mode | Latency | Throughput | Source |
|---|---|---:|---:|---|
| Jetson AGX Thor | OpenPI FP8, 2 cameras | **40.71 ms** | **24.6 Hz** | [Verified results](docs/thor/pi05.md#4-check-the-result) |
| Jetson AGX Thor | OpenPI NVFP4 + FA4, 2 cameras | **20.33 ms** | **49.2 Hz** | [Verified results](docs/thor/pi05.md#4-check-the-result) |
| RTX 5090 | FP8, 2-view | **13.10 ms** | **76 Hz** | [Blackwell VLA](examples/blackwell/README.md#vla-latency-rtx-5090) |
| RTX 5090 | FP4, 2-view | **8.75 ms** | **114 Hz** | [Pi0.5 NVFP4](docs/pi05_prefix_nvfp4.md#latest-verified-modes-2026-10-16) |
| RTX 5090 | NVFP4 on fused kernels, 2 cameras, pictures to actions | **3.87 ms** | **258 Hz** | [Fused pipeline](docs/pi05_rtx_fused_nvfp4.md) |
| RTX 4090 | INT8 prefix + INT4 action expert on fused kernels, 2 cameras, pictures to actions | **9.59 ms** | **104 Hz** | [Fused pipelines on RTX 4090](docs/fused_sm89.md) |
| AMD Instinct MI350X | FP8, CDNA4 | **16.4 ms** | **61 Hz** | [AMD Pi0.5](docs/deployment_amd_pi05.md) |
| NVIDIA H100 (PCIe) | BF16, 3-view, horizon 50 | **23.8 ms** | **42 Hz** | [Pi0.5 on SM90](docs/pi05_sm90.md#readings) |
| NVIDIA H100 (PCIe) | BF16, 2-view, horizon 10 | **19.0 ms** | **53 Hz** | [Pi0.5 on SM90](docs/pi05_sm90.md#readings) |

The Thor rows use OpenPI `pi05_libero`, two cameras and 10 denoising steps.
These are steady-state medians from the public Thor image after 200 warmups and
1,000 measured calls. Action cosine against OpenPI is 0.999905 (FP8) / 0.999707 (NVFP4).
For the optional adaptive NVFP4 policy, see [Pi0.5 Lite on Thor](docs/pi05_lite_thor.md)
for build instructions, latency and LIBERO closed-loop results.

Using OpenPI's `pi05_libero` model, FlashRT achieved **94.29% success on LIBERO-10**. On RTX 5090 the NVFP4 tier scores **93.32%** on LIBERO-10
over 10 seeds (5000 episodes; [protocol](docs/pi05_prefix_nvfp4.md#libero-10-closed-loop)).

**Guide:** [Thor](docs/thor/pi05.md) · [RTX 5090](examples/blackwell/README.md) · [AMD](docs/deployment_amd_pi05.md).

### Pi0

| Hardware | Mode | Latency | Throughput | Source |
|---|---|---:|---:|---|
| Jetson AGX Thor | FP8, 2-view | **45.8 ms** | **22 Hz** | [Thor VLA](examples/thor/README.md#thor-vla-performance) |
| RTX 5090 | FP8, 1-view | **18.43 ms** | **54 Hz** | [API snippets](#api-snippets) |
| RTX 5090 | FP8, 2-view | **21.16 ms** | **47 Hz** | [API snippets](#api-snippets) |
| RTX 5090 | FP8, 3-view | **24.48 ms** | **41 Hz** | [API snippets](#api-snippets) |

**Guide:** [Thor](examples/thor/README.md) · [RTX 5090](examples/blackwell/README.md).

### GROOT N1.6

| Hardware | Mode | Latency | Throughput | Source |
|---|---|---:|---:|---|
| Jetson AGX Thor | T=16 | **41 ms** | **24 Hz** | [Thor VLA](examples/thor/README.md#thor-vla-performance) |
| Jetson AGX Thor | T=50 | **45 ms** | **22 Hz** | [Thor VLA](examples/thor/README.md#thor-vla-performance) |
| RTX 5090 | T=16, 2-view | **12.53 ms** | **80 Hz** | [Blackwell VLA](examples/blackwell/README.md#vla-latency-rtx-5090) |
| RTX 5090 | T=50, 2-view | **13.08 ms** | **76 Hz** | [Blackwell VLA](examples/blackwell/README.md#vla-latency-rtx-5090) |

**Guide:** [Thor](examples/thor/README.md) · [RTX 5090](examples/blackwell/README.md).

### GROOT N1.5

| Hardware | Mode | Latency | Source |
|---|---|---:|---|
| RTX 4090 | FP8 (default), 3-view, `infer` / graph replay | **30.8 ms** / 21.2 ms (upstream eager 81.2 ms) | [GROOT N1.5 SM89](docs/groot_n15_rtx_sm89.md) |
| RTX 4090 | BF16, 3-view, `infer` / graph replay | **35.0 ms** / 24.9 ms | [GROOT N1.5 SM89](docs/groot_n15_rtx_sm89.md) |

### GROOT N1.7

| Hardware | Mode | Latency | Throughput | Source |
|---|---|---:|---:|---|
| Jetson AGX Thor | NVFP4 + FA4, LIBERO `libero_10`, 1 camera | **23.23 ms** | **43.0 Hz** | [Reproduce](docs/thor/groot-n17.md) |
| Jetson AGX Thor | NVFP4 + FA4, DROID 2-view feature graph | **29.60 ms** | **33 Hz** | — |
| Jetson AGX Thor | FP8, DROID 2-view feature graph | **48.94 ms** | **20.4 Hz** | — |
| RTX 5090 | FP8, 2-view base, full graph | **14.0 ms** | **71 Hz** | [GROOT N1.7 API](#groot-n17-rtx) |
| RTX 5090 | NVFP4 action head + fused FP8 backbone, 2-view, full graph | **8.64 ms** | **116 Hz** | [GROOT N1.7 NVFP4](docs/groot_n17_rtx_nvfp4.md) |
| RTX 5090 | INT8 backbone + NVFP4 action head on fused kernels, LIBERO-10, 2 cameras, pictures to actions | **3.50 ms** | **286 Hz** | [Fused pipeline](docs/groot_n17_rtx_nvfp4.md#the-fused-pipeline-camera-pictures-to-actions-in-one-graph) |
| RTX 4090 | INT8 backbone + INT4 action head on fused kernels, LIBERO-10, 2 cameras, pictures to actions | **6.56 ms** | **152 Hz** | [Fused pipelines on RTX 4090](docs/fused_sm89.md) |
| AMD Instinct MI350X | FP8 backbone + BF16 DiT, full frame | **16.0 ms** | **62 Hz** | [AMD deployment](docs/deployment_amd.md) |

The Thor LIBERO row uses four denoising steps, batch 1 and two CPU threads. Latency
includes input transfer, backbone and action head, measured as native medians.
The older DROID feature-graph rows exclude image/text embedding generation and
physical decoding.

**Preprocessing:** approximately 4 ms per frame with the official GR00T processor
and `--cpu-threads 2`, measured separately from model inference.

**Guide:** [Thor](docs/thor/groot-n17.md) · [RTX 5090](#groot-n17-rtx) · [AMD](docs/deployment_amd.md).

### Pi0-FAST

| Hardware | Mode | Latency | Throughput | Source |
|---|---|---:|---:|---|
| Jetson AGX Thor | max-perf | **8.1 ms/token** | **123 tok/s** | [Thor VLA](examples/thor/README.md#thor-vla-performance) |
| RTX 5090 | max-perf | **2.39 ms/token** | **418 tok/s** | [Blackwell VLA](examples/blackwell/README.md#vla-latency-rtx-5090) |

**Guide:** [Thor](examples/thor/README.md) · [RTX 5090](examples/blackwell/README.md).

### LingBot-VLA

| Hardware | Mode | Latency | Throughput | Source |
|---|---|---:|---:|---|
| Jetson AGX Thor | FA4, 10 steps | **64.1 ms** | **16 Hz** | [LingBot usage](docs/lingbot_usage.md#5-accuracy--latency-thor-sm_110-cuda-graph-replay) |
| Jetson AGX Thor | FA4, 25 steps | **97.5 ms** | **10 Hz** | [LingBot usage](docs/lingbot_usage.md#5-accuracy--latency-thor-sm_110-cuda-graph-replay) |
| Jetson AGX Thor | FA4, 50 steps | **155.8 ms** | **6 Hz** | [LingBot usage](docs/lingbot_usage.md#5-accuracy--latency-thor-sm_110-cuda-graph-replay) |

**Guide:** [Thor](docs/lingbot_usage.md).

### Qwen3.6-27B

RTX 5090:

| Mode | Prefill | Decode | Source |
|---|---:|---:|---|
| NVFP4, 128 | **31.4 ms** | **144.9 tok/s** | [Qwen3.6 NVFP4](docs/qwen36_nvfp4.md) |
| NVFP4, 4 K | **350.9 ms** | **129.6 tok/s** | [Qwen3.6 NVFP4](docs/qwen36_nvfp4.md) |
| NVFP4, 16 K | **1.570 s** | **175.4 tok/s** | [Qwen3.6 NVFP4](docs/qwen36_nvfp4.md) |
| NVFP4, 256 K | **87.976 s** | **144.6 tok/s** | [Qwen3.6 NVFP4](docs/qwen36_nvfp4.md) |

Jetson AGX Thor:

| Mode | Prefill | Decode | Source |
|---|---:|---:|---|
| NVFP4, 128 | **268 ms** | **42.8 tok/s** | [Qwen3.6 Thor](docs/qwen36_nvfp4.md#jetson-agx-thor-numbers) |
| NVFP4, 16 K | **19.23 s** | **52.9 tok/s** | [Qwen3.6 Thor](docs/qwen36_nvfp4.md#jetson-agx-thor-numbers) |

DGX Spark / GB10:

| Mode | Prefill | Decode | Source |
|---|---:|---:|---|
| NVFP4, 128 | **170.1 ms** | **40.42 tok/s** | [Qwen3.6 Spark](docs/qwen36_spark.md#performance) |
| NVFP4, 16 K | **8.545 s** | **54.94 tok/s** | [Qwen3.6 Spark](docs/qwen36_spark.md#performance) |

**Guide:** [Thor](docs/qwen36_nvfp4.md#jetson-agx-thor-numbers) · [RTX 5090](docs/qwen36_nvfp4.md) · [DGX Spark](docs/qwen36_spark.md).

### Qwen3.6-35B-A3B

RTX 5090:

| Mode | Prefill | Decode | Source |
|---|---:|---:|---|
| NVFP4, 64 | **40.42 ms** | **257.95 tok/s** | [Qwen3.6-MoE usage](docs/qwen36_moe_usage.md#validation) |

Jetson AGX Thor, against vLLM 0.26.0 on the same part and protocol:

| Mode | Prefill | Decode | Source |
|---|---:|---:|---|
| NVFP4, 20 | **89.5 ms** (vLLM 102.3) | | [Qwen3.6-MoE Thor](docs/qwen36_moe_usage.md#jetson-agx-thor-numbers) |
| NVFP4, 1 K | **216.0 ms** (vLLM 319.4) | **87.1 tok/s** (vLLM 31.6) | [Qwen3.6-MoE Thor](docs/qwen36_moe_usage.md#jetson-agx-thor-numbers) |
| NVFP4, 2 K | **379.6 ms** (vLLM 495.0) | **86.3 tok/s** (vLLM 31.5) | [Qwen3.6-MoE Thor](docs/qwen36_moe_usage.md#jetson-agx-thor-numbers) |
| NVFP4, 32 K | **7207.5 ms** (vLLM 7231.8) | | [Qwen3.6-MoE Thor](docs/qwen36_moe_usage.md#jetson-agx-thor-numbers) |

TTFT leads at every length from 20 to 32768 tokens; 128 K context reaches the
board at 2470 tok/s of prefill. The decode column was taken before a later
round that moved the steady step from 89.0 to 102.6 tok/s, and vLLM's side is
unaffected by it, so the ratios shown are lower bounds.

Speculative decode with the MTP head reaches **106.74 tok/s** against 100.35
plain in the same process, emitting the same tokens as greedy decoding. See
[speculative decode](docs/qwen36_moe_usage.md#speculative-decode).

**Guide:** [Thor](docs/qwen36_moe_usage.md#jetson-agx-thor-numbers) · [RTX 5090](docs/qwen36_moe_usage.md).

### Flint (official NVFP4 GGUF)

FlashRT W4A16 kernels and a torch frontend for RTX 5090. Batch 1, greedy,
identical public token inputs; both executors use full-forward wall time.
The reference is stock llama.cpp CUDA at `1b44e30`; FlashRT uses BF16 KV,
llama.cpp F16 KV. [Protocol, accuracy and reproduction](docs/flint_usage.md).

**Decode** (256 steps after prefill):

| Context tokens | llama.cpp tok/s | FlashRT tok/s | Speedup | Throughput increase |
|---:|---:|---:|---:|---:|
| 1,024 | 234.8 | **683.6** | **2.91×** | +191.1% |
| 8,192 | 217.9 | **603.0** | **2.77×** | +176.8% |
| 32,768 | 197.7 | **478.9** | **2.42×** | +142.3% |
| 102,400 | 157.8 | **303.8** | **1.93×** | +92.5% |

**Prefill** (through the first generated token):

| Prompt tokens | llama.cpp ms | FlashRT ms | Speedup | Latency reduction |
|---:|---:|---:|---:|---:|
| 1,024 | 105.0 | **41.4** | **2.54×** | 60.6% |
| 8,192 | 681.4 | **267.9** | **2.54×** | 60.7% |
| 32,768 | 3,126.0 | **1,603.2** | **1.95×** | 48.7% |
| 102,400 | 14,410.5 | **9,476.2** | **1.52×** | 34.2% |

**Guide:** [RTX 5090 setup and limits](docs/flint_usage.md).

### Inkling 2 Mini (NVFP4 / MXFP8, RTX 5090)

Native SM120 kernels for the text decoder of `thinkingmachines/Inkling-2-Mini`
at the checkpoint's precision (BF16 attention, NVFP4 / MXFP8 experts with the
activation quantization the checkpoint declares), with the checkpoint's DSpark
drafter or the DFlash 2 drafter
([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2))
for speculative decoding. Verification rows run the decode step's arithmetic,
so both return exactly the greedy tokens. Batch 1, greedy, 512 new tokens;
contexts up to 128K tokens on the 32 GB card.
[Protocol, numerics and reproduction](docs/inkling2_rtx_usage.md).

| Prompt | Prefill | Decode, tok/s | DSpark, tok/s (tokens / step) | DFlash 2, tok/s (tokens / step) |
|---|---:|---:|---:|---:|
| 512 tokens | **40.1 ms** | **219.6** | **274.3** (2.11) | **381.2** (2.86) |
| 4K tokens | **382 ms** | **207.9** | **287.0** (2.42) | **345.7** (2.80) |
| 32K tokens | **4.48 s** | **157.7** | **203.6** (2.88) | **254.9** (3.03) |
| 128K tokens | **36.8 s** | **78.2** | **78.0** (2.51) | **100.4** (2.38) |

On sixteen short code requests DFlash 2 decodes at 518.5 tok/s (3.96 tokens per
step) and DSpark at 352.4 (2.62), on sixteen general ones at 397.2 (2.80) and
278.3 (2.05), against 218.7 and 216.2 plain. The opt-in `fp8=True` (E4M3
attention / output projections and LM head; its own greedy output) decodes the
512-token prompt at 266.2 tok/s, 415.8 with DFlash 2.

### Flint (MLX int4, Apple Silicon)

Native Metal plan for the `RecursiveSI/flint-int4` checkpoint on M4 Pro / M4
Max, with the reference engine's precision (affine int4 g64 weights, BF16
activations and KV). Prefill is bit-identical to rec's, and the `reference`
decode program to its resident kernel. Same Mac (M4 Pro, 64 GB), same token
ids, batch 1; the reference is rec v0.1.1 (MLX).
[Protocol, equivalence and reproduction](docs/flint_apple_usage.md).

| Context tokens | Prefill, rec s | Prefill, FlashRT s | Decode greedy, rec tok/s | Decode greedy, FlashRT tok/s |
|---:|---:|---:|---:|---:|
| 1,024 | 1.11-1.28 | **0.96** | 131.2-133.5 | **137.0** |
| 8,192 | 11.94-12.27 | **8.18** | 108.1-111.4 | **120.9** |
| 32,768 | 58.4-66.1 | **48.3-50.6** | 69.1-75.9 | **86.9-89.5** |
| 131,072 | 603.1 | **473.1** | 29.7 | **42.0** |

Optional greedy lookup decoding (n-gram draft tokens, each verified row
bit-identical to the greedy step) decodes the same tokens 10-17% faster on
these code prompts (1K-32K).

### Qwen3.6-35B-A3B (MLX int4, Apple Silicon)

Native Metal plan for the text decoder of `mlx-community/Qwen3.6-35B-A3B-4bit`
on M4 Pro / M4 Max at the checkpoint's precision (affine int4 g64 weights, BF16
activations and KV, FP32 DeltaNet state). One-token decode steps are
bit-identical to mlx-lm's at every context length; the chunked prefill agrees
with it at the level of its own reordering noise. Same Mac (M4 Pro, 64 GB),
same token ids, batch 1, interleaved runs; the reference is mlx-lm 0.31.3.
[Protocol, equivalence and reproduction](docs/qwen36_moe_apple_usage.md).

| Context tokens | Prefill, mlx-lm s | Prefill, FlashRT s | Decode greedy, mlx-lm tok/s | Decode greedy, FlashRT tok/s |
|---:|---:|---:|---:|---:|
| 1,024 | 1.13-1.16 | **0.95** | 87.0-87.1 | **110.3** |
| 4,096 | 4.43-4.48 | **3.62** | 83.6-83.8 | **106.5** |
| 16,384 | 21.7-22.0 | **17.6** | 72.2 | **92.2** |
| 65,536 | 132.4-133.0 | **126.5** | 49.4-49.6 | **60.0** |

With the checkpoint's default sampling (temperature 1, top-p 0.95, top-k 20)
decode is 24-33% faster than mlx-lm (109.6 against 82.6 tok/s at 1K).

### Inkling 2 Mini (NVFP4 / MXFP8, Apple Silicon)

Native Metal plan for the text decoder of `thinkingmachines/Inkling-2-Mini` on
M4 Pro at the checkpoint's precision (BF16 attention, NVFP4 / MXFP8 experts),
with the checkpoint's DSpark drafter or the DFlash 2 drafter
([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2))
for speculative decoding. One-token decode
steps are bit-identical to mlx-lm's (2100 consecutive steps). The model card's
benchmark shape: 1024-token prompts, exactly 1024 generated tokens, greedy,
C concurrent sequences; decode tokens/s aggregated over the sequences (prefill
excluded), same Mac (M4 Pro, 64 GB), same token ids, interleaved runs against
mlx-lm with Inkling 2 support (BatchGenerator; `stream_generate` at C = 1).
[Protocol, equivalence and reproduction](docs/inkling2_apple_usage.md).

| Concurrency | mlx-lm tok/s | FlashRT tok/s | FlashRT + DSpark tok/s |
|---:|---:|---:|---:|
| 1 | 28.4 (`stream_generate`) | **35.3** | **89.2** |
| 4 | 52.6 | **64.3** | **86.4** |
| 16 | 72.6 | **116.3** | **154.3** |
| 64 | 120.1 | **210.7** | **212.8** |

DSpark at C = 1 above uses `verify="fast"`; the default `verify="rows"` keeps
the previous release's row programs. One sequence, `verify="fast"` with
lookup drafts from the text (2-16 verified rows per step), all generated tokens
over all decode time of twelve 1024-token prompt slices:

| Drafter | Checkpoint precision | `q8=True` (Q8_0 attention projections and LM head) |
|---|---:|---:|
| DSpark | **104.7** | **100.2** |
| DFlash 2 | **107.8** | **110.5** |

Prefill of the 1024-token prompts matches mlx-lm (2.08 s against 2.17 s at
C = 1, 147.8 s against 148.5-149.9 s at C = 64). DSpark's gain depends on the
text (source code here) and shrinks as the batch grows, since the M4 Pro is
compute-bound from C = 16. A FlashRT token at C = 1 takes 28.3 ms; the model
card's SGLang run on one B300 reports 29.7 ms without the drafter
(whole-benchmark throughput, prefill included).

### Qwen3-8B

| Hardware | Mode | Prefill | Decode | Source |
|---|---|---:|---:|---|
| RTX 5090 | P=64 | **9.1 ms** | **150 tok/s** | [Qwen3-8B NVFP4](docs/qwen3_8b_nvfp4.md) |
| RTX 5090 | P=1024 | **24.8 ms** | **150 tok/s** | [Qwen3-8B NVFP4](docs/qwen3_8b_nvfp4.md) |

**Guide:** [RTX 5090](docs/qwen3_8b_nvfp4.md).

### Qwen3-VL-8B

RTX 5090, NVFP4 language stack + FP8 ViT, image + text:

| Input profile | Prompt tokens | TTFT | Decode | Source |
|---|---:|---:|---:|---|
| Full resolution | 1581 | **~100 ms** | **~150 tok/s** | [Qwen3-VL RTX 5090](docs/qwen3_vl_nvfp4.md#1-headline-performance) |
| 0.5 MP cap | 473 | **~32 ms** | **~150 tok/s** | [Qwen3-VL resolution sweep](docs/qwen3_vl_nvfp4.md#ttft-vs-resolution-the-dominant-knob) |

**Guide:** [RTX 5090](docs/qwen3_vl_nvfp4.md).

### Qwen3-VL-2B on Jetson

Official BF16 checkpoint, full-resolution image + text (1581 prompt tokens,
6256 vision patches), with opt-in weight-only decode quantization:

| Hardware | Decode tier | Prefill | Decode | Source |
|---|---|---:|---:|---|
| Jetson AGX Thor | BF16 | **230 ms** (eager) | **66.4 tok/s** | [Qwen3-VL Jetson Thor](docs/qwen3_vl_thor.md#jetson-thor-validation) |
| Jetson AGX Thor | `w8` (FP8 e4m3) | 230 ms (eager) | **106.6 tok/s** | [Measured tiers](docs/qwen3_vl_thor.md#measured-tiers) |
| Jetson AGX Thor | `w4` (NVFP4 e2m1) | 230 ms (eager) | **158.1 tok/s** | [Measured tiers](docs/qwen3_vl_thor.md#measured-tiers) |
| Jetson AGX Orin | BF16 | 927 ms (graph) | 36.8 tok/s | [Qwen3-VL Jetson Orin](docs/qwen3_vl_rtx_bf16.md#jetson-orin-validation) |

Thor prefill is eager by measurement, not omission: a prefill CUDA Graph
prototype bought 0.3% there (GPU-bound), so it was not shipped; see
[Where prefill time goes](docs/qwen3_vl_thor.md#where-prefill-time-goes).

**Guide:** [Thor](docs/qwen3_vl_thor.md) · [Orin](docs/qwen3_vl_rtx_bf16.md).

### Higgs Audio v3

| Hardware | Mode | Latency | TTFA | Throughput | Source |
|---|---|---:|---:|---:|---|
| RTX 5090 | FP8 AR decode | **3.6 ms/frame** | **~79 ms** | RTF **0.09** | [Higgs performance](docs/higgs_audio_v3.md#performance) |
| RTX 5090 | BF16 AR decode | **6.0 ms/frame** | **~127 ms** | RTF **0.151** | [Higgs performance](docs/higgs_audio_v3.md#performance) |

**Guide:** [RTX 5090](docs/higgs_audio_v3.md).

### Motus Stage3

| Hardware | Mode | Latency | Throughput | Source |
|---|---|---:|---:|---|
| RTX 5090 | fast profile | **167 ms** | **6.0 Hz** | [Motus usage](docs/motus_usage_beta.md) |
| RTX 5090 | TeaCache | **100 ms** | **10 Hz** | [Motus usage](docs/motus_usage_beta.md) |

**Guide:** [RTX 5090](docs/motus_usage_beta.md).

### Wan2.2 TI2V-5B

| Hardware | Mode | Generation time | Source |
|---|---|---:|---|
| RTX 5090 | 720p, 121f, 20 steps | **178.6 s** | [Wan2.2 benchmarks](docs/wan22_usage.md#benchmarks) |
| RTX 5090 | TeaCache 0.3 | **114.2 s** | [Wan2.2 benchmarks](docs/wan22_usage.md#benchmarks) |

**Guide:** [RTX 5090](docs/wan22_usage.md).

### Cosmos3-Edge AV inverse dynamics and Reasoner

Jetson AGX Thor, 30-step denoise boundary, 15 hot back-to-back iterations:

| Mode | Denoise P50 | Speedup | Source |
|---|---:|---:|---|
| Official eager | 33.14 s | 1.00x | [Cosmos3-Edge usage](docs/cosmos3_edge_thor.md#performance) |
| FlashRT FP8, no step cache | 5.792 s | **5.72x** | [Cosmos3-Edge usage](docs/cosmos3_edge_thor.md#performance) |
| FlashRT FP8 + NVFP4 FFN, no step cache | 5.020 s | **6.60x** | [Cosmos3-Edge usage](docs/cosmos3_edge_thor.md#performance) |

Reasoner decode throughput uses batch 1, greedy decode, 128 output tokens, and
the public 1705/911/1263-token text/image/video profile:

| Mode | Text | Image | Video | Source |
|---|---:|---:|---:|---|
| FlashRT NVFP4 + whole-step CUDA Graph | **104.3 tok/s** | **112.6 tok/s** | **108.7 tok/s** | [Cosmos3-Edge Reasoner usage](docs/cosmos3_edge_thor.md) |

**Guide:** [Thor](docs/cosmos3_edge_thor.md).

### Alpamayo 1.5 reasoning driving VLA

Jetson AGX Thor, nine PhysicalAI-AV clips x three seeds (1719 windows per
arm), mean latency per request: 4 cameras x 4 frames, 128-token reasoning
budget, one trajectory sample. Every FlashRT row is neutral in trajectory
error against its reference (paired ADE intervals include zero). Guide:
[Alpamayo 1.5 on Thor](docs/alpamayo15.md).

| Full request (official procedure) | Jetson Thor |
|---|---:|
| Alpamayo 1.5 (ms) | 3322 |
| + FlashRT, `balanced` preset, the default (ms) | **897** |
| + FlashRT, `fast` preset (ms) | **811** |
| Speedup | **3.7x / 4.1x** |

| Streaming (FlashDrive procedure) | Jetson Thor |
|---|---:|
| FlashDrive (ms per window) | 958 |
| + FlashRT backend (ms) | **458** |
| + FlashRT backend with its INT8 / INT8 / FP8 tiers (ms) | **345** |
| Speedup | **2.1x / 2.8x** |

### Cosmos3-Nano text-to-video

RTX 5090, 480p, 49 frames, 10-step UniPC:

| Mode | Denoise | VAE decode | E2E | Source |
|---|---:|---:|---:|---|
| Official eager | ~53.5 s | ~2.3 s | **~55.8 s** | [Cosmos3-Nano usage](docs/cosmos3_video_usage.md#1-precision--speed-rtx-5090--sm120) |
| FlashRT BF16, no step cache | 4.4 s | 2.3 s | **6.7 s** | [Cosmos3-Nano usage](docs/cosmos3_video_usage.md#1-precision--speed-rtx-5090--sm120) |
| FlashRT FP8, no step cache | 2.5 s | 2.3 s | **4.8 s** | [Cosmos3-Nano usage](docs/cosmos3_video_usage.md#1-precision--speed-rtx-5090--sm120) |

**Guide:** [RTX 5090](docs/cosmos3_video_usage.md).

## Quick Start

> Already built? Run the snippet below. **Not yet built? See [Build & install](#build--install) first** — `cmake .. && make -j` produces the kernel `.so` files this snippet imports. About 6 minutes from `git clone` to first inference.

```python
import flash_rt   # Python module name; the project is FlashRT

model = flash_rt.load_model(
    checkpoint="/path/to/pi05_checkpoint",
    config="pi05",          # or "pi0", "groot", "groot_n17", "pi0fast"
    framework="torch",      # or "jax"
)

actions = model.predict(
    images=[base_img, wrist_img],
    prompt="pick up the red block",
)
# Pi0.5: actions shape (10, 7) — 10 future steps, 7 DOF
```

The first call calibrates and captures the CUDA Graph (about 3 s); every later call replays it (latencies in [Benchmark](#pi05)). No `.engine` file, no rebuild after restart. Full snippets for Pi0 / GROOT / Pi0-FAST in [API snippets](#api-snippets).



## Start here

The official Jetson Thor image is `ghcr.io/flashrt-project/flashrt-thor:thor-v0.2.0`.

[Thor Docker setup](docker/README.md#thor) · [OpenPI π0.5](docs/thor/pi05.md) · [GR00T N1.7](docs/thor/groot-n17.md) · [LIBERO evaluation scripts](examples/thor/libero)

| If you want to … | Read |
|---|---|
| **Run your first inference** | [Build & install](#build--install) — Docker and native Linux paths |
| **Run a LeRobot policy with FlashRT** | [Install the runtime, evaluate on LIBERO and configure the policy server](docs/lerobot_runtime.md#quick-start) |
| **See API examples for all 4 VLA models + the Qwen3.6 LLM** | [API snippets](#api-snippets) |
| **Run Qwen3.6-27B NVFP4 (LLM, 256 K on RTX 5090; Spark/GB10 supported)** | [`docs/qwen36_nvfp4.md`](docs/qwen36_nvfp4.md) — quickstart, K selection, measured throughput · [`docs/qwen36_spark.md`](docs/qwen36_spark.md) — DGX Spark usage and performance · [`docs/qwen36_usage.md`](docs/qwen36_usage.md) — full parameter reference · [`serving/qwen36_agent/`](serving/qwen36_agent/README.md) — OpenAI-compatible HTTP server |
| **Run Qwen3-8B NVFP4 text serving** | [`docs/qwen3_8b_nvfp4.md`](docs/qwen3_8b_nvfp4.md) · [`examples/qwen3_openai_server.py`](examples/qwen3_openai_server.py) |
| **Build natively on Windows (MSVC + CUDA, no WSL)** | [`docs/BUILDING_WINDOWS.md`](docs/BUILDING_WINDOWS.md) — toolchain, build script, Windows-specific fixes, validation status |
| **Run Higgs Audio v3 TTS** | [`docs/higgs_audio_v3.md`](docs/higgs_audio_v3.md) — usage + performance · [`serving/higgs_audio_agent/`](serving/higgs_audio_agent/README.md) — HTTP serving |
| **Run Motus RTX beta, TeaCache, or legacy async chunk runner** | [`docs/motus_usage_beta.md`](docs/motus_usage_beta.md) · [`docs/rtc_lite_design.md`](docs/rtc_lite_design.md) |
| **Run Wan2.2 TI2V-5B official-pipeline baseline** | [`docs/wan22_usage.md`](docs/wan22_usage.md) |
| **Run Cosmos3-Edge AV inverse dynamics or Reasoner on Jetson AGX Thor** | [`docs/cosmos3_edge_thor.md`](docs/cosmos3_edge_thor.md) — SM110 build, official AV baseline, optimized denoise, Reasoner text/image/video usage, correctness checks, and benchmarks |
| **Run Cosmos3-Nano text-to-video on RTX 5090** | [`docs/cosmos3_video_usage.md`](docs/cosmos3_video_usage.md) — SM120 build, BF16/FP8 denoise, quality metrics, and benchmark workflow |
| **Run LaWAM (LeRobot `lawam-pretrain-lerobot`) on RTX SM120** | [`docs/lawam_rtx.md`](docs/lawam_rtx.md) — SM120 build, one CUDA graph for the whole policy step, precision tiers, measured latency and correctness |
| **Use FlashRT kernels through Hugging Face Kernel Hub** | [`flashrt-project/FlashRT-HF-kernels`](https://github.com/flashrt-project/FlashRT-HF-kernels) · [`huggingface.co/flashrt`](https://huggingface.co/flashrt) |
| **Deploy the Python-free PI0.5 C++ pipeline** | [`docs/pi05_native_cpp.md`](docs/pi05_native_cpp.md) — build, configure, calibrate, and execute · [`docs/pi05_native_calibration.md`](docs/pi05_native_calibration.md) — FP8 artifacts · [`docs/model_runtime_api.md`](docs/model_runtime_api.md) — stable C ABI |
| **Integrate FlashRT with Nexus** | [`FlashRT-Nexus`](https://github.com/LiangSu8899/FlashRT-Nexus) — embedded and HTTP deployment over `frt_model_runtime_v1` · [`docs/runtime_contract.md`](docs/runtime_contract.md) — FlashRT-side contract |
| **Run VLA inference asynchronously** | [`docs/vlash.md`](docs/vlash.md) — projected-state VLASh · [`docs/rtc_temporal_fusion.md`](docs/rtc_temporal_fusion.md) — overlapping chunk fusion · [`docs/rtc_lite_design.md`](docs/rtc_lite_design.md) — legacy chunk runner |
| **Run serving hosts** | [`serving/README.md`](serving/README.md) — scenario hosts · [`docs/serving_design.md`](docs/serving_design.md) — capsules and roadmap · [`docs/serving_production.md`](docs/serving_production.md) — production notes |
| **Look up the stable Python API surface** | [`docs/stable_api.md`](docs/stable_api.md) |
| **Integrate a new model into FlashRT** | [`docs/adding_new_model.md`](docs/adding_new_model.md) — end-to-end walkthrough; external plugin pattern in [`docs/plugin_model_template.md`](docs/plugin_model_template.md) |
| **Contribute a bug fix, benchmark, or model path** | [`CONTRIBUTING.md`](CONTRIBUTING.md) — development rules, validation expectations, and PR checklist |
| **Understand the architecture** | [`docs/architecture.md`](docs/architecture.md) — the 8 infrastructure components and how they compose |
| **Use a load-bearing API** (weight loading, attention, calibration) | [`docs/extension/weight_spec.md`](docs/extension/weight_spec.md) · [`docs/extension/attention_backend.md`](docs/extension/attention_backend.md) · [`docs/extension/calibration.md`](docs/extension/calibration.md) |
| **See supported model list** | [Supported Models](#supported-models) |
| **See measured performance** | [Benchmark](#benchmark) · [Benchmark comparison](docs/benchmark_comparison.md) |
| **Know which GPUs have been tested (and how to contribute a run)** | [Hardware Support](#hardware-support) · [Community benchmarks](#community-hardware-benchmarks) |
| **Know what kernels ship and whether they fit your model** | [`docs/kernel_catalog.md`](docs/kernel_catalog.md) — the "parts list" with a re-use decision tree |
| **See which fusion patterns exist and why some were rejected** | [`docs/kernel_fusion.md`](docs/kernel_fusion.md) |
| **Understand FP8 calibration mechanics** | [`docs/calibration.md`](docs/calibration.md) |
| **Train a Pi0.5 LoRA fine-tune (FP8 + LoRA, plain or RECAP/ACP-conditioned, PyTorch *or* JAX)** | [`training/README.md`](training/README.md). JAX companion at [`training/jax/README.md`](training/jax/README.md) |
| **Run advantage-conditioned (RECAP / π\*0.6) policies with classifier-free guidance** | [`docs/rl_inference.md`](docs/rl_inference.md) — PyTorch + JAX frontends both supported |
| **Roll out many environments per forward, reproduce a sample, inspect the denoise loop, export prefix features (B=N batching, seeded noise, denoise trace, prefix hidden state)** | [`docs/rl_inference.md`](docs/rl_inference.md#reproducible-sampling-and-denoise-trace-rl-rollouts) — Pi0.5 RTX |
| **See how FlashRT differs from TensorRT / vLLM / SGLang** | [`docs/inference_engine_differences.md`](docs/inference_engine_differences.md) |

---

## Key techniques

Model-specific dataflows over static buffers, precision tiers (FP8, NVFP4,
INT8 / W4A8) whose quantization is fused into the producing kernels,
cross-layer fusion, and CUDA / HIP / NPU graph replay. GEMMs run on
hand-written kernels (tcgen05 on Blackwell, MFMA on AMD, AscendC on Ascend)
or on the vendor library where it is faster at the shape (cuBLASLt,
hipBLASLt); attention runs on vendored FlashAttention 2 (RTX), FlashAttention
4 (Thor) or FlashRT's own kernels.

Details by topic:

- [`docs/kernel_catalog.md`](docs/kernel_catalog.md) — every kernel
  shipped, grouped by function, with a re-use decision tree for
  non-VLA models.
- [`docs/kernel_fusion.md`](docs/kernel_fusion.md) — production
  fusion patterns, the dead-end optimizations, and why the fusion set
  converged where it did.
- [`docs/calibration.md`](docs/calibration.md) — FP8 static
  calibration mechanics.
- [`docs/pi05_native_calibration.md`](docs/pi05_native_calibration.md) —
  native PI0.5 single-view, multi-view and dataset artifact workflow.

---

## API snippets

Already built? Jump to API examples below. Not yet built? See
[Build & install](#build--install) for the full Docker / native
Linux flow, then come back.

### 3 Lines of Code

```python
import flash_rt

model = flash_rt.load_model(
    checkpoint="/path/to/checkpoint",
    framework="torch",    # or "jax"
    autotune=3,           # 0=off, 3=default, 5=thorough
)

actions = model.predict(
    images=[base_img, wrist_img],
    prompt="pick up the red block",
)
# Pi0.5: actions shape (10, 7) — 10 future steps, 7 DOF

# State is part of the VLA observation. Pi0/GROOT N1.6 consume it during
# inference; token-based variants encode it in the prompt prefix.

# Pi0 (continuous state input):
model = flash_rt.load_model(
    checkpoint="/path/to/pi0_checkpoint",
    config="pi0",
)
actions = model.predict(
    images=[base_img, wrist_img],
    prompt="pick up the red block",
    state=state,
)
# Pi0: actions shape (10, 7)

# GROOT N1.6:
model = flash_rt.load_model(
    checkpoint="/path/to/groot_checkpoint",
    config="groot",
)
actions = model.predict(
    images=[base_img, wrist_img],
    prompt="pick up the red block",
    state=state,
)
# GROOT: actions shape (50, 128) — 50 steps, 128-dim padded

# Pi0-FAST (autoregressive — discrete token generation, not diffusion):
model = flash_rt.load_model(
    checkpoint="/path/to/pi0_fast_base",  # Orbax (jax) or safetensors-converted (torch)
    config="pi0fast",
    framework="torch",  # or "jax"
)
actions = model.predict(images=[base_img, wrist_img], prompt="pick up the red block")
# Pi0-FAST: action sequence is generated as discrete FAST tokens then decoded
# to continuous actions via the FAST tokenizer (DCT inverse).

# Pi0-FAST max-performance mode (for fixed-prompt 24h deployment):
model = flash_rt.load_model(
    checkpoint="/path/to/pi0_fast_base",
    config="pi0fast",
    decode_cuda_graph=True,       # capture decode loop as CUDA Graph
    decode_graph_steps=46,        # action tokens per inference (50 total with text prefix)
)
```

#### Qwen3.6-27B NVFP4 (LLM, RTX 5090)

The LLM path uses a dedicated frontend — same kernel binary, separate
generation API since chat completion has a different surface from VLA
control. See [`docs/qwen36_usage.md`](docs/qwen36_usage.md) for the
full parameter reference and [`docs/qwen36_nvfp4.md`](docs/qwen36_nvfp4.md)
for the K-curve / measured throughput / model-dependency notes.

```python
import os
import torch
from flash_rt.frontends.torch.qwen36_rtx import Qwen36TorchFrontendRtx

# The NVFP4 ckpt has no MTP head; point this env var at a paired
# FP8 ckpt directory that contains mtp.safetensors. Without it,
# speculative decode is disabled (pure-decode still works at ~36 tok/s).
os.environ["FLASHRT_QWEN36_MTP_CKPT_DIR"] = "/path/to/qwen36_fp8_ckpt"

fe = Qwen36TorchFrontendRtx(
    "/path/to/qwen36_nvfp4",   # prithivMLmods/Qwen3.6-27B-NVFP4
    quant="nvfp4",
)

prompt = "Explain quantum entanglement in one short paragraph."
input_ids = fe._tokenizer(prompt, return_tensors="pt").input_ids.cuda()

out = fe.generate_own_speculative_KN_nvfp4(
    input_ids, max_new_tokens=256, K=6,   # K=6 peaks at NTOK<=128
)
text = fe._tokenizer.decode(out[0, input_ids.shape[1]:].tolist())
print(text)
```

For an OpenAI-API-compatible HTTP server (chat completions, drop-in
replacement for `OpenAI(base_url=...)`), use the production agent server
[`serving/qwen36_agent/`](serving/qwen36_agent/) (see its
[`README.md`](serving/qwen36_agent/README.md)):

```bash
pip install fastapi uvicorn
export FLASHRT_QWEN36_MTP_CKPT_DIR=/path/to/qwen36_mtp_ckpt
python -m serving.qwen36_agent.server \
    --checkpoint /path/to/qwen36_nvfp4 \
    --port 8000
# Then: curl http://localhost:8000/v1/chat/completions ...
```

### Framework Choice

| Checkpoint Format | `framework=` | Source |
|-------------------|:---:|--------|
| **safetensors** (HuggingFace/PyTorch) | `"torch"` | `model.safetensors` |
| **Orbax** (JAX/Physical Intelligence) | `"jax"` | `checkpoint/` dir |

Both frontends produce equivalent results (cosine > 0.999) and share the same `flash_rt_kernels.so`.

### Hardware Auto-Dispatch

User code does **not** need to know which GPU it's running on.
`load_model()` inspects `torch.cuda.get_device_capability()` at call
time and routes to the best-matching backend automatically:

| Compute capability | GPU | Backend |
|---|---|---|
| SM110 (11.0) | Jetson AGX Thor | `flash_rt.hardware.thor.*` |
| SM120 (12.0) | RTX 5090 Blackwell | `flash_rt.hardware.rtx.*`, falling back to Thor for models without a 5090-native class (Pi0-FAST uses Thor's in-file SM120 runtime fork) |
| SM89  (8.9)  | RTX 4090 Ada | `flash_rt.hardware.rtx.*` |
| SM90  (9.0)  | H100 Hopper | `flash_rt.hardware.rtx.*` (Pi0.5 torch, BF16 only; see [Pi0.5 on SM90](docs/pi05_sm90.md)) |

Override with `hardware="thor"` / `"rtx_sm120"` / `"rtx_sm89"` / `"rtx_sm90"` for
cross-hardware debugging — `"auto"` (default) is what you almost
always want. Unsupported SM levels raise a clear `RuntimeError` at
`load_model` time rather than falling back silently, because a wrong
backend at runtime is more expensive to debug than a clean crash.

```python
# Same code path on every supported GPU. On an RTX 5090 this resolves
# to RtxTorchGroot; on Jetson Thor it resolves to ThorPipelineTorchGroot.
model = flash_rt.load_model(
    "/path/to/groot_checkpoint",
    config="groot",
    embodiment_tag="gr1",     # see GROOT embodiment slots below
)
```

### GROOT N1.6 embodiment slots

GROOT's per-embodiment MLPs (state encoder / action encoder / action
decoder) live in 32 parallel slots inside a single checkpoint. In the
`GR00T-N1.6-3B` base checkpoint only a subset of those slots are
actually trained — the rest are at initialization std ~0.02 and emit
noise-like actions regardless of input. **Pick a trained slot for any
demo or deployment**:

| `embodiment_tag=` | Slot | Description |
|---|---|---|
| `gr1` | 20 | GR1 humanoid, 1 camera view. Good default for single-cam demos. |
| `robocasa_panda_omron` | 13 | Tabletop arm + mobile base, 3 camera views |
| `behavior_r1_pro` | 24 | BEHAVIOR humanoid, 3 camera views |
| `new_embodiment` | 10 | Placeholder for fine-tuning (UNTRAINED in base) |

Any other tag in the map (`libero_panda`, `oxe_google`, `oxe_widowx`,
`unitree_g1`, `oxe_droid`) is **untrained** in the base 3B checkpoint
and logs a warning at load time. Fine-tune one of those slots
yourself or pick a trained tag for immediate use.

### GROOT N1.7 RTX

```python
import flash_rt

model = flash_rt.load_model(
    "/path/to/GR00T-N1.7-3B",
    framework="torch",
    config="groot_n17",
    hardware="rtx_sm120",
    num_views=2,
    embodiment_tag="oxe_droid_relative_eef_relative_joint",
)

model.set_prompt(aux=aux, prompt="put the blue block in the green bowl")
actions_normalized = model.infer(
    state_normalized,
    aux=aux,  # fresh observation/model inputs
    initial_noise=initial_noise,
    use_dit_graph=True,
)
```

GROOT N1.7 uses a `set_prompt(aux=...)` / normalized-state `infer(...)`
contract; the RTX registration (`rtx_sm120`, `rtx_sm89`) selects the FP8
frontend, `use_fp4=True` on `rtx_sm120` the NVFP4 action-head tier. See
[USAGE.md](USAGE.md#groot-n17-rtx) and
[GROOT N1.7 NVFP4](docs/groot_n17_rtx_nvfp4.md); Thor:
[GR00T N1.7 on Thor](docs/thor/groot-n17.md).

### More options

[CUDA Graph autotune](USAGE.md#autotune) ·
[Pi0-FAST decode modes](USAGE.md#pi0-fast) ·
[Pi0.5 NVFP4 on Thor](USAGE.md#nvfp4-pi05-only) ·
[calibration](USAGE.md#calibration) ·
[full parameter examples](USAGE.md#full-parameter-examples) ·
[Thor reproduction guide](docs/thor/pi05.md)

---

## Install from PyPI (pure Python, no local build)

```bash
pip install flash-rt
```

The published distribution is **pure Python**: it carries the frontends,
the structure catalog (`flash_rt.catalog`) and the kernel sources, and no
`.so` at all. That is enough to read the catalog and inspect a binding.
It is *not* enough for the native `flash_rt.load_model` path, which needs
compiled extensions; asking for them without a build produces a refusal
that names the cmake line rather than a missing-module traceback. Build
them with the section below.

Attaching structures to an unmodified PyTorch host, or inside vLLM /
SGLang, is the job of the separate
[FlashRT-Structures](https://github.com/flashrt-project/FlashRT-Structures) package
(`pip install flashrt-structures`). It depends on this distribution for
the catalog and the calibration contract, and obtains its kernels from
the kernel hub at bind time. Its README covers which door a host takes,
how to read a refusal, and the hub build-matrix boundaries.

## Build & install

This is the hands-on "go from a fresh machine to a green benchmark"
section. For a single-page install reference (prerequisites,
troubleshooting table, JAX/transformers pin rationale) see
[`docs/INSTALL.md`](docs/INSTALL.md).

Docker and native Linux paths produce the same extension modules:

| Artifact | Size | What it contains |
|---|---|---|
| `flash_rt/flash_rt_kernels.so` | 3-25 MB, by GPU and enabled model groups | Hand-written kernels (normalization, activation, fusion, quantization, attention, the tcgen05 / few-row GEMMs) and the cuBLASLt wrappers. **Always built.** |
| `flash_rt/flash_rt_fp4.so` | ~6 MB | NVFP4 GEMMs and quantizers. **Built on SM100+ targets** (Thor, RTX 50-series, DGX Spark). |
| `flash_rt/flash_rt_fa2.so` | ~135 MB | Vendored Flash-Attention 2 v2.7.4.post1 fwd (fp16 + bf16, SM80/86/89/120). **Built automatically on RTX targets.** Thor skips it by default and uses `fvk.attention_qkv_fp16` (cuBLAS-decomposed) instead; `-DFLASHRT_ENABLE_THOR_FA2=ON` builds it there for the one model whose long prefill needs it (Qwen3.6, bf16 head_dim 256 — a single instantiation). |

**Crucially — no `pip install flash-attn` required.** The FA2 kernel
is vendored at source level and built into `flash_rt_fa2.so` during
`cmake`/`make`; at runtime `import flash_rt` loads both .so files
directly, so you never hit the `flash-attn` wheel's
`torch × CUDA × driver × glibc` compatibility matrix. Setting
`FVK_RTX_FA2=0` is still supported as a fall-back to `pip flash-attn`
for debugging, but the default path has zero pip-wheel dependency.

### Option A — Prebuilt Docker image (fastest, recommended)

The published image already has CUDA 13.0, PyTorch 2.9, the
FlashRT kernels prebuilt, and CUTLASS vendored — pull and run, no
local compile, no `flash-attn` wheel hunting:

```bash
docker pull ghcr.io/liangsu8899/flashrt:latest
docker run --rm --gpus all -it ghcr.io/liangsu8899/flashrt:latest
# Drops you in a Python REPL with `flash_rt` already imported.
```

For Modal / RunPod / Vast and other cloud runners, point the image
config at the same registry — Modal cold-start drops from a 10-minute
kernel compile to a ~30-second pull:

```python
image = modal.Image.from_registry("ghcr.io/liangsu8899/flashrt:0.2.0")
```

Tags + advanced usage (build args, slim variants, mounting checkpoints):
see [`docker/README.md`](docker/README.md).

> **Thor (SM110 / ARM64)** uses a separate NVIDIA base. Follow the [Thor Docker guide](docker/README.md#thor) or the [model guides](docs/thor/pi05.md). Pull `ghcr.io/flashrt-project/flashrt-thor:thor-v0.2.0`.

### Option B — Build the Docker image yourself

If you need a different GPU arch, want to pin a specific commit, or
prefer to vet the image source:

```bash
git clone https://github.com/flashrt-project/FlashRT.git
cd FlashRT
docker build -t flashrt:dev -f docker/Dockerfile .
docker run --rm --gpus all -it flashrt:dev
```

Build args (`GPU_ARCH`, `FA2_HDIMS`, `BASE_IMAGE`, `CUTLASS_REF`)
documented in [`docker/README.md`](docker/README.md). Cold build on a
fresh host is ~25 min (NGC pull + FA2 codegen); warm rebuild ~12 min.

### Option C — Native Linux (no Docker)

System requirements:

| Component | Minimum | Notes |
|---|---|---|
| GPU | SM80+ (A100, 30xx+, Thor, 4090, 5090, DGX Spark) | |
| NVIDIA driver | 545+ for CUDA 13, 525+ for CUDA 12.4 | 5090 needs 550+ |
| CUDA Toolkit | 12.4+ (Thor/Hopper) or 12.8+ (Blackwell) | CUDA 13 recommended on 5090 |
| Python | 3.10 / 3.11 / 3.12 | 3.12 on the default NGC image |
| GCC/G++ | 11+ with C++17 | |
| CMake | 3.24+ | |

**Create an isolated Python environment first.** The build step calls
`python3 -m pybind11 --cmakedir` to locate pybind11 headers, so the
Python that runs `cmake ..` MUST be the same interpreter the `.so`
files will be imported from. System-Python + conda-Python mix-ups are
the #1 native-install failure mode.

```bash
python3.12 -m venv .venv         # 3.10 / 3.11 / 3.12 all supported
source .venv/bin/activate
```

Minimum pip list (for the `torch` frontend; everything **must** be
installed *before* `cmake ..`):

```bash
# 1. PyTorch matching your CUDA:
pip install torch --index-url https://download.pytorch.org/whl/cu128   # 5090 / CUDA 12.8+
# or
pip install torch --index-url https://download.pytorch.org/whl/cu124   # 4090 / A100 / Thor

# 2. Build helpers
pip install pybind11 cmake "numpy>=1.24" safetensors

# 3. Runtime / benchmarking
#    transformers is pinned <4.56 because the Pi0.5 PaliGemma tokenizer
#    path broke in 4.56+; drop the upper bound once we verify the new
#    tokenizer API.
pip install "transformers<4.56" pandas pillow pyarrow

# 4. JAX-side (optional — only if you will load Orbax checkpoints).
#    Versions are pinned because the Orbax/jaxlib/PJRT plugin ABI is
#    not stable across minor releases; upgrading any of the four
#    without matching the others is a reliable way to get cryptic
#    "PJRT device not registered" errors at import time. Pin bump is
#    tracked upstream — see docs/INSTALL.md §JAX for rationale.
pip install jax==0.5.3 jax-cuda12-pjrt==0.5.3 jax-cuda12-plugin==0.5.3 ml_dtypes==0.5.3
```

Then build:

```bash
git clone https://github.com/flashrt-project/FlashRT.git
cd FlashRT
git clone --depth 1 --branch v4.4.2 \
    https://github.com/NVIDIA/cutlass.git third_party/cutlass

pip install -e ".[torch]"          # or "[jax]" / "[all]"
# NOTE: editable mode (-e) is required. The cmake build below drops
# compiled .so files into flash_rt/ in the source tree; editable
# install makes that directory importable directly. A non-editable
# `pip install .` would install a copy BEFORE the .so files exist and
# `import flash_rt` would fail at runtime with a missing-module error.

cmake -B build -S .                 # auto-detects GPU arch
cmake --build build -j$(nproc)
# CMake writes .so files directly into flash_rt/ — no `cp` /
# `make install` / `ninja install` step needed.
```

### GPU arch override

CMake reads `nvidia-smi --query-gpu=compute_cap` to pick the target
arch. Override for cross-compilation or when auto-detect fails:

```bash
cmake -B build -S . -DGPU_ARCH=110   # Jetson AGX Thor   (FA2 opt-in, CUTLASS SM100 path ON)
cmake -B build -S . -DGPU_ARCH=121   # DGX Spark / GB10   (FA2 sm_121 AOT, NVFP4 ON)
cmake -B build -S . -DGPU_ARCH=120   # RTX 5090           (FA2 sm_120 AOT, NVFP4 ON)
cmake -B build -S . -DGPU_ARCH=90    # H100               (FA2 sm_90a AOT)
cmake -B build -S . -DGPU_ARCH=89    # RTX 4090           (FA2 sm_80 AOT natively runs on Ada)
                                     #   + -DFLASHRT_ENABLE_FUSED_SM89=ON: fused Pi0.5 and GR00T N1.7 pipelines
cmake -B build -S . -DGPU_ARCH=86    # RTX 3090 / A10     (FA2 sm_80 AOT)
cmake -B build -S . -DGPU_ARCH=80    # A100               (FA2 sm_80 AOT)
```

FA2 is enabled by CMake when `GPU_ARCH ∈ {80, 86, 87, 89, 90, 120, 121}`,
and on Thor SM110 when `-DFLASHRT_ENABLE_THOR_FA2=ON` is passed. Other
arches (SM100, and Thor without that flag) route attention through the
cuBLAS-decomposed `fvk.attention_qkv_fp16` path instead of FA2 —
`flash_rt_fa2.so` simply isn't built, and no runtime error results.

### Verify

```bash
python examples/quickstart.py \
    --checkpoint /path/to/pi05_checkpoint \
    --benchmark 20                      # GROOT N1.6: --checkpoint <groot> --config groot
```

`quickstart.py` times `model.predict(...)` with the host clock, so its numbers
include the image normalization, upload, download and un-normalization around
the captured graph. The [Benchmark](#benchmark) tables time the graph replay;
the [Thor π0.5 guide](docs/thor/pi05.md) gives the full measurement protocol
and the expected results. Build times, FA2 slim-build flags and ccache are in
[`docs/INSTALL.md`](docs/INSTALL.md#63-build-time-fa2-slim-flags-and-ccache).

---

## Supported Models

- **Pi0.5** (`config="pi05"`) — [quickstart](#quick-start), [API reference](USAGE.md#api-reference), [NVFP4 notes](USAGE.md#nvfp4-pi05-only), [Thor example](examples/thor/README.md), [RTX 5090 example](examples/blackwell/README.md), [RTX 5090 fused NVFP4 pipeline](docs/pi05_rtx_fused_nvfp4.md), [H100 (SM90) BF16](docs/pi05_sm90.md)
- **Pi0** (`config="pi0"`) — [API snippets](#api-snippets), [usage guide](USAGE.md#api-reference)
- **GROOT N1.6** (`config="groot"`) — [API snippets](#api-snippets), [GROOT embodiment slots](#groot-n16-embodiment-slots)
- **GROOT N1.7** (`config="groot_n17"`) — [Thor guide](docs/thor/groot-n17.md), [usage guide](USAGE.md#groot-n17-rtx), [API snippet](#groot-n17-rtx), [RTX NVFP4 tier](docs/groot_n17_rtx_nvfp4.md), [AMD](docs/deployment_amd_groot_n17.md), [Ascend](docs/deployment_npu_groot_n17.md)
- **Pi0-FAST** (`config="pi0fast"`) — [usage guide](USAGE.md#pi0-fast), [decode modes](USAGE.md#performance-modes)
- **MolmoAct2** (allenai, `config="molmoact2"`) — RTX SM120/SM121 NVFP4 VLA: 3-view ViT + pooling adapter + Qwen2.5-style text tower with a 10-step flow-matching action expert, captured in one CUDA Graph. **51.0 ms** graph replay on RTX 5060 Ti, 7.87× over the bf16 HF reference; [usage and performance](docs/molmoact2_usage.md). Needs `-DFLASHRT_ENABLE_MOLMOACT2=ON` and is constructed directly (per-call state + real-data calibration).
- **Hy-Embodied-0.5-VLA** (`config="hyvla"`) — Jetson Thor SM110, Jetson Orin SM87, and RTX SM120 (SM120 block-128 FP8 with a default NVFP4 ViT + VLM-prefill tier, expert tower on FP8); [RTX SM120 usage](docs/hyvla05_rtx_sm120.md), [Thor notes](docs/hyvla05_thor_sm110.md), [Orin SM87 notes](docs/hyvla05_orin_sm87.md)
- **LaWAM** (`config="lawam"`) — RTX SM120 (RTX 5060 Ti validated), LeRobot `jialei02/lawam-pretrain-lerobot`: Qwen3-VL + DINOv3 + LAM decoder + 10-step flow DiT replayed as one CUDA graph, 18.85 ms E2E (8.11x vs the stock LeRobot policy), action cosine 0.9957 on held-out LIBERO frames; [usage and performance](docs/lawam_rtx.md)
- **VLA-JEPA (LeRobot)** (`config="vla_jepa"`) — RTX SM120/SM121: Qwen3-VL-2B + 16-block DiT-B flow head, whole-pipeline CUDA Graph, NVFP4/FP8 tiers. 8.12 ms p50 per decision vs 69.63 ms for the stock LeRobot eager path (8.58x) on 16 real LIBERO frames, action cosine min 0.9966 / mean 0.9988; [usage, build flag and performance](docs/vla_jepa_rtx.md). Constructed directly (per-call robot state + real-data calibration)
- **Alpamayo 1.5** — the official full request and the FlashDrive streaming procedure on Jetson AGX Thor; [Alpamayo 1.5 on Thor](docs/alpamayo15.md)
- **LingBot-VLA** — [LingBot usage](docs/lingbot_usage.md), [Thor latency](docs/lingbot_usage.md#5-accuracy--latency-thor-sm_110-cuda-graph-replay)
- **X-VLA** (`config="xvla"`) — RTX SM120/SM121, torch only; NVFP4 default with FP8/BF16 tiers; [RTX SM120 usage](docs/xvla_rtx_sm120.md)
- **Motus Stage3 RTX beta** (`config="motus"`) — [Motus usage](docs/motus_usage_beta.md), [legacy async chunk runner](docs/rtc_lite_design.md)
- **Wan2.2 TI2V-5B** (`config="wan22_ti2v_5b"`) — [Wan2.2 usage](docs/wan22_usage.md)
- **Cosmos3-Nano text-to-video** (`config="cosmos3_video"`) — RTX 5090 BF16/FP8 denoise and complete benchmark workflow; [usage and performance](docs/cosmos3_video_usage.md)
- **Cosmos3-Edge AV inverse dynamics and Reasoner** (`config="cosmos3_edge"`) — Jetson AGX Thor official baseline, 6.60x no-cache AV denoise, and NVFP4 multimodal chat decode; [complete usage and performance](docs/cosmos3_edge_thor.md)
- **Qwen3-VL-8B** — RTX 5090 NVFP4/FP8 multimodal path, RTX 4090 official-FP8 path, and Jetson BF16 paths for Thor and Orin; [RTX 5090 usage](docs/qwen3_vl_nvfp4.md), [RTX 4090 usage](docs/qwen3_vl_fp8_sm89.md), [Jetson Thor usage](docs/qwen3_vl_thor.md), [Jetson Orin usage](docs/qwen3_vl_rtx_bf16.md)
- **Chameleon-7B** — Jetson Thor dynamic-FP8 prefill (~120 ms E2E, ~30 tok/s decode) and Jetson Orin INT8/QuaRot-INT4 path; [usage](docs/chameleon_usage.md), [Thor notes](docs/chameleon_thor_sm110.md), [Orin SM87 notes](docs/chameleon7b_rtx_sm87.md)
- **MiniMax-Remover** — FP8 transformer + NVFP4 VAE video inpainting; [usage and performance](docs/minimax_remover_usage.md)
- **Mel-Band RoFormer** — kernelized FP8 audio source separation; [usage and performance](docs/melband_roformer_usage.md)
- **OmniVoice TTS** — BF16/FP4 acceleration and HTTP serving; [serving quickstart](serving/omnivoice_agent/README.md)
- **Higgs Audio v3 TTS-4B** — [Higgs usage](docs/higgs_audio_v3.md#3-quickstart), [Higgs serving](serving/higgs_audio_agent/README.md)
- **Qwen3.6-27B NVFP4** — [Qwen3.6 usage](docs/qwen36_nvfp4.md), [parameter reference](docs/qwen36_usage.md), [serving](serving/qwen36_agent/README.md), [DGX Spark](docs/qwen36_spark.md)
- **Qwen3.6-35B-A3B NVFP4** — [Qwen3.6-MoE usage](docs/qwen36_moe_usage.md)
- **Qwen3-8B NVFP4** — [Qwen3-8B usage](docs/qwen3_8b_nvfp4.md), [OpenAI server example](examples/qwen3_openai_server.py)
- **BAGEL world-model path** — research preview; see [kernel catalog](docs/kernel_catalog.md) and [adding a model](docs/adding_new_model.md)
- **Reusable HF kernel packages** — [flashrt-project/FlashRT-HF-kernels](https://github.com/flashrt-project/FlashRT-HF-kernels), [huggingface.co/flashrt](https://huggingface.co/flashrt)

---

## Hardware Support

FlashRT ships CUDA, ROCm/HIP, and AscendC/CANN implementations. The kernel composition
pattern is not vendor-specific; what is vendor-specific is which artifacts
have been built and tested, and the dispatch map that selects them.

| Hardware | Architecture | Status | Validated paths / notes |
|---|---:|---|---|
| Jetson AGX Thor | SM110 | Production target | Pi0, Pi0.5, GROOT N1.6 and N1.7, Pi0-FAST, LingBot-VLA, Hy-Embodied-0.5-VLA, Alpamayo 1.5 (full request and FlashDrive streaming), Cosmos3-Edge AV / Reasoner, Qwen3.6, and Qwen3-VL BF16 with opt-in W8/W4 decode; reproduction guides for [π0.5](docs/thor/pi05.md) and [GR00T N1.7](docs/thor/groot-n17.md). |
| RTX 5090 | SM120 | Production target | Pi0/Pi0.5/GROOT/Pi0-FAST RTX paths, Qwen3.6, Qwen3-8B, Qwen3-VL, Higgs Audio v3 FP8, Motus, Wan2.2, Cosmos3-Nano, and HF Kernel Hub package validation; see [RTX 5090 latency](examples/blackwell/README.md#vla-latency-rtx-5090). Inkling 2 Mini (NVFP4 / MXFP8) with DSpark or DFlash 2 speculative decoding; see [Inkling 2 Mini on RTX 5090](docs/inkling2_rtx_usage.md). |
| AMD Instinct MI350X | gfx950 (CDNA4) | Supported | Pi0.5 at **16.4 ms** FP8 and GROOT N1.7 at **16.0 ms** full-frame, on a standalone ROCm/HIP backend: hand-written HIP kernels, hipBLASLt FP8 GEMM, MFMA attention, HIP graph capture. Uses the gfx950 source set, checked at build and runtime. See [AMD deployment](docs/deployment_amd.md) and [Pi0.5 on MI350X](docs/deployment_amd_pi05.md). |
| AMD Instinct MI300X | gfx942 (CDNA3) | Supported | Architecture-specific BF16/FP8 FNUZ kernels and HIP graphs. See [AMD deployment](docs/deployment_amd.md), [π0.5](docs/deployment_amd_pi05.md), and [GR00T N1.7](docs/deployment_amd_groot_n17.md). |
| Ascend 910B4 | Ascend NPU | Supported | Pi0.5 and GR00T N1.7 backend with native AscendC kernels and NPU graphs. See [π0.5 deployment](docs/deployment_npu.md) and [GR00T N1.7 deployment](docs/deployment_npu_groot_n17.md). |
| Apple Silicon | Metal / PyTorch MPS | Experimental | Pi0.5 BF16 eager execution using the shared torch pipeline. No CUDA build required; checkpoint accuracy and production latency remain unqualified. See [Apple setup with uv](docs/deployment_apple.md). Flint MLX int4 on the native Metal plan (M4 Pro / M4 Max), bit-identical prefill to rec; see [Flint on Apple Silicon](docs/flint_apple_usage.md). Qwen3.6-35B-A3B MLX int4 on the same plan, one-token decode steps bit-identical to mlx-lm; see [Qwen3.6-35B-A3B on Apple Silicon](docs/qwen36_moe_apple_usage.md). Inkling 2 Mini (NVFP4 / MXFP8) with DSpark or DFlash 2 speculative decoding; see [Inkling 2 Mini on Apple Silicon](docs/inkling2_apple_usage.md). |
| RTX 4090 | SM89 | Validated / supported target | RTX VLA build path and deployment recipe; Higgs BF16 path compiles/configures. See [deployment_rtx4090.md](docs/deployment_rtx4090.md). |
| NVIDIA H100 | SM90 | Validated target (Pi0.5 BF16) | Pi0.5 torch on the RTX frontend's BF16 pipeline, checked against the OpenPI PyTorch reference on the same GPU; other configs and precision tiers are refused. See [Pi0.5 on SM90](docs/pi05_sm90.md). |
| RTX 5060 Ti | SM120 | Community validated | Pi0.5 FP8 and LIBERO Spatial submission, Hy-Embodied-0.5-VLA (`config="hyvla"`, SM120 FP8 / NVFP4 ViT+prefill), LaWAM (`config="lawam"`, 18.85 ms E2E), MolmoAct2 (`config="molmoact2"`, 51.0 ms graph replay, 7.87x), and VLA-JEPA (`config="vla_jepa"`, 8.12 ms p50, 8.58x over LeRobot eager); see [Community benchmarks](#community-hardware-benchmarks), [HyVLA RTX notes](docs/hyvla05_rtx_sm120.md), [LaWAM RTX notes](docs/lawam_rtx.md), [MolmoAct2 usage](docs/molmoact2_usage.md), and [VLA-JEPA usage](docs/vla_jepa_rtx.md). |
| RTX 4060 Ti | SM89 | Validated build/run target | Included in current tested hardware list; run local benchmarks before making model-specific latency claims. |
| NVIDIA L40 | SM89 | Community validated | Pi0.5 FP8 submission; see [Community benchmarks](#community-hardware-benchmarks). |
| Jetson AGX Orin | SM87 | Community port | Pi0.5 INT8/BF16 paths, Orin tile dispatch, frame-cache inference, and Qwen3-VL BF16 with opt-in INT8/INT4 decode ([docs](docs/qwen3_vl_rtx_bf16.md)); see [deployment_orin.md](docs/deployment_orin.md). |
| A100 / A10 / RTX 3090 / RTX 3080 / A5000 / A6000 and other SM80/86/89 GPUs | SM80/86/89 | Build target | CMake and FA2 gates cover Ampere/Ada shapes. Treat unlisted cards as expected to build until a benchmark or regression row is submitted. |

Feature notes:

- `flash_rt_kernels.so` is the always-built core extension.
- RTX targets build `flash_rt_fa2.so`; Thor routes attention through Thor-specific kernels.
- SM100+ targets can build the NVFP4/FP4 extension where the model frontend uses it.
- Unsupported SM levels fail at dispatch/build time instead of silently selecting an incorrect backend.

---


<a name="community-benchmarks"></a>

## Community Hardware Benchmarks

These runs are external hardware submissions using public quickstart or
deployment scripts. Exact latency depends on driver, CUDA, clock state,
warmup count, and checkpoint.

| Contributor | Hardware | Model | Cameras | Warmup | Cache | P50 | P95 / range | Throughput | Check |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [@cuihengrui35](https://github.com/cuihengrui35) | RTX 5060 Ti, SM120, 16 GB | Pi0.5 FP8 | 2 | 200 | - | **41.4 ms** | 40.9-43.2 ms | **24 Hz** | - |
| [@wangerforcs](https://github.com/wangerforcs) | NVIDIA L40, SM89 | Pi0.5 FP8 | 2 | 500 | - | **26.6 ms** | 26.2-27.3 ms | **38 Hz** | - |
| [@gugudeshubao](https://github.com/gugudeshubao) | Jetson AGX Orin 64 GB, SM87 | Pi0.5 DROID INT8 | 2 | - | 1 | **124 ms** | - | **8.04 Hz** | 1.000 |
| [@gugudeshubao](https://github.com/gugudeshubao) | Jetson AGX Orin 64 GB, SM87 | Pi0.5 DROID INT8 | 2 | - | 2 | **127 / 39 ms** | - | **12.2 Hz** | 0.991 |
| [@strayberry](https://github.com/strayberry) | Jetson AGX Orin 32 GB, SM87 | Pi0.5 BF16 | 2 | - | 1 | **215.9 ms** | 217.1 ms | **4.6 Hz** | - |
| [@strayberry](https://github.com/strayberry) | Jetson AGX Orin 32 GB, SM87 | Pi0.5 BF16 | 2 | - | 2 | **137 ms** | 218 ms | **7.3 Hz** | - |

Task-level submission:

| Contributor | Hardware | Task | Trials | Success | Rate |
|---|---|---|---:|---:|---:|
| [@cuihengrui35](https://github.com/cuihengrui35) | RTX 5060 Ti, SM120, 16 GB | Pi0.5 LIBERO Spatial | 350 | **344** | **98.3%** |

If you contribute a hardware benchmark, include the exact command, warmup count,
driver/CUDA/PyTorch versions, and `nvidia-smi` output. For new cards, start with
`python examples/quickstart.py --checkpoint <...> --benchmark 20`.

---

## Citation

If FlashRT is useful in your project or research, please cite the paper and link to
[this repository](https://github.com/flashrt-project/FlashRT)
([`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{su2026flashrtpai,
  title={FlashRT-PAI: Fast Kernels Are Not Fast Pipelines for Physical AI},
  author={Liang Su and David Chen and Jason Li and Kevin Guo and Teresa Lv},
  year={2026},
  eprint={2610.24349},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  doi={10.48550/arXiv.2610.24349},
  url={https://arxiv.org/abs/2610.24349},
}
```

Work on execution-state checkpoint and restore should also cite:

```bibtex
@misc{su2026executionstatecapsules,
  title={Execution-State Capsules: Graph-Bound Execution-State Checkpoint and Restore for Low-Latency, Small-Batch, On-Device Physical-AI Serving},
  author={Liang Su},
  year={2026},
  eprint={2606.20537},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  doi={10.48550/arXiv.2606.20537},
  url={https://arxiv.org/abs/2606.20537},
}
```

---

## Acknowledgment

FlashRT builds on [CUTLASS](https://github.com/NVIDIA/cutlass) (GEMM
templates), [FlashAttention](https://github.com/Dao-AILab/flash-attention) and
[FlashInfer](https://github.com/flashinfer-ai/flashinfer) (attention kernels),
and [vLLM](https://github.com/vllm-project/vllm) (Marlin). Sources, licenses
and local changes are recorded in file headers and directory-local `VENDOR.md`
files.

FlashRT accelerates models released by their authors. Thank you to:

| Models | Authors |
|---|---|
| π0, π0.5, π0-FAST | [Physical Intelligence](https://github.com/Physical-Intelligence/openpi) |
| GR00T N1.6, N1.7 | [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T) |
| Alpamayo 1.5 | [NVIDIA](https://github.com/NVlabs/alpamayo1.5); streaming: [FlashDrive](https://github.com/z-lab/flashdrive) (z-lab) |
| Cosmos3 | [NVIDIA Cosmos](https://github.com/NVIDIA/cosmos) |
| LingBot-VLA | [Robbyant](https://github.com/Robbyant/lingbot-vla) |
| Hy-Embodied-0.5-VLA | [Tencent Hunyuan](https://github.com/Tencent-Hunyuan/HY-Embodied) |
| Motus | [thu-ml](https://github.com/thu-ml/Motus) |
| Qwen3, Qwen3-VL, Qwen3.6 | [Qwen](https://github.com/QwenLM) |
| Wan2.2 | [Wan-AI](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) |
| BAGEL | [ByteDance Seed](https://github.com/ByteDance-Seed/BAGEL) |
| Chameleon | [Meta FAIR](https://github.com/facebookresearch/chameleon) |
| MiniMax-Remover | [MiniMax-Remover authors](https://github.com/zibojia/MiniMax-Remover) |
| Higgs Audio v3 | [Boson AI](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b) |
| OmniVoice | [k2-fsa](https://github.com/k2-fsa/OmniVoice) |
| Mel-Band RoFormer | ByteDance SAMI ([paper](https://arxiv.org/abs/2310.01809)); [melband-roformer-infer](https://github.com/openmirlab/melband-roformer-infer) |

Community contributions are credited in [News](#news) and
[Community Hardware Benchmarks](#community-hardware-benchmarks).
[Community statement](docs/COMMUNITY_AND_CREDIT.md) (English / 中文).

---

## Integrations

FlashRT provides adapters and kernel support for the projects below; see the [integration guide](docs/integrations.md) for implementations and usage, including the community-built EagleVLA-Edge provider.

[HF Kernels](https://huggingface.co/flashrt) ([source](https://github.com/flashrt-project/FlashRT-HF-kernels)) ·
[LeRobot](https://github.com/huggingface/lerobot) ·
[OpenPI](https://github.com/Physical-Intelligence/openpi) ·
[Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T) ·
[Transformers](https://github.com/huggingface/transformers) ·
[Diffusers](https://github.com/huggingface/diffusers) ·
[vLLM](https://github.com/vllm-project/vllm) ·
[SGLang](https://github.com/sgl-project/sglang) ·
[EagleVLA-Edge](https://github.com/PKU-SEC-Lab/EagleVLA-Edge).
