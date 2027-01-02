# FlashRT Kernel Catalog

> **Audience**: you are evaluating whether FlashRT can accelerate
> *your* model (not necessarily a VLA). This doc lists every CUDA
> kernel shipped by FlashRT and the fusion patterns they enable,
> so you can judge re-use against your model's compute graph
> before adopting the framework.
>
> **TL;DR**: FlashRT exports pybind entries across three modules:
> **`flash_rt_kernels`** (~98 entries; memory-bound ops, fp8
> quant/dequant, cuBLASLt wrappers, Thor FMHA — always built),
> **`flash_rt_fp4`** (~23 entries; NVFP4 weight prep and SM120
> block-scaled GEMM wrappers — built on SM100+/SM120),
> and **`flash_rt_fa2`** (2 entries; vendored Flash-Attention 2
> fwd for fp16 + bf16 — RTX/SM80-family only, skipped on Thor).
> Counts are approximate and can shift by a handful between
> releases; this doc lists them by group, not by individual entry.
> Hand-written kernels cover the memory-bound ops (norm / activation
> / fusion / quantize / pointer marshalling); compute-bound ops
> (GEMM, attention) delegate to cuBLASLt, CUTLASS, and the vendored
> FA2.

---

## Why this matters beyond VLA

The same kernel set that powers Pi0 / Pi0.5 / GROOT is a natural fit
for any small-batch transformer-flavored model:

- **Gemma / PaliGemma / Qwen backbones** — re-use the full encoder
  FFN fusion stack (RMSNorm + QKV + RoPE + GQA + gate-geglu + FP8
  GEMM; Qwen3's true-SiLU FFN uses the `silu_mul_split_*` path
  instead of the merged GEGLU kernels).
- **DiT / diffusion transformers** — re-use the MHA attention entry
  (`attention_mha_fp16`), residual+norm fusion, FP8 GEMM, and the
  diffusion-step helper (`gpu_euler_step`).
- **Audio / video diffusion** — internal teams have already
  validated a ~4× speedup on audio/video transformer generators by
  reusing this exact kernel set. The abstraction is "small-batch
  low-latency inference", not "VLA-specific".
- **Anything with CUDA Graph potential** — every kernel here is
  graph-capture-safe: no dynamic allocation, deterministic launch
  footprint, pointer-only interface.

If your model has any of {RMSNorm, SwiGLU/GeGLU, GQA, FP8 tensors,
CUDA Graph, diffusion Euler step} in its forward, you will likely
find fused kernels here that save 30–60% latency vs a naive PyTorch
implementation.

---

## Module layout

```python
from flash_rt import flash_rt_kernels as fvk       # 87 kernels, always built (pybind, PyTorch)
from flash_rt import flash_rt_fa2     as fa2       # 2 entries, RTX only (SM80/86/89/120)
from flash_rt import flash_rt_lawam   as lk        # 41 entries, opt-in (FLASHRT_ENABLE_LAWAM, SM120)
# JAX side (training + inference): consumed via ctypes + jax.ffi
#   <repo>/flash_rt/flash_rt_jax_ffi.so             # 2 XLA FFI handlers, optional
```

`flash_rt_fa2` is skipped on Thor SM110 (Thor uses `fvk.attention_qkv_fp16`
cuBLAS-decomposed attention — hand-tuned for Thor's unified LPDDR).
`flash_rt_lawam` is the opt-in LaWAM (LeRobot) module built by
`-DFLASHRT_ENABLE_LAWAM=ON` on SM120; its entries are grouped by pipeline
stage in [LaWAM on RTX SM120](lawam_rtx.md).
`flash_rt_jax_ffi.so` is built only when JAX + the XLA FFI header are
importable at configure time; it carries **zero new compute kernels**
— each handler delegates to an existing entry in `flash_rt_kernels`
(see § 11).

---

## 1. Norm (14 kernels)

RMSNorm and LayerNorm variants, parameterized on compute dtype, output
dtype (float vs FP8-quantized), weight presence, and Ada / style
modulation.

| Kernel | Compute in / out | Notes |
|---|---|---|
| `layer_norm` | fp32 | Reference |
| `layer_norm_fp16` | fp16 in/out | |
| `layer_norm_fp8` | fp16 → FP8 | Fused quantize-out; pairs with cuBLASLt FP8 GEMM |
| `layer_norm_no_affine_fp16` | fp16, no γ/β | Used by some Qwen3 blocks |
| `rms_norm` | fp32 | Reference |
| `rms_norm_fp16` | fp16 in/out | |
| `rms_norm_fp8` | fp16 → FP8 | |
| `rms_norm_fp8_fp16` | fp16 → FP8 + fp16 passthrough | Dual-output |
| `rms_norm_fp8_noweight_bf16` / `_fp16` | Normalize without external weight | Paligemma RMS has folded (1+w) into QKV; this variant handles it |
| `rms_norm_inplace` | In-place | |
| `ada_layer_norm_fp16` | fp16 + style tensor | Pi0.5 decoder AdaLN |
| `ada_rms_norm_style` / `_fp8` | AdaRMSNorm with style modulation | Used by DiT blocks |
| `adarms_fp16` | AdaRMSNorm, explicit style weight | |

## 2. Activation (4 kernels)

| Kernel | Op | dtype |
|---|---|---|
| `gelu_inplace` / `_fp16` | GELU | fp32 / fp16 |
| `silu_inplace_fp16` | SiLU | fp16 |
| `relu_inplace_fp16` | ReLU | fp16 |
| `fused_add_silu_bf16` / `_fp16` | `silu(x + bias)` fused | bf16 / fp16 |

## 3. Fusion — composite (17 kernels)

This is where most of FlashRT's latency wins come from. Each kernel
collapses 2–4 PyTorch ops into a single launch, removing memory
round-trips.

| Kernel | What it fuses | Typical site |
|---|---|---|
| `gate_geglu` / `_fp16` | `gelu_tanh(gate) * up` (GEGLU — **not** SwiGLU) | Paligemma / Gemma FFN |
| `gate_geglu_merged` / `_fp16` / `_fp8` / `_fp8_fp16` | Same, but reads from a merged `[gate \| up]` buffer; one load for both halves | When `gate_up_proj` is a single GEMM output |
| `silu_mul_split_fp8_fp16` | SwiGLU from a pre-split buffer, FP8 quantize out | Encoder FFN boundary into FP8 down_proj |
| `geglu_fp8_static_fp16` | GeGLU (`gelu(gate) * up`) + FP8 quantize | Alternative to SwiGLU |
| `gate_mul_residual` | `gate * up + residual` | |
| `gate_res_fp16` | Same, fp16 | |
| `gate_res_adarms_fp8_static_fp16` | `x + gate*up → AdaRMSNorm → FP8` in one launch | Pi0.5 decoder; saves 3 ops |
| `gate_residual_ada_norm_fp8` | Variant | |
| `fused_adarms_fp8_static_fp16` | `AdaRMSNorm → FP8` | |
| `residual_add` / `_fp16` | Plain residual | |
| `residual_add_rms_norm` | `x + residual → RMSNorm` | |
| `residual_add_rms_norm_fp8` / `_fp8_fp16` / `_fp8_noweight_bf16` / `_fp8_noweight_fp16` | Same but FP8-quantized out, with/without explicit weight | The single biggest latency-saving fusion in encoder blocks |
| `plain_res_rms_fp8_fp16` | Non-Ada variant | |
| `plain_rms_fp8_fp16` | RMSNorm only → FP8 | |
| `bias_residual` / `_fp16` | `x + residual + bias` | |

## 4. Quantize (8 kernels)

| Kernel | In → Out | Notes |
|---|---|---|
| `quantize_fp8` | fp32 → FP8 E4M3 | Per-tensor scale (static) |
| `quantize_fp8_device` / `_fp16` | Scale pointer on device | Enables fused pipelines |
| `quantize_fp8_static` / `_fp16` | Scale as host scalar | |
| `cast_fp16_fp8` | fp16 → FP8, no scale | Matches PyTorch `to(torch.float8_e4m3fn)` |
| `quantize_bf16_to_nvfp4` | bf16 → NVFP4 | SM120 only, requires `has_nvfp4() == True` |
| `quantize_bf16_to_nvfp4_swizzled` | Swizzled NVFP4 layout | For CUTLASS block-scaled GEMM input |

## 5. GEMM (3 wrappers + 1 class)

| Symbol | Under the hood | Use when |
|---|---|---|
| `GemmRunner` (class) | cuBLASLt handle + workspace + heuristic cache | You want a persistent handle with heuristic autotune |
| `gmm_fp16` | cuBLAS HGEMM | Small / non-FP8 matmuls (noise/state projection etc.) |
| `fp8_gemm_descale_fp16` / `_bf16out` / `_f32out` | cuBLASLt FP8 GEMM with per-tensor `alpha` descale | Main workhorse for all FP8 projections |

Add-on NVFP4 / block-scaled GEMM lives in the separate
`flash_rt_fp4.so` module (SM120 only).

## 6. Attention (10 entries, fvk + fa2 combined)

### Thor / decomposed path (`flash_rt_kernels`)

| Kernel | Shape it serves | Notes |
|---|---|---|
| `attention_qkv_fp16` | GQA 8Q/1KV, HD=256 | Paligemma encoder/decoder on Thor |
| `attention_qkv_fp16_padded` | Same, S_kv rounded | For odd-sequence prompts |
| `attention_qkv_fp16_state_masked` | Pi0 decoder row-0 sees only `[:state_nk]` | Single-call state-masked cross-attn |
| `attention_mha_fp16` | MHA (H_q == H_kv), arbitrary HD | Used by DiT per-head, or SigLIP loop-per-view |
| `fmha_strided_full` | FA-style strided QKV buffer | SigLIP on Thor |
| `fmha_forward` / `fmha_strided_forward` | Low-level loaders | |
| `load_fmha_library` / `_strided_library` | Dynamic .so load for Thor's FMHA lib | |
| `softmax_fp16` | Standalone softmax | Useful as a building block |

### RTX / Flash-Attention 2 path (`flash_rt_fa2`)

| Kernel | Notes |
|---|---|
| `fa2.fwd_fp16` | FA2 forward, fp16, GQA + cross-attn + splitkv |
| `fa2.fwd_bf16` | FA2 forward, bf16, same feature set |

The RTX backend (`RtxFlashAttnBackend`) auto-dispatches between
`fa2.fwd_fp16` and `fa2.fwd_bf16` based on buffer dtype. The Thor
backend (`ThorFlashAttnBackend`) uses the decomposed path above.

## 7. RoPE / QKV split (6 kernels)

These fuse the projection output → head split → optional RoPE →
optional KV-cache write into a single kernel, saving one memory
traversal per layer.

| Kernel | Action |
|---|---|
| `qkv_split` / `_fp16` | Split a merged `[Q \| K \| V]` buffer into three output pointers |
| `qkv_split_rope` | Same + apply RoPE to Q/K |
| `qkv_split_rope_kvcache_fp16` | Same + write K/V into a layered KV cache slot in one pass |
| `rope_apply` | Standalone RoPE (for cases without qkv_split) |
| `rope_rotate_half_fp16` | Rotate half the last-dim axis; also reusable for DiT cross-attn |

## 8. Vision patch embedding (2 kernels)

| Kernel | Action |
|---|---|
| `patch_im2col` | Image → `(num_patches, patch_dim)` |
| `patch_embed_bias_pos` | Patch → `linear + bias + pos_embed` fused |

## 9. Memory / utility (7 kernels)

| Kernel | Action |
|---|---|
| `add_bias_fp16` | `x += b` broadcast |
| `gpu_cast_fp32_to_fp16` | Element-wise cast |
| `gpu_copy` | Aligned device-to-device memcpy (graph-safe) |
| `gpu_strided_copy_fp16` | Strided copy (for gather/scatter patterns) |
| `gpu_fill_neginf_fp16` | Attention mask init |
| `gpu_repeat_interleave_heads` | GQA K/V broadcast when an attention backend needs full H_q × HD tensors |
| `gpu_euler_step` | `x_{t+1} = x_t + dt * v(x_t, t)` for flow-matching / diffusion decoders |

## 10. Context & capability flags (5)

| Symbol | What it does |
|---|---|
| `FvkContext` (class) | Holds cuBLAS handle + workspace; required by GEMM & attention kernels |
| `GemmRunner` (class) | High-level GEMM dispatch with autotune cache |
| `get_sm_version()` | Returns `(major, minor)` of the current device |
| `has_cutlass_fmha()` | Thor / SM100+ FMHA template availability |
| `has_cutlass_sm100()` | SM100-family CUTLASS FP8 GEMMs built in |
| `has_nvfp4()` | SM120 NVFP4 quant + block-scaled GEMM available (separate `flash_rt_fp4.so`) |

## 11. JAX FFI bindings (2 entries, optional `flash_rt_jax_ffi.so`)

XLA Foreign Function Interface handlers that expose the existing
FP8 GEMM + activation-quantize entries to JAX, used by the
**training** path under [`training/jax/`](../training/jax/).
Both handlers carry **zero new compute logic** — each delegates
to a kernel already documented in §4 / §5 — and accept the
caller's CUDA stream via XLA's `PlatformStream<cudaStream_t>` so
the FP8 path stays inside an XLA GraphTrees capture (mirrors the
PyTorch fix for `cudaErrorInvalidResourceHandle` under
`torch.compile(reduce-overhead)`). Source under
[`csrc/training/jax_ffi/`](../csrc/training/jax_ffi/); built by
CMake gated on `python3 -c "import jax.ffi; print(jax.ffi.include_dir())"`.

| FFI target name | Source file | Delegates to | Use site |
|---|---|---|---|
| `flashvla::quantize_fp8_static` | [`activation_quantize_ffi.cu`](../csrc/training/jax_ffi/activation_quantize_ffi.cu) | `quantize_fp8_static` (§4) — bf16 → FP8 E4M3 byte tensor with pre-computed device scale | JAX-side activation quantize before each FP8 GEMM in [`training/jax/fp8/fp8_jax.py`](../training/jax/fp8/fp8_jax.py) |
| `flashvla::fp8_gemm_bf16_out` | [`fp8_gemm_ffi.cu`](../csrc/training/jax_ffi/fp8_gemm_ffi.cu) | `GemmRunner::fp8_nn_dev` (§5) — `D_bf16 = scale_a · scale_b · A_fp8 @ B_fp8` (no transpose, K-N layout) | JAX-side FP8 LoRA GEMM (training) and openpi LoRA Einsum / FeedForward patch in [`training/jax/fp8/lora_patch.py`](../training/jax/fp8/lora_patch.py) |

**Why no new compute kernels:** the FP8 cuBLASLt path
(`cublasLtMatmul` with `CUDA_R_8F_E4M3` operands +
device-scale-pointer descale) was already there for PyTorch
inference + training; the JAX path's only requirement was a
non-pybind binding XLA can call. The performance characteristics
are identical to the PyTorch FP8 path (the underlying kernel is
the same one); see
[`training/jax/README.md` § Per-shape FP8 forward microbench](../training/jax/README.md)
for measured numbers on RTX 5090 SM120.

## 12. SM120 small-row NVFP4 and fused prefill families (`GPU_ARCH=120/121`)

Built into `flash_rt_kernels` on SM120 builds only; the bindings are compiled
under the same gate, so other architectures do not expose them and the
frontends keep their FP8 paths there.

| Group | Symbols | What it is |
|---|---|---|
| Skinny W4A4 GEMM | `nvfp4_skinny_gemm`, `nvfp4_skinny_gemm_bf16_act`, `nvfp4_skinny_pack_weight`, `nvfp4_skinny_quantize_weight`, `nvfp4_skinny_config_*` | `mma.sync` block-scaled e2m1 GEMM for <= 48 rows per CTA (action decoders, DiT heads); weights prefetched into registers before the programmatic-dependent-launch wait; FP32 K-split partials |
| Skinny consumers | `nvfp4_skinny_layer_norm`, `nvfp4_skinny_sum_bias_residual_norm`, `nvfp4_skinny_sum_bias_gelu`, `nvfp4_skinny_partials_attention` | Sum the partials and run the next step (bias, residual, LayerNorm / AdaLN, GELU, attention) while emitting the next NVFP4 operand |
| Prefill NVFP4 | `nvfp4_norm_quant`, `nvfp4_quant`, `nvfp4_qk_norm_rope`, `nvfp4_scatter_add_rows`, `nvfp4_sf_bytes` | Norm / quantize producers writing e2m1 + swizzled UE4M3 scales for the CUTLASS block-scaled GEMMs |
| CUTLASS NVFP4 epilogues | `nvfp4_gemm_bias_res_bf16out`, `nvfp4_gemm_bias_gelu_fp4out`, `nvfp4_gemm_geglu_fold_fp4out` | W4A4 GEMMs with bias + residual (BF16 out) or GELU / GeGLU straight to the next NVFP4 operand |
| FP8 prefill (FP16 stream) | `fp8_residual_norm_quant`, `fp8_qkv_split`, `fp8_bias_gelu_quant` | Residual + norm -> FP8, Q/K/V split with bias / q-k RMSNorm / RoPE, bias + GELU -> FP8 around per-tensor FP8 GEMMs |
| Prefill attention | `fused_qkv_attention` | Non-causal FP16 / BF16 attention reading Q/K/V straight from projection rows (bias / RoPE on load), head_dim 64 / 72 |

Pi0.5's decoder-specific consumers (`pi05_dec_fp4_*`) build only with
`-DFLASHRT_ENABLE_PI05_NVFP4=ON`.
The [Pi0.5 NVFP4 megakernel](pi05_mega_decoder.md) (`pi05_mega_*`) also
requires `GPU_ARCH=120` and `-DFLASHRT_ENABLE_PI05_SKINNY=ON`. Select it
explicitly on the Torch RTX frontend.

### GR00T N1.7 fused pipeline kernels (`-DFLASHRT_ENABLE_GROOT_N17_FUSED=ON`, `GPU_ARCH=120` or `121`)

50 model-shaped kernels in `flash_rt_kernels` (default OFF), in
`csrc/kernels/groot_n17/sm120`, on templates in `csrc/kernels/fused_sm120`
(products with what precedes and follows them, by precision and shape). They are
registered by name instead of bound one by one: `groot_n17_fused_kernels()` lists them with their parameters,
`groot_n17_fused_kernel_handle(name)` gives the kernel, and
`flash_rt/runtime/kernel_launch.py` launches it. The same option builds
`GraphHostCall`, which copies a call's inputs to page-locked memory, launches a
graph, waits for its word and returns its output, all without the interpreter
(`csrc/runtime/graph_host_call.h`). See
[GROOT N1.7 NVFP4](groot_n17_rtx_nvfp4.md).

| Group | Kernels | What it is |
|---|---|---|
| Input / output | `copy`, `pixels`, `actions_to_host` | Page-locked host memory to the device and back, crop and resize |
| Input / output on the device | `pixel_values`, `check_token_ids`, `state_to_bf16`, `actions_to_fp32` | FP32 pixel values to INT8 patches, token ids checked, FP32 state to BF16 and actions back |
| Patch embedding, helpers | `vit_patch_embed`, `clear_tile_words`, `fetch_weights` | INT8 patches to the first residual and operand; the words that say which tiles are written to zero; weights into the L2 cache ahead of their launch |
| Products behind a norm | `vit_qkv_first`, `vit_qkv`, `vit_ffn_up`, `llm_qkv`, `llm_ffn_up`, `vlsa_qkv`, `vlsa_ffn_up` | INT8 GEMM with the norm applied to its result, + rotary embedding, or activation and INT8 output |
| Products into the residual | `vit_attention_output`, `vit_ffn_down`, `llm_attention_output`, `llm_ffn_down`, `llm_ffn_down_deepstack`, `vlsa_ffn_down`, `vlsa_ffn_down_last` | INT8 GEMM + bias + residual, the next INT8 operand and the row statistics of its norm |
| Attention | `vit_attention`, `llm_attention`, `vlsa_attention` | Per view on INT8 queries, keys and values, causal with grouped keys and full attention on BF16 ones; INT8 output |
| Norms at stage borders | `llm_first_norm`, `vlsa_first_norm` | First operand and row statistics of a stage |
| Mergers | `tap_norm`, `tap_fc1`, `tap_fc2`, `merger_norm`, `merger_fc1`, `merger_fc2` | 2 x 2 patches to a language model row; DeepStack taps (a quarter of a product per launch) and the final merger |
| Cross-attention keys and values | `cross_text_rows`, `cross_image_rows`, `cross_text_kv` | NVFP4 operands from the features' text and image rows, the text rows' product |
| DiT | `dit_cross_attention_kv64`, `dit_cross_attention_kv128`, `dit_self_qkv`, `dit_self_attention`, `dit_attention_output`, `dit_ffn_up`, `dit_ffn_down`, `dit_ffn_down_last` | NVFP4 products with AdaLN / LayerNorm, attention, GELU, residual and the next operand |
| Action encoder / decoder | `action_encode_in`, `action_encode_out`, `action_decode_in`, `action_decode_out` | BF16 products with norm, activation, Euler step and residual setup |

### Pi0.5 fused NVFP4 pipeline kernels (`-DFLASHRT_ENABLE_PI05_FUSED_NVFP4=ON`, `GPU_ARCH=120`)

41 model-shaped kernels in `flash_rt_kernels` (default OFF), in
`csrc/kernels/pi05/sm120`, and 16 of the action expert for other numbers of
actions than ten (`expert_rows_*`), on the same templates and registered in the same way:
`pi05_fused_nvfp4_kernels()` and `pi05_fused_nvfp4_kernel_handle(name)`. The
option builds `GraphHostCall` too. See
[Pi0.5 on fused NVFP4 kernels](pi05_rtx_fused_nvfp4.md).

| Group | Kernels | What it is |
|---|---|---|
| Input / output | `copy`, `actions_to_host` | Page-locked host memory to the device and back |
| Embeddings | `vision_pictures`, `vision_patches`, `prefix_words` | Pictures to exact patch operands; patch embedding with 16-bit weights in two INT8 halves + position; BF16 token table rows, both with the first residual, operand and sums of squares |
| Vision tower | `vision_qkv`, `vision_attention`, `vision_attention_output`, `vision_ffn_up`, `vision_ffn_down`, `vision_end` | NVFP4 products behind LayerNorms, 72-wide heads, GELU, residuals; the last norm with the projection to the language model's width |
| Language model | `prefix_qkv_6x4`, `prefix_qkv_4x2`, `prefix_attention`, `prefix_attention_output_{4,5}x4`, `prefix_ffn_up_{14,16,17}`, `prefix_ffn_up_units`, `prefix_ffn_down_{11,12}x{3,4}` | NVFP4 products behind RMSNorms with rotary embedding, GeGLU and residuals; the numbers are tiles of 16 rows and blocks of 32 columns, chosen by the prompt's length |
| Keys and values | `prefix_keys_values` | A layer's INT8 keys and values for the action expert |
| Action expert | `expert_start`, `expert_encode`, `expert_qkv`, `expert_attention_weights`, `expert_attention_values_{17..23}`, `expert_attention_output`, `expert_ffn_up`, `expert_ffn_down`, `expert_ffn_down_last`, `expert_decode` | NVFP4 products behind AdaRMS norms, attention on INT8, FP32 residuals; the action encoder in FP32, the decoder in BF16 with the Euler step |

### GR00T N1.7 and Pi0.5 fused pipeline kernels (`-DFLASHRT_ENABLE_FUSED_SM89=ON`, `GPU_ARCH=89`)

60 model-shaped kernels in `flash_rt_kernels` (default OFF), in
`csrc/kernels/groot_n17/sm89` and `csrc/kernels/pi05/sm89`. As the SM120 ones they
are registered by name: `fused_sm89_kernels()` lists them with their parameters,
`fused_sm89_kernel_handle(name)` gives the kernel. See
[GR00T N1.7 and Pi0.5 on RTX 4090](fused_sm89.md).

| Group | Kernels | What it is |
|---|---|---|
| Input / output | `copy`, `pixels`, `actions_to_host` | Page-locked host memory to the device and back, crop and resize (GR00T) |
| Input / output on the device (GR00T) | `pixel_values`, `check_token_ids`, `embed_tokens`, `actions_out` | FP32 pixel values to INT8 patches, token ids checked and looked up, the actions' copy |
| GR00T vision tower, a launch per picture behind the patch embedding | `vit_patch_embed`, `vit_qkv`, `vit_attention`, `vit_attention_output`, `vit_ffn_up`, `vit_ffn_down` | INT8 GEMM with the norm applied to its result, + rotary embedding, or activation, or residual and the next INT8 operand |
| GR00T mergers | `tap_norm`, `merger_norm`, `merger_fc1`, `merger_fc2` | 2 x 2 patches to a language model row; DeepStack taps and the final merger |
| GR00T language model, VL self-attention | `llm_first_norm`, `llm_qkv`, `llm_attention`, `llm_attention_output`, `llm_ffn_up`, `llm_ffn_down`, `llm_ffn_down_deepstack`, `vlsa_first_norm`, `vlsa_qkv`, `vlsa_attention`, `vlsa_ffn_up`, `vlsa_ffn_down`, `vlsa_ffn_down_last` | The same for the language layers: causal attention with grouped keys, gated FFN |
| GR00T cross-attention keys and values | `cross_rows`, `cross_text_kv`, `cross_image_kv` | INT8 operands from the features' text and image rows, and their products |
| GR00T action head | `action_step` | The DiT's 32 layers of a denoising step in one launch, INT4 weights |
| GR00T state and action encoder, decoder | `state_encode_in`, `state_encode_out`, `action_encode_in`, `action_encode_out`, `action_decode_in`, `action_decode_out` | BF16 products with norm, activation, Euler step and residual setup |
| Pi0.5 vision tower | `vision_patches`, `vision_patch_embed`, `vision_qkv`, `vision_attention`, `vision_attention_output`, `vision_ffn_up`, `vision_ffn_down`, `vision_project` | uint8 pictures to INT8 patches; INT8 GEMMs as above; projection to the language model's width |
| Pi0.5 language model | `prefix_in`, `language_attention_9`; `language_qkv_*`, `language_attention_output_*`, `language_ffn_up_*`, `language_ffn_down_*` with `_11` and `_9` | INT8 GEMMs as above, on three tiles of 176 rows (`_11`, prompts of up to 16 tokens) or four of 144 (`_9`); the attention serves both |
| Pi0.5 action expert | `action_prepare`, `action_steps` | All layers of all denoising steps in one launch, INT4 weights |

## 13. Flint (`flash_rt_flint`, `-DFLASHRT_ENABLE_FLINT=ON`, `GPU_ARCH=120`)

A separate module for the Flint official NVFP4 GGUF (W4A16: NVFP4 weights,
BF16 activations); nothing builds into `flash_rt_kernels`. Shapes are Flint's
(hidden 2048, 32/4 heads of 128, 256 experts top-6); the runtime only calls them with
those, and the GEMM / GEMV launchers reject unsupported N / K.

| Group | Symbols | What it is |
|---|---|---|
| Load | `repack_nvfp4` | GGUF type-40 blocks -> row-major e2m1 codes + UE4M3 scales, bit-exact, with interleaved / grouped row placement |
| Decode step (PDL, graph-captured) | `embed_pdl_bf16`, `gemv_fused_w4a16`, `decode_attention_fused_bf16`, `router_norm_bf16`, `moe_gate_up_pdl_bf16`, `moe_down_combine_pdl_bf16`, `lm_head_greedy_w4a16` (`add_rmsnorm_pdl_bf16`, `argmax_next_f32` for the unfused tail) | Six kernels per MoE layer: residual-RMSNorm + QKV GEMV, Q/K norm + RoPE + KV write + split attention with sinks (cluster merge), o_proj GEMV, norm + router + top-6, routed + shared SwiGLU, down + weighted combine; then final norm + LM head + greedy pick in one kernel; static weights loaded before the dependency wait |
| Decode reference | `embed_at_pos_bf16`, `add_rmsnorm_bf16`, `gemv_w4a16`, `qk_norm_rope_kv_bf16`, `decode_attention_bf16`, `router_topk_bf16`, `moe_gate_up_bf16`, `moe_down_combine_bf16` | Unfused step (`FLINT_DECODE=basic`), the tests' reference for the fused one |
| Prefill (graph-captured per chunk shape) | `embed_rows_bf16`, `gemm_w4a16_qkrope`, `prefill_attention_bf16`, `gemm_w4a16`, `gemm_w4a16_grouped`, `router_topk_rows_bf16`, `moe_scan_place`, `moe_combine_norm_rows_bf16`, `advance_pos` (`qk_norm_rope_kv_rows_bf16`, `moe_combine_rows_bf16` unfused) | W4A16 tensor-core GEMM (exact dequant into `mma.sync` fragments, 16-128-row tiles, cluster split-K) for dense and expert-grouped matrices; the QKV GEMM epilogue does the Q/K norm, RoPE and KV-cache write per 128-column head tile; tensor-core router with top-6, expert placement (padding rows past the prompt take no expert slot), MoE combine fused with the next layer's residual + RMSNorm, split-KV causal / sliding attention with sinks |
| Tuning hooks | `gemm_w4a16_cfg`, `set_gemm_override`, `set_gemv_launch_config`, `set_moe_launch_config`, `get_moe_launch_config`, `set_lm_head_rows` | Explicit launch shapes for searches; defaults need none |

---

## 13. X-VLA RTX SM120 helpers (`GPU_ARCH=120/121`)

Model-specific kernels for `lerobot/xvla-libero`; compiled into
`flash_rt_kernels` only when `FLASHRT_BUILD_XVLA=ON` and GPU_ARCH is 120/121,
and their pybind entries are under the same option plus
`ENABLE_CUTLASS_SM120_NVFP4_W4A16`. Other architectures do not inherit these
sources or bindings.

| Group | Symbols | What it is |
|---|---|---|
| Opt-in shared entries | `add_bias_bf16_pdl`, `residual_add_pdl`, `layer_norm_pdl`, `quantize_bf16_to_nvfp4_swizzled_v3`, `fp8_per_token_block128_quant_bf16_v2` | Distinctly named PDL/vectorized siblings used only by the X-VLA pipeline; the existing shared symbols are unchanged |
| Small-M NVFP4 GEMM | `xvla_fp4_gemm_bias_bf16out`, `xvla_fp4_gemm_bias_gelu_fp4out` | TMA producer + `mma.sync` block-scaled e2m1 consumers, 32-112-row M tiles for M=262/100/30; bias/BF16 out or bias+GELU+NVFP4+SF out |
| Flow / decoder helpers | `xvla_flow_step_bf16`, `xvla_action_decoder_gemv`, `xvla_add2_bf16`, `xvla_proprio_bf16`, `xvla_finalize_bf16` | Euler step, decoder GEMV, prefix/proprio add, action postprocess |
| Fold / norm helpers | `xvla_add_ln_quant_bf16`, `xvla_add_ln_quant_norm_bf16`, `xvla_ln_quant_bf16`, `xvla_ln_quant_bf16_nt256`, `xvla_ln_bf16` | Residual + LayerNorm + NVFP4 pack (denoise and encoder variants) |
| Copy / cast | `xvla_copy_bf16`, `xvla_copy_f16`, `xvla_cast_f16_to_bf16` | Graph-safe staging helpers |
| DaViT tower | `xvla_vision_resize`, `xvla_vision_im2col`, `xvla_vision_add_bias`, `xvla_vision_dwconv3x3_res`, `xvla_vision_window_attn`, `xvla_vision_window_qkv_pad[_fill]`, `xvla_vision_window_out_unpad_to_nvfp4`, `xvla_vision_channel_attn`, `xvla_vision_gelu_erf_to_nvfp4`, `xvla_vision_projector_pack` | Florence-2 DaViT-L tower at the four static stage shapes |
| FA2 tile set | `fa2.fwd_bf16_tile64m32w2[_qnvfp4]` (`<64,32,64,2>`) and the internal `<64,64,64,4>` / `<64,32,64,4>` entries | Additive head_dim-64 instantiations of the vendored FA2 templates; see `csrc/attention/flash_attn_2_src/VENDOR.md` |

## 14. GR00T N1.5 (`flash_rt_groot_n15`, `-DFLASHRT_ENABLE_GROOT_N15=ON`, `GPU_ARCH=89`)

A separate module for GR00T N1.5 on RTX 4090; nothing builds into
`flash_rt_kernels`. The forward also uses the shared `patch_im2col_nchw_bf16`,
`embedding_lookup_bf16`, `bf16_matmul_cublaslt_ref_bf16`, the `*_hf_bf16`
Qwen3 kernels, `GemmRunner.fp8_nt_dev` and `flash_rt_fa2`. See
`docs/groot_n15_rtx_sm89.md`.

| Group | Symbols | What it is |
|---|---|---|
| Torch-algorithm GEMMs | `groot_n15_linear_bias_bf16`, `groot_n15_bmm_bf16` | `x @ W^T + b` on the cuBLASLt bias-epilogue algorithm torch's addmm runs; `x @ W` on the strided-batched cuBLAS call torch.bmm makes for one batch -- both bitwise equal to PyTorch 2.5 (the release the reference pins) |
| Norms | `groot_n15_layer_norm_bf16`, `groot_n15_layer_norm_to_f32`, `groot_n15_residual_layer_norm_f32`, `groot_n15_residual_add_f32_to_bf16`, `groot_n15_ada_layer_norm_bf16` | Residual add + LayerNorm on bf16 or fp32 residual streams, AdaLayerNorm with bf16 `(1 + scale)` / `shift` tables, rounded where the bf16-autocast reference rounds; dim <= 2048 |
| Elementwise | `groot_n15_add_rows_bf16`, `groot_n15_bias_act_bf16`, `groot_n15_concat_bias_bf16`, `groot_n15_gelu_tanh_bf16`, `groot_n15_actions_init`, `groot_n15_euler_step` | Bias / position add, bias + ReLU / swish, action-encoder concat, GELU (tanh), flow-matching state |
| FP8 tier | `groot_n15_quant_rows_fp8`, `groot_n15_rescale_rows_bf16` | Per-token E4M3 activation quantization; token x channel dequantization + bias after a unit-scale FP8 GEMM |

## 15. Inkling 2 Mini (`flash_rt_inkling2`, `-DFLASHRT_ENABLE_INKLING2=ON`, `GPU_ARCH=120`)

A separate module for `thinkingmachines/Inkling-2-Mini` at the checkpoint's
precision (BF16 attention, NVFP4 / MXFP8 experts with NVFP4 / MXFP8 inputs);
nothing builds into `flash_rt_kernels`. Shapes are the checkpoint's (hidden
2304, 24/8 heads of 128, 128 experts top-8, 48 layer visits); every entry takes
a dict of device pointers and a stream, and the launchers reject row counts
outside `1..MAX_ROWS` (per-row programs), `1..MAX_MMA_ROWS` (tensor-core GEMVs)
or `1..MAX_CHUNK` (prompt chunks). See `docs/inkling2_rtx_usage.md`.

| Group | Symbols | What it is |
|---|---|---|
| Products | `gemv_multi`, `norm_rows`, `gemm` | Several BF16 GEMVs per launch over 1-8 rows (RMSNorm / gate prologues, BF16 or FP32 out, per-row arithmetic independent of the row count); RMSNorm of up to 512 rows; `C = A B^T` for prompt chunks on a cuBLAS handle of the module (BF16 inputs, FP32 accumulation, reduced-precision reductions disallowed, caller's workspace), independent of PyTorch's matmul settings |
| Tensor-core GEMVs | `gemv_mma`, `gemv_fp8`, `gemv_fp4w` | Several GEMVs per launch over 1-16 rows on `mma.sync` m16n8k16 (FP32 accumulation), a row's result independent of the others: BF16 weights; E4M3 copies with an FP32 scale per row (FP16 MMA; one row may take the RMSNorm prologue); weight-only NVFP4 copies (E2M1, E4M3 scale per 16, FP32 per row) |
| Layer visit | `visit_boundary`, `post_attention`, `gate_mix`, `msg_gate` | Depth attention over the block residuals with the previous visit's expert combine (verification rows: also the attention inputs' RMSNorm), message gates between passes of the looped layers (per-row kernel, MMA tiles above 8 rows; up to 8 rows the controllers' down projections, mixing and input norms in one cluster kernel with the three kernels' arithmetic), post-attention convolution and residual |
| Attention | `kv_rows`, `attn_decode`, `attn_flash` | K / V convolutions, L2 clips, V norm and staged KV rows; split-key decode / verification attention with relative bias, sinks and the output gate (up to 8 rows computing the new rows' K / V itself); tensor-core prompt attention (BF16 Q K, bias from MMA tables, P V in two FP16 parts) |
| Experts, per row | `expert_w13`, `expert_w2`, `expert_route`, `expert_router_route`, `expert_flat_fused`, `expert_w13_flat`, `expert_act_quant`, `expert_w2_flat` | Routing (sigmoid + bias top-8), NVFP4 (`fouroversix_mae`) / MXFP8 input quantization, exact FP4 / FP8 block products: fused for one row; flat passes over the distinct experts of up to 8 rows, with the router GEMV in the routing pass and w13 + w2 in one kernel (per-group counts of finished w13 items instead of a kernel boundary; every w13 item claimed from a counter by a running block, so the waits do not need the blocks resident at once) |
| Experts, prompt chunks | `expert_sort`, `expert_mma_w13`, `expert_mma_w2` | Slots sorted by expert, grouped `mma.sync` `kind::mxf4nvf4` m16n8k64 (NVFP4) / `kind::mxf8f6f4` m16n8k32 (MXFP8) tiles on the checkpoint's codes and scale rows |
| Head and speculation | `lm_head`, `accept`, `commit` | Final norm + LM head + greedy argmax over up to 8 rows (optional E4M3 weight copy), acceptance of drafts against the targets, commit of the accepted rows' KV / convolution states |
| DSpark drafter | `mtp_context_mix`, `mtp_context_write`, `mtp_block_embed`, `mtp_norm`, `mtp_qk`, `mtp_attention`, `mtp_silu`, `mtp_rnn_in`, `mtp_gates`, `mtp_pick` | Context rows from the target features, the 8-position block over three layers, the Markov RNN head and the folded vocabulary pick |
| DFlash 2 drafter | `df_embed`, `df_conv`, `df_conv_add_norm`, `df_qk`, `df_attention`, `df_silu`, `df_ctx_write`, `df_topk`, `df_select` | `incoai/Inkling-2-Mini-DFlash2`: the block of the anchor and 7 mask rows, two-tap grouped convolutions with the residual and norm, q / k head norm + RoPE, attention over a 2047-key window and the block (each KV head's keys read once, a cluster of 4 blocks per head), SwiGLU, context K / V writes, the mask rows' 16 largest logits and largest probability, the candidate selector's greedy path; the products on `gemv_fp8` / `gemv_fp4w` |

## Re-use decision tree

When evaluating FlashRT for a new model, walk this checklist:

1. **Does your model use RMSNorm + SwiGLU/GeGLU + GQA?**
   → `residual_add_rms_norm_fp8_noweight_fp16` + `qkv_split_rope_kvcache_fp16`
   + `gate_geglu_merged_fp8_fp16` cover the Gemma FFN pattern (for true-SiLU Qwen3, use `silu_mul_split_fp8_fp16`)
   end-to-end.
2. **Is your attention standard MHA / GQA / cross-attn?**
   → `fa2.fwd_fp16` / `fa2.fwd_bf16` on RTX, `fvk.attention_qkv_fp16`
   on Thor. Batch=1, arbitrary seqlen, HD ≤ 256.
3. **Do you need FP8 anywhere?**
   → `fp8_gemm_descale_*` (cuBLASLt) for the matmul + the full
   calibrate-once-use-forever machinery in `flash_rt.core.quant`.
4. **Is your decoder a flow-matching / diffusion loop?**
   → `gpu_euler_step` + CUDA Graph capture of a single denoise step
   replayed N times. Pi0 / Pi0.5 / GROOT DiT all work this way; your
   generative model likely does too.
5. **Is attention-masking the blocker?** (state token, causal, window)
   → `attention_qkv_fp16_state_masked` for row-0 masks; FA2 also
   supports causal + `attn_mask` via the pybind args.
6. **Are you on JAX (training or inference)?**
   → Same FP8 GEMM + activation-quantize, exposed as XLA FFI
   handlers in `flash_rt_jax_ffi.so` (§ 11). The training path
   (FP8 + LoRA + RECAP) is documented in
   [`training/jax/README.md`](../training/jax/README.md); the
   inference path uses
   [`flash_rt.frontends.jax.pi05_rtx`](../flash_rt/frontends/jax/pi05_rtx.py),
   which inherits the CFG pipeline machinery from the PyTorch
   frontend so RL inference works on JAX-loaded checkpoints
   without extra wiring.

If the answer to ≥2 of these is yes, FlashRT saves you the 3-6
months of hand-written CUDA + cuBLASLt wrangling it took to build
this. See [`adding_new_model.md`](adding_new_model.md) for the
step-by-step model integration guide and
[`plugin_model_template.md`](plugin_model_template.md) for an
out-of-tree plugin example.

---

## Not yet supported

Shape features that currently have no fused kernels in FlashRT:

- **MLA (DeepSeek-style)**. No GQA alternative that splits
  latent K/V differently. Would need a dedicated `attention_mla_*`
  family.
- **Sliding-window attention** (SWA). The vendored FA2 has the
  feature flag disabled; enabling it is ~50 LoC but the path has
  not been exercised end-to-end.
- **Tree-attention / speculative decoding**. Out of scope —
  FlashRT targets batch=1, not batch-N speculation.
- **RWKV / Mamba / state-space models**. Different primitive set
  entirely; no overlap with the kernel library here.
- **8-bit weight + 8-bit activation in pure INT8** (BitsAndBytes
  style). The FP8 path is E4M3 with per-tensor scale; INT8
  symmetric would need new GEMM bindings.

File a request (or a PR adding the instantiation) if your model
needs one of the above.

## Pi0.5 SM87 gated INT8 tile (opt-in)

`FLASHRT_ENABLE_PI05_GATED_TILE_SM87=ON` selects a 64x128x64 CTA tile only
for the gated INT8 GEMM shape `(M,N,K)=(15,4096,1024)` on SM87. The existing
`cutlass_int8_silu_gated_bf16out` binding, output type, gate and scale semantics
are unchanged. Other shapes keep the 128-row tile. The build option defaults
off and rejects unsupported architectures. See
[Pi0.5 SM87 gated tile](pi05_sm87_gated_tile.md) for validation and limits.

## Pi0.5 SM87 strict visual consumers (opt-in)

Build with `FLASHRT_ENABLE_PI05_STRICT_VISUAL_SM87=ON`; select the path with
`FLASHRT_PI05_STRICT_VISUAL=1`. Both are off by default. See
[Pi0.5 strict visual consumers](pi05_sm87_strict_visual.md) for constraints,
rounding semantics and reproduction commands.

| Binding | Ownership and contract |
|---|---|
| `pi05_strict_visual_available` | Always-importable capability probe; false when not built |
| `qkv_split_bias_bf16` | Existing shared BF16 bias/split kernel, additionally owned by the main target under the Pi0.5 gate; separate Qwen3-VL target unchanged |
| `pi05_projector_bias_rms_norm_int8` | Pi0.5-owned mutable visual-prefix bias, strict BF16 residual, RMSNorm and dynamic per-token INT8; language rows unchanged |

The optional bindings raise explicit not-built errors when unavailable. The
existing patch/residual/LayerNorm and FFN strict kernels retain their ABI.
