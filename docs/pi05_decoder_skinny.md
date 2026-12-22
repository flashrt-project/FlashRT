# Pi0.5 decoder on the skinny FP8 GEMM family (RTX 5090, sm_120a)

This experimental path requires `-DFLASHRT_ENABLE_PI05_SKINNY=ON` at
build time and `kernel_mode="skinny"` at runtime. Both the frontend
and pipeline default to `cublaslt`; a default build excludes these kernels.

The action expert of Pi0.5 runs ten denoising steps over a ten-row action
chunk, and every step streams the whole Gemma-300M decoder (about 311 MB of
FP8 weights) from HBM. This small-row workload has limited weight reuse
and benefits from model-specific GEMMs and fused consumers.

This page documents the replacement: a small family of kernels that stream
each weight row exactly once, split K across CTAs, hand FP32 partial sums to
one fused consumer per GEMM, and chain through programmatic dependent launch
so every GEMM prefetches its weights while the previous kernel drains.

## What it is

Source: `csrc/kernels/pi05/pi05_decoder_skinny_fp8_sm120.cu` (bindings `pi05_dec_skinny_*`),
selected by the `Pi05Pipeline` / `Pi05TorchFrontendRtx` keyword
`kernel_mode` (`"cublaslt"` default, `"skinny"`, `"auto"`) or the
environment variable `FLASHRT_PI05_KERNEL_MODE`. For `"mega"` and the
NVFP4 Full profile, see [Pi0.5 Megakernel](pi05_mega_decoder.md).
Only the calibrated FP8
decoder uses it; calibration, the BF16 decoder, INT8, the encoder and the
vision tower are unchanged. `FLASHRT_PI05_SKINNY_PDL=0` disables the
programmatic dependent launch attribute for debugging.

Per decoder layer the family issues ten kernels instead of eleven, and
per denoising step two more replace the seven around the layer stack:

| stage | kernel | replaces |
|---|---|---|
| step start | `action_in_norm`: input projection, bias, first adaptive norm to FP8 | cuBLASLt (K = 32) + bias add + `ada_rms_norm_style_fp8` |
| QKV projection | `gemm` (K-split partials) | cuBLASLt |
| | `sum_rope`: scale, BF16 round, RoPE, K/V cache append | `qkv_split_rope` |
| attention | `attn` split-KV pair: one CTA per 64 keys, head and sample (QK^T and PV on `mma.sync` bf16, K/V/Q staged with `cp.async`, V overlapped with QK^T), then one CTA per row, head and sample combining the partials; keys past the device count are masked, both launches join the PDL chain | FlashAttention-2 split-KV pair (outside the chain) |
| output projection | `gemm_bf16_act`: BF16 attention output quantized on load | `quantize_fp8_static` + cuBLASLt |
| | `residual_ada_norm`: gated residual, adaptive RMS norm, FP8 quantize | `gate_residual_ada_norm_fp8` |
| gate/up | `gemm` | cuBLASLt |
| | `gate_gelu_fp8`: GeGLU, FP8 quantize | `gate_geglu_merged_fp8` |
| down | `gemm` | cuBLASLt |
| | `residual_ada_norm` with the next layer's style (or the final norm in BF16 on the last layer) | `gate_residual_ada_norm_fp8` (+ `ada_rms_norm_style` at the end of the step) |
| step end | `action_out_residual`: output projection (K = 1024, N = 32), bias, trace copies, Euler update | cuBLASLt (12.9 µs for a 64 KB weight) + bias add + two copies + `residual_add` |

The GEMM kernel: `mma.sync.kind::f8f6f4.m16n8k32` on e4m3 operands, weight
rows `[N, K]` loaded straight from global memory into the B fragments (a
per-lane 16-byte load covers 16 consecutive k of one row; A and W share the
same k permutation, so the reduction is exact up to FP32 summation order),
the activation tile staged once in shared memory, one CTA per (BN weight
rows, KC k, 16 activation rows). Partial sums are written as
`[K / KC][M][N]` FP32 and reduced by the consumer in a fixed order, so
replays are bit-identical. Rows beyond 16 use a grid dimension; the weight
re-reads then come from L2.

The `"kn"` FP8 layout used on sm_120 keeps the decoder weights as `[K, N]`
for the library path; the frontend adds a transposed `[N, K]` copy of the 72
decoder tensors under `<name>__nk` (same values, same per-tensor scale,
about 311 MB) only when the family is explicitly selected. The `"nk"` layout uses the
tensors as they are.

Consumers apply `alpha = a_scale * w_scale` from the device scale buffers,
round the projection to BF16 first (the unfused path consumed a BF16 GEMM
output), then perform exactly the arithmetic of the kernels they replace;
`tests/test_pi05_decoder_skinny.py` checks them bit-identical against those
kernels on identical inputs.

## Numbers

Report only synchronized observation-to-final-action E2E. Use the same
container, checkpoint, observations, seed and input contract for both arms:

```bash
PYTHONPATH=. python tools/bench_pi05_e2e.py \
  --checkpoint /path/to/pi05_checkpoint \
  --observations /path/to/observations.npz \
  --profile default --output /path/to/default.json
PYTHONPATH=. python tools/bench_pi05_e2e.py \
  --checkpoint /path/to/pi05_checkpoint \
  --observations /path/to/observations.npz \
  --profile skinny --output /path/to/skinny.json
```

The default benchmark includes per-observation normalized state in the
prompt, image preprocessing and transfer, vision/prefix, all ten denoise
steps, and action unnormalization/download. It synchronizes before and after
the timed call; loading, calibration and initial graph capture are excluded.
The fixed-text-only contract requires an explicit `--no-state-prompt`.
Do not compare timings across these input contracts or report graph/kernel
time as E2E. JSON records the contract, environment, fixture and kernel hashes;
the companion NPZ records final actions for cross-arm numerical comparisons.

The tests separately cover fused-consumer rounding, deterministic replay,
attention parity and final-action agreement with cuBLASLt. Approximate FP8
summation orders may differ; task-level qualification is still required.

## More than 16 rows: the wide variants

An action chunk of 50 (the LIBERO π0.5 checkpoints) has 50 decoder rows,
four 16-row tiles. Source: `csrc/kernels/pi05/pi05_decoder_skinny_wide_sm120.cu`
(bindings `pi05_dec_skinny_wide_*`), built with the family.

- `gemm` / `gemm_bf16_act`: a CTA loads its weight slice into registers once
  and runs it over `tiles_per_cta` (1 to 4) activation tiles, where the skinny
  gemm re-reads the slice from L2 for every tile. Each tile's accumulation
  is the skinny gemm's, so the partials are its bits and the consumers are
  unchanged.
- `attn`: the decoder attention for up to 64 query rows a sample, in the PDL
  chain. A CTA stages 64 keys and values once and runs `tiles_per_cta` query
  tiles over them; with at most 16 rows it is the skinny attn bit for bit.

They are opt-in: the frontend option `decoder_wide_rows=True` (default
`False`, the one-tile kernels and the FlashAttention-2 pair as above). With
it, a chunk of more than 16 rows routes the
decoder GEMMs to the wide variants (`FLASHRT_PI05_SKINNY_WIDE=0` keeps the
one-tile kernels) with their own
configuration table (`Pi05Pipeline._SKINNY_CFG_WIDE_ROWS`: configuration and
tiles per CTA per shape). A chunk of 17 to 64 rows also takes the wide
attention instead of the FlashAttention-2 pair, with 4 query tiles a CTA on
the FP8 decoder and 2 on the NVFP4 one. The routing goes by the chunk, not by
the total rows: a batch of short chunks keeps the one-tile kernels and their
table.

Choosing them: every candidate full graph captured in one process, then
timed in shuffled rounds against the baseline of the same round, each call
with fresh inputs (images, noise). Replaying a graph without
resetting its inputs lets the denoising state drift; it made some variants
look 5-10% faster and reordered them.

At chunk 50 on the RTX 5090 (B = 1, state prompt, fixed shape), p50 of
a call (images to normalised actions on the device):

| decoder | one-tile kernels + FlashAttention-2 | wide variants |
|---|---|---|
| FP8 | 17.84 ms | 16.31 ms |
| NVFP4 | 12.30 ms | 12.05 ms |

On 16 LIBERO frames, the wide variants and the one-tile path agree to cosine
0.99999 per sample (FP8) and 0.99995 (NVFP4); their distance to the PyTorch
reference policy (FP32) is the same.

## Limits and next steps

- sm_120a only (`mma.kind::f8f6f4`); other targets keep the library path
  automatically (`pi05_dec_skinny_available()` gates it at run time).
- `residual_ada_norm` is specialised for the 1024-wide decoder.
- The attention kernels assume the packed decoder output buffer and a
  chunk of at most 16 rows; other configurations keep the FlashAttention-2
  pair (`FLASHRT_PI05_SKINNY_ATTN=0` forces it).
- Next: fold the consumers into last-CTA GEMM epilogues, a weight-sharing
  variant for M > 16 (batched rollouts), and the prefix, which is now two
  thirds of the graph.
