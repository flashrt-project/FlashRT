# GR00T N1.7 on NVFP4 (RTX 5090, sm_120a)

`use_fp4=True` on `rtx_sm120` runs the GR00T N1.7 action head — the 32-layer
DiT and its cross-attention K/V projections — on NVFP4 (e2m1 values, UE4M3
scales per 16 elements, a per-tensor global scale) and keeps the VLM backbone on
FP8. Both tiers share the fused FP8 backbone described below. Quantization
always happens inside the kernel that produces the operand; no standalone
quantize / dequantize pass runs around the 4-bit GEMMs.

```python
model = flash_rt.load_model(
    "/path/to/GR00T-N1.7-3B", framework="torch", config="groot_n17",
    hardware="rtx_sm120", num_views=2,
    embodiment_tag="oxe_droid_relative_eef_relative_joint",
    use_fp4=True)                     # default: the FP8 tier
model.set_prompt(aux=aux)
actions = model.infer(state_normalized, aux=aux, initial_noise=noise)
```

Needs a `GPU_ARCH=120` build, on DGX Spark `121` (the skinny NVFP4 family and the SM120
block-scaled GEMMs are built for it unconditionally).

## What runs where

| stage | tier | per layer |
|---|---|---|
| ViT (to the last DeepStack tap, 18 layers) | FP8 | LayerNorm (+ the previous layer's residual and bias) → FP8; one fused QKV GEMM; bias + RoPE head split; FA2; O GEMM; residual + bias + LayerNorm → FP8; fc1 GEMM; bias + GELU → FP8; fc2 GEMM |
| DeepStack mergers | FP8 | run at their tap, straight off the ViT residual stream |
| LLM (16 layers) | FP8 | residual (+ DeepStack injection) + RMSNorm → FP8; fused QKV GEMM; per-head q/k RMSNorm + M-RoPE writing BF16 attention operands; FA2 causal GQA with split-KV (no K/V expansion, no logits buffer); O GEMM; residual + RMSNorm → FP8; gate / up GEMMs; SiLU-mul → FP8; down GEMM |
| vlln + VL self-attention (4 layers) | FP8 | vlln fused with the LLM's last residual; same producer pattern as the ViT |
| cross K/V (16 blocks) | NVFP4 | two W4A4 GEMMs per frame — the text rows and the image rows each against the concatenated K\|V weights of their 8 blocks (N = 24576, bias in the epilogue); each block reads its K / V as a column slice |
| DiT (32 layers x 4 steps) | NVFP4 | skinny W4A4 GEMMs (weights prefetched into registers before the programmatic-dependent-launch wait, K-split partials) and fused consumers: AdaLN → e2m1, attention straight off the Q / QKV projection partials (`nvfp4_skinny_partials_attention`, mma.sync), O GEMM quantizing its BF16 input on load, bias + residual + LayerNorm → e2m1, bias + GELU → e2m1 |

The fused FP8 producers live in `kernels/fp8_prefill_fp16.cu`
(`fp8_residual_norm_quant`, `fp8_qkv_split`, `fp8_bias_gelu_quant`); the
backbone forward is `models/groot_n17/pipeline_rtx_fp8_fused.py`.

### Why the backbone stays FP8

A torch emulator of the W4A4 kernels (it reproduces their outputs) on real DROID
frames, cosine against the HF activations:

| backbone precision | DeepStack features (taps 5 / 11 / 17) | VL self-attention output |
|---|---|---|
| FP8 | 0.997 / 0.980 / 0.978 | 0.957 |
| NVFP4 everywhere | 0.973 / 0.853 / 0.872 | 0.69–0.75 |
| NVFP4 ViT FFNs only (layers 2–17) | 0.994 / 0.966 / 0.956 | — |

The errors compound through the ViT and the LLM, with or without static
activation global scales, so 4-bit is limited to the action head.
`FLASHRT_GROOT_N17_BB_NVFP4=vit,llm,vlsa` builds the NVFP4 backbone stages for
experiments only.

## The fused pipeline: camera pictures to actions in one graph

`FLASHRT_GROOT_N17_KERNEL_MODE=fused` (default `skinny`: everything else on this
page) runs the whole policy on kernels that hold each matrix product of the
transformer layers together with the norm, bias, activation, residual and
quantization around it. The
backbone is on INT8 and needs no calibration, the action head keeps the NVFP4
weights of the tier above, and the call is one CUDA graph of 1026 nodes.

```python
from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused

policy = GrootN17TorchFrontendRtxFused("/path/to/checkpoint", num_views=2,
                                       embodiment_tag="libero_sim")
policy.set_prompt(aux=aux)            # pixel_values, input_ids, grid_thw,
                                      # visual_pos_masks, rope_cos, rope_sin

# host memory to host memory: two uint8 [256, 256, 3] camera pictures and the
# normalized state in, the normalized actions [1, 40, 132] out
actions = policy.infer_pictures(pictures, state_normalized)

# or the arguments of the other RTX frontends with image_embeds_from_pixels=True
actions = policy.infer(state_normalized, aux=aux, initial_noise=noise)
```

The kernels are an option of the build, off by default; other builds do not
compile them, and the frontend's error names the option when they are missing:

```bash
cmake -B build -S . -DGPU_ARCH=120 -DFLASHRT_ENABLE_GROOT_N17_FUSED=ON   # DGX Spark: -DGPU_ARCH=121
```

`flash_rt.load_model(..., use_fp4=True)` builds the same frontend when the
variable is set. `infer_pictures` crops and resizes as the policy's processor
does at evaluation (the centre 95%, then OpenCV's `INTER_AREA`), so both entries
give the same bits for the same pictures. Another prompt of the same length and
image positions needs only its token ids (`infer_pictures(..., input_ids=...)`,
or `infer`'s `aux`).

`infer` copies its arguments into the graph's buffers, launches the graph and
returns: with arguments on the device it does not wait for it (copying one from
host memory waits for the call before). The actions are ready in the order of the
caller's current stream, like the result of any PyTorch operation, and
`latency_records` has no entry for the call. Only the first call with `aux` and
the first without wait, because they make their graph.

Token ids have to be within the vocabulary and have the image placeholder where
the prepared prompt has it. Those in host memory are checked before the launch
(`ValueError`), those on the device by the graph, without a read back: it never
looks up an id outside the vocabulary, and the actions of ids it refuses are NaN.

A control loop sleeps between two calls, and behind a sleep the CPU's core is slow
and its caches are cold. `infer_pictures` therefore copies, launches and waits in
one C++ function (`csrc/runtime/graph_host_call.h`). Until `policy.sleep()`,
`policy.stay_awake()` has a thread keep the core busy that the last call was made
on, so that the loop wakes up on a core at full speed. The thread has the lowest
priority there is (`SCHED_IDLE`) and makes way for any other at once, but the core
does not rest. That time counts as the process's own, which matters where a
container has a CPU quota. It is off unless asked for.

### What runs where

| stage | operands | launches |
|---|---|---|
| upload, crop and resize, patch embedding | uint8 to INT8 | 3: the graph reads page-locked host memory itself |
| ViT, 24 layers | INT8 | 5 per layer and picture: LayerNorm + QKV + rotary embedding; attention; O + residual; LayerNorm + FFN up + GELU; FFN down + residual |
| DeepStack mergers and the final merger | INT8 | 10 for each DeepStack one, small ones that run beside the ViT; 3 per picture for the final one |
| LLM, 16 layers | INT8 | 5 per layer: RMSNorm + QKV + head norms' sums + rotary embedding; attention; O + residual; RMSNorm + both FFN factors + SiLU; FFN down + residual (+ DeepStack) |
| VL self-attention, 4 layers | INT8 | 5 per layer |
| cross K/V | NVFP4 | 11: the image's in one GEMM; the text's one per cross layer, beside the action layers in front of it |
| DiT, 32 layers x 4 steps | NVFP4 | 4 per cross-attention layer (the query projection is part of the attention), 5 per self-attention layer |
| encoder, decoder and Euler step | BF16 | 4 per step: products with nothing nonlinear between them are one matrix |

- **Norms behind the product.** A norm needs the mean and deviation of a whole
  row before the product behind it can start. Here the kernel that writes the
  residual also adds up each row's sum and sum of squares, and the norm is
  applied to the product's result, with `W w` and `W t + b` as per-layer
  constants. Kernels therefore quantize the residual times the norm's weight,
  where the other tiers quantize the normalized operand.
- **INT8 without calibration.** Weights have one scale per output. An
  activation has one scale per row and 64 columns (32 behind the language
  model's FFN), measured by the kernel that writes it. The only numbers kept
  from the `set_prompt` frame are the two global scales of the NVFP4
  cross-attention operands.
- **Attention.** In the ViT its two products are INT8 as well: the queries, keys
  and values have one scale per 16 rows and head, and the softmax is taken 64
  keys at a time, as unsigned codes. In the LLM and the VL self-attention they
  are BF16.
- **Early starts.** 984 of the graph's 1048 edges are programmatic dependent
  launches: a kernel is already on the device when the one before it finishes.
- **Tiles instead of launches in the ViT.** The pictures attend only to
  themselves, so each has its own chain of launches, side by side. Within a
  chain a block does not wait until the whole launch in front has finished:
  every output tile has a word in device memory that is set once the tile is
  written, and a block fetches each part of its operand as soon as the tiles in
  it are there.
- **Weights ahead of the launch that reads them.** Outside the ViT a launch waits
  for its weights rather than for the tensor cores. Part of them is therefore
  brought into the L2 cache while the device memory has little to do: in the LLM
  and the VL self-attention by small launches at the side that nothing waits
  for, in the DiT by the first launch of each layer.
- **Operand bytes in the DiT.** A DiT block reads its weights in front of its
  wait and its operand behind it, so only the operand's bytes delay it. The
  attention's output projection therefore has blocks of 16 rows, which get a
  third of the bytes a block of 48 rows would, and the FFN's operand is laid out
  so that a block copies the 41 rows there are and not the 48 it has room for.
- **Where the code is.** The 50 kernels are CUDA C++ in
  `csrc/kernels/groot_n17/sm120`, on templates in `csrc/kernels/fused_sm120` that
  the [fused Pi0.5 pipeline](pi05_rtx_fused_nvfp4.md) shares, and part of
  `flash_rt_kernels` when it is built with `-DFLASHRT_ENABLE_GROOT_N17_FUSED=ON`.
  `flash_rt/runtime/kernel_launch.py` launches them by name,
  `flash_rt/runtime/kernel_graph.py` puts the graph together, and
  `flash_rt/models/groot_n17/pipeline_rtx_fused.py` is the pipeline.

### Latency

RTX 5090, driver 580.159.03, CUDA 13.0, GR00T N1.7 LIBERO-10 checkpoint, two
256 x 256 views, batch size 1, four denoising steps. Median / p95 of 200 calls
after 50 warm-up calls, each row in its own process on an idle card (the fused
rows: the median of five such processes):

| pipeline | input and output | prompt tokens | latency |
|---|---|---:|---:|
| fused | camera pictures, state and noise in host memory; actions in host memory | 149 | **3.50 / 3.51 ms** |
| fused | the same | 155 | **3.50 / 3.51 ms** |
| fused | `infer(aux=...)`, pixel values on the device | 149 | 3.54 / 3.54 ms |
| NVFP4 tier above | `infer(aux=...)`, pixel values on the device | 149 | 9.47 / 9.49 ms |

`infer` is timed with a `torch.cuda.synchronize()` before and after it. State
normalization and action decoding are not included. The median of 5000 calls in
a row was 3.54 ms, on a card warm from two minutes of calls. Peak GPU memory is
4.2 GB, against 8.1 GB for the NVFP4 tier.

At the pace of a control loop, sleeping between the calls (`infer_pictures`, 149
tokens, median / p95 of 100 calls, the median of three processes; Core Ultra 9
285K):

| a call every | as it is | under `stay_awake()` |
|---|---:|---:|
| 33 ms | 3.60 / 3.72 ms | 3.39 / 3.40 ms |
| 100 ms | 3.68 / 3.70 ms | 3.40 / 3.41 ms |

```bash
python tools/bench_groot_n17_rtx.py --checkpoint <checkpoint> --frames <frames.pt> \
    --pipeline fused          # then nvfp4; --tokens 155 for the second row;
                              # --every 33 and --stay-awake for the second table
```

### Accuracy

Decoded 16 x 7 actions against the official policy in FP32 with the same noise:
20 LIBERO-10 observations (prompts of 145 to 156 tokens) with 8 noises each.
Relative error is the norm of the difference over the norm of the reference.

| | median | 90th percentile | worst | above 5% |
|---|---:|---:|---:|---:|
| official policy in BF16 | 0.0065 | 0.025 | 0.18 | 4 of 160 |
| NVFP4 tier above | 0.0200 | 0.069 | 0.30 | 24 of 160 |
| fused | 0.0165 | 0.043 | 0.20 | 16 of 160 |

The fused pipeline's error is 0.90 ± 0.07 times that of the NVFP4 tier
(geometric mean over observations, standard error). The worst values of all three
rows come from one observation, on which the official policy in BF16 is itself
more than 5% off for four of the eight noises. The official policy ran in the
Isaac GR00T package, which is not a dependency of this repository, so this table
and the next have no command here;
`tests/test_groot_n17_rtx_fused.py` compares the backbone's features, the
cross-attention keys and values and the actions with an FP32 implementation on
random weights (the actions on the quantized weights).

### Closed loop

LIBERO-10, all ten tasks from each of the 50 fixed initial states of the
benchmark, 500 episodes per policy, with the LIBERO-10 checkpoint:

| | successes | rate | 95% interval |
|---|---:|---:|---:|
| fused, `infer_pictures` | 443 of 500 | **88.6%** | 85.5–91.1% |
| official policy in BF16 | 435 of 500 | 87.0% | 83.8–89.7% |

Both policies started every episode from the same state and got the same noise at
every query. The fused pipeline alone succeeded in 41 episodes and the official
policy alone in 33: a difference of 1.6 points with a 95% interval of -1.8 to 5.0,
so this run does not tell the two apart. Successes per task, in LIBERO's order:

| task | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fused | 44 | 48 | 48 | 44 | 41 | 47 | 44 | 46 | 41 | 40 |
| official policy in BF16 | 45 | 47 | 46 | 43 | 41 | 48 | 44 | 47 | 36 | 38 |

Protocol: eight of the 16 predicted actions per query, at most 720 simulator steps
(within 520 steps: 435 and 432 successes), no waiting steps at the start,
observations and gripper commands as in NVIDIA's LIBERO evaluation, a new
environment per episode seeded with 1000 x task + episode, two 256 x 256 cameras
with software rendering, MuJoCo 3.1.6 and robosuite 1.4.1.

### Shapes

One sample, two views of 256 x 256 pixels (128 image tokens, each view's in one
run), 1 to 32 text tokens and 40 actions; `set_prompt` and `infer` refuse
anything else with a `ValueError`. The number of denoising steps is fixed by
`set_prompt(num_inference_timesteps=...)`. The mergers' GELU is the tanh form,
as in the FP8 tier's DeepStack mergers. Linux only. The LeRobot runtime keeps
the FP8 and NVFP4 tiers.

## Numbers

RTX 5090, 12 real DROID 2-view observations (`infer(aux=...)`: backbone graph
replay with the fresh observation, then the action graph; four denoising
steps; GPU time per call, median of 200):

| tier | latency |
|---|---:|
| FP8 before this tier (all 24 ViT layers, unfused backbone) | 16.51 ms |
| FP8 | 14.01 ms |
| NVFP4 (`use_fp4=True`) | 8.64 ms |

Agreement, same inputs and noise:

| tier | vs FP16 frontend, normalized actions (mean / min cosine) | vs official policy, relative actions (mean / min cosine) |
|---|---|---|
| FP16 frontend | — | 0.932 / 0.222 |
| FP8 | 0.99979 / 0.99811 | 0.995 / 0.979 |
| NVFP4 | 0.99976 / 0.99846 | 0.988 / 0.967 |

Two of the twelve frames are numerically sensitive against the official policy
(relative actions near zero); which implementation misses them varies, which is
why the FP16 frontend's minimum is the lowest.

## Switches

| variable | effect |
|---|---|
| `FLASHRT_GROOT_N17_KERNEL_MODE=fused` | `load_model(use_fp4=True)` builds the fused pipeline (default `skinny`) |
| `FLASHRT_GROOT_N17_BB_FUSED=0` | unfused FP8 backbone sequence |
| `FLASHRT_GROOT_N17_CK_NVFP4=0` | BF16 cross K/V projections |
| `FLASHRT_GROOT_N17_DIT_FP4_MSE=<n>` | block-scale search steps of the DiT weights (default 4) |
| `FLASHRT_GROOT_N17_DIT_PDL=0` | DiT without programmatic dependent launch |
| `FLASHRT_GROOT_N17_BB_NVFP4=<stages>` | experimental NVFP4 backbone stages (inaccurate, see above) |

## Limits

- sm_120a only.
- The DiT is bound by its chain of eight dependent kernels per layer
  (~27 us per layer against ~8 us of weight streaming).
