# GR00T N1.7 and Pi0.5 on RTX 4090: camera pictures to actions in one graph

Two opt-in pipelines for SM89 that run the whole policy as one CUDA graph of
fused kernels: camera pictures in host memory in, actions in host memory out.
Vision tower and language model run on INT8, the action head (GR00T) and the
action expert (Pi0.5) on INT4 weights. Nothing is calibrated. The default tiers
are unchanged.

| RTX 4090, two cameras | denoising steps | latency | |
|---|---:|---:|---:|
| GR00T N1.7, LIBERO-10 checkpoint | 4 | **6.56 ms** | 152 Hz |
| Pi0.5, `pi05_libero` | 10 | **9.59 ms** | 104 Hz |

## Build and use

The kernels are an option of the build, off by default. Other builds do not
compile them, and the frontends' errors name the option when they are missing:

```bash
cmake -B build -S . -DGPU_ARCH=89 -DFLASHRT_ENABLE_FUSED_SM89=ON
cmake --build build -j
```

An environment variable per model selects the pipeline in `load_model`; the
classes can also be constructed directly.

```python
# FLASHRT_PI05_KERNEL_MODE=fused
model = flash_rt.load_model("/path/to/pi05_libero", config="pi05", hardware="rtx_sm89")
policy = model.pipeline               # Pi05TorchFrontendRtxFusedSm89
policy.set_prompt("pick up the black bowl")
actions = policy.infer({"images": [base, wrist]})["actions"]    # uint8 [224, 224, 3]; [10, 7] in the robot's units
```

```python
# FLASHRT_GROOT_N17_KERNEL_MODE=fused
model = flash_rt.load_model("/path/to/checkpoint", config="groot_n17", hardware="rtx_sm89",
                            embodiment_tag="libero_sim")
policy = model.pipeline               # GrootN17TorchFrontendRtxFusedSm89
policy.set_prompt(aux=aux)            # pixel_values, input_ids, grid_thw, visual_pos_masks, rope_cos, rope_sin

# two uint8 [256, 256, 3] pictures and the normalized state in, normalized actions [1, 40, 132] out
actions = policy.infer_pictures(pictures, state_normalized)
# or the arguments of the other RTX frontends
actions = policy.infer(state_normalized, aux=aux, initial_noise=noise)
```

GR00T's calls behave as those of the
[SM120 pipeline](groot_n17_rtx_nvfp4.md#the-fused-pipeline-camera-pictures-to-actions-in-one-graph):
`infer` with arguments on the device launches the graph and returns without
waiting for it, token ids are checked before they index the embedding table, and
both entries give the same bits for the same pictures.

Pi0.5's `infer` returns when the actions are in host memory. It makes a graph for
every prompt length on the first `set_prompt` of that length;
`noise=` takes the [10, 32] values the denoising starts from. The options of
`load_model` that the pipeline has no counterpart for (`cache_frames`,
`vision_pool_factor`, `vision_num_layers`, the fixed state prompt mode) are refused.

## What runs where

| stage | operands | launches |
|---|---|---|
| GR00T: upload, crop and resize, patch embedding | uint8 to INT8 | the graph reads page-locked host memory itself |
| ViT, 24 layers | INT8 | 5 per layer and picture; the two pictures' chains run beside each other, each on half of the device |
| DeepStack mergers and the final merger | INT8 | 4 each: a norm per picture, two products; the four beside each other |
| LLM, 16 layers; VL self-attention, 4 layers | INT8, attention on BF16 | 5 per layer |
| cross K/V | INT8 | 4 |
| DiT, 32 layers | INT4 weights | **1 per denoising step** |
| action encoder, decoder and Euler step | BF16 | 4 per step |
| Pi0.5: upload, patch embedding | uint8 to INT8 | 4 |
| SigLIP, 27 layers | INT8 | 5 per layer |
| language model, 18 layers | INT8 | 5 per layer; of the last layer only keys and values |
| action expert, 18 layers x 10 steps, with its input and output projections | INT4 weights | **1 for all steps** |

GR00T's graph has 391 launches, Pi0.5's 230.

- **One kernel per product.** A transformer layer is norm + QKV + rotary
  embedding, attention, O + residual, norm + FFN up + activation, FFN down +
  residual. Each kernel quantizes the next one's operand as it writes it.
- **Norms behind the product.** The kernel that writes a residual also adds up
  each row's sum and sum of squares, and the norm is applied to the product's
  result with precomputed per-layer constants. No kernel has to read a row twice.
- **INT8 without calibration.** Weights have one scale per output. An operand has
  one scale per row and block of columns (64; 32 or 256 around the language
  models' FFNs), INT8 queries, keys and values one for 16 rows, measured by the
  kernel that writes them. At load the columns of a matrix are
  rescaled towards the same weight, with the inverse in what writes the operand:
  the model stays the same, and the INT8 rounding loses less.
- **INT4 action head.** Every 32 inputs of an output share a whole number from 1
  to 17, and up to 768 of them (GR00T) or all of them (Pi0.5) an FP32 scale. The
  tensor cores multiply INT8, code times number, so the memory traffic of the
  weights is halved and the products stay whole numbers. The residual is
  FP32.
- **The action layers are one launch.** 10 rows (Pi0.5) or 41 (GR00T) leave so
  little work per layer that the launches would take a large part of the time. The
  blocks stay on the device instead and hand each other their results through
  device memory. Those that have no share of the products send for the weights of
  the layers ahead, so that they are in the L2 cache when they are used.
- **Weights lie in the order in which they are read,** and the kernels of GR00T's
  backbone and of Pi0.5's vision tower send for the weights of a later launch while
  they compute.

The kernels are CUDA C++ in `csrc/kernels/groot_n17/sm89` and
`csrc/kernels/pi05/sm89` (see the [catalog](kernel_catalog.md)). The pipelines are
`flash_rt/models/groot_n17/pipeline_rtx_fused_sm89.py` and
`flash_rt/models/pi05/pipeline_rtx_fused_sm89.py`; `flash_rt/runtime/kernel_launch.py`
and `kernel_graph.py` launch the kernels by name and put the graphs together.

## Latency

RTX 4090, driver 580.105.08, CUDA 12.8, PyTorch 2.7.0, one sample, two pictures.
Host time in milliseconds, median / p95 of 200 calls after 100 warm-up calls, idle
card, a process per pipeline and prompt length. "Every 33 ms" and "every 100 ms" sleep
that long before each call, as a control loop does; the device lowers its clocks
and the CPU sleeps in between.

**Pi0.5**, `pi05_libero`, 10 denoising steps, 10 actions. From two uint8 pictures
in host memory to the denormalized actions in host memory; setting the prompt is
not included:

| pipeline | prompt tokens | back to back | every 33 ms | every 100 ms |
|---|---:|---:|---:|---:|
| fused | 13 | **9.59** / 9.66 | 10.04 / 10.13 | 10.05 / 10.17 |
| fused | 20 | **10.18** / 10.22 | 10.64 / 10.71 | 10.66 / 10.79 |
| default tier (FP8) | 13 | 22.34 / 22.59 | 22.68 / 23.36 | 24.03 / 24.47 |

**GR00T N1.7**, LIBERO-10 checkpoint, 4 denoising steps, 40 actions. State
normalization and action decoding (0.13 ms with the official processor) are not
included:

| pipeline | prompt tokens | back to back | every 33 ms | every 100 ms |
|---|---:|---:|---:|---:|
| fused, `infer_pictures`: host memory to host memory | 149 | **6.56** / 6.68 | 7.21 / 7.55 | 7.18 / 7.30 |
| the same | 155 | **6.54** / 6.64 | 7.14 / 7.22 | 7.15 / 7.29 |
| fused, `infer(aux=...)`: device to device | 149 | 6.62 / 6.67 | 7.41 / 7.47 | 7.42 / 7.60 |
| FP8 path, device to device | 149 | 15.33 / 15.34 | | |

The last row is the present FP8 path, whose backbone and action head were recorded
into one graph for this measurement, from pixel values on the device to normalized
actions on the device, as `infer(aux=...)`.

Device memory held by a frontend: 2.7 GB for either model (Pi0.5's default tier:
9.5 GB). It is ready in about 6 s.

```bash
python tools/bench_fused_sm89.py pi05 --checkpoint <pi05_libero>      # --pipeline default for the last row
python tools/bench_fused_sm89.py groot_n17 --checkpoint <libero_10> --frames <frames.pt>
```

## Accuracy

Actions against the official policies in FP32 with the same noise, on 20 LIBERO
observations per model. Relative error is the norm of the difference over the norm
of the reference.

**Pi0.5**, the 10 x 7 normalized actions, prompts of 10 to 21 tokens:

| | geometric mean | worst | mean absolute error | largest |
|---|---:|---:|---:|---:|
| official policy in BF16 | 0.0034 | 0.0073 | 0.0012 | 0.010 |
| default tier (FP8) | 0.0153 | 0.0453 | 0.0058 | 0.067 |
| fused | **0.0119** | **0.0198** | **0.0046** | **0.030** |

**GR00T N1.7**, the decoded 16 x 7 actions, LIBERO-10, prompts of 145 to 156
tokens:

| | median | 90th percentile | worst | above 5% |
|---|---:|---:|---:|---:|
| official policy in BF16 | 0.0061 | 0.011 | 0.036 | 0 of 20 |
| FP8 path, recorded as for the latency table | 0.0151 | 0.045 | 0.153 | 2 of 20 |
| fused | **0.0084** | **0.021** | **0.058** | 1 of 20 |

These are errors of single predictions. No closed-loop evaluation was run on this
device. The official policies ran in their own packages, which this repository
does not depend on; `tests/test_groot_n17_rtx_fused_sm89.py` and
`tests/test_pi05_rtx_fused_sm89.py` compare the pipelines with FP32
implementations on random weights.

## Limits

- One sample. GR00T: two views of 256 x 256 pixels, 1 to 32 text tokens, 40
  actions; a frontend serves one prompt length and image layout. Pi0.5: two views
  of 224 x 224 pixels, prompts of 1 to 64 tokens, 10 actions. Anything else is
  refused with a `ValueError`.
- Pi0.5 checkpoints that read the robot's state from the prompt need the default
  tier: a state padded to 32 values takes about 120 to 160 tokens with the task.
  `pi05_libero` takes the task alone.
- The number of denoising steps is fixed by
  `set_prompt(num_inference_timesteps=...)` (GR00T) or the constructor's
  `num_steps` (Pi0.5).
- One call at a time per frontend.
- SM89 with 128 multiprocessors, the RTX 4090, on Linux. The constructors refuse
  every other device with a `RuntimeError`, other SM89 cards too: the blocks of the
  action kernels wait for each other and all have to be on the device at once, one
  per multiprocessor. Only the driver above was tested.
