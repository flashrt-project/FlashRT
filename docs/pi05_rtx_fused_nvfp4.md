# Pi0.5 on fused NVFP4 kernels (RTX 5090, sm_120a)

`Pi05TorchFrontendRtxFusedNvfp4` runs Pi0.5 from camera pictures in host memory
to actions in host memory as one CUDA graph. Its kernels hold each matrix product
of a layer together with the norm, rotary embedding, activation, residual and
quantization around it, so a layer of the vision tower or the language model is
five launches and one of the action expert six. With OpenPI's `pi05_libero`, two
cameras and ten denoising steps a call takes **3.87 ms** on an RTX 5090. That is
for chunks of 10 actions; 50, as in `pi05_base`, take **5.25 ms**.

It stands beside the other Pi0.5 modes on RTX and changes none of them. The
[`skinny` and `mega` modes](pi05_prefix_nvfp4.md) of `Pi05TorchFrontendRtx` keep
the wider interface: batches, guidance, more cameras, reused prefixes. The
RTX 4090 has [a pipeline of its own](fused_sm89.md).

[Pi0.5 Lite](pi05_lite.md) is an opt-in approximation for two cameras on
SM120. It combines a compact language prefix with adaptive denoising and
requires a separately fitted bundle.

## Try it

The kernels are an option of the build, off by default:

```bash
cmake -B build -S . -DGPU_ARCH=120 -DFLASHRT_ENABLE_PI05_FUSED_NVFP4=ON
cmake --build build --target flash_rt_kernels -j
```

```python
from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import Pi05TorchFrontendRtxFusedNvfp4

policy = Pi05TorchFrontendRtxFusedNvfp4("/path/to/pi05_libero_pytorch")
policy.set_prompt("pick up the black bowl and place it on the plate")
policy.calibrate([{"image": image, "wrist_image": wrist}])      # once; one real frame is enough
actions = policy.infer({"image": image, "wrist_image": wrist})["actions"]      # [10, 7], in the robot's units
```

`flash_rt.load_model(..., config="pi05", hardware="rtx_sm120", use_fp4=True)`
builds the same frontend when `FLASHRT_PI05_KERNEL_MODE=fused` is set. The
checkpoint is `model.safetensors` in OpenPI's or LeRobot's names.

**Chunk size.** `chunk_size` is the number of actions the checkpoint was trained
to predict, 1 to 64; without it, 10.

**Prompts.** `set_prompt(text)` for policies without the state in the prompt,
`set_prompt(text, state=normalized_state)` before every call for those with it.
Every prompt length from 1 to 200 tokens has a graph of its own, of some 1,480
nodes. It takes 12 to 20 ms to make, on first use, and shares weights and buffers
with the others; `warm_state_prompt_buckets(text, states)` makes the ones a task
needs beforehand.

**Calibration.** `calibrate` runs the vision tower and the language model once on
the sample frames in FP32 and keeps a power of two for every operand, from the
largest value of all frames. It holds for other prompts and frames. There is no
percentile to choose: `percentile` may be 100.0, or the 99.9 that
`VLAModel.calibrate()` passes by default and that means the same here; other
values raise a `ValueError`.

**Noise.** `infer(..., noise=...)` takes the [chunk_size, 32] starting values; without it
they come from `generator` or PyTorch's default CPU generator. The same inputs
give the same bits, on every call and at every prompt length.

**Control loops.** A loop sleeps between two calls, and behind a sleep the CPU's
core is slow: everything the loop does then, its own Python and the tokenizer
too, takes several times as long. Until `policy.sleep()`, `policy.stay_awake()`
has a thread keep the core busy that the last call was made on. The thread has the
lowest priority there is (`SCHED_IDLE`) and makes way for any other at once, but
the core does not rest. That time counts as the process's own, which matters where
a container has a CPU quota. It is off unless asked for.

## What runs where

| stage | operands | launches |
|---|---|---|
| upload, patch embedding | uint8, exact | 3: the graph reads page-locked host memory itself |
| vision tower, 27 layers | NVFP4, attention values INT8 | 5 per layer and picture: LayerNorm + QKV; attention; O + residual; LayerNorm + FFN up + GELU; FFN down + residual |
| last norm and projection, token embeddings | NVFP4, BF16 | 2 |
| language model, 18 layers | NVFP4, attention values INT8 | 5 per layer: RMSNorm + QKV + rotary embedding; attention; O + residual; RMSNorm + both FFN factors + GELU; FFN down + residual. One more hands the keys and values to the expert. The last layer ends with its keys and values |
| action expert, 18 layers x 10 steps | NVFP4, attention INT8 | 6 per layer: AdaRMS norm + QKV + rotary embedding; attention weights; attention values; O + residual; norm + FFN up + GELU; FFN down + residual |
| action projections and Euler step | FP32 in, BF16 out | 2 per step |

- **Norms behind the product.** A norm needs a statistic of a whole row before
  the product behind it can start. Here the kernel that writes a residual also adds
  up each row's sum of squares and writes the residual times the norm's weight as
  the next operand; `1 / rms` and the bias or shift are applied to the product's
  result. A LayerNorm also takes off the row's mean. The vision tower's residual is
  read by LayerNorms alone, so the weights that write to it are stored without their
  mean over the columns, and there is no mean left to take off.
- **Scales.** Weights have one scale for 16 values, searched for the least squared
  error. The scales of activations are measured by the kernel that writes them; the
  powers of two from the calibration keep them within what the format's 8-bit
  scales can say.
- **Early starts.** Every edge of the graph is a programmatic dependent launch: a
  kernel is on the device, with its weights on the way, when the one before it
  finishes.
- **Stages beside each other.** The two pictures attend only to themselves, so each
  has its own chain of launches. A layer of the expert needs only the keys and values
  of the same layer of the language model, so the first denoising step runs beside
  the language model rather than behind it.
- **Shapes by prompt length.** The language model has 513 to 712 rows. Which tiles
  its products use, and how many blocks share a matrix, is chosen from the length.
- **Any number of actions.** Ten actions are one tile of 16 rows, and the expert's
  kernels are made for that one. For any other number it has a second set, whose
  blocks hold two or four tiles: a step reads the expert's 175 MB of weights once
  for all of them, so 50 actions cost far less than five times what ten do. Rows
  behind the last action weigh nothing in the attention.
- **Where the code is.** The 57 kernels are CUDA C++ in `csrc/kernels/pi05/sm120`,
  on templates in `csrc/kernels/fused_sm120` that the
  [fused GR00T N1.7 pipeline](groot_n17_rtx_nvfp4.md#the-fused-pipeline-camera-pictures-to-actions-in-one-graph)
  shares. `flash_rt/models/pi05/pipeline_rtx_fused_nvfp4.py` puts them together and
  `flash_rt/frontends/torch/_pi05_fused_nvfp4_weights.py` makes the weights.

## Latency

RTX 5090, driver 580.159.03, CUDA 13.0, OpenPI `pi05_libero`, two 224 x 224
views, ten denoising steps, batch size 1. Observation in host memory to actions in
host memory, `tools/bench_pi05_e2e.py`: median / p95 of 200 calls after 30 warm-up
calls on the eight packaged LIBERO frames, the median of three processes, each
alone on an idle card:

| `--kernel-mode` | prompt (13 tokens) | prompt with the state (147 to 150 tokens) |
|---|---:|---:|
| `fused` | **3.87 / 3.88 ms** | **4.43 / 4.44 ms** |
| `mega` | 6.55 / 6.57 ms | 7.28 / 7.30 ms |
| `skinny`, `--profile nvfp4-full` | 8.34 / 8.36 ms | 9.14 / 9.20 ms |

The rows with the state include normalizing and tokenizing it on every call.
`pi05_libero` is trained without it, so the first column is its deployment latency.

At the pace of a control loop, sleeping between the calls (100 calls; Core Ultra 9
285K, `powersave` governor):

| a call every | prompt | as it is | under `stay_awake()` |
|---|---|---:|---:|
| 33 ms | 13 tokens | 4.27 / 4.37 ms | **3.82 / 3.83 ms** |
| 33 ms | with the state | 4.99 / 5.48 ms | **4.37 / 4.40 ms** |
| 100 ms | 13 tokens | 4.35 / 4.41 ms | **3.83 / 3.86 ms** |
| 100 ms | with the state | 5.57 / 5.64 ms | **4.37 / 4.40 ms** |

The time depends on the length of the prompt, in steps where a product takes one
more tile. The graph alone, from its launch to its end:

| tokens | 1–16 | 17–32 | 33–64 | 65–96 | 97–128 | 129–160 | 161–192 | 193–200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ms | 3.81 | 3.86 | 4.07 | 4.20 | 4.23 | 4.29 | 4.48 | 4.55 |

With `chunk_size=50`, median / p95 of 200 calls, the median of two processes:

| actions | prompt (13 tokens) | prompt with the state (147 to 150 tokens) |
|---|---:|---:|
| 50 | **5.25 / 5.27 ms** | **5.81 / 5.83 ms** |

```bash
python tools/bench_pi05_e2e.py --checkpoint <checkpoint> \
    --observations examples/thor/assets/pi05_libero.npz --output fused.json \
    --kernel-mode fused --no-state-prompt      # without the last flag: the state in the prompt
                                               # --every 33 and --stay-awake for the second table,
                                               # --chunk-size 50 for the last
```

## Accuracy

The 10 x 7 actions in the robot's units against OpenPI's policy in FP32 with the
same noise: 40 observations from LIBERO-10 episodes with 4 noises each. Relative
error is the norm of the difference over the norm of the reference.

| | median | 90th percentile | worst | above 5% |
|---|---:|---:|---:|---:|
| OpenPI's policy in BF16 | 0.0023 | 0.0035 | 0.42 | 1 of 160 |
| `skinny`, `nvfp4-full` | 0.0318 | 0.0524 | 0.57 | 22 of 160 |
| `mega` | 0.0323 | 0.0534 | 0.57 | 22 of 160 |
| `fused` | **0.0280** | **0.0387** | 0.62 | **7 of 160** |

The error of `fused` is 0.85 ± 0.06 times that of either other mode (geometric mean
over observations, standard error). All three were calibrated on the eight packaged
frames.

OpenPI's policy is not a dependency of this repository, so this table has no
command here. `tests/test_pi05_rtx_fused_nvfp4.py` compares with an FP32
implementation written from the checkpoint's names.

## Closed loop

LIBERO-10, all ten tasks from each of the benchmark's 50 fixed initial states, 500
episodes, OpenPI's `pi05_libero` calibrated once on the eight packaged frames:

| | successes | rate | 95% interval |
|---|---:|---:|---:|
| fused | 468 of 500 | **93.6%** | 91.1–95.4% |

For the same checkpoint and suite OpenPI
[publishes 92.4%](https://github.com/Physical-Intelligence/openpi/tree/main/examples/libero).
That is a run of its own with other noise, so the two rates are no paired
comparison. Successes per task, in LIBERO's order, of 50:

| task | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fused | 48 | 50 | 49 | 49 | 47 | 49 | 48 | 50 | 34 | 44 |

Protocol, as in OpenPI's LIBERO example: ten waiting steps, then five of the ten
predicted actions per query and at most 520 simulator steps; both 256 x 256 pictures
turned by 180 degrees and resized to 224 x 224; no state in the prompt. A new
environment per episode seeded with 1000 x task + episode, software rendering,
MuJoCo 3.1.6 and robosuite 1.4.1.

## Shapes

One sample; two views of 224 x 224 pixels, uint8 RGB; prompts of 1 to 200 tokens;
1 to 64 actions (`chunk_size`) of 32 values, of which `infer` returns the first
seven in the robot's units; any number of denoising steps (`num_steps`). Anything else is refused with
a `ValueError`. Linux and sm_120a only.

## Tests

```bash
export PI05_LIBERO_PYTORCH_CHECKPOINT=<checkpoint>     # for the test on real frames
python -m pytest -q tests/test_pi05_rtx_fused_nvfp4.py tests/test_fused_sm120_build_gates.py
```

Without the checkpoint they run on random weights: keys, values and actions
against an FP32 implementation, reads and writes past the end of every buffer, the
order of reads and writes in the graph, every prompt length's layout, bitwise
repeats across lengths and threads. Without an SM120 card what needs one is skipped.
