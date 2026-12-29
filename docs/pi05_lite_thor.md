# Pi0.5 Lite on Jetson AGX Thor

Use the [Pi0.5 Lite](pi05_lite.md) policy with FlashRT's PyTorch frontend on
SM110. A call consumes two 224 × 224 RGB images and a prompt and returns
ten 7-D LIBERO actions. Copy the fitted Lite bundle from an existing run or
[fit a new bundle on Thor](#rebuild-on-thor); the loader repacks the fitted
FP4 codes into SM110 CUTLASS layouts at startup. Only activation calibration
needs example images.

## Build

Follow the [Thor source setup](thor/pi05.md#b-clone-install-and-compile)
for CUDA PyTorch, CUDA 13 and CUTLASS. From the FlashRT root, use a separate
build directory and enable both Thor targets.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUTLASS_DIR="$PWD/third_party/cutlass"
export CUTE_DSL_ARCH=sm_101a
export LINGBOT_FA4_SRC="$PWD/csrc/attention/flash_attn_4_src"
cmake -S . -B build-thor-lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGPU_ARCH=110 -DCMAKE_CUDA_ARCHITECTURES=OFF -DCUTLASS_DIR="$CUTLASS_DIR" \
  -DFLASHRT_ENABLE_PI05_THOR=ON -DFLASHRT_ENABLE_PI05_THOR_LITE=ON
cmake --build build-thor-lite -j 4 --target flash_rt_kernels flash_rt_pi05_thor \
  flash_rt_pi05_adaptive fmha_fp16_strided flash_rt_fp4
```

`FLASHRT_ENABLE_PI05_THOR_LITE` defaults to `OFF`. The additional graph
kernels live in `flash_rt_kernels`, the GEMMs in `flash_rt_pi05_thor` and
the device switch in `libflash_rt_pi05_adaptive.so`. Build `flash_rt_fp4`
for the existing Thor preset comparison. A missing Lite build raises an error.

## Run a fitted bundle

Keep these files under a single directory.

```text
lite/
├── lite.pt
└── heads/
    ├── manifest.json
    └── readout.npz
```

The loader checks the fitted weights, checkpoint, normalization data and
the actual PaliGemma tokenizer used to encode prompts. Both GPU backends
require `tokenizer_sha256` in `heads/manifest.json`. For an older bundle,
[verify the original tokenizer or refit the heads](pi05_lite.md#run-a-fitted-bundle)
before transferring it. The hashes in `tokens_sha256` identify token sequences
and cannot substitute for the tokenizer model digest.

Use [the FP32 conversion](pi05_lite_reproduction.md#environments) of
`pi05_libero`. The standard Thor preset also supports BF16 checkpoints,
but a Lite bundle is tied to the exact FP32 file used during fitting.
The input directory needs `model.safetensors` and
`assets/physical-intelligence/libero/norm_stats.json`.

```bash
export CK=/path/to/pi05_libero_pytorch_fp32
export FLASH_RT_PALIGEMMA_TOKENIZER=/path/to/paligemma_tokenizer.model
export PI05_LITE_DIR=/path/to/lite
python tools/pi05_lite_fit/check.py policy --checkpoint "$CK" \
  --tokenizer "$FLASH_RT_PALIGEMMA_TOKENIZER" --use-fa4
python examples/quickstart.py --checkpoint "$CK" --hardware thor \
  --pi05_lite "$PI05_LITE_DIR" --use_fa4 --benchmark 20
```

The quickstart uses a synthetic image for a smoke test. For inference with
real images, calibrate once on representative pairs of camera frames.

```python
import os

import numpy as np
import flash_rt

model = flash_rt.load_model(
    os.environ["CK"], config="pi05", framework="torch", hardware="thor",
    pi05_lite=os.environ["PI05_LITE_DIR"], use_fa4=True,
)
with np.load("examples/thor/assets/pi05_libero.npz", allow_pickle=False) as f:
    frames = [{"image": f[f"img_{i}"], "wrist_image": f[f"wrist_{i}"]}
              for i in range(int(f["n"]))]
prompt = "pick up the black bowl and place it on the plate"
model.set_prompt(prompt)
model.calibrate(frames)
result = model.infer(frames[0])
assert result["actions"].shape == (10, 7) and np.isfinite(result["actions"]).all()
print(result["actions"].shape, result["path"], result["steps"])
```

The default `use_fa4=False` uses FMHA for SigLIP and FP16 attention with a
padded logits pitch for the language prefix. With FA4 installed, pass
`use_fa4=True` for both sites. Expert attention uses the same SM110 kernel
in either case. The FA4 option fails if its runtime is unavailable.

For state prompts, normalize the eight LIBERO state values with the
checkpoint's state quantiles. Pass `state=normalized_state` on **every**
`model.predict(frames[0], prompt=prompt, state=normalized_state)` call.
Omitting state on the next call returns to text only. For the detailed
result above, call `model.set_prompt(prompt, state=normalized_state)`
before `model.infer`. The graph cache distinguishes exact token counts
from 1 to 200 and whether the state is present. To warm representative
lengths before timing, call
`model.warm_state_prompt_buckets(frames[0], prompt, normalized_states)`
and pass the prompt on the next prediction.

Omit `num_steps` and Thor preset overrides. Alternatively, put the fitted
bundle under `$CK/lite` and set `FLASHRT_PI05_KERNEL_MODE=lite`.

## What runs on Thor

- Both views traverse all 27 SigLIP layers. The selector scores the input
  to layer 24 and keeps 96 front and 160 wrist patches. Text tokens retain
  their original positions after the 512 image tokens. Expert RoPE starts
  after the original prompt.
- The compact prefix uses FFN widths 16,128 in layers 0–15 and 3,072 in
  layer 16. Layer 17 produces only K and V. The loader rearranges the
  fitted NVFP4 pairs and scale bytes into SM110 CUTLASS layouts. The
  GeGLU epilogue applies the per-row RMS factor and the calibrated gain.
  Two 256-row tiles cover the compact prefix for all supported prompts.
- Each expert GEMM prefetches three weight tiles while the previous
  activation finishes. The expert's attention splits the key sequence
  into groups of 64 and merges their softmax statistics on the GPU.
- The first expert evaluation estimates gripper risk. One CUDA graph
  chooses the text-only or state short path (four or three evaluations),
  the six-evaluation path or the ten-evaluation path. Only short paths
  correct the six arm coordinates. The [routing rule](pi05_lite.md) and
  fitted readouts are shared across GPUs.

## Rebuild on Thor

The whole Lite pipeline can run on Thor without any artifact from an RTX
5090 run. Follow the [reproduction guide](pi05_lite_reproduction.md) for
the training data and OpenPI environment when needed, and pass `--use-fa4`
to the Thor fitting commands. The `cal` stage samples the pinned LIBERO
training split; the `fit` stage runs the dense FP32 teacher, selector,
compact FFNs and readouts on Thor.

```bash
python tools/reproduce_pi05_lite.py --stage cal --out "$RUN"
python tools/reproduce_pi05_lite.py --stage fit --checkpoint "$CK" \
  --out "$RUN" --use-fa4
```

The bundle is written to `$RUN/lite`. Its manifest records
`backend="thor"`, `use_fa4=true` and the SM110 kernel, pipeline and weight
digests.

## Eight-frame comparison

For a quick comparison with the existing Thor NVFP4 preset, run the same
eight-frame example in both modes. Both use FA4 and identical NumPy noise
draws rounded through FP16. Generate the FP32 actions once in the
[OpenPI environment](pi05_lite_reproduction.md#environments). For timing
alone, skip the first command and omit `--reference` from the other two.

```bash
"$OPENPI_PYTHON" tools/pi05_lite_fit/reference.py --checkpoint "$CK" \
  --thor-fixture examples/thor/assets/pi05_libero.npz \
  --tokenizer "$FLASH_RT_PALIGEMMA_TOKENIZER" --output results/pi05-fp32.npz
python examples/thor/pi05.py --checkpoint "$CK" --mode fp4 \
  --reference results/pi05-fp32.npz --warmup 100 --iters 500 --output results/pi05-fp4.npz
python examples/thor/pi05.py --checkpoint "$CK" --mode lite \
  --lite-dir "$PI05_LITE_DIR" --reference results/pi05-fp32.npz \
  --warmup 100 --iters 500 --output results/pi05-lite.npz
PI05_LIBERO_PYTORCH_CHECKPOINT="$CK" python -m pytest -q \
  tests/test_pi05_lite_thor.py tests/test_pi05_adaptive_readout.py
```

## Lite-only LIBERO closed loop

`tools/pi05_lite_fit/closed_lite.py` runs the fitted Lite policy on LIBERO
starts and reports success counts per suite and task. The simulator runs in
the `--sim-python` environment; the policy runs in the GPU environment. On
Jetson AGX Thor the simulator can run on the host with Python 3.12 and EGL
rendering (`MUJOCO_GL=egl`, `MUJOCO_EGL_DEVICE_ID=0`), using the
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) checkout at
commit `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`.

```bash
python -u tools/pi05_lite_fit/closed_lite.py --checkpoint "$CK" \
  --lite-dir "$PI05_LITE_DIR" --out "$RUN/closed" --use-fa4 \
  --suite all --per-task 50 --mode both --jobs 8
python -u tools/pi05_lite_fit/closed_lite.py --checkpoint "$CK" \
  --lite-dir "$PI05_LITE_DIR" --out "$RUN/closed-ten" --use-fa4 \
  --suite libero_10 --per-task 50 --mode both --jobs 8
```

### Measured results

The numbers below come from a rebuild on Thor (800 training
observations, dense FP32 teacher, selector, compact FFNs and readouts all
fitted on Thor) on a Jetson AGX Thor Developer Kit, MAXN with dynamic
clocks, driver 580.00, CUDA 13.2, PyTorch 2.12.0a0 (NGC 26.05) and CUTLASS
4.4.2, with FA4 attention and batch size 1.

Synchronized observation-to-action latency on eight example frames with a fixed text prompt (100 warmup and 500 timed calls). Each call starts with the two uint8 camera pictures and prompt in host memory and ends with the unnormalized actions in host memory, including noise generation, copies and synchronization:

| Configuration | P50 (ms) | P95 (ms) | Mean cosine vs FP32 | Worst cosine |
|---|---:|---:|---:|---:|
| Existing Thor NVFP4 preset (`--mode fp4`) | 22.48 | 22.58 | 0.999749 | 0.999560 |
| Lite | **16.04** | 23.24 | 0.999550 | 0.998618 |

Both agreed with the FP32 gripper sign on all 80 actions.

Lite-only closed loop on Thor (50 starts per task, 2,000 starts per prompt
mode, including the 600 replay starts):

| State in prompt | Suite | Starts | Lite successes |
|---|---|---:|---:|
| No | LIBERO-10 | 500 | 469 (93.80%) |
| No | Spatial | 500 | 492 (98.40%) |
| No | Object | 500 | 496 (99.20%) |
| No | Goal | 500 | 489 (97.80%) |
| No | Overall | 2,000 | 1,946 (97.30%) |
| Yes | LIBERO-10 | 500 | 456 (91.20%) |
| Yes | Spatial | 500 | 491 (98.20%) |
| Yes | Object | 500 | 493 (98.60%) |
| Yes | Goal | 500 | 468 (93.60%) |
| Yes | Overall | 2,000 | 1,908 (95.40%) |

For reference, the RTX 5090 fit in the #338 2,000-start table reached
1,933 and 1,887 for the two prompt modes.
