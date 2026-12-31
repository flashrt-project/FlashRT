# Pi0.5 Lite on RTX 5090

[Jetson AGX Thor](pi05_lite_thor.md) can use the same fitted bundle with its
native SM110 build. The commands and results on this page cover SM120.

Lite runs one front and one wrist image through the [Fused NVFP4
pipeline](pi05_rtx_fused_nvfp4.md) on SM120. It keeps 96 front and 160 wrist
patches out of 512, preserves their positions and all text tokens, and
narrows the language FFNs. Both cameras still run all 27 vision layers.

Lite always uses adaptive denoising. A CUDA graph checks the first estimate
of the gripper trajectory for a sign change, a magnitude below 0.8 in
physical units or a nonfinite value. It selects the following total number
of expert evaluations without a host decision.

| Predicted risk | Text only | Text and state |
|---|---:|---:|
| None in ten actions | 4 | 3 |
| Only the full ten-action check triggers | 6 | 6 |
| The first five actions trigger | 10 | 10 |

The low-risk paths use fitted corrections for the six arm coordinates.
The gripper stays uncorrected. The ten-evaluation fallback still uses the
compact prefix. All paths return ten actions of seven values each. Lite rejects
an explicit `num_steps`. Existing Fused calls keep their original behavior.

## Build

From the repository root on Linux, install the [torch build
dependencies](INSTALL.md). Build both targets, including the CUDA graph
switch library. The tested setup used CUDA 13.2 and PyTorch 2.12.0a0.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CK=/path/to/pi05_libero_pytorch_fp32
export FLASH_RT_PALIGEMMA_TOKENIZER=/path/to/paligemma_tokenizer.model
export LITE=/path/to/lite
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_ARCH=120 \
  -DCUTLASS_DIR=/path/to/cutlass -DFLASHRT_ENABLE_PI05_FUSED_NVFP4=ON
cmake --build build -j 8 --target flash_rt_kernels flash_rt_pi05_adaptive
```

## Reproduce the full experiment

To build the model without running benchmarks, follow
[Rebuild and verify the bundle only](pi05_lite_reproduction.md#rebuild-and-verify-the-bundle-only).
It includes checksums for the calibration files and fitted weights.

Start with the original FP32 checkpoint, its tokenizer and the LIBERO
benchmark assets. [Rebuild and evaluate Pi0.5 Lite](pi05_lite_reproduction.md)
covers environment setup, sampling, fitting, paired timing, OpenPI action
comparisons and closed-loop evaluation. The command below runs all stages
from the repository root after the build and environment setup.

```bash
python tools/reproduce_pi05_lite.py --checkpoint "$CK" --out "$RUN" \
  --libero-root "$LIBERO_ROOT" --sim-python "$SIM_PYTHON" \
  --openpi-python "$OPENPI_PYTHON" --jobs 8
export LITE="$RUN/lite"
```

Calibration uses 800 observations from 200 LIBERO training demonstrations.
The runner downloads the selected data at a pinned revision. Pass
`--dataset /path/to/libero` to read a local copy. Only replay and closed-loop
evaluation generate simulator trajectories. See `$RUN/RESULTS.md` for the
standard report and follow the [four-suite controls](pi05_lite_reproduction.md#libero-10-and-openpi-fp32-controls)
to reproduce the comparison with OpenPI FP32 below.

## Run a fitted bundle

`$LITE` must contain `lite.pt`, `heads/readout.npz` and `heads/manifest.json`.
The manifest binds the two heads to the compact weights, checkpoint,
normalization data and PaliGemma tokenizer. Lite checks `tokenizer_sha256`
against the SentencePiece model loaded by OpenPI or FlashRT and keeps that
tokenizer for subsequent prompts. Moving the same model to a new path is fine.

If the tokenizer digest is missing or mismatched, verify the original
tokenizer and regenerate the bundle with the
[calibration and fitting commands](#fit-a-bundle). Standard Fused inference
needs no Lite bundle.
The repository contains neither the checkpoint nor a fitted bundle.

```python
import os
import numpy as np
import flash_rt

with np.load("examples/thor/assets/pi05_libero.npz", allow_pickle=False) as f:
    frames = [
        {"image": f[f"img_{i}"], "wrist_image": f[f"wrist_{i}"]}
        for i in range(int(f["n"]))
    ]

model = flash_rt.load_model(os.environ["CK"], config="pi05", pi05_lite=os.environ["LITE"])
model.set_prompt("pick up the black bowl and place it on the plate")
model.calibrate(frames)
actions = model.predict(frames[0])
assert actions.shape == (10, 7) and np.isfinite(actions).all()
```

The eight bundled frames calibrate activation gains for this example. Use
representative frames for your environment. To include state in the prompt,
pass `state=s` to every `model.predict` call. Normalize the eight raw state
values as `s = 2 * (raw - q01) / (q99 - q01 + 1e-6) - 1` using the checkpoint's
state quantiles. Omitting state switches back to text only.

The direct `Pi05TorchFrontendRtxFusedNvfp4` constructor also accepts
`pi05_lite=directory`. For a bundle at `<checkpoint>/lite`, an alternative
is to set `FLASHRT_PI05_KERNEL_MODE=lite` and call
`flash_rt.load_model(checkpoint, config="pi05", use_fp4=True)`.

## Fit a bundle

Use the original FP32 LIBERO checkpoint and a fresh directory. Calibration
samples the training split without a simulator. Each of the 40 tasks
contributes five demonstrations, with one observation per quarter of
each demonstration. The sampler excludes the eight episodes that contain
the examples used for activation calibration.

```bash
export RUN=/path/to/fresh-fit
python -m pip install pyarrow "Pillow>=9.1" huggingface_hub
python tools/reproduce_pi05_lite.py --stage cal --out "$RUN"
python tools/reproduce_pi05_lite.py --stage fit --checkpoint "$CK" --out "$RUN"
export LITE="$RUN/lite"
```

Keep `observations.npz`, `observations.json` and `sample-index.csv` together
in `$RUN/recordings`. The archive contains camera pairs, raw states, prompts
and the training task, episode and frame indices. The FP32 teacher generates
the target actions. The runner fits the patch selector, compact FFNs and
correction heads in order. See the [sampling and verification details](pi05_lite_reproduction.md#rebuild-and-verify-the-bundle-only)
for the pinned dataset and checksums.

## Check inference

```bash
export PI05_LIBERO_PYTORCH_CHECKPOINT="$CK" PI05_LITE_DIR="$LITE"
python -m pytest -q tests/test_pi05_lite*.py tests/test_pi05_rtx_fused_nvfp4.py \
  tests/test_pi05_fused_adaptive.py tests/test_pi05_adaptive_readout.py
for mode in no-state-prompt state-in-prompt; do
  python tools/bench_pi05_e2e.py --checkpoint "$CK" --observations examples/thor/assets/pi05_libero.npz \
    --kernel-mode lite --lite-dir "$LITE" --"$mode" --output "lite-$mode.json"
done
```

## Accuracy and latency

We measured single-request latency on RTX 5090 from the two images in
host memory to the actions returned to the host. Each value is the median of
three rounds of 4,800 text-only or 1,200 state-prompt requests per round.

| State in prompt | OpenPI FP32 P50 | Fused P50 | Lite P50 | P90 relative L2 vs OpenPI FP32, Fused → Lite |
|---|---:|---:|---:|---:|
| No | 237.943 ms | 4.070 ms | 2.524 ms | 4.56% → 5.02% |
| Yes | 248.580 ms | 4.684 ms | 2.911 ms | 5.44% → 5.92% |

The action errors cover 14,400 and 3,600 regular replay chunks with
matched noise. OpenPI ran in eager FP32 with ten denoising steps.

### Closed-loop success

For each prompt mode, we ran all 50 starts per task in each of the four
suites. Each policy replanned every five actions. The 2,000 starts include
all 600 replay starts. Each suite accounts for one quarter of the total.

| State in prompt | Suite | Starts | OpenPI FP32 | `fused` | `lite` |
|---|---|---:|---:|---:|---:|
| No | LIBERO-10 | 500 | 466 (93.20%) | 465 (93.00%) | 463 (92.60%) |
| No | Spatial | 500 | 487 (97.40%) | 492 (98.40%) | 492 (98.40%) |
| No | Object | 500 | 497 (99.40%) | 492 (98.40%) | 497 (99.40%) |
| No | Goal | 500 | 487 (97.40%) | 491 (98.20%) | 481 (96.20%) |
| No | Overall | 2,000 | 1,937 (96.85%) | 1,940 (97.00%) | 1,933 (96.65%) |
| Yes | LIBERO-10 | 500 | 443 (88.60%) | 459 (91.80%) | 455 (91.00%) |
| Yes | Spatial | 500 | 489 (97.80%) | 483 (96.60%) | 482 (96.40%) |
| Yes | Object | 500 | 495 (99.00%) | 492 (98.40%) | 488 (97.60%) |
| Yes | Goal | 500 | 460 (92.00%) | 475 (95.00%) | 462 (92.40%) |
| Yes | Overall | 2,000 | 1,887 (94.35%) | 1,909 (95.45%) | 1,887 (94.35%) |

The following differences use percentage points. The paired 95% intervals
come from 30,000 bootstrap draws stratified by suite and task.

| State in prompt | Lite − OpenPI FP32 | Lite − Fused |
|---|---:|---:|
| No | -0.20 [-1.10, +0.70] | -0.35 [-1.25, +0.55] |
| Yes | +0.00 [-1.20, +1.15] | -1.10 [-2.20, +0.00] |

Calibration covers all 40 tasks. These results describe simulation on
familiar tasks. Follow the
[protocol and controls](pi05_lite_reproduction.md#libero-10-and-openpi-fp32-controls)
to extend the default three-suite run and write `FULL_CLOSED.md`.
