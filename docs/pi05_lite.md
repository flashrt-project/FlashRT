# Pi0.5 Lite on RTX 5090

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
covers environment setup, recording, fitting, paired timing, OpenPI action
comparisons and closed-loop evaluation. The command below runs all stages
from the repository root after the build and environment setup.

```bash
python tools/reproduce_pi05_lite.py --checkpoint "$CK" --out "$RUN" \
  --libero-root "$LIBERO_ROOT" --sim-python "$SIM_PYTHON" \
  --openpi-python "$OPENPI_PYTHON" --jobs 8
export LITE="$RUN/lite"
```

The runner creates the observations from fresh Fused rollouts. It needs
no existing recording, Lite weights, teacher targets or evaluation traces.
See `$RUN/RESULTS.md` for the verified results.

## Run a fitted bundle

`$LITE` must contain `lite.pt`, `heads/readout.npz` and `heads/manifest.json`.
The manifest binds the two heads to the compact weights, checkpoint,
normalization data and PaliGemma tokenizer. Lite checks `tokenizer_sha256`
against the SentencePiece model loaded by OpenPI or FlashRT and keeps that
tokenizer for subsequent prompts. Moving the same model to a new path is fine.

If an older manifest lacks the digest, restore it from the original fit's
verified tokenizer record or rerun [the head fitting step](#fit-a-bundle)
with the original inputs and a fresh output directory. A mismatch requires
the tokenizer used for fitting. Standard Fused inference needs no Lite bundle.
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

Use a fresh output directory, the FP32 LIBERO checkpoint with
`model.safetensors` and `assets/physical-intelligence/libero/norm_stats.json`,
and a LIBERO-10 calibration recording. The commands below require at
least 640 observations for patch scoring. The reference recording had 796.
The eight example frames alone cannot fit the model.

| NPZ field | Shape | Contents |
|---|---|---|
| `images` | `[N, 2, 224, 224, 3]` | uint8 RGB, front then wrist |
| `states` | `[N, 8]` | Finite raw numeric state values |
| `prompts` | `[N]` | NumPy Unicode strings |
| `task`, `episode`, `query` | Each `[N]` | Integer task, initial state and nonnegative query index |

Use all 80 combinations of tasks 0–9 and episodes 4, 6, 8, 10, 12, 16, 18
and 20, with no other starts. Each `(task, episode, query)` must be unique.
The calibration stage extracts these six fields from `recordings/cal.npz`
into `recordings/observations.npz`. For an existing recording, skip the
collection command and run
`python tools/prepare_pi05_lite.py /path/to/cal.npz "$WORK/observations.npz"`
and use that file below in place of `"$WORK/recordings/observations.npz"`.
The FP32 teacher produces targets for both prompt modes and scores the
visual patches. Fit the patch
selector, compact FFNs and correction heads in that order.

```bash
export WORK=/path/to/fresh-fit
mkdir -p "$WORK" "$LITE"
python tools/reproduce_pi05_lite.py --stage cal --checkpoint "$CK" --out "$WORK" \
  --libero-root "$LIBERO_ROOT" --sim-python "$SIM_PYTHON" --jobs 8
python tools/pi05_lite_teacher.py --checkpoint "$CK" --observations "$WORK/recordings/observations.npz" \
  --out "$WORK/teacher" --count 640 --probes 3
python tools/fit_pi05_selector.py --checkpoint "$CK" --observations "$WORK/recordings/observations.npz" \
  --sensitivity "$WORK/teacher/sensitivity.npz" --out "$WORK/select" --frames 256
python tools/fit_pi05_lite.py --checkpoint "$CK" --rows "$WORK/select/rows.pt" \
  --frames "$WORK/select/frames.pt" --out "$LITE/lite.pt" \
  --limit 192 --max-rows 16384 --target fp32 --ridge 0.03 0.3 2.0
python tools/fit_pi05_lite_heads.py --checkpoint "$CK" --observations "$WORK/recordings/observations.npz" \
  --teacher "$WORK/teacher" --store "$LITE/lite.pt" --out "$LITE/heads"
```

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

Earlier same-card tests of this policy used an RTX 5090 with driver
595.99.02. The table compares upstream Fused (`28cd2c8`) with Lite. Latency
is the median of three host P50s from paired images in memory to physical
actions, with 4,800 text-only and 1,200 state-prompt requests per round.
The eight-frame check above uses different inputs.

| Prompt | Fused → Lite P50 | P90 relative L2 vs OpenPI FP32 | LIBERO successes per 1,200 starts |
|---|---:|---:|---:|
| Text only | 3.928 → 2.442 ms | 4.56% → 5.08% | 1,180 → 1,181 |
| Text and state | 4.466 → 2.778 ms | 5.44% → 5.97% | 1,160 → 1,155 |

The error measurements cover 14,400 and 3,600 regular action blocks respectively.
The simulations used paired starts in LIBERO Spatial, Object and Goal, with
replanning every five actions. Both paired 95% intervals for the success
rate difference included zero. These results do not establish equivalent
accuracy. No physical robot was tested. Check motion and gripper transitions
on your target tasks before deployment.
