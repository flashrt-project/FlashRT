# Rebuild and evaluate Pi0.5 Lite

Calibrate Pi0.5 Lite with 800 observations sampled from the LIBERO training
split. The FP32 teacher supplies targets for fitting the Lite weights.
Use LIBERO simulation for replay and closed-loop evaluation. The two
FlashRT policies share the same replay inputs and simulator starts.
OpenPI FP32 provides the reference actions.

## Inputs

- The pinned [LIBERO training split](https://huggingface.co/datasets/physical-intelligence/libero/tree/a4336d589d589045d1c56423ffdf3b88a0e19b1f).
  The runner downloads the required files unless you pass `--dataset`.
- The OpenPI `pi05_libero` checkpoint converted to PyTorch in **FP32**.
  `$CK` must contain `model.safetensors` and
  `assets/physical-intelligence/libero/norm_stats.json`. For the original Orbax
  weights, see the conversion step below.
- The PaliGemma SentencePiece model used by Pi0.5. Set
  `FLASH_RT_PALIGEMMA_TOKENIZER` to its path. The public tokenizer is available
  separately from the checkpoint. The command below downloads it if needed.
- The [LIBERO benchmark](https://github.com/Lifelong-Robot-Learning/LIBERO)
  with its task definitions, official initial states, simulator code and assets.
  Only the evaluation stages need the simulator and the OpenPI reference
  installation. You can build a Lite bundle without either of them.

## Environments

Use Linux on [SM120](pi05_lite.md#build) or [Jetson AGX Thor](pi05_lite_thor.md#build).
The original run used an RTX 5090, CUDA 13.2, PyTorch 2.12.0a0 in NGC 26.05
and CUTLASS 4.4.2. On Thor, pass `--use-fa4` to the `check` and `fit`
stages; see [Pi0.5 Lite on Jetson AGX Thor](pi05_lite_thor.md) for the Thor
build, closed-loop runs and measurements. Keep the repository's eight
activation-calibration frames at `examples/thor/assets/pi05_libero.npz`.
Run all commands from the FlashRT checkout. Use a directory outside the
checkout for the recordings and the environments. Install the training
data dependencies in the interpreter that runs `reproduce_pi05_lite.py`.
Only automatic downloads require `huggingface_hub`.

```bash
python -m pip install pyarrow "Pillow>=9.1" huggingface_hub
export CK=/path/to/pi05_libero_pytorch_fp32
export LAB=/path/to/lite-experiment
export RUN="$LAB/run"
export LIBERO_ROOT="$LAB/LIBERO"
export SIM_PYTHON="$LAB/sim/bin/python"
export OPENPI_PYTHON="$LAB/reference/openpi-venv/bin/python"
export FLASH_RT_PALIGEMMA_TOKENIZER="$LAB/paligemma_tokenizer.model"
mkdir -p "$LAB"
if [ ! -s "$FLASH_RT_PALIGEMMA_TOKENIZER" ]; then
  curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
    -o "$FLASH_RT_PALIGEMMA_TOKENIZER"
fi
```

**Optional checkpoint conversion.** For an Orbax checkpoint, use the
OpenPI environment and point `ORBAX` to the directory containing `params/`.
Choose a fresh `CK` for conversion. Make sure the original normalization
statistics are present even if the converter skips the assets directory.

```bash
export ORBAX=/path/to/pi05_libero
export OPENPI_ROOT=/path/to/openpi
python "$OPENPI_ROOT/examples/convert_jax_model_to_pytorch.py" \
  --config-name pi05_libero --checkpoint-dir "$ORBAX" \
  --output-path "$CK" --precision float32
stats=assets/physical-intelligence/libero/norm_stats.json
if [ -f "$ORBAX/$stats" ]; then
  install -D -m 644 "$ORBAX/$stats" "$CK/$stats"
fi
test -s "$CK/$stats"
```

**Simulator.** Skip this setup when building the bundle without evaluation.
Use Python 3.10, the CPU build of PyTorch, and OSMesa.
On Ubuntu install `libosmesa6` and `libgl1`. The following checkout is the
LIBERO revision pinned by OpenPI in the experiment. If you already have
it, point `LIBERO_ROOT` to the existing checkout.

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_ROOT"
git -C "$LIBERO_ROOT" checkout --detach f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
python3.10 -m venv "$LAB/sim"
"$SIM_PYTHON" -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
"$SIM_PYTHON" -m pip install -r tools/pi05_lite_fit/requirements-sim.txt
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
ulimit -Sn 4096
```

## Rebuild and verify the bundle only

Start with an empty `RUN`. The `cal` stage reads the pinned
[LIBERO training split](https://huggingface.co/datasets/physical-intelligence/libero/tree/a4336d589d589045d1c56423ffdf3b88a0e19b1f).
It runs on CPU and requires no model, tokenizer or simulator. The `fit`
stage uses FlashRT on the evaluation GPU (SM120 or SM110). To use FA4 on
Thor, append `--use-fa4` to the `fit` command.

```bash
python tools/reproduce_pi05_lite.py --stage cal --out "$RUN"
python tools/reproduce_pi05_lite.py --stage fit --checkpoint "$CK" --out "$RUN"
```

For the original RTX 5090 configuration, verify the reference files with
the [checksum list](../tools/pi05_lite_fit/bundle.sha256).

```bash
checksums="$PWD/tools/pi05_lite_fit/bundle.sha256"
(cd "$RUN" && sha256sum --check "$checksums")
```

By default the [sampler](../tools/prepare_pi05_lite_demos.py) fetches
the metadata and 200 selected Parquet files through Hugging Face Hub.
For offline sampling, add `--dataset /path/to/libero` to the `cal` command.
Point it at the dataset root containing `meta/` and `data/`. The separate
`--libero-root` option points to the simulator checkout for evaluation.

Calibration writes `observations.npz`, `observations.json` and
`sample-index.csv` under `$RUN/recordings`. The fit verifies the dataset
revision, sample order, episode split and file digests before computing
teacher targets. Start a fresh run if the directory contains calibration
data from an earlier version. The sampler reads images, raw state and
identifiers, with the prompt from the episode metadata. It never reads
recorded actions. Both camera views are already upright. The sampler
resizes them from 256 × 256 to 224 × 224 using Pillow bilinear sampling.

For each of the 40 tasks, the sampler picks five demonstrations, one per
length quintile. It takes one frame per quarter of each demonstration.
Together the 20 frames cover all 20 equal intervals of task progress.
This gives 800 observations, 200 per suite. The sampler excludes the
eight episodes containing the bundled examples. Fused and Lite use
the eight example frames to calibrate activations.

- `validation_episodes` selects one of the five demonstrations per task for
  selector and FFN tuning. The readouts can use low-risk examples from all
  800 observations.
- `reserved_episodes` lists a separate demonstration per task. These 40
  episodes stay outside the 800 observations and all fitting stages.
  The reported evaluations use simulator trajectories, so they do not
  use these reserved demonstrations either.

With the pinned sampler, the 640 scoring observations split into 520 for
fitting and 120 for tuning. Of the first 192 observations used for the
FFNs, 152 are for fitting and 40 for tuning. The FFNs estimate internal
gains on the first eight of those 152 fit observations. These are separate
from the eight examples used by the inference pipeline.

The [checksums](../tools/pi05_lite_fit/bundle.sha256) cover the calibration
files, teacher targets, selector outputs and Lite bundle of the original
RTX 5090 run. Use these checksums only for that reference run. A fresh
Thor fit uses native activations and can produce different trajectories
and weights. The reference `model.safetensors` has SHA-256
`ebd56fb5f295a0432aad50516e1c6346b9568a12a1ac0179c9f7a61aa9720159`.
The reference sampler used Python 3.12.3, NumPy 2.1.0, PyArrow 24.0.0,
Pillow 12.2.0 and zlib 1.3 on Linux. Image decoders or archive formats can
change file digests. Compare the CSV and the six `fields_sha256` entries
in `observations.json` to check whether the input arrays changed.

To evaluate an existing bundle, set up the simulator and OpenPI and run
the individual stages from `replay` through `report` in order. Use a fresh
output directory for a full run.

## OpenPI for evaluation

Keep the patched Transformers installation separate from the
FlashRT environment. Use the repository's [reference environment
installer](../docker/install-reference.sh) in the CUDA development environment,
or set `OPENPI_PYTHON` to an existing OpenPI interpreter. The original
reference used OpenPI `215abfb217dbac7d5f1273282331b9b1866c0479` and its
Transformers 4.53.2 replacements. To pin this revision, update only the
dedicated clone that the installer creates and refresh its replacements.

```bash
bash docker/install-reference.sh "$LAB/reference" openpi
git -C "$LAB/reference/openpi" fetch --depth 1 origin 215abfb217dbac7d5f1273282331b9b1866c0479
git -C "$LAB/reference/openpi" checkout --detach FETCH_HEAD
site=$("$OPENPI_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
cp -R "$LAB/reference/openpi/src/openpi/models_pytorch/transformers_replace/." "$site/transformers/"
```

## Full run

Use the FlashRT interpreter for the driver. The default command first checks
the simulator, weights, tokenizer, compiled operators and OpenPI imports.
The input checkpoint is read-only. Choose a fresh output directory.

```bash
python tools/reproduce_pi05_lite.py --checkpoint "$CK" --out "$RUN" \
  --libero-root "$LIBERO_ROOT" --sim-python "$SIM_PYTHON" \
  --openpi-python "$OPENPI_PYTHON" --jobs 8
```

The full run uses the same training sampler as `--stage cal`. Add
`--dataset /path/to/libero` to read local training data. Omit `--dataset`
for individual stages other than `cal`, including `check` and resumed runs.

Increase `--jobs` for more CPU simulators if memory and cores permit.
The GPU still runs one observation at a time. Run the timing stage on an
idle card. To inspect the commands first, append `--dry-run`. To check
the environments alone, append `--stage check`.

| Stage | Output under `$RUN` | What runs |
|---|---|---|
| `cal` | `recordings/observations.npz`, JSON manifest and CSV index | 800 training observations, 20 per task |
| `fit` | `fit/`, `lite/lite.pt`, `lite/heads/` | FP32 teacher, patch scores, compressed FFNs and both short-path readouts |
| `replay` | `recordings/replay.npz` | 600 Fused episodes across four suites |
| `reference` | `openpi.npz` | Independent OpenPI PyTorch actions from the recorded observations and noise |
| `evaluate` | `eval/summary.json`, `eval/latency.npz`, `eval/predictions.npz` | Three timing rounds and paired action errors for both policies |
| `closed` | `closed/{plain,state}/` | 1,200 starts × two policies × two prompt modes |
| `report` | `RESULTS.md` | Check provenance and recompute the main comparisons from saved results |

Append `--stage NAME` to run one stage. To recover after an interruption,
run the same command with `--stage replay --resume`
or `--stage closed --resume`. These stages validate completed episodes before
reusing them. The OpenPI reference resumes automatically from its partial
file. Fit and timing write new files only. Move incomplete fit or timing
outputs aside before retrying the affected stage. Run each remaining stage
in table order. To recompute just the final report, use
`python tools/pi05_lite_fit/report.py --out "$RUN"`.

For a check without a separate OpenPI environment, replace
`--openpi-python "$OPENPI_PYTHON"` with `--reference teacher`. This uses
the in-tree dense FP32 teacher. The report identifies the reference.
Use independent OpenPI for comparisons with the published action errors.

## Protocol

Calibration uses training demonstrations for all 40 tasks. The table
lists simulator starts for evaluation only. These results measure
performance on familiar tasks.

The simulator uses the 256 × 256 front and wrist views, reverses both image
axes and resizes each view to 224 × 224 with Pillow bilinear sampling. It
settles for ten steps and executes five of the ten predicted actions before
replanning. By default it renders only the frames needed for the next
prediction. Use `--render-all` to render intermediate steps too. Physics runs
at every step. Each episode stops at success or at its action limit.

| Suite | Replay initial states per task | Closed-loop initial states per task | Action limit |
|---|---|---|---:|
| LIBERO-10 | 30 starts in [collect.py](../tools/pi05_lite_fit/collect.py) | 0–49 in the separate run | 520 |
| Spatial | 2, 7, …, 47 | 40 by default, 0–49 for the full run | 220 |
| Object | 2, 7, …, 47 | 40 by default, 0–49 for the full run | 280 |
| Goal | 2, 7, …, 47 | 40 by default, 0–49 for the full run | 300 |

Each suite has ten tasks. The collector takes eight evenly spaced queries per
episode when available. It adds up to two extra gripper-transition queries for
LIBERO-10 and one for each transfer episode. The selection and merge order are
independent of worker completion order. The reference run produced
5,660 replay frames. Other renderers, simulator versions,
checkpoint conversions or tokenizers can change the trajectories.

The replay archive combines six cohorts in a fixed order. It stores the
original rollout noise and regenerates the additional draws from the suite,
task, episode and query indices. `recordings/replay.json` records the archive
and array digests. For comparisons with separate recordings, check the
ordered frames and noise draws for each cohort.

The `evaluate` stage writes pooled metrics to `eval/summary.json` and
the paired action chunks to `eval/predictions.npz`. The `report` stage also
writes a per-suite breakdown in `RESULTS.md`.

The fit uses 640 observations and three probes per observation for patch
scoring. Keep the selector outputs `rows.pt`, `frames.pt` and `metrics.json`
together. The FFN stage checks both file digests against the selector
metrics. The readout stage checks that the teacher and compact weights
use the same demonstration manifest. The selector exports 256 frames.
The FFN fit uses the first 192, with at most 16,384 rows. The readouts use low-risk examples from the
calibration split. The replay and closed-loop splits never train the model.

The independent reference uses the same images, prompt tokens and noise as
the two candidates, with TF32 and autocast disabled. Replay uses four noise
draws per LIBERO-10 observation and two per transfer observation. The state
comparison uses regular queries at offsets 0 and 4 of each episode. Extra
transition queries are reported separately. Relative L2 divides the norm
of the difference over all 70 physical action values by the FP32 norm.
The report breaks down regular replay errors by suite.
LIBERO-10 accounts for two thirds of the regular replay chunks and one
quarter of the demonstration samples. The overall p90 pools the chunks
before computing the percentile.

Latency starts with both images in host memory and ends with the actions
in host memory. It includes state normalization and tokenization when the
state is present, noise generation, transfers and synchronization. Each
percentile is the median of three rounds after 30 warmup calls. The two
policies receive the same input order and noise stream. The eight-frame
[example benchmark](pi05_lite.md#check-inference) uses different inputs.

Closed-loop episodes use matching initial states and indexed noise. Later
observations depend on each policy's own actions. Success-rate intervals
use 30,000 paired bootstrap draws stratified by suite and task. The report
covers simulation only.

## LIBERO-10 and OpenPI FP32 controls

These checks use the same run, including its completed
`closed` stage, `recordings/replay.npz` and independent `openpi.npz`.
Set `RUN` to that directory. Use the same checkpoint, tokenizer, simulator,
Torch and CUDA versions for all policies. The commands assume separate
interpreters on the same host. The simulator never imports the GPU policy.

**All 2,000 starts.** Each of the four suites has ten tasks with 50
official starts per task. The default `closed` stage covers 40 starts per
task on Spatial, Object and Goal. Copy its results to a fresh directory
and extend that copy to 50. The sampler appends IDs 2, 7, …, 47 for each
task, retaining the first 1,200 entries in exactly the same order.
`--resume` verifies each stored episode and the policy and simulator
signatures before using it. Run LIBERO-10 in its own directory.

```bash
export LIBERO_CONFIG_PATH="$RUN/.libero"
export PYTHONPATH="$LIBERO_ROOT:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PI05_LITE_POLICY_PYTHON="$(command -v python)"
mkdir "$RUN/closed-all"
cp -R "$RUN/closed/plain" "$RUN/closed/state" "$RUN/closed-all/"
"$SIM_PYTHON" tools/pi05_lite_fit/closed_loop.py --checkpoint "$CK" \
  --lite-dir "$RUN/lite" --out "$RUN/closed-all" --jobs 32 \
  --suite all --per-task 50 --mode both --resume
"$SIM_PYTHON" tools/pi05_lite_fit/closed_loop.py --checkpoint "$CK" \
  --lite-dir "$RUN/lite" --out "$RUN/closed-ten" --jobs 32 \
  --suite libero_10 --per-task 50 --mode both --resume
```

If you already have results under `closed-all` or `closed-ten`, skip
the directory setup and rerun the corresponding command with `--resume`.
Use the same checkout and environment that generated the cached runs.
If their signatures differ, start in a fresh directory.

**Official OpenPI policy.** Use the same FP32 checkpoint with the OpenPI
environment described above. The policy calls `PI0Pytorch.sample_actions`
with ten denoising steps, without compilation, autocast or TF32. The
text-only prompt matches the checkpoint's deployment setting. The second
mode inserts the normalized state in the prompt for comparison. It uses
the same model and tokenizer.

```bash
export JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 NVIDIA_TF32_OVERRIDE=0
export PI05_LITE_POLICY_PYTHON="$OPENPI_PYTHON"
for suite in libero_10 all; do
  paired="$RUN/closed-all"
  if [ "$suite" = libero_10 ]; then paired="$RUN/closed-ten"; fi
  "$SIM_PYTHON" tools/pi05_lite_fit/openpi_closed.py --checkpoint "$CK" \
    --paired "$paired" --out "$RUN/openpi-$suite" --suite "$suite" \
    --mode both --jobs 32 --openpi-batch 16 --per-task 50 --resume
done
```

Here `all` selects the same three suites as the default `closed` stage.
The control checks the paired runs and starts a new simulation for OpenPI.
Every policy receives the same initial state, first camera pair, prompt and
indexed noise. Subsequent observations follow each policy's own actions.
The output for each prompt mode includes `pairs.csv` and `summary.json`.
Append `--resume` to validate and reuse completed episodes or `--report-only`
to check saved results. Keep the two output directories separate.

OpenPI can group requests from up to 16 independent simulations per call.
Batch size depends on worker readiness. Small changes in floating-point
rounding can affect later steps of a rollout. The default
`--openpi-batch 1` executes only one request per call.

**Four-suite report.** Run this after both paired comparisons finish.
It reads the per-episode files, checks their protocols and matches the
first observations. It writes the per-suite and overall success rates and
paired intervals to `FULL_CLOSED.md` without replacing `RESULTS.md`.

```bash
python tools/pi05_lite_fit/report.py --out "$RUN" --full-closed
```

Each prompt mode contributes 2,000 paired starts. Sum successes across
the four suites and divide by 2,000. Because every suite contributes 500
starts, this is also the unweighted mean of the four suite rates.
All 600 starts used in replay appear in these counts, including the 300
added to Spatial, Object and Goal. Each policy runs its own closed loop.
All policies ran on the same 40 tasks covered by the calibration data.

**Single-request latency.** Run these commands on an idle GPU. The script
first checks eight regular requests per mode against the FP32 reference
with explicit noise. Timed calls include native noise generation. Their
random streams can differ between OpenPI and FlashRT. Each round has 30
warmups and uses the same regular observations in the same order.

```bash
for mode in plain state; do
  "$OPENPI_PYTHON" tools/pi05_lite_fit/time_openpi.py --checkpoint "$CK" \
    --tokenizer "$FLASH_RT_PALIGEMMA_TOKENIZER" --mode "$mode" \
    --observations "$RUN/recordings/replay.npz" --reference-file "$RUN/openpi.npz" \
    --out "$RUN/openpi-timing" --rounds 3 --warmup 30
done
```

## Separate containers

`--policy-launcher` and `--openpi-launcher` accept executable wrappers. Each
receives a Python command as separate arguments, starting with `python`.
Mount the checkout and output directory in both environments, preserve
the relative working directory and forward the tokenizer variable. Use
paths visible to the corresponding interpreter. The policy and simulator
communicate through a private Unix socket under the checkout. No network
service is required.
