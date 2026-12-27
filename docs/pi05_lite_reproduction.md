# Rebuild and evaluate Pi0.5 Lite

Run the uncompressed `fused` policy in LIBERO to collect observations, fit a
new Lite bundle, then compare `fused` and `lite` on the same replay inputs and
the same held-out simulator starts. The reference for action error is
OpenPI in FP32. The runner keeps generated weights and raw data under the
output directory.

## Inputs

- The OpenPI `pi05_libero` checkpoint converted to PyTorch in **FP32**.
  `$CK` must contain `model.safetensors` and
  `assets/physical-intelligence/libero/norm_stats.json`. For the original Orbax
  weights, see the conversion step below.
- The PaliGemma SentencePiece model used by Pi0.5. Set
  `FLASH_RT_PALIGEMMA_TOKENIZER` to its path. The public tokenizer is available
  separately from the checkpoint. The command below downloads it if needed.
- The [LIBERO benchmark](https://github.com/Lifelong-Robot-Learning/LIBERO)
  with its task definitions, official initial states, simulator code and assets.
  The runner generates trajectories with the policy under test. Downloading
  the demonstration HDF5 or LeRobot files alone does not supply the simulator.
  No pre-recorded trajectories or proprietary calibration data are required.

## Environments

Use Linux on SM120. The reference run used an RTX 5090, CUDA 13.2, PyTorch
2.12.0a0 in NGC 26.05 and CUTLASS 4.4.2. Build the two targets in the
[Lite build instructions](pi05_lite.md#build) and keep the repository's
eight activation-calibration frames at `examples/thor/assets/pi05_libero.npz`.
Run all commands from the FlashRT checkout. Use a directory outside the
checkout for the recordings and the environments.

```bash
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

**Simulator.** Use Python 3.10, the CPU build of PyTorch, and OSMesa.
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

After the FlashRT build and simulator setup, run these commands with the
FlashRT interpreter. They stop after fitting. This path needs no OpenPI
reference installation and runs no evaluation.

```bash
python tools/reproduce_pi05_lite.py --stage cal --checkpoint "$CK" --out "$RUN" \
  --libero-root "$LIBERO_ROOT" --sim-python "$SIM_PYTHON" --jobs 8
python tools/reproduce_pi05_lite.py --stage fit --checkpoint "$CK" --out "$RUN"
checksums="$PWD/tools/pi05_lite_fit/bundle.sha256"
(cd "$RUN" && sha256sum --check "$checksums")
```

The [checksums](../tools/pi05_lite_fit/bundle.sha256) cover the reference run
on the RTX 5090. The reference `model.safetensors` had SHA-256
`ebd56fb5f295a0432aad50516e1c6346b9568a12a1ac0179c9f7a61aa9720159`.
The simulator wrote `cal.npz` with Python 3.10.22 and NumPy
1.24.4. The fitting environment used Python 3.12.3, NumPy 2.1.0 and zlib 1.3.
The calibration stage runs [prepare_pi05_lite.py](../tools/prepare_pi05_lite.py)
in that environment to extract the six fields in `observations.npz`. The
teacher reads only these fields and embeds the hash of the archive. Check
`recordings/observations.json` for individual array digests if a Python or
zlib version changes the ZIP headers or compression.

To continue with evaluation, set up OpenPI and run the stages from `replay`
through `report` in order. Use a fresh output directory for a full run.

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

Increase `--jobs` for more CPU simulators if memory and cores permit.
The GPU still runs one observation at a time. Run the timing stage on an
idle card. To inspect the commands first, append `--dry-run`. To check
the environments alone, append `--stage check`.

| Stage | Output under `$RUN` | What runs |
|---|---|---|
| `cal` | `recordings/cal.npz`, `recordings/observations.npz` | 80 LIBERO-10 starts, text-only Fused policy |
| `fit` | `fit/`, `lite/lite.pt`, `lite/heads/` | FP32 teacher, patch scores, compressed FFNs and both short-path readouts |
| `replay` | `recordings/replay.npz` | 600 further Fused episodes across four suites |
| `reference` | `openpi.npz` | Independent OpenPI PyTorch actions from the recorded observations and noise |
| `evaluate` | `eval/summary.json`, `eval/latency.npz`, `eval/predictions.npz` | Three timing rounds and paired action errors for both policies |
| `closed` | `closed/{plain,state}/` | 1,200 starts × two policies × two prompt modes |
| `report` | `RESULTS.md` | Check provenance and recompute the main comparisons from saved results |

Append `--stage NAME` to run one stage. To recover after an interruption,
run the same command with `--stage cal --resume`, `--stage replay --resume`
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

The simulator uses the 256 × 256 front and wrist views, reverses both image
axes and resizes each view to 224 × 224 with Pillow bilinear sampling. It
settles for ten steps and executes five of the ten predicted actions before
replanning. By default it renders only the frames needed for the next
prediction. Use `--render-all` to render intermediate steps too. Physics runs
at every step. Each episode stops at success or at its action limit.

| Suite | Calibration initial states per task | Replay initial states per task | Closed-loop initial states per task | Action limit |
|---|---|---|---|---:|
| LIBERO-10 | 4, 6, 8, 10, 12, 16, 18, 20 | 30 disjoint starts in [collect.py](../tools/pi05_lite_fit/collect.py) | Excluded | 520 |
| Spatial | None | 2, 7, …, 47 | Remaining 40 of 50 | 220 |
| Object | None | 2, 7, …, 47 | Remaining 40 of 50 | 280 |
| Goal | None | 2, 7, …, 47 | Remaining 40 of 50 | 300 |

Each suite has ten tasks. The collector takes eight evenly spaced queries per
episode when available. It adds up to two extra gripper-transition queries for
LIBERO-10 and one for each transfer episode. The selection and merge order are
independent of worker completion order. The reference run had 796 calibration
frames and 5,660 replay frames. Other renderers, simulator versions,
checkpoint conversions or tokenizers can change the trajectories.

The replay archive combines six cohorts in a fixed order. It stores the
original rollout noise and regenerates the additional draws from the suite,
task, episode and query indices. `recordings/replay.json` records the archive
and array digests. For comparisons with separate recordings, check the
ordered frames and noise draws for each cohort.

The fit uses 640 observations and three probes per observation for patch
scoring. The selector exports 256 frames. The FFN fit uses the first 192,
with at most 16,384 rows. The readouts use low-risk examples from the
calibration split. The replay and closed-loop splits never train the model.

The independent reference uses the same images, prompt tokens and noise as
the two candidates, with TF32 and autocast disabled. Replay uses four noise
draws per LIBERO-10 observation and two per transfer observation. The state
comparison uses regular queries at offsets 0 and 4 of each episode. Extra
transition queries are reported separately. Relative L2 divides the norm
of the difference over all 70 physical action values by the FP32 norm.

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

## Separate containers

`--policy-launcher` and `--openpi-launcher` accept executable wrappers. Each
receives a Python command as separate arguments, starting with `python`.
Mount the checkout and output directory in both environments, preserve
the relative working directory and forward the tokenizer variable. Use
paths visible to the corresponding interpreter. The policy and simulator
communicate through a private Unix socket under the checkout. No network
service is required.
