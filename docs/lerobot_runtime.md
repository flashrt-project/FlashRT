# Run LeRobot policies with FlashRT

FlashRT adds a runtime named `flashrt` to [LeRobot](https://github.com/huggingface/lerobot). With
`--policy.runtime=flashrt`, FlashRT's native GPU pipelines compute the policy's action chunks. The checkpoint, the
processors, the action queue, the robot and the commands stay LeRobot's.

- **Nine policies:** π0.5, GR00T N1.7, π0, π0-FAST, X-VLA, VLA-JEPA, LaWAM, MolmoAct2 and DM05.
- **From desktop to robot:** GeForce RTX 50 and 40 series, L40S and L4, H100 and H200, A100 and A800, Jetson AGX Thor.
- **Fast:** on an RTX 5090 with two cameras, GR00T N1.7 computes a chunk in 3.5 ms (LeRobot: 59.8 ms, compiled
  47.3 ms) and π0.5 a chunk of 50 actions in 5.8 ms (LeRobot: 99.9 ms, compiled 36.3 ms), of 10 in 4.4 ms.
- **Your checkpoints as they are:** fine-tuned weights, LoRA adapters, your cameras, chunk size and denoising steps.

[Quick start](#quick-start) · [Policies and hardware](#policies-and-hardware) · [Precision](#choose-a-precision) ·
[Rollout, server, Python](#ways-to-run-it) · [Options](#options) · [Fine-tuned policies](#fine-tuned-policies) ·
[Native kernels](#native-kernels) · [Performance](#performance) · [What comes next](#updates-and-what-comes-next) ·
[Troubleshooting](#troubleshooting)

## Quick start

You need Linux, Python 3.12 or newer, PyTorch with CUDA, and a LeRobot that has `--policy.runtime`.

### 1. Install

In the environment you run LeRobot from:

```bash
pip install "flash-rt[hub,build]"
python -c "from lerobot.policies.runtime import available_runtimes; print(sorted(available_runtimes()))"
```

The second command prints `['flashrt']`. `hub` downloads prebuilt kernels, `build` compiles them on your machine where
there are no prebuilt ones yet ([Native kernels](#native-kernels)). On a Jetson AGX Thor add FlashAttention-4, which
π0.5 and GR00T N1.7 use there:

```bash
pip install "flash-rt[hub,build,thor-fa4]"
```

π0.5, π0 and π0-FAST use Google's [PaliGemma tokenizer](https://huggingface.co/google/paligemma-3b-pt-224). Accept its
license on that page once and log in with `hf auth login`.

### 2. Run a policy

One LIBERO episode with π0.5 (LeRobot's `pi` and `libero` extras; on a headless machine `export MUJOCO_GL=egl` first):

```bash
lerobot-eval \
  --policy.path=lerobot/pi05-libero \
  --policy.runtime=flashrt \
  --env.type=libero --env.task=libero_object --env.task_ids='[0]' \
  --eval.n_episodes=1 --eval.batch_size=1
```

The log says `Preparing the pi05 policy with runtime 'flashrt' for inference`. Leave out `--policy.runtime` and the
same command runs LeRobot's own implementation, which makes the two easy to compare.

### 3. Go faster

```bash
  --policy.runtime_kwargs='{"precision": "fused"}'
```

`fused` is the fastest precision of π0.5 and GR00T N1.7 on RTX cards, `nvfp4` on a Jetson AGX Thor.
[Choose a precision](#choose-a-precision) lists the others.

## Policies and hardware

The precisions of every policy on every architecture, the default in bold:

| Policy | RTX 50 series (SM120) | RTX 40 series, L40S, L4 (SM89) | H100, H200 (SM90) | A100, A800 (SM80) | Jetson AGX Thor (SM110) |
|---|---|---|---|---|---|
| π0.5 | **fp8**, bf16, nvfp4, fused | **fp8**, bf16, fused (RTX 4090) | **bf16** | **bf16** | **fp8**, nvfp4 |
| GR00T N1.7 | **fp8**, nvfp4, fused | **fp8**, fused (RTX 4090) | | | **fp8**, nvfp4 |
| π0 | **fp8**, fp16 | **fp8**, fp16 | | | |
| π0-FAST | **bf16** | | | | |
| X-VLA | **nvfp4**, fp8, bf16 | | | | |
| VLA-JEPA | **fp8**, nvfp4, bf16 | | | | |
| LaWAM | **w8a16**, bf16 | | | | |
| MolmoAct2 | **nvfp4_fp8**, nvfp4, bf16 | | | | |
| DM05 | **fp8**, nvfp4 | | | | |

What each pipeline takes, with a public checkpoint to start from:

| Policy | Checkpoint | Inputs and actions |
|---|---|---|
| π0.5 | `lerobot/pi05-libero` | any number of cameras and chunk size; prompts up to 200 tokens, LeRobot's own limit |
| GR00T N1.7 | `nvidia/gr00t17-lerobot-libero_10-640` | any number of cameras and prompt length |
| π0 | `lerobot/pi0_libero_finetuned_v044` | any number of cameras and chunk size |
| π0-FAST | `lerobot/pi0fast-libero` | any number of cameras; prompts up to 255 tokens; greedy or sampled tokens |
| X-VLA | `lerobot/xvla-libero` | cameras of 224 × 224; actions of width 20; any domain, prompt length and chunk size |
| VLA-JEPA | `lerobot/VLA-JEPA-LIBERO` | cameras resized to 224 × 224, a robot state; prompts up to 512 tokens, image and action queries included |
| LaWAM | `jialei02/lawam-libero-sft-lerobot` | cameras of 256 × 256; up to 24 actions |
| MolmoAct2 | `allenai/MolmoAct2-LIBERO-LeRobot` | continuous actions, up to 32 of them in up to 23 denoising steps |
| DM05 | `lerobot/dm05_libero` | any number of cameras, prompt length and chunk size |

VLA-JEPA, LaWAM, MolmoAct2 and GR00T's `fused` on the RTX 50 series use a PyTorch built with CUDA 13 (`cu130`).
Everything else runs with CUDA 12 (`cu128`) or 13.

## Choose a precision

Pass it as an option: `--policy.runtime_kwargs='{"precision": "nvfp4"}'`.

| Precision | What it is | Choose it for |
|---|---|---|
| `fused` | the whole policy as one graph of kernels written for its shape, with NVFP4 weights | the lowest latency for π0.5 and GR00T N1.7 |
| `nvfp4`, `nvfp4_fp8` | 4-bit NVFP4 matrix products, alone or together with FP8 | speed on RTX 50 series and Thor |
| `fp8`, `w8a16` | 8-bit matrix products, or 8-bit weights with 16-bit activations | a fast default, very close to LeRobot's actions |
| `bf16`, `fp16` | 16-bit throughout | actions closest to LeRobot's |

What `fused` takes:

| | RTX 50 series | RTX 4090 |
|---|---|---|
| π0.5 | two cameras, up to 200 prompt tokens, a `chunk_size` of up to 64 | two cameras, up to 64 prompt tokens, a `chunk_size` of 10 |
| GR00T N1.7 | two cameras of 256 × 256, up to 32 text tokens | the same |

Details of single policies:

- π0.5 on Thor: `nvfp4` computes the action decoder in NVFP4 for a `chunk_size` of 10 or 50 with 10 denoising steps, and
  in FP8 for other sizes. 50 actions from two cameras are the fastest, at 22 ms; 10 actions take 25 ms.
- π0 in `fp8` keeps the action expert in FP16. `"use_fp8_decoder": true` computes it in FP8 too, which is faster.
- DM05 computes its action expert in INT8 for chunks of up to 16 actions and in BF16 for longer ones.
- VLA-JEPA computes the vision tower in NVFP4 in `fp8` and `nvfp4`, and in BF16 in `bf16`.

## Ways to run it

### Evaluation

`lerobot-eval` as in the quick start. The same settings in a YAML file:

```yaml
# eval.yaml, run with: lerobot-eval --config_path=eval.yaml
policy:
  path: lerobot/pi05-libero
  runtime: flashrt
  runtime_kwargs:
    precision: fused
env:
  type: libero
  task: libero_object
eval:
  n_episodes: 10
  batch_size: 1
```

### On the robot

Add the runtime to a `lerobot-rollout` command that works, in place of `--use_torch_compile`:

```bash
lerobot-rollout \
  --strategy.type=base \
  --policy.path=${HF_USER}/my_policy \
  --policy.runtime=flashrt \
  --robot.type=so100_follower --robot.port=/dev/ttyACM0 \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --task="Put lego brick into the box"
```

**Real-time chunking** works with LeRobot's own flags, `--inference.type=rtc` and `--inference.rtc.*`:

| Policy | RTC |
|---|---|
| π0.5 | `guided` (`fused`: RTX 50 series), `trained` (all precisions but `fused`) |
| π0, MolmoAct2 | `guided` |
| GR00T N1.7 | LeRobot's overlap of consecutive chunks |

### Policy server

Install FlashRT next to LeRobot's `remote` extra on the GPU machine. The robot's computer needs neither FlashRT nor a
change of its configuration.

```bash
lerobot-policy-server --config_path=server.yaml \
  --model.runtime=flashrt --model.runtime_kwargs='{"precision": "fused"}'
```

The server warms up on blank images; FlashRT calibrates on the first real observation after that.

### Python

```python
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.runtime import load_runtime

policy = PI05Policy.from_pretrained("lerobot/pi05-libero").to("cuda").eval()
policy = load_runtime("flashrt").prepare(policy, mode="inference", precision="fused")

action = policy.select_action(batch)            # as before
chunk = policy.predict_action_chunk(batch)
```

## Options

Everything in `--policy.runtime_kwargs` (a JSON object), `runtime_kwargs` in YAML, or keyword arguments in Python:

| Option | Policies | Meaning |
|---|---|---|
| `precision` | all | one of the precisions above; the default depends on the hardware |
| `calibration` | π0.5, GR00T N1.7, π0, MolmoAct2, DM05 | a JSON file with the calibration: loaded if it exists, written if it does not |
| `calibration_percentile` | the same | the percentile of the activations that sets the scales, 99.9 by default |
| `batching` | π0.5, GR00T N1.7 | `"auto"`: a batch in one pass where the pipeline has one; `"rows"`: one observation after another |
| `prompt_mode` | π0.5 on RTX cards | `"fixed"`: one pipeline for all prompt lengths; `"exact"`: one for each length, faster per call |
| `use_fp8_decoder` | π0 | the action expert in FP8 too |
| `offload_policy` | all | `true` by default: LeRobot's own copy of the weights moves to host memory, so the GPU holds one model |

### Calibration

The 8-bit and 4-bit precisions of π0.5, GR00T N1.7, π0, MolmoAct2 and DM05 scale their activations with a calibration.
It is measured on the first observation, in the first call. Name a file to keep it, so that every later run starts
with the same one:

```bash
  --policy.runtime_kwargs='{"precision": "fp8", "calibration": "my_policy.calibration.json"}'
```

From Python you can measure it on observations you choose, as the policy's preprocessor returns them:

```python
policy = load_runtime("flashrt").prepare(
    policy, mode="inference", sample_batch=[batch_1, batch_2, batch_3], calibration="my_policy.calibration.json"
)
```

The other policies have nothing to calibrate.

## Fine-tuned policies

A checkpoint from `lerobot-train` runs as it is.

- **Cameras.** The ones your robot has, in any number (`fused` takes two). Slots a checkpoint names and the robot does
  not fill (`empty_cameras`, or a base model's third camera) are left out, as LeRobot masks them.
- **LoRA, LoHa and LoKr adapters.** An adapter that is not merged is merged in host memory when the policy starts. The
  files of the checkpoint stay as they are.
- **Denoising steps and chunk size.** The values in the policy's config.
- **Relative actions** (π0.5, π0). The policy's processors compute them, as they do without the runtime.
- **Token embeddings** (π0.5, π0). LeRobot trains `embed_tokens`, and that is the table the runtime uses.

## Native kernels

The first time a policy runs on a machine, FlashRT finds its kernels in this order:

1. kernels already on the machine, from the package or an earlier build;
2. prebuilt kernels from the [Kernel Hub](https://huggingface.co/flashrt): π0.5 and GR00T N1.7 on the RTX 50 series;
3. a build on this machine, once per policy, cached in `~/.cache/flash_rt`.

A build takes 6 to 15 minutes on a desktop and somewhat longer on a Jetson, and compiles only the kernels of the
policy you run. It needs:

- `flash-rt[build]` (CMake, Ninja, pybind11) and g++;
- a CUDA toolkit with cuBLAS, of the same major version as PyTorch's: 12.8 or later for the RTX 50 series with
  CUDA 12, 12.4 or later for the other cards, 13.x with CUDA 13.

With several toolkits installed, FlashRT takes the fitting one from `PATH` or `/usr/local`; `CUDA_HOME` names one
elsewhere. To have the kernels ready before the robot starts:

```bash
python -c "from flash_rt.hosts._native import ensure_native_extensions as build; build('pi05')"
```

The names are `pi05`, `pi05-fused`, `groot_n17`, `groot_n17-fused`, `pi0`, `pi0_fast`, `xvla`, `vla_jepa`, `lawam`,
`molmoact2` and `dm05`.

| Variable | |
|---|---|
| `CUDA_HOME`, `CUDACXX` | the CUDA toolkit, or its `nvcc` |
| `FLASHRT_CACHE_DIR` | where builds are kept |
| `FLASHRT_BUILD_JOBS` | files compiled at a time |
| `FLASHRT_SOURCE_DIR`, `CUTLASS_DIR` | FlashRT and CUTLASS sources on the machine, for a build without a network |
| `FLASHRT_AUTO_BUILD=0` | use prebuilt kernels or an earlier build only |

## Performance

One call of `predict_action_chunk` at batch 1, median. **Cameras** is the number of pictures in the call, **Actions**
the length of the chunk the policy predicts in it (`chunk_size`); both change the latency. In brackets: the cosine to
LeRobot's own chunk on the same device, the lowest of 8 LIBERO frames.

**GR00T N1.7** (4 denoising steps) **and π0.5** (10 denoising steps)

| Policy | Device | Cameras | Actions | LeRobot, eager | `flashrt`, default | `flashrt`, fastest |
|---|---|---:|---:|---:|---|---|
| **GR00T N1.7** | RTX 5090 | 2 | 16 | 59.8 ms | 14.0 ms, fp8 (0.999) | **3.5 ms**, fused (0.999) |
| | Jetson AGX Thor | 2 | 16 | 155 ms | 39 ms, fp8 (0.997) | **25 ms**, nvfp4 (0.997) |
| | L4 | 2 | 16 | 152 ms | 42 ms, fp8 (0.999) | |
| **π0.5** | RTX 5090 | 2 | 10 | 96 ms | 13.2 ms, fp8 (0.999) | **4.4 ms**, fused (0.993) |
| | RTX 5090 | 2 | 50 | 99.9 ms | 15.5 ms, fp8 (0.999) | **5.8 ms**, fused (0.989) |
| | RTX 5090 | 3 | 10 | 99 ms | 15.8 ms, fp8 (0.998) | **10.1 ms**, nvfp4 (0.992) |
| | RTX 5090 | 3 | 50 | 101 ms | 19.1 ms, fp8 (0.998) | **13.4 ms**, nvfp4 (0.975) |
| | RTX 5060 Ti | 2 | 50 | 214 ms | 51 ms, fp8 | **22 ms**, fused |
| | Jetson AGX Thor | 2 | 10 | 276 ms | 47 ms, fp8 (0.999) | **25 ms**, nvfp4 (0.991) |
| | Jetson AGX Thor | 2 | 50 | 249 ms | 47 ms, fp8 (0.998) | **22 ms**, nvfp4 (0.981) |
| | Jetson AGX Thor | 3 | 10 | 248 ms | 54 ms, fp8 (0.999) | **30 ms**, nvfp4 (0.993) |
| | Jetson AGX Thor | 3 | 50 | 252 ms | 55 ms, fp8 (0.998) | **31 ms**, nvfp4 (0.987) |
| | L4 | 2 | 50 | 275 ms | 75 ms, fp8 (0.994) | |
| | H200 | 2 | 50 | 166 ms | 16.4 ms, bf16 (0.9999) | |
| | A800 | 2 | 50 | 239 ms | 37 ms, bf16 (0.998) | |

`fused` takes two cameras, so three run fastest in `nvfp4`. With `torch.compile`, LeRobot takes 47.3 ms (GR00T N1.7) and
36.3 ms (π0.5, 50 actions) on the RTX 5090 with two cameras. The Thor numbers are with `flash-rt[thor-fa4]`.

**The other policies**, LeRobot eager → `flashrt` in its default precision

| Policy | Cameras | Actions | RTX 5090 | RTX 5080 | RTX 5060 Ti | Cosine |
|---|---:|---:|---|---|---|---|
| π0 | 2 | 50 | 127 → **24.4 ms** | 137 → **30.1 ms** | 132 (compiled) → **56.9 ms** | 0.9997 |
| X-VLA | 2 | 30 | 121 → **13.9 ms** | 135 → **17.2 ms** | 284 → **22.6 ms** | 0.9995 |
| DM05 | 2 | 10 | 350 → **40.1 ms** | 347 → **48.7 ms** | 361 → **85.6 ms** | 0.999 |
| π0-FAST | 2 | 10 | 238 → **119 ms** | 294 → **149 ms** | 552 → **310 ms** | 0.973 |
| VLA-JEPA | 2 | 7 | 36 → **8.0 ms** | 47 → **10.0 ms** | 69 → **18.5 ms** | 0.998 |
| LaWAM | 2 | 8 | 80 → **11.2 ms** | 102 → **13.5 ms** | 145 → **20.0 ms** | 0.9999 |
| MolmoAct2 | 2 | 10 | 122 → **27.1 ms** | 143 → **33.6 ms** | 257 → **50.1 ms** | 0.9995 |

The chunk lengths are those of the LIBERO checkpoints. The π0 checkpoint turns `torch.compile` on; with it LeRobot takes
43 ms on the RTX 5090 and 60 ms on the RTX 5080. π0-FAST writes its actions as tokens: the runtime chooses the same
token as LeRobot in fp32 in 193 of 198 places, LeRobot in bf16 in 189. On the RTX 5090, LaWAM and MolmoAct2 were timed
with their base checkpoints; their cosines are those of the LIBERO checkpoints on the other two cards.

**Larger batches**, π0.5 in `fp8` on the RTX 5090, two cameras, 50 actions

| Batch | LeRobot | LeRobot, compiled | `flashrt` |
|---|---|---|---|
| 1 | 99.9 ms | 36.3 ms | **15.5 ms** |
| 4 | 161.7 ms | 93.8 ms | **36.7 ms** |
| 16 | 482.3 ms | 313.5 ms | **123.1 ms** |

**Closed loop.** `lerobot/pi05-libero` (two cameras, chunks of 50 actions, 10 of them executed) through `lerobot-eval`
on an RTX 5090: 1,200 LIBERO episodes for each column, with the same seeds and starting states.

| | LeRobot | fp8 | fused |
|---|---|---|---|
| Success | 96.4 % | 96.5 % | 96.1 % |

With this checkpoint the gripper moves one step earlier than LeRobot's in one of the 8 frames, which gives that frame a
cosine of 0.985 in fp8 and 0.979 in fused; the other seven are at 0.9995 and 0.993 or more.

## Updates and what comes next

New policies, hardware and faster kernels reach the same `--policy.runtime=flashrt` through FlashRT releases. LeRobot,
your commands and your checkpoints stay as they are:

```bash
pip install -U "flash-rt[hub,build]"
```

Prebuilt kernels are picked up from the Kernel Hub as soon as they are published, without a new release.

Next:

- **AMD GPUs.** FlashRT already runs [π0.5](deployment_amd_pi05.md) and [GR00T N1.7](deployment_amd_groot_n17.md)
  natively on AMD; the LeRobot runtime gets them with the community.
- **More prebuilt kernels.** `fused`, the RTX 40 series, Thor and the remaining policies.
- **`fused` with three cameras.**
- **Jetson AGX Orin.**
- **More LeRobot policies.**

Which policy or device do you need first? Tell us in an [issue](https://github.com/flashrt-project/FlashRT/issues).

## Troubleshooting

| Message or symptom | What to do |
|---|---|
| `Unknown policy runtime 'flashrt'` | Install `flash-rt` into the environment that runs LeRobot: `python -m pip install "flash-rt[hub,build]"`. |
| No module named `lerobot.policies.runtime` | Update LeRobot to a version that has `--policy.runtime`. |
| `building needs …` | The message names what is missing: a CUDA toolkit of PyTorch's major version, g++, CMake or pybind11. |
| `CUDA::cublas` … `was not found` | The CUDA toolkit has no cuBLAS development files. Add its `libcublas-dev` package, or point `CUDA_HOME` to a full toolkit. |
| `… was linked with cuBLAS …` | A second CUDA installation was found first. Set `CUDA_HOME` to the toolkit that matches PyTorch. |
| `GLIBCXX_…` `not found` | The conda environment has an older C++ runtime than the compiler. Update it: `conda install -c conda-forge libstdcxx-ng`. |
| `precision … it offers […]` | Pick one of the precisions listed in the message. |
| 401 or 403 for `google/paligemma-3b-pt-224` | Accept the license on the model page, then `hf auth login`. |
| The first run takes minutes | The kernels are being built, once. The log names the build log. |
| The first call is slower than the rest | It calibrates and captures the CUDA graphs. Keep the calibration in a [file](#calibration). |
| The build runs out of memory | `export FLASHRT_BUILD_JOBS=1` |

## For contributors

### Add a device

1. A row in `flash_rt/hosts/_targets.py`: the extension modules its frontends import and the CMake options. Kernels
   only one model needs go into `MODELS` there, so that only its users compile them.
2. A row in the binding's `HARDWARE` table (`flash_rt/hosts/lerobot/`, a file per policy), and the native frontend
   behind it. One derived from the RTX frontend needs nothing else; a frontend of its own (Thor's) gets a host subclass
   like `_pi05_thor.py`.
3. A comparison of its actions with LeRobot's on the device.

### Publish prebuilt kernels

An installed FlashRT asks the Kernel Hub for a component by the name of the device, so publishing it is enough. A
component is taken when

- its repository is `flashrt/flashrt-<component>-<smXY>`: `core`, `fa2` and the model's (`pi05`, `pi05-fused`,
  `groot-n17`, `groot-n17-fused`, `pi0`, `xvla`, ...), with `sm80`, `sm89`, `sm90`, `sm110`, `sm120` or `sm121`; on
  `sm110`, `fp4` and `pi05-thor` take the place of `fa2`;
- its version is the `_VERSION` of `flash_rt/hosts/_native.py`, and its `_COMPONENT` is `(_SOURCE, _VERSION, role)`:
  every architecture of a version is built from the same kernel sources;
- it has a variant for the PyTorch and CUDA in use.

A release with a new `_SOURCE` or `_VERSION` takes new components for every architecture; the others are built on the
machine.
