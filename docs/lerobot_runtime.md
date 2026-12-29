# The LeRobot runtime

`flash_rt.hosts.lerobot` registers the runtime `flashrt` for LeRobot's `--policy.runtime`. LeRobot does not know what
hardware it runs on; that is decided here.

```bash
pip install "flash-rt[hub]"            # prebuilt kernels where there are any
pip install "flash-rt[hub,build]"      # and the tools to build them here where there are none
lerobot-eval --policy.path=<checkpoint> --policy.runtime=flashrt ...
```

## Hardware

| | π0.5 | GR00T N1.7 | prebuilt |
|---|---|---|---|
| SM120: RTX 5090, 5080 | fp8 (default), bf16, nvfp4, fused | fp8 (default), nvfp4, fused | yes, fused: build |
| SM89: RTX 4090, L40S | fp8 (default), bf16, fused on the RTX 4090 | fp8 (default), fused on the RTX 4090 | build |
| SM90: H100 | bf16 | – | build |
| SM80: A100, A800 | bf16 | – | build |
| SM110: Jetson AGX Thor | fp8 (default), nvfp4; one observation at a time | fp8 (default), nvfp4 | build |

On Thor, π0.5's nvfp4 computes the action decoder in NVFP4 for a `chunk_size` of 10 and in FP8 for any other.

`fused` (`--policy.runtime_kwargs='{"precision": "fused"}'`) is another pipeline: the whole policy as one graph of
kernels written for its shape, the fastest there is. The rows of a batch run one after another, and what does not fit
the shape is refused by name.

| | takes | one chunk on an RTX 5090 | in fp8 |
|---|---|---|---|
| π0.5 | two cameras, up to 200 prompt tokens, a `chunk_size` of up to 64 | 5.8 ms for 50 actions, 4.4 ms for 10 | 15.7 ms, 13.3 ms |
| GR00T N1.7 | two cameras of 256 × 256, up to 32 text tokens | 3.5 ms | 14 ms |

The RTX 4090 has kernels of its own. GR00T's take the same; π0.5's take two cameras, up to 64 prompt tokens, the
state's among them, and a `chunk_size` of 10, without real-time chunking.

The kernels of `fused` are a build of their own. GR00T's need a PyTorch built with CUDA 13 on SM120: CUDA 12's
assembler does not take them.

More policies, each with kernels of its own that are built on the machine the first time:

| policy | hardware | tiers | what it computes |
|---|---|---|---|
| X-VLA | SM120 | nvfp4 (default), fp8, bf16 | cameras of 224 × 224, actions of width 20; any domain, prompt length and chunk size |
| VLA-JEPA | SM120, with a PyTorch built with CUDA 13 | fp8 (default), nvfp4, bf16 | cameras resized to 224 × 224, a robot state; prompts of up to 512 tokens, the pictures' and the action queries' among them. The fp8 and nvfp4 tiers compute the vision tower in NVFP4, bf16 all of it in BF16 |
| LaWAM | SM120, with a PyTorch built with CUDA 13 | w8a16 (default), bf16 | the released model (Qwen3-VL-2B cut to 16 layers): cameras of 256 × 256, no robot state, up to 24 actions |
| MolmoAct2 | SM120, with a PyTorch built with CUDA 13 | nvfp4_fp8 (default), nvfp4, bf16 | the continuous actions, up to 32 of them in up to 23 denoising steps; no discrete actions |
| DM05 | SM120 | fp8 (default), nvfp4 | any prompt length and chunk size; a chunk of more than 16 actions has its action expert in bfloat16, a shorter one in INT8 |

These run on the kernels all RTX pipelines share:

| policy | hardware | tiers | what it computes |
|---|---|---|---|
| π0 | SM120, SM89 | fp8 (default), fp16 | any chunk size. In fp8 the action expert stays in FP16; `"use_fp8_decoder": true` computes it in FP8 too, faster and further from LeRobot's actions |
| π0-FAST | SM120 | bf16 | the policy's tokens, greedy or sampled, for up to 255 prompt tokens. The native pipeline's own FP8 is not offered: with it a third of the tokens are not the policy's |

## What a fine-tuned policy may have

- **Cameras.** Any number, for every policy, except that `fused` takes two. Where a policy has a bf16 tier (fp16 for
  π0), it is the closest to LeRobot's own actions; the quantized tiers are faster.
- **Adapters.** A LoRA (or LoHa, LoKr) checkpoint that is not merged is merged when the runtime takes the policy, in host
  memory. The checkpoint's files stay as they are. An adapter that is not a change of the weights, such as prompt tuning,
  is refused.
- **Denoising steps.** The number in the policy's config, on every hardware.
- **Real-time chunking.** `lerobot-rollout --inference.type=rtc`, with LeRobot's own `RTCConfig`: the guided form for
  π0.5 (not in `fused` on the RTX 4090), π0 and MolmoAct2, the trained form for π0.5 (not in `fused`), and GR00T's
  overlap (relative-action checkpoints are left out, as LeRobot does). The other policies have none in LeRobot either.
- **Relative actions** (π0.5, π0): the policy's processors compute them, as without the runtime.

The binding's `HARDWARE` table (in `flash_rt/hosts/lerobot/`, a file per policy) says what is offered: π0.5 on SM120,
SM89, SM90, SM80 and Thor, GR00T on SM120, SM89 and Thor, π0 on SM120 and SM89, the others on SM120. Hardware without a
row is refused by name before anything is downloaded or built.

The π0.5 pipeline runs on the cameras the robot has. A checkpoint may name more (`empty_cameras`, or a base model's
three): LeRobot masks those slots, so they are left out here. The first observations, a warm-up's included, or a loaded
calibration decide the count; once the pipeline is calibrated, another count is refused.

LeRobot embeds the prompt with `embed_tokens` and trains that table alone, so a π0.5 or π0 fine-tuned there keeps the
table it started from in `lm_head`. That is where these pipelines' own loaders read it, since openpi's checkpoints have
one table under both names. The bindings give the loaders the trained one; the loaders know nothing of LeRobot, so run
such a checkpoint through this runtime.

## Against LeRobot's own actions

`predict_action_chunk` on one observation, LeRobot's own (eager, the dtype of the checkpoint's config) and the default
tier's; the cosine of the two action chunks is the worst of 8 LIBERO frames.

| policy | card | LeRobot | `flashrt` | cosine |
|---|---|---|---|---|
| π0.5 | RTX 5090 | 99.9 ms | 15.5 ms, fp8 | 0.999 |
| GR00T N1.7 | RTX 5090 | 59.8 ms | 14.0 ms, fp8 | 0.999 |
| π0 | RTX 5080 | 137 ms, 60 compiled | 30.1 ms, fp8 | 0.9997 |
| π0 | RTX 5060 Ti | 132 ms compiled | 56.9 ms, fp8 | 0.9997 |
| π0-FAST | RTX 5080 | 294 ms | 149 ms, bf16 | 0.973, see below |
| π0-FAST | RTX 5060 Ti | 552 ms | 310 ms, bf16 | 0.985, see below |
| X-VLA | RTX 5080 | 135 ms | 17.2 ms, nvfp4 | 0.9997 |
| X-VLA | RTX 5060 Ti | 284 ms | 22.6 ms, nvfp4 | 0.9996 |
| VLA-JEPA | RTX 5080 | 47 ms | 10.0 ms, fp8 | 0.998 |
| VLA-JEPA | RTX 5060 Ti | 69 ms | 18.5 ms, fp8 | 0.998 |
| LaWAM | RTX 5080 | 102 ms | 13.5 ms, w8a16 | 0.9999 |
| LaWAM | RTX 5060 Ti | 145 ms | 20.0 ms, w8a16 | 0.9999 |
| MolmoAct2 | RTX 5080 | 143 ms | 33.6 ms, nvfp4_fp8 | 0.9995 |
| MolmoAct2 | RTX 5060 Ti | 257 ms | 50.1 ms, nvfp4_fp8 | 0.9995 |
| DM05 | RTX 5080 | 347 ms | 48.7 ms, fp8 | 0.999 |
| DM05 | RTX 5060 Ti | 361 ms | 85.6 ms, fp8 | 0.999 |

Compiled is LeRobot with `compile_model`, which the π0 checkpoint turns on.

π0-FAST writes its actions as tokens, and one token chosen otherwise changes the ones behind it. The pipeline's tokens
differ from the policy's as often as the policy's own do between bfloat16 and float32, where the cosine falls to 0.977.

The other tiers: DM05's and MolmoAct2's `nvfp4` take about an eighth less time and are further away (0.975 and 0.993);
VLA-JEPA's `nvfp4` takes 9.0 ms on the RTX 5060 Ti, at 0.991.

π0.5's faster tiers are further away than fp8 too. On `lerobot/pi05-libero`, which predicts 50 actions, seven of the 8
frames are at 0.9995 or more in fp8, 0.985 in nvfp4 and 0.993 in fused. In the eighth the gripper moves earlier than
in LeRobot's chunk, by one step in fp8 and fused and by three in nvfp4, which puts that frame at 0.985, 0.979 and
0.939. bf16 is at 0.9999 in all of them. On an RTX 5060 Ti such a chunk takes 51 ms in fp8, 34 in nvfp4 and 22 in
fused, LeRobot's own 214 ms.

In closed loop that checkpoint does the same with and without the runtime. `lerobot-eval` on an RTX 5090, ten episodes
for each of the 40 LIBERO tasks in three rounds, the same seeds and starting states for all three:

| 1,200 episodes | LeRobot | fp8 | fused |
|---|---|---|---|
| success | 96.4 % | 96.5 % | 96.1 % |

A tier with a calibration takes it from the first observation unless it is given one (`sample_batch`, `calibration`).
What one frame shows is not the largest a policy will see, so the pipelines whose error grows with it hold their scales
at twice the measured value.

## Where the native extensions come from

In order, for the device the policy is on:

1. a build in the package itself, or one made here before;
2. the Kernel Hub, `flashrt/flashrt-<component>-<smXY>`;
3. a build on this machine, once, into `~/.cache/flash_rt`.

If none works, the error gives the reason for each. The runtime never falls back to the policy's own forward pass.

The build compiles the kernels of the model asked for, not everything a native build of FlashRT has. It needs a CUDA
toolkit of torch's major version (12.4 or later, 12.8 for SM120) with the development files of cuBLAS, g++, and
`flash-rt[build]` (cmake, ninja, pybind11). It downloads the sources of the installed FlashRT version and CUTLASS, takes
6 to 15 minutes a model on a desktop and longer on a Jetson, and leaves the package and any checkout untouched. On a
robot, run it beforehand:

```bash
python -c "from flash_rt.hosts._native import ensure_native_extensions as e; e('pi05')"
```

| variable | |
|---|---|
| `FLASHRT_AUTO_BUILD=0` | never build |
| `FLASHRT_CACHE_DIR` | where builds go |
| `FLASHRT_SOURCE_DIR`, `CUTLASS_DIR` | sources already on the machine (no download) |
| `CUDACXX`, `CUDA_HOME` | the toolkit |
| `FLASHRT_BUILD_JOBS` | files compiled at a time |

## Publishing components for more hardware

An installed FlashRT asks the Hub for a component by the device's name, so publishing one is enough: no FlashRT
release is needed for it to be found. A component is taken when all of this holds:

- its repository is `flashrt/flashrt-<component>-<smXY>`: `core`, `fa2` and the model's (`pi05`, `groot-n17`,
  `groot-n17-fused`, `pi05-fused`, `pi0`, `xvla`, ...) with `sm80`, `sm89`, `sm90`, `sm110`, `sm120`, `sm121` (on `sm110`, `fp4` and
  `pi05-thor` in place of `fa2`);
- its version is the `_VERSION` of `flash_rt/hosts/_native.py`, and its `_COMPONENT` is `(_SOURCE, _VERSION, role)`:
  every architecture of a version is built from the same kernel sources;
- it has a variant for the torch and CUDA in use.

A new `_SOURCE` or `_VERSION` in a release means publishing every architecture again; until then those not republished
are built locally.

## Adding hardware

1. A row in `flash_rt/hosts/_targets.py`: the extension modules its frontends import and the CMake options. Kernels only
   one model needs go into `MODELS` there, so that nobody else compiles them.
2. A row in the binding's `HARDWARE`, and the native frontend behind it. One derived from the RTX frontend needs
   nothing else; a frontend of its own (Thor's) gets a host subclass like `_pi05_thor.py`.
3. Its actions compared with LeRobot's on the device.
4. Published components, when they are worth having.
