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
| SM120: RTX 5090, 5080 | fp8 (default), bf16, nvfp4 | fp8 (default), nvfp4, fused | yes, fused: build |
| SM89: RTX 4090, L40S | fp8 (default), bf16 | fp8 (default), fused | build |
| SM90: H100 | bf16 | – | build |
| SM80: A100, A800 | bf16 | – | build |
| SM110: Jetson AGX Thor | fp8 (default), nvfp4; 10 denoising steps, one observation at a time | fp8 (default), nvfp4 | build |

On Thor, π0.5's nvfp4 computes the action decoder in NVFP4 for a `chunk_size` of 10 and in FP8 for any other.

GR00T's `fused` (`--policy.runtime_kwargs='{"precision": "fused"}'`) is another pipeline: the whole policy in kernels
written for one shape, two 256 × 256 pictures and up to 32 text tokens. On an RTX 5090 a chunk takes 3.5 ms, 14 ms in
fp8. The rows of a batch run one after another, and what does not fit the shape is refused by name. Its kernels are a
build of their own, which on SM120 needs a PyTorch built with CUDA 13: CUDA 12's assembler does not take them.

More policies, each with kernels of its own that are built on the machine the first time:

| policy | hardware | tiers | what it computes |
|---|---|---|---|
| X-VLA | SM120 | nvfp4 (default), fp8, bf16 | the released shape: 50 prompt tokens, two cameras and an empty one, 30 actions of width 20; any domain and any number of denoising steps |
| VLA-JEPA | SM120, with a PyTorch built with CUDA 13 | nvfp4 (default), fp8, bf16 | cameras resized to 224 × 224, a robot state; any chunk size and number of denoising steps; prompts of up to 512 tokens, the pictures' and the action queries' among them |
| LaWAM | SM120 | w8a16 (default), bf16 | the released model (Qwen3-VL-2B cut to 16 layers): two cameras of 256 × 256, no robot state, up to 24 actions; any prompt, action rate and number of denoising steps |
| MolmoAct2 | SM120, with a PyTorch built with CUDA 13 | nvfp4_fp8 (default), nvfp4, bf16 | the continuous actions of the released model: two cameras, prompts of up to 704 tokens, up to 32 actions, up to 23 denoising steps; no discrete actions, no real-time chunking, LoRA layers merged first |
| DM05 | SM120 | fp8 (default), nvfp4 | 1 or 2 cameras, up to 1024 prompt tokens with the pictures', any chunk length and number of denoising steps; a chunk of more than 16 actions has its action expert in bfloat16, a shorter one in INT8 |

These run on the kernels all RTX pipelines share:

| policy | hardware | tiers | what it computes |
|---|---|---|---|
| π0 | SM120, SM89 | fp8 (default), fp16 | 1 to 3 cameras, 10 denoising steps, any chunk size. In fp8 the action expert stays in FP16; `"use_fp8_decoder": true` computes it in FP8 too, faster and further from LeRobot's actions |
| π0-FAST | SM120 | bf16 | the policy's greedy tokens, for 1 to 3 cameras and up to 255 prompt tokens. The native pipeline's own FP8 is not offered: with it a third of the tokens are not the policy's |

The binding's `HARDWARE` table (in `flash_rt/hosts/lerobot/`, a file per policy) says what is offered. A row whose
`verified` is false, or does not name the tier, runs the native pipeline of that hardware but has not been compared with
LeRobot's own actions there: it logs a warning. Compared so far: π0.5 and GR00T on SM120, SM89 (GR00T in fp8) and Thor,
π0.5 on SM90 and SM80, X-VLA, VLA-JEPA, π0, LaWAM, MolmoAct2, DM05 and π0-FAST on SM120. Hardware without a row is refused by name before anything is downloaded or built.

The π0.5 pipeline runs on the cameras the robot has. A checkpoint may name more (`empty_cameras`, or a base model's
three): LeRobot masks those slots, so they are left out here. The first observations, a warm-up's included, or a loaded
calibration decide the count, 1 to 3; once the pipeline is calibrated, another count is refused.

## Where the native extensions come from

In order, for the device the policy is on:

1. a build in the package itself, or one made here before;
2. the Kernel Hub, `flashrt/flashrt-<component>-<smXY>`;
3. a build on this machine, once, into `~/.cache/flash_rt`.

If none works, the error gives the reason for each. The runtime never falls back to the policy's own forward pass.

The build needs a CUDA toolkit of torch's major version (12.4 or later, 12.8 for SM120), g++, and `flash-rt[build]` (cmake, ninja, pybind11). It
downloads the sources of the installed FlashRT version and CUTLASS, takes 6 minutes on a desktop with an RTX 5090 and
longer on a Jetson, and leaves the package and any checkout untouched. On a robot, run it ahead of time:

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
  `groot-n17-fused`, `pi0`, `xvla`, ...) with `sm80`, `sm89`, `sm90`, `sm110`, `sm120`, `sm121` (on `sm110`, `fp4` and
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
3. Its actions compared with LeRobot's on the device; then `verified` (true, or the tiers compared).
4. Published components, when they are worth having.
