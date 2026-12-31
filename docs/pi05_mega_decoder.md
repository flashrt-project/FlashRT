# Pi0.5 Megakernel for nvfp4-full on SM120

Pi0.5 Megakernel covers SigLIP, the Gemma encoder and the action decoder.
On Linux SM120, the prefix runs specialized operators in the same CUDA Graph
as the persistent decoder. Each prefix operator has its own grid, register
budget and shared memory allocation.

## Try it

Follow the [build instructions](INSTALL.md) with `GPU_ARCH=120`,
`FLASHRT_ENABLE_PI05_SKINNY=ON` and `FLASHRT_ENABLE_PI05_NVFP4=ON`.
Select the kernel on the Torch RTX frontend before calibration.

```python
from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

rt = Pi05TorchFrontendRtx(checkpoint_dir, kernel_mode="mega")
rt.set_prompt("pick up the black bowl and place it on the plate")
rt.calibrate(observations)
actions = rt.infer(observations[0])["actions"]
```

For one sample with a ten-row chunk, the
[fused NVFP4 pipeline](pi05_rtx_fused_nvfp4.md) is faster and has a frontend of
its own.

The Torch RTX frontend selects both NVFP4 tiers with this one option.
`FLASHRT_PI05_KERNEL_MODE=mega` selects the same mode when the Python
argument is omitted. An explicit FP8 tier conflicts with `mega` and raises
before the checkpoint is loaded.

The previous names `decoder_kernel`, `FLASHRT_PI05_DECODER_KERNEL` and
`--decoder-kernel` remain aliases for the Torch RTX argument, environment
variable and benchmark flag. Explicit arguments take precedence over the
environment. Use just one spelling per setting. Legacy `mega` requests with
no prefix precision now warn because the prefix also runs in NVFP4.
To keep an FP8 prefix and an NVFP4 decoder, use `kernel_mode="skinny"`
with `prefix_precision="fp8"` and `decoder_precision="nvfp4"`.

For the reference NVFP4 path, set `kernel_mode="skinny"` with both precision
arguments set to `"nvfp4"`. Omitting the mode and precisions retains the usual
frontend defaults. Select a mode before loading weights and capturing graphs.

The [prefix operators](pi05_prefix_nvfp4.md#specialized-prefix-in-mega-mode)
build with `flash_rt_kernels` under the same two build options on Linux.
The standard `flash_rt_fa2` build supplies the encoder attention epilogue.

## How the decoder divides the work

For a ten-row chunk with ten denoising steps, the [skinny decoder](pi05_prefix_nvfp4.md)
records `10 × (18 × 10 + 2) = 1,820` kernel nodes in a CUDA Graph. The
persistent decoder records one. Each block keeps its job through all layers
and steps. This lets a block prefetch weights while waiting for activations
and keep residuals and noise in shared memory.

Let `M` be the chunk length and `E` the allocated prefix length in tokens.
Attention uses `S = ceil((E + M) / 64)` splits. Each block (CTA) has 256
threads and uses 48 KiB of dynamic shared memory. The table follows the
data dependencies of one layer. The last column gives the original
`blockIdx.x` values for `M=10`, `E=659` and the measured order `qogdrcs`.

| Pool | Work | CTAs | Block indices |
|---|---|---:|---:|
| r | Input projection, row norms, residuals and output update | M | 168–177 |
| q | QKV projection, RoPE and K/V append | 40 | 0–39 |
| s | One attention head and key range | 8S | 218–305 |
| c | Combine partial attention for two row/head pairs | 4M | 178–217 |
| o | Output projection | 32 | 40–71 |
| g | Gate and up projections, GeGLU and quantization | 64 | 72–135 |
| d | Down projection, including four K splits | 32 | 136–167 |

The total is `168 + 5M + 8S`. For this example it is 306 CTAs. A shorter
prefix of 525 tokens needs 290. The [launch code](../csrc/kernels/pi05/pi05_mega_decoder_sm120.cu)
queries the compiled kernel's occupancy and the device's cooperative launch
support. Every CTA must fit at once because one pool can wait on another.
At two resident CTAs per SM, a 306-block grid needs at least 153 SMs.
The runtime checks occupancy on the actual GPU for each new handle.

In `op_done`, the block finishes its writes and signals a device counter.
In `wait_ge`, one thread polls the counter, performs an acquire and lets
the rest of the block proceed through a barrier. For example, the split
pool can prefetch prefix K/V but waits for all 40 QKV blocks before
consuming the current layer's new rows. The counters determine when data
is ready even if the hardware places different blocks together.

## Why the 1 KiB row stride?

An activation row contains 1,024 packed four-bit values, or 512 bytes.
Scale bytes live in a separate buffer. With a 512-byte stride, consecutive
rows would compete for the same pair of L2 slices on the RTX 5090 we
measured. Up to 64 gate-up blocks read these activations concurrently.

We inferred contention groups by timing simultaneous reads of two 256-byte
regions. To repeat the probe, start at a 64 KiB boundary, use a block per
SM and alternate 16-byte loads between the two regions across lanes. Use
`ld.global.L1::no_allocate` and write a checksum to keep the loads live.
Warm up, time the same region twice as a baseline, then vary the second
address. We grouped a pair when the best repeated time exceeded 1.5 times
the baseline. This threshold separated two timing clusters on the test card.

| 256-byte regions at offsets | 0 | 256 | 512 | 768 | 1024 | 1280 | 1536 | 1792 |
|---|---|---|---|---|---|---|---|---|
| Observed contention group | A | B | A | B | C | D | C | D |

The probe found 48 groups. Taking the first 512 bytes of each 1 KiB
region in the first 16 KiB spread 16 rows across 32 groups. This is why
`ACT_RS` exceeds the payload size. Group labels describe measured
contention. The kernel does not need physical slice IDs.

## Why reorder the blocks?

`placement()` builds a permutation. At entry, `p.remap[blockIdx.x]`
selects the logical job. On a 170-SM RTX 5090 we observed frequent
pairing of blocks `i` and `i + 170`. For example, in the table above block
0 does QKV and block 170 handles row 2. Assigning complementary work to
blocks likely to share an SM can reduce competition during weight loads.
CUDA makes no promise about those pairings. No correctness check relies
on them.

To check a new device, record PTX `%smid` once in thread 0 of each block,
indexed by the original `blockIdx.x`. Record the remapped job separately.
Compare which jobs share an SM across launches. Remove the probe before
timing. Changing M moves pool boundaries, which is why `pool_order()`
is indexed by M. For the benchmark, hold the chunk at 10 rows and the
denoising schedule at 10 steps. Compare permutations with the same prefix
length, weights and noise before changing the `qogdrcs` entry.

## Numerical and operational limits

- [Dispatch](../flash_rt/models/pi05/mega_decoder.py) requires a calibrated
  single-sample pipeline, skinny attention, the default NVFP4 tiles, 1–16
  rows, at most 12 splits and at most 1,024 step/layer pairs. K-split order
  and intermediate BF16 rounding follow the skinny path. The kernel reads
  the per-step activation scales on each replay.
- Calibration, RTC prefixes, SDE, denoising traces and derived pipelines
  bypass the persistent kernel. Insufficient cooperative residency selects
  skinny with a warning. Missing required NVFP4 kernels, CUDA setup errors
  and launch failures raise errors.
- A bounded wait that times out leaves a sticky error and marks the output
  with NaN. After readback the Torch frontend checks the raw values before
  unnormalizing, resets failed counters and raises. It does not retry an
  inference. Native runtime export rejects a captured megakernel because
  it would bypass this check.

## Validate the path

Set `PI05_LIBERO_PYTORCH_CHECKPOINT` to the converted checkpoint directory
and `FLASH_RT_PALIGEMMA_TOKENIZER` to the SentencePiece model. From the
repository root, after building the extensions, run

```bash
python -m pytest -q -rs tests/test_pi05_mega_decoder.py tests/test_pi05_mega_prefix.py \
  tests/test_pi05_mega_prefix_inference.py
for kernel in skinny mega; do
  python tools/bench_pi05_e2e.py \
    --checkpoint "$PI05_LIBERO_PYTORCH_CHECKPOINT" \
    --observations examples/thor/assets/pi05_libero.npz \
    --profile nvfp4-full --kernel-mode "$kernel" --no-state-prompt \
    --warmup 30 --iterations 200 --seed 2026 --output "$kernel.json"
done
```

The benchmark measures synchronized observation-to-action time. The explicit
`nvfp4-full` profile holds precision fixed for both modes. You can also use
`--kernel-mode mega` alone to check the frontend defaults. The benchmark
checks that each warmed length has a captured persistent decoder and
dispatches both SigLIP and Gemma kernels. The JSON report lists any
per-operator fallbacks. Remove `--no-state-prompt`
to update the prompt with state each frame. By default each prompt length
uses its own graph. For a single padded graph use
`FLASHRT_PI05_STATE_PROMPT_MODE=fixed` with state enabled.

For byte comparisons, hold the calibrated pipeline, prefix and initial
noise fixed. Separately initialized processes can select different GEMM
algorithms during calibration, even with the same seed. The tests compare
captured output to an independent skinny execution on the same pipeline.
