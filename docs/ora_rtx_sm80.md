# Ora on SM80 (A100 / A800)

The native Ora path ([docs/ora_rtx_sm120.md](ora_rtx_sm120.md): vision tower, hybrid decoder, action sampler, FSQ
decoder, DFlash 2 text, sessions) on Ampere data-center cards. The step program, its semantics and its tests are the
SM120 ones; this page is what SM 8.0 changes. The official Ora serving stack lists Hopper and Blackwell only, so there
is no official number to compare with on these cards.

## What SM 8.0 has

| | SM 12 | SM 8.0 |
|---|---|---|
| Tensor-core formats | BF16, FP8, NVFP4 (block scaled) | BF16, INT8 |
| FP8 / FP4 conversions, cuBLASLt block-scaled GEMMs | yes | no |
| Programmatic dependent launch | yes | no |

Measured on an A800 (108 SMs, 1.41 GHz): one `mma` per 2.06 cycles per SM, i.e. 303 TFLOP/s in BF16 and 607 TOP/s in
INT8 (m16n8k32 does twice the multiply-adds); L2 feeds the SMs 4.9 TB/s, DRAM streams 1.8 TB/s, shared memory reads
128 bytes per cycle per SM.

## Numerics

The checkpoint is the mixed NVFP4 / FP8 one. Its weights are read exactly everywhere; what differs from SM 12 is the
activations.

* **Rows of 16 or fewer** (decode, verification): the rows GEMM, weights dequantized in registers, BF16 activations --
  the SM 12 kernels as they are. (SM 12 runs 9..16 NVFP4 rows on W4A4; here they stay W4A16.)
* **Long rows** (prefill), two modes (`OraRtxSm80(..., long_rows=...)` or `FRT_SM80_LONG`; one per process):
  * `s8` (default): INT8 x INT8 on the INT8 tensor cores. Weights are quantized per output row (max / 127).
    A row of activations holds a few channels far above the rest -- in the normalized residual stream one channel
    carries most of a row's energy -- so the 32 channels of largest magnitude of a call form a second group with its
    own row scales; the rest is quantized per row. No calibration data.
  * `bf16`: the weight's exact BF16 image times BF16 activations, one FP32 accumulator per output. Scales and
    rounding are the rows GEMM's, so long rows and short rows differ by FP32 summation order only. The reference the
    `s8` mode is gated against; 18 % slower per step.
* **Vision tower**: BF16 (the tower the SM 12 MXFP8 tower was gated against).

Teacher-forced on 48 held-out probes of the official calibration release, against the `bf16` mode (action slots:
4096-way scores of slots 1..4; text: full-vocabulary scores of the reasoning rows):

| | Action slots: top-1 / KL | Text: top-1 / KL | Route top-1 |
|---|---|---|---|
| Tower output perturbed by 2^-9 (noise floor) | 0.958 / 0.0005 | 0.9945 / 0.0004 | 1.000 |
| `s8` long rows | 0.875 / 0.0052 | 0.9766 / 0.0031 | 1.000 |
| SM 12 / official long-row numerics, emulated (W4A4 with the calibrated scales + MXFP8) | 0.729 / 0.0314 | 0.9581 / 0.0145 | 1.000 |
| INT8 with one scale per row, no second group (emulated) | 0.609 / 0.061 | 0.948 / 0.023 | 1.000 |

Closed loop. The official station and suite (three tasks, seeds 0..4, 15 episodes) against the same program with both
long-row modes; the program ran on an RTX 5090 next to the station (its kernels are plain sm_80 instructions; the
smallest GEMM tile, which the product does not depend on):

| Server | Episodes solved | count one into box / in-hand transfer / turn mug |
|---|---|---|
| this program, `bf16` long rows | 11 / 15 | 5 / 4 / 2 of 5 |
| this program, `s8` long rows | 11 / 15 | 5 / 4 / 2 of 5 |
| the SM 12 program (two runs) | 11 / 15, 11 / 15 | 5 / 4 / 2 of 5 |
| official server (TensorRT-LLM, mixed precision) | 9 / 15 | 5 / 4 / 0 of 5 |

The in-hand transfer of seed 1 fails for every server; which mug episodes are solved changes from run to run of one
server.

## Kernels (`csrc/hybrid_sm80`)

`libflashrt_hybrid_sm80` is the `csrc/hybrid_sm120` sources built for sm_80 plus:

* `gemm.cu` -- the long-row GEMM, BF16 and INT8 (`frt_hy_gemm_bf16`, `frt_hy_gemm_s8`). 8 warps x 64 x 64 accumulator
  tiles; operands through cp.async, 128 bytes of a row per stage, three stages in flight; the fragment loads of the
  next step and the cp.async of the stage three ahead sit between the mma of the current step. The tile is chosen per
  shape from a measured block-cost table so that the grid makes whole waves over the SMs, with no K split. The
  epilogue reads nothing from L2: its vectors are copied to shared memory when the block starts, the old output tile
  (residual form) during the last stages, and results leave in 16-byte stores. The BF16 kernel is bit for bit
  cuBLASLt's unsplit algorithm at the prefill shapes; the INT8 kernel and its operand kernels are bit for bit their
  PyTorch forms.
* `quant_s8.cu` -- the INT8 operands of a call: column maxima, the 32 largest channels (histogram threshold + prefix
  sum), both groups quantized per row, the second group's weights.

cuBLASLt's default for BF16 narrow outputs over a long K (4096 x 12288) splits K and adds partial sums rounded to
BF16: 40% of the outputs then differ from the single-accumulator product. The calls that still go to cuBLASLt take
its unsplit configuration (`lt_split_k = -1`).

Long-row GEMMs at 920 rows (us per call):

| Linear (outputs x K) | cuBLASLt default | cuBLASLt unsplit | SM80 GEMM, BF16 | SM80 GEMM, INT8 (with operands) |
|---|---|---|---|---|
| gate\|up 24576 x 4096 | 855 | 841 | 814 | 508 |
| down 4096 x 12288 | 424 (split K) | 602 | 432 | 292 |
| qkvz 12352 x 4096 | 438 | 446 | 442 | 292 |
| out 4096 x 4096 | 213 | 220 | 148 | 128 |

## Results

A800-SXM4-80GB, CUDA 12.3, three 450 x 600 cameras, 917 rows per observation, CUDA graphs for the tower and the action
turn, medians of 12 steps:

| Stage | `bf16` long rows | `s8` long rows |
|---|---|---|
| Vision tower (3 x 1064 patches) | 23.3 ms | 22.9 ms |
| Prefill of the observation | 69.1 ms | 52.1 ms |
| Action turn (4 tokens) | 20.5 ms | 20.2 ms |
| **Step** | **113.8 ms** | **96.1 ms** |

Device memory: 27 GiB (`bf16`: the checkpoint's codes and the BF16 image), 25 GiB (`s8`: the codes, the INT8 image and
the codes once more in K-major order, which the second group's weights are read from; no BF16 image is kept).

## Usage

```bash
cmake -S . -B build-hybrid -G Ninja -DGPU_ARCH=80 -DFLASHRT_SLIM_BUILD=ON -DFLASHRT_ENABLE_HYBRID_SM80=ON
cmake --build build-hybrid --target flashrt_hybrid_sm80     # -> flash_rt/libflashrt_hybrid_sm80.so
# or, the library alone: bash csrc/hybrid_sm80/build.sh
```

```python
from flash_rt.models.ora.pipeline_rtx_sm80 import OraRtxSm80

m = OraRtxSm80("<Ora-NVFP4>", "<Ora-DFlash2-NVFP4>", camera_shapes=[(450, 600)] * 3)   # long_rows="bf16": exact mode
m.capture_all()
m.reset()
route = m.observe(frames, state, prompt="turn the mug right side up")
turn = m.act() if m.L.is_action(route) else m.think_spec()
```

Everything else -- sessions, shared action turns, capsules -- is the SM120 program's
([docs/ora_rtx_sm120.md](ora_rtx_sm120.md)).

## Tests

On an A800: `tests/test_hybrid_sm80_kernels.py` (the hybrid library's kernel tests against the sm_80 build plus the
SM80 kernels: 338 pass, 31 need FP8 / FP4 instructions), `tests/test_ora_rtx_sm80_model.py` (8) and
`tests/test_ora_rtx_sm80_sessions.py` (19), the last two in both long-row modes.
