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
* `attn_prefill.cu` -- the prefill attention with 32 query rows per block (`frt_hy_attn_prefill_sm80`). The library's
  kernel is laid out for 99 KB of shared memory: 16 query rows per block, so a K / V tile is copied into shared
  memory once per 16 rows -- with a long cached prefix 58 times the K / V bytes, three quarters of what L2 can feed
  the SMs -- and the work per tile that is no product is a third of the kernel. With 164 KB a block holds 32 rows
  (Q 128 rows, K and V 64 keys: 135 KB), its 8 warps are 4 heads x 2 row tiles and each scores all 64 keys: copies
  and per-tile work halve per product. 132 -> 104 us per 1000 cached keys and layer (36 % -> 45 % of the tensor
  cores' rate; the products alone need 46 us, the fragment loads from shared memory 53). Same arithmetic, FP32 sums
  in another order: from the same episode state both kernels give the same route in 36 of 36 observations, route
  scores apart by KL 7e-5 (`bf16` long rows; with `s8` 1e-3, what any last-place change of an input does there).
  `FRT_SM80_ATTN=0`: the library's kernel.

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

Three 450 x 600 cameras, 917 rows per observation, CUDA graphs for the tower and the action turn, medians of 30
steps (two runs):

| | A800 80 GB (CUDA 12.3) | A100 80 GB (CUDA 13.0, Hugging Face Jobs) |
|---|---|---|
| **Step, `s8` long rows (default)** | **96.5 ms** | **97.1 ms** |
| vision tower / prefill / action turn | 22.9 / 52.5 / 20.2 ms | 23.1 / 52.5 / 20.3 ms |
| Step, `bf16` long rows | 114.8 ms | 117.9 ms |
| vision tower / prefill / action turn | 23.1 / 69.9 / 20.6 ms | 23.4 / 72.1 / 21.0 ms |
| Device memory, `s8` / `bf16` | 24.9 / 27.0 GiB | 24.9 / 27.0 GiB |

Memory: `bf16` holds the checkpoint's codes and the BF16 image; `s8` the codes, the INT8 image and the codes once
more in K-major order, which the second group's weights are read from (no BF16 image is kept).

On the reference station's clock (a chunk every 166.7 ms, its answer due 101.3 ms after the request) one card serves
one robot: 96 to 97 ms from request to action with the `s8` long rows, every chunk on time, on both cards; a second
robot does not fit in the period. The `bf16` mode answers in 114 to 117 ms: late for every chunk without stopping
the robot. Several cards and several robots: FlashRT Nexus, `docs/fleet_admission.md`.

A request grows with the episode's context: the prefill attention reads all of it, and every reasoning turn leaves
its observation there. A step of the program on an A800, `s8` long rows:

| Rows of context | 3.8 K | 6.7 K | 12.4 K |
|---|---|---|---|
| Step, SM80 attention kernel | 95.3 ms | 98.4 ms | 103.8 ms |
| Step, the library's attention kernel | 96.8 ms | 100.5 ms | 107.2 ms |

With the server's host work on top (about 1.5 ms), an episode passes the station's 101 ms at about 7.5 K rows; a
long episode with many reasoning turns gets there (300 chunks of drawn frames: 7.6 K rows, 101 ms, 56 % of the
chunks on time and none stalled).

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

One architecture per process. The SM 8.0 and SM 12.0 libraries are bound through one ctypes layer (a library handle
and the PDL switch for the process). A program claims its backend when it is constructed (`hybrid_sm120.claim`):
with a model of the other architecture already in the process, `OraRtxSm80` -- or, the other way round, `OraRtx` --
raises and leaves the running model's binding as it is. Several cards of different architectures take a process
each.

## Tests

On an A800: `tests/test_hybrid_sm80_kernels.py` (the hybrid library's kernel tests against the sm_80 build plus the
SM80 kernels: 346 pass, 31 need FP8 / FP4 instructions), `tests/test_ora_rtx_sm80_model.py` (8) and
`tests/test_ora_rtx_sm80_sessions.py` (19), the last two in both long-row modes. `tests/test_hybrid_backend_binding.py`
(no GPU): binding the other architecture's library is refused in both directions and changes nothing.

Text at a temperature, operator chat and turns without the state are the shared program's
([`ora_rtx_sm120.md`](ora_rtx_sm120.md)); on an A100: `tests/test_hybrid_text_sample.py` (18),
`tests/test_ora_layout_turns.py` (13, CPU) and `tests/test_ora_rtx_text_chat.py` (10). A verify round with the text
sampler takes 13.59 ms against the certified greedy round's 12.96 ms.
