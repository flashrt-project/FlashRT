# Ora on SM90 (H100 / H200)

The native Ora path ([docs/ora_rtx_sm120.md](ora_rtx_sm120.md): vision tower, hybrid decoder, action sampler, FSQ
decoder, DFlash 2 text, sessions) on Hopper data-center cards. The step program, its semantics and its tests are the
SM120 ones and the paths are those of the SM 8.0 program ([docs/ora_rtx_sm80.md](ora_rtx_sm80.md)); this page is
what SM 9.0 adds.

Two checkpoint pairs run:

* `Amazon-FAR/Ora-FP8` + `Amazon-FAR/Ora-DFlash2-FP8` -- the pair the official Ora stacks serve on Hopper, so the
  comparison below is on the same weights;
* `Amazon-FAR/Ora-NVFP4` + `Amazon-FAR/Ora-DFlash2-NVFP4` -- the mixed pair of the other FlashRT targets (the
  official stacks serve it on Blackwell only).

## Results

An H100 80 GB and an H200 (Hugging Face Jobs), three 450 x 600 cameras (917 rows per observation), DFlash 2, CUDA
graphs for the tower and the action turn; medians of 30 steps:

| | H100, FP8 pair | H100, NVFP4 pair | H200, FP8 pair | H200, NVFP4 pair |
|---|---|---|---|---|
| **Step** | **46.0 ms** | **47.8 ms** | **42.8 ms** | **46.0 ms** |
| vision tower / prefill / action turn | 10.5 / 20.5 / 14.2 ms | 10.5 / 24.0 / 12.5 ms | 10.0 / 20.0 / 11.8 ms | 10.0 / 23.3 / 11.6 ms |
| Device memory | 16.8 GiB | 23.5 GiB | 16.8 GiB | 23.5 GiB |

**Against the official stacks**, same card, same FP8 pair, every server behind the official streaming protocol
(the native program through FlashRT-Nexus `examples/ora_robot`). Robots on the reference station's clock (a chunk
every 166.7 ms, its answer due 101.3 ms after the request), 100 chunks each, two rounds: request to action
(median) and the chunks that arrived in time.

| Robots, H100 | FlashRT native, one server | Official TensorRT-LLM, a process per robot | Official SGLang, one engine |
|---|---|---|---|
| 1 | **59 ms, 99 %** | 107 ms, 1 - 2 % | 121 - 124 ms, 1 - 2 % |
| 2 | **60 - 64 ms, 99 %** | 215 - 218 ms, 1 % | 175 - 177 ms, 1 % |
| 3 | 63 - 95 ms, 71 - 99 % | no third process (31.5 GB each) | 222 - 226 ms, 0.5 % |
| 4 | 120 - 122 ms, 46 % | | 275 - 278 ms, 0.3 % |

| Robots, H200 | FlashRT native, one server | Official TensorRT-LLM, a process per robot | Official SGLang, one engine |
|---|---|---|---|
| 1 | **47 ms, 99 %** | 94 ms, 99 - 100 % | 89 - 90 ms, 99 % |
| 2 | **47 ms, 99 %** | 173 - 196 ms, 6 % | 118 - 123 ms, 7 - 22 % |
| 3 | **62 - 74 ms, 99 %** | 279 - 293 ms, 3 % | 157 - 161 ms, 4 % |
| 4 | 84 - 86 ms, 69 - 73 % | 381 - 383 ms, 3 % | 204 ms, 3 % |

On the H100 the official answers take longer than the station's 101 ms with a single robot; on the H200 they make
it for one robot and for no more. Of the native server's 59 ms on the H100 node the model is 47; 7.5 ms are the
three JPEGs (its CPU governor lets idle cores fall to 800 MHz between requests; the same pictures decode in 2.5 ms
on a busy core -- the official servers pay the same). On the H200 node a request is 47 ms of which the model is
43.6. With admission in front (FlashRT-Nexus `cards.py`): of four robots on the station's clock two are placed and
run 100 % on time (47 ms on the H100, 44 ms on the H200); four at half rate run together, 100 % on time. The NVFP4
pair: 60 ms for one and two robots (97 - 98 % on time) and 70 ms for three (90 %) on the H100; 50 ms for one to three
robots (99 %) on the H200.

**Closed loop** on the same card: the official station in real time with GPU rendering, the official suite client,
3 tasks x seeds 0..4 (120 chunks an episode).

| | FlashRT native, FP8 pair | Official TensorRT-LLM, FP8 pair | FlashRT native, NVFP4 pair |
|---|---|---|---|
| Action request, p50 / p95 | **58.5 / 65.3 ms** | 104.9 / 109.5 ms | 61.1 / 66.5 ms |
| Request with reasoning text, p50 / p90 | **148.3 / 172.6 ms** | 253.1 / 281.7 ms | 163.3 / 190.0 ms |
| First request of an episode (median) | 176 ms | 288 ms | 208 ms |
| Model time per episode (median) | 7.6 s | 13.6 s | 8.0 s |
| Action chunks that arrived late | 82 | 1647 | 82 |
| **Task success** | **11 / 15** | **11 / 15** | **12 / 15** |

Per task (turn mug right side up / count one into opaque box / in-hand transfer, 5 seeds each): 1 / 5 / 5,
3 / 5 / 3 and 2 / 5 / 5. Actions are sampled, so single episodes flip between runs.

On the H200 the container has no GPU graphics, so the station renders on the CPU in lockstep (the latencies are
the model's; the success rates are not comparable with the real-time runs above). The same 15 episodes, FP8 pair:

| | FlashRT native | Official TensorRT-LLM |
|---|---|---|
| Action request, p50 / p95 | **47.2 / 49.7 ms** | 92.4 / 94.6 ms |
| Request with reasoning text, p50 / p90 | **124.2 / 148.8 ms** | 219.5 / 240.5 ms |
| First request of an episode (median) | 162 ms | 253 ms |
| Model time per episode (median) | 6.1 s | 11.9 s |
| **Task success** | **12 / 15** | **12 / 15** |

## What SM 9.0 has

Measured on an H100 80 GB SXM (132 SMs, CUDA 13.2):

| | |
|---|---|
| Warpgroup MMA (`wgmma`), operands at rest in shared memory | 981 TFLOP/s in BF16, 1906 in FP8, 2027 TOP/s in INT8 |
| `mma.sync` (the SM 8.0 kernels as they are) | 660 TFLOP/s in BF16, 1344 TOP/s in INT8 |
| DRAM, streamed (TMA boxes, or plain 16-byte loads from 512 threads per SM) | 3.2 TB/s |
| L2 into the SMs (TMA; fastest with about 64 KB outstanding per SM) | 85 to 90 bytes per ns per SM (11 TB/s) |
| Shared memory of an SM: what `wgmma` reads and TMA writes, together | about 155 bytes per ns |
| Shared memory per block | 227 KB |
| Programmatic dependent launch, FP8 tensor cores, FP8 conversions | yes |
| FP4 tensor-core format, block-scaled GEMMs | no |

Three of these decide the kernels:

* **Shared memory binds a GEMM, not the multipliers.** `wgmma` reads both operands from shared memory (64 rows and
  up to 256 rows of 32 bytes per instruction) and TMA writes the next stage into the same memory; with both running
  an SM passes 155 bytes per ns, which is 70 % of what the multipliers could take at the largest tile the register
  file allows (192 x 256). A GEMM with its operands at rest runs at 833 ns per stage, with the copies at 1160.
* **The FP8 multipliers sum a step in fixed point.** Inside one `wgmma` (32 elements) a product about 2^13 times
  smaller than the largest one is dropped: 448 x 448 next to thirty products of 1 gives 448 x 448; the same thirty
  products in another step are summed exactly. It is the card's FP8 arithmetic (any FP8 GEMM on it has it); INT8
  sums are exact.
* **`wgmma` reads shared memory through the asynchronous proxy.** Values a thread stores there need
  `fence.proxy.async` before a `wgmma` reads them; with `wgmma.fence` alone the rows a warp wrote last arrive stale.

## Numerics

The weights are read as the checkpoint stores them; what differs between the paths is the activations.

* **Rows of 16 or fewer** (decode, verification): weight-only, BF16 activations, FP32 accumulation, as on every
  target. NVFP4 weights run on the hybrid library's rows GEMM (the codes dequantized in registers). FP8 weights go
  through the FP16 tensor-core format: `cvt.rn.f16x2.e4m3x2` turns two codes into two FP16 values in one
  instruction, exactly, where the BF16 form takes seven; the activations are converted to FP16 too, which is exact
  for magnitudes in [2^-17, 65504] and zero. Within that range the outputs are the library kernels' bit for bit (the
  products are the same real numbers and are summed in the same order); a smaller activation is rounded to a
  multiple of 2^-24, a larger one saturates at 65504. Over the turns of a few episodes the largest activation that
  reaches a target linear is 592 (the MLP's down projection; 110 times below the limit) and 0.1 % of them lie below
  2^-17; in the drafter the largest is 32768, a factor two below the limit -- a draft that saturated would be a
  different draft, which the target verifies like any other. `FRT_SM90_ROWS_F16=0`: the library's rows GEMM for FP8
  weights as well.
* **Long rows** (prefill), three modes (`OraRtxSm90(..., long_rows=...)` or `FRT_SM90_LONG`; one per process):
  * `fp8` (default): an FP8 weight's own codes against activations quantized to E4M3 with one scale per row
    (max / 448), on the FP8 tensor cores -- W8A8 with dynamic per-row scales, the arithmetic of the official SGLang
    FP8 path. E4M3 keeps three mantissa bits at every magnitude, so the few channels that carry most of a row's
    energy need no second group. Weights that are not FP8 (the NVFP4 MLPs of the mixed checkpoint) take the `s8`
    operands.
  * `s8`: INT8 x INT8 with two activation groups for every weight (the SM 8.0 default; the same bits as there).
  * `bf16`: the weight's exact BF16 image times BF16 activations (the reference the other two are gated against).
* **Vision tower**: BF16, as on SM 8.0.

Teacher-forced on 48 held-out probes of the official calibration release, against the `bf16` mode on the same card
(action slots: 4096-way scores of slots 1..4; text: full-vocabulary scores of the reasoning rows):

| | FP8 pair: action slots top-1 / KL | text top-1 / KL | NVFP4 pair: action slots top-1 / KL | text top-1 / KL |
|---|---|---|---|---|
| Tower output perturbed by 2^-9 (noise floor) | 0.938 / 0.0005 | 0.9954 / 0.0004 | 0.964 / 0.0005 | 0.9943 / 0.0004 |
| `fp8` long rows (default) | 0.854 / 0.0040 | 0.9794 / 0.0024 | 0.865 / 0.0054 | 0.9798 / 0.0030 |
| `s8` long rows | 0.870 / 0.0044 | 0.9787 / 0.0029 | 0.870 / 0.0050 | 0.9792 / 0.0031 |
| FP8 operands summed exactly (emulated: what the fixed-point steps cost) | 0.911 / 0.0034 | 0.9809 / 0.0023 | | |

The route is the reference's on every probe in every mode. The `s8` line is the SM 8.0 result (0.875 / 0.0052 on an
A800), which the closed loop there did not tell from the exact mode.

## Kernels (`csrc/hybrid_sm90`)

`libflashrt_hybrid_sm90` is the `csrc/hybrid_sm120` and `csrc/hybrid_sm80` sources built for sm_90a plus:

* `gemm.cu` -- the long-row GEMM on `wgmma` with operands and output by TMA (`frt_hy_gemm90_bf16`,
  `frt_hy_gemm90_s8`, `frt_hy_gemm90_e4m3`). A block is 1 to 3 warpgroups of 64 rows against 128 / 192 / 256
  columns; a stage is 128 bytes of each row in two TMA boxes written in the layout `wgmma` reads; one stage is on
  its way at a time and one waits. The epilogue forms the output in shared memory, 64 columns at a time, and each
  box leaves by TMA as soon as it is complete; rows and columns past the output are not written. The tile is the
  one with the least waves x block time for the shape (a block's time from its shared-memory traffic): 917 x 4096
  outputs take 128 blocks of 128 x 256, which fill the 132 SMs, where 80 blocks of 192 x 256 would leave 52 idle.
  BF16 and INT8 give the SM80 kernels' bits (`wgmma` sums a BF16 step as `mma.sync` does; INT8 sums are integers).
* `quant_e4m3.cu` -- the E4M3 activations of the `fp8` mode (`frt_hy_e4m3_quant_rows`): bit for bit the PyTorch
  form; 4.4 us for 917 x 4096 where the INT8 operands (selection, two groups, the second group's weights) take 22.
* `rows_f16.cu` -- the rows GEMM and its norm-fused form for FP8 weights through FP16 (`frt_hy_rows_f16`,
  `frt_hy_rows_f16_norm`): the library kernels line for line with the dequantization replaced. They pass the weight
  at the library kernels' rate (2.3 TB/s of the 3.2 DRAM gives); the gain is in what they make possible: the decode
  gate | up projection with its RMSNorm in front and the SiLU behind as one persistent kernel
  (`frt_hy_rows_f16_gu`, `frt_hy_rows_f16_gu_norm`; the library has this form for NVFP4 weights only) -- 35 us for
  the 24576 x 4096 weight where the three kernels take 50.
* `tma.cuh` / `tma.cu` -- TMA boxes, their barriers, and tensor maps kept per (pointer, shape, box); `wgmma.cuh` --
  the `wgmma` wrappers (generated by `gen_wgmma.py`).

Long-row GEMMs at 917 rows on an H100 (us per call):

| rows x outputs x K | SM80 kernel (`mma.sync`), GEMM | SM90 `s8`, GEMM | SM90 `s8` with its operands | SM90 `fp8` with its operands |
|---|---|---|---|---|
| 917 x 24576 x 4096 (gate \| up) | 277 | 185 | 238 | 161 |
| 917 x 4096 x 12288 (down) | 142 | 102 | 148 | 107 |
| 917 x 12352 x 4096 (q, k, v, z) | 149 | 95 | 134 | 87 |
| 917 x 4096 x 4096 (out) | 58 | 35 | 74 | 40 |

The vision tower's BF16 GEMMs (3192 rows): 21 / 50 / 66 / 69 us for the patch projection, q k v, fc1 and fc2, where
the SM80 kernel takes 28 / 78 / 102 / 83.

Programmatic dependent launch is on for the short rows' kernels except the rows GEMMs themselves, and off on the
long rows: a dependent that starts under its predecessor's tail takes SMs from it (a prefill 27.4 ms without, 28.6
with; an action turn 12.6 ms with the rows GEMMs launched plainly, 14.0 with them dependent).

## Usage

```bash
cmake -S . -B build-hybrid -G Ninja -DGPU_ARCH=90 -DFLASHRT_SLIM_BUILD=ON -DFLASHRT_ENABLE_HYBRID_SM90=ON
cmake --build build-hybrid --target flashrt_hybrid_sm90     # -> flash_rt/libflashrt_hybrid_sm90.so
# or, the library alone: bash csrc/hybrid_sm90/build.sh
```

```python
from flash_rt.models.ora.pipeline_rtx_sm90 import OraRtxSm90

m = OraRtxSm90("<Ora-FP8>", "<Ora-DFlash2-FP8>", camera_shapes=[(450, 600)] * 3)   # or the NVFP4 pair
m.capture_all()
m.reset()
route = m.observe(frames, state, prompt="turn the mug right side up")
turn = m.act() if m.L.is_action(route) else m.think_spec()
```

Everything else -- sessions, shared action turns, capsules -- is the SM120 program's
([docs/ora_rtx_sm120.md](ora_rtx_sm120.md)). One architecture per process, as on the other targets: with an SM 9.0
model in the process the SM 8.0 and SM 12.0 programs raise and change nothing.

| Variable | Default | Meaning |
|---|---|---|
| `FRT_SM90_LONG` | `fp8` | the long-row mode: `fp8`, `s8`, `bf16` |
| `FRT_SM90_ROWS_F16` | 1 | short rows over FP8 weights through FP16; 0: the library's rows GEMM |
| `FRT_SM90_GEMM` | 1 | long rows on the SM90 GEMM; 0: the SM80 kernel (`mma.sync`, `cp.async`) |
| `FRT_SM90_PDL`, `FRT_SM90_PDL_LONG`, `FRT_SM90_GEMM_PDL_ROWS` | 1, 0, 0 | programmatic dependent launch: short rows' kernels, long rows, the rows GEMMs |

## Tests

On an H100 and on an H200: `tests/test_hybrid_sm90_kernels.py` (the hybrid library's kernel tests and the SM80 kernels' against the
sm_90a build, and the SM90 kernels: 399 pass, 31 need FP4 instructions), `tests/test_ora_rtx_sm90_model.py` (9) and
`tests/test_ora_rtx_sm90_sessions.py` (19), the last two with either checkpoint pair
(`FRT_TEST_ORA_POLICY`, `FRT_TEST_ORA_DRAFTER`).

Text at a temperature, operator chat and turns without the state are the shared program's
([`ora_rtx_sm120.md`](ora_rtx_sm120.md)); on an H200 with either pair: `tests/test_hybrid_text_sample.py` (18),
`tests/test_ora_layout_turns.py` (13, CPU) and `tests/test_ora_rtx_text_chat.py` (10). A verify round with the text
sampler takes 6.44 ms against the certified greedy round's 6.22 ms (FP8 pair).
