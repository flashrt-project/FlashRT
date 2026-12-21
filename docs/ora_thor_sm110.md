# Ora on Jetson AGX Thor (SM110, native)

[Ora](https://github.com/amazon-far/Ora) is a 9B vision-language-action policy that reasons in words and drives two
robot arms. This path runs the whole policy on FlashRT kernels on one Jetson AGX Thor: the vision tower, the
Qwen3.5-family hybrid decoder (24 gated DeltaNet + 8 gated attention layers, hidden 4096), the action sampler and FSQ
decoder, and text with the DFlash 2 drafter. It is the RTX SM120 program ([`ora_rtx_sm120.md`](ora_rtx_sm120.md))
with Thor's hardware parts; behind the official streaming server the model is served by the
[FlashRT Nexus](https://github.com/LiangSu8899/FlashRT-Nexus) example `examples/ora_robot` (its `ora_model` picks
`OraThor` on an SM 11.0 card). Episode sessions (several episodes on one model, reasoning in units, shared action
turns; [`ora_rtx_sm120.md`](ora_rtx_sm120.md)) are the RTX program's and hold on Thor bit for bit.

## Results

Same Jetson AGX Thor (MAXN, clocks locked at 1575 MHz), the official checkpoints (`Amazon-FAR/Ora-NVFP4`, mixed NVFP4 /
FP8, and `Amazon-FAR/Ora-DFlash2-NVFP4`), the official ABC Crank station and client (`ora.playground.suite`). Official:
the Ora TensorRT-LLM streaming server with its SM110 patches (cuBLASLt NVFP4, an SM110 quantizer, SDPA vision
attention: the TRT-LLM context FMHA has no SM110 kernel).

| Per request (client, realtime clock, 60 chunks of `count_one_into_opaque_box`, seed 0; FlashRT behind the Nexus example) | Official | FlashRT | FlashRT, exact FP8 build |
|---|---|---|---|
| Action request p50 / p95 / p99 | 420 / 423 / 978 ms | **164 / 174 / 429 ms** | 217 / 220 / 540 ms |
| First request of the episode (opening reasoning) | 1497 ms | 827 ms | 894 ms |
| Wall time for the 60 chunks (300 actions = 10 s at 30 Hz) | 28 s | 13 s | 15 s |
| Chunks that arrived late (the queue ran dry) | 60 / 60 | 59 / 60 | 59 / 60 |

Server step (three 450 x 600 cameras, ~2 K tokens of context):

| Stage | FlashRT | Floor (estimated: bytes at ~260 GB/s, GEMMs at the measured FP8 / NVFP4 rates) |
|---|---|---|
| Vision tower (3 x 1064 patches) | 24.9 ms | ~14 ms |
| Prefill of the observation (~920 rows) | 58.8 ms | ~41 ms |
| Action turn (4 single-row passes over 4.05 GB, NVFP4 projections) | 71.5 ms | ~62 ms (at 260 GB/s) |
| **Step** | **~155 ms** | ~117 ms |
| DFlash 2 verify round (16 rows + drafter + certified head) | 32.9 ms | ~25 ms |

The action passes stream NVFP4 images of the FP8 projections by default (value-changing, see Correctness); the exact
FP8 build (`FRT_ORA_DECODE_FP4=0`, 4.95 GB per pass) takes 84.1 ms for the action turn and ~168 ms per step.

A 5-step chunk at 30 Hz plays 166.7 ms (133.3 ms when the next one is requested a frame early): neither server keeps
the queue filled on Thor, and the floor of a full-precision step is above that budget.

Closed loop (lockstep clock, the `abc-sim` preset's own; the client pauses before a request while the junction is above
64 C, which the station waits out, so the episode is the one the clock defines):

Six tasks of the ABC Crank suite have their simulator assets on the board; each ran on both servers with the same
seeds, the native one behind the FlashRT Nexus fleet example (`examples/ora_robot/serve.py`), both at the official
context capacity of 16384 tokens:

| Task, seeds | Official | FlashRT |
|---|---|---|
| `count_one_into_opaque_box` 0-2 | 3 / 3 | 3 / 3 |
| `count_two_into_opaque_box` 0-2 | 3 / 3 | 3 / 3 |
| `put_plastic_bottles_in_bin` 0-2 | 1 / 3 (seeds 0, 2: context full) | 2 / 3 (seed 2: context full) |
| `throw_plastic_bottles_in_bin` 0-2 | 3 / 3 | 3 / 3 |
| `ball_tray_balancing` 0-2 | 0 / 3 | 0 / 3 |
| `sort_lego_blocks` 0 | 0 / 1 (context full) | 0 / 1 (context full) |
| **All** | **10 / 16** | **11 / 16** |
| Action request p50 (client) | 417-462 ms | 164-185 ms |

"Context full": the policy keeps every reasoning turn's text for the episode (`preserve_thinking`) and the official
runtime ends the episode with an error once the kept text and the next turn exceed its fixed K/V capacity (no
eviction of reasoning); the native program keeps the same rule and capacity (seed 0 of `put_plastic_bottles_in_bin`
on the official server: 14 reasoning turns, then 16861 tokens needed at chunk 210; seed 2 on the native one: 15, at
chunk 201). The mug and in-hand transfer tasks of the RTX tables lack their assets on this board.

Sustained closed loop with the simulator on the same board reaches the 72 C stop of the runs' thermal guard in about
two minutes with either server: realtime runs are short timing probes, success is measured on the lockstep clock.

## Correctness

- **Same semantics.** Cameras, resolution, chunk length, sampling (top-25, adaptive temperature, progressive repeat
  guard), text stops, eviction and the task checks are the official ones; the official server, station and
  evaluator run unchanged.
- **Same distance to the official runtime as its own noise.** 24 held-out probes of the official DFlash 2 calibration
  release (prepared input ids, pixels and positions), teacher-forced on both runtimes: route, action slots 1-4 and
  every reasoning row's full-vocabulary scores. FlashRT vs official: action-slot KL 0.062, reasoning top-1 94.7%,
  KL 0.025; the official runtime against itself with its vision output moved by a 2^-9-relative perturbation: 0.066,
  94.3%, 0.022.
- **Exact where the arithmetic is the same.** The Thor kernels that replace RTX ones (two-kernel WY DeltaNet, one-kernel
  camera preprocessing, the fused-epilogue GEMMs, the readers that apply deferred row scales, the vision LayerNorms,
  the qkv projection with the RoPE in its epilogue, fc2 into the residual, the merger GEMMs) give their outputs bit
  for bit (`tests/test_hybrid_sm110_*.py`, `tests/test_ora_thor_image.py`); the shared program's model-level
  properties hold on Thor (`tests/test_ora_thor_model.py`), and the 24 probes' teacher-forced scores are unchanged
  by every such replacement.
- **Within the noise where the arithmetic is not the same.** The FA4 tiles change the attention's summation order.
  On the 24 probes, against the exact build: action-slot KL 0.048, reasoning top-1 93.9%, KL 0.023; the exact build
  with its tower output moved by a 2^-9-relative perturbation: 0.048, 93.9%, 0.025. Against the official runtime:
  0.054 (exact build 0.062; the official runtime against its own perturbation 0.066).
- **Value-changing, on by default: NVFP4 images of the FP8 projections for the action passes** (`FRT_ORA_DECODE_FP4=1`;
  0 is the exact FP8 build). The action program's one-row passes stream an NVFP4 copy of the per-row-scaled FP8 input / output
  projections (made at load); the prefill and every reasoning-text row keep FP8 (`FRT_ORA_DECODE_FP4_SCOPE=action`):
  ~0.9 GB fewer bytes per pass, action turn 84.0 -> 71.5 ms (step ~156 ms). On the 24 probes the action-slot scores
  move by KL 0.009 against the exact build (its own 2^-9 perturbation: 0.054); against the official runtime 0.061
  (exact build 0.054; the official runtime against its own perturbation 0.066); route and reasoning rows are
  unchanged. Taking the copies for the reasoning text as well is an opt-in (`FRT_ORA_DECODE_FP4_SCOPE=all`,
  `FRT_ORA_DECODE_FP4_ROWS=16` for the verification rounds): its teacher-forced rows move by KL 0.029 against a
  self-control of 0.021, above the noise floor, and with the copies on every one-row call the closed loop ran out of
  context on `put_plastic_bottles_in_bin` seed 0 (count_one seeds 0-2 succeeded). With the default action scope the
  closed loop (lockstep, the four episodes of the table above) is 4 / 4, reasoning turns 3 / 3 / 3 / 15 (exact build
  15 on put_plastic, the FA4-tile build 13), client action requests p50 165 ms (FA4-tile build 186).

## Usage

### Build (on the Thor)

```bash
git clone --branch v4.4.2 --depth 1 https://github.com/NVIDIA/cutlass third_party/cutlass   # the fused-epilogue GEMMs
cmake -S . -B build-h110 -G Ninja -DGPU_ARCH=110 -DFLASHRT_SLIM_BUILD=ON -DFLASHRT_ENABLE_HYBRID_SM110=ON
cmake --build build-h110 --target flashrt_hybrid_sm110          # -> flash_rt/libflashrt_hybrid_sm110.so
# or without CMake (the same sources and flags): csrc/hybrid_sm110/build.sh
pip install -e ".[torch,thor-fa4]"                              # FA4 runtime: nvidia-cutlass-dsl 4.5.1, quack 0.4.1
```

Tested with JetPack R39.2.1 (driver 595.78, CUDA 13.2), PyTorch 2.12.

### Python

```python
import flash_rt
vla = flash_rt.load_model("<Ora-NVFP4>", config="ora", framework="torch", hardware="thor", num_views=3,
                          draft_checkpoint="<Ora-DFlash2-NVFP4>")
chunk = vla.predict([top, left_wrist, right_wrist], prompt="put exactly 1 object in the box", state=state)
# chunk: [5, 20] float32 (None when the model reports the task done); vla.pipeline.infer(obs) also returns the route,
# the reasoning text and the stage times. vla.pipeline.model is the program (observe / act / think_spec /
# capsule / restore) for schedulers that drive the stages.
```

### Official streaming server

```bash
python <FlashRT-Nexus>/examples/ora_robot/serve.py --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> --port 23171 \
  --camera base_0_rgb=450x600 --camera left_wrist_0_rgb=450x600 --camera right_wrist_0_rgb=450x600
```

The same script serves several robots from the one model (`--robots N`, Nexus `docs/fleet_serving.md`). On Thor a
single episode's request already takes longer than the station's lookahead, so one board serves one robot.

### Supported configurations

| Hardware | Checkpoints | Status |
|---|---|---|
| SM 11.0 (Jetson AGX Thor) | `Amazon-FAR/Ora-NVFP4` + `Amazon-FAR/Ora-DFlash2-NVFP4` | validated |

## How it works

| Part | Where |
|---|---|
| Kernels: the hybrid library (`csrc/hybrid_sm120`, one C ABI) built for `sm_110a`, plus Thor-only kernels (`csrc/hybrid_sm110`: two-kernel WY DeltaNet, one-kernel camera preprocessing, MXFP8-output GEMM, fused-epilogue GEMMs on CUTLASS SM100) | `flash_rt/hardware/thor/hybrid_sm110.py` |
| Attention: `AttentionSpec` (vision, prefill, rows) and the pipeline-owned backend; vision and long-row attention on FA4 (tcgen05) | `flash_rt/hardware/thor/attn_backend_ora.py` |
| Decoder, tower, cameras, program | `flash_rt/models/qwen3_5/pipeline_thor.py`, `flash_rt/models/ora/{vision,image,pipeline}_thor.py` |
| Frontend (`load_model` / `predict`) | `flash_rt/frontends/torch/ora_thor.py` (`_PIPELINE_MAP[("ora", "torch", "thor")]`) |

What differs from the RTX program, and why (measured on Thor):

| Choice | Reason |
|---|---|
| Vision and prefill attention on FA4 | mma.sync runs at 64 TFLOP/s on SM110; FA4 (tcgen05): 798 -> 391 us per vision layer, prefill attention 15.1 -> 3.9 ms per observation |
| 9..16-row NVFP4 on cuBLASLt W4A4 | no warp-level block-scaled MMA on SM110 (the rows FP4 kernel refuses the device) |
| Decode NVFP4 tiles by the kernel's rule, no gate\|up + SiLU kernel | 1 tile per block streams gate\|up at 234 GB/s, the rule's 4 at 246; the persistent gate\|up kernel is slower on 20 SMs |
| Measured, not taken | the down projection on the CUTLASS residual GEMM (228 vs 232 us; cuBLASLt's beta = 1 epilogue rounds once at 920 rows and twice at 17, so the values would differ by row count); a 4-CTA cluster multicasting the gate\|up weight (396 vs 337 us); vision attention on one CTA per tile instead of persistent CTAs (251 vs 260 us alone, no faster in the graph); the vision attention output projection on the epilogue kernel below (61 vs 61 us in a dirty L2); a GELU in the merger's first GEMM epilogue (torch's erff, CUDA 13.0, and this build's, 13.2, differ on 7 of the 65536 BF16 inputs); vision proj adding into the residual (the LayerNorm after it takes its statistics from the unrounded FP32 sum); in the action turn: persistent tile groups for the decode rows GEMM (gate\|up 230 -> 275 us), the GDN states kept in L2 with an evict_last policy (no change at 6-24 layers), the decode attention on a smaller grid (no change: at 2.8 K keys it reads 11.6 MB at ~82% of DRAM), fewer registers for more resident rows-GEMM blocks (spills: 289 us); in the prefill: the WY DeltaNet over row segments so that a segment's workspace stays in L2 (60.2 -> 61.1-61.7 ms: the scan is a per-chunk latency chain, not workspace traffic), one scan block per SM (365 vs 303 us), the conv in the qkvz GEMM's epilogue (the CUTLASS MXFP8 GEMM equals cuBLASLt bit for bit, but the head-aligned 128-wide tiles the conv's l2 norm needs take 417 us vs 320); the decode DeltaNet conv inside the recurrence kernel (same values; the recurrence runs 1.6 waves at the DRAM rate, so the conv's loads land in every block's path, and the k-head's q / k conv state needs a cross-block counter: action turn +0.7 ms); the gated norm inside the output projection's rows GEMM (same values; each of its 256 blocks recomputes the 4096-wide gated vector: +8 us per layer); the decode recurrence with 32 state values per thread (128 blocks; 88 registers leave 5 per SM, capped at 72 it spills: at best equal) |
| Narrow long-row GEMMs take cuBLASLt's second heuristic result | SM110's heuristic offers no split-K algorithm; the second is 15-19% faster for N <= 4096 at 920 rows |
| Two-kernel WY DeltaNet | the three-kernel form hands S0 / v_new to its output kernel through DRAM (~24 MB per layer); 873 -> 805 us per layer, same values |
| One-kernel camera preprocessing | ~10 PyTorch kernels per camera -> one; vision 45.3 -> 41.0 ms, same values |
| Vision fc1 writes fc2's MXFP8 operand | the 27 MB BF16 activation is neither written nor re-read; 338 -> 132 us per layer |
| Long-row input projections leave their per-row scales to the readers | the in-place rescale moves 45 MB per layer; the conv run, WY gates, gated norm, attention prep and gate form the same bf16(y * rs) on load: prefill -2.4 ms, same values |
| WY scan launches a head's slices together; WY prep issues its k / v rows as async copies up front; attention prep 8 rows per block | phase stamps (`-DFRT_WYF_STAMPS`) showed the prep's loads paying a DRAM latency per round and the one-row prep bound by block turnover: prefill -1.1 ms, same values |
| Long-row gate\|up GEMM writes the down projection's NVFP4 operand (`frt_hy_gu_swiglu_fp4`) | the BF16 gate\|up product is 45 MB per layer at 920 rows, written and read back; CUTLASS's 2-SM block-scaled GEMM reads the weight through a paired view (tile j = gate block j \| up block j, no copy) and the epilogue forms SwiGLU and the static-scale operand from TMEM: 611 -> 338 us per layer, same values (cuBLASLt's accumulators; the epilogue's SiLU from two MUFU approximations equals the accurate form on all 65536 BF16 inputs) |
| Long-row output projection adds into the residual in its epilogue (`frt_hy_gemm_res_rowscale`) | the per-row-scaled FP32 product (15 MB per layer) went to memory and back for the post norm; output projection + post norm 348 -> 199 us per layer, same values |
| WY scan stages q with the chunk's prefetch and issues Q S0^T in the v_new loop | phase stamps + SASS: the chunk's time sat in two 16-step mma.sync chains (~150 cycles per step on SM110) and in 32 scattered q loads per thread; each accumulator keeps its k order: 7.2 -> 5.9 us per chunk, prefill -3.1 ms, same values |
| Persistent WY prep; the scan reads the k rows | per-item phase stamps: the one-item-per-block prep waited a DRAM latency at every block start and spent 5.8 us per item in a 15-step shuffle chain (the diagonal inverse) slowed by the other block's traffic. Two blocks per SM now loop over the items with the next item's k / v / q in flight, the diagonal blocks are solved a whole column per lane (each row's fmaf chain unchanged, no shuffle), P / w / u leave through shared memory in 16-byte rows, and k^T is no longer written (the scan takes the same fragments from the k rows by ldmatrix.trans): GDN 629 -> 541 us per layer, prefill -2.1 ms, same values; the prep is now at the DRAM rate of its 88 KB per item |
| Long-row gated norm / attention gate write the output projection's MXFP8 operand | the BF16 gated output (7.5 MB per layer) is neither written nor re-read; the scale exponent from the float's bits equals the log2f form on every finite float (checked); same values |
| FA4 tiles per site: vision 128 x 64, prefill 128 x 96 (`FRT_ORA_FA4_TILES`) | FA4 takes 128 x 128 on SM110 for every head dim; narrower key tiles: vision 406 -> 389 us per layer, prefill 239 -> 190 us per layer at 2000 keys (128 x 80 and 128 x 48 hang on SM110); step: vision -0.7 ms, prefill -0.7 ms. Values move by rounding only (another summation order): see Correctness |
| Vision LayerNorms one warp per row, 16-byte accesses | the block kernel quantized a row with 36 of its 256 threads behind three barriers; lane l holds columns 8l..8l+7 of each 256, the reductions keep the block kernel's tree order (two shuffles + three in-lane steps): with residual 160 -> 82 us, without 123 -> 38.5 us per call, same values (a first one-warp version with one 32-lane max per scale block: 218 us) |
| Vision attention with two Q tiles per CTA (FA4 `q_stage` 2) | FA4 keeps one Q tile per CTA on SM110; each row's arithmetic is unchanged with two: 388 -> 272 us per layer, same values (hd 256 does not fit) |
| Vision qkv projection with the 2D RoPE in its epilogue (`frt_hy_gemm_mx8_bias_rope`) | the RoPE kernel read and rewrote q / k (15 MB each way per layer). The q / k weight rows are permuted so every 32 accumulator columns hold 16 whole pairs (each output keeps its dot product); the epilogue adds the bias, rotates with the RoPE kernel's roundings (its bf16x2 add / sub equal FP32-then-round on all 2^32 operand pairs) and stages each warp's rows in shared memory for row-contiguous stores (from 32 rows at once: 311 us). qkv + RoPE 214 -> 151 us per layer in the graph, same values |
| Vision fc2 into the residual on the same kernel (`frt_hy_gemm_mx8_bias_res`) | cuBLASLt resolves its algorithm's kernel variant at launch: fc2 ran 122 us per layer in one process and 139 in another; the epilogue kernel gives its bias + beta = 1 values ((acc + y) + bias) at 126, every process |
| Vision merger linears on CUTLASS 2-SM 256 x 256 BF16 tiles (`frt_hy_gemm_bf16_bias`) | torch's cuBLAS takes 384 x 160 tiles at 798 rows (a third of the rows padding): 857 -> 413 us for the two, same values |
| Top-k sampler: each warp's top k + 1, then one merge | k + 1 block argmax rounds paid two block barriers each; (radix key, index) is a strict total order, so the warps' candidates give the same list: 100 -> 31 us per action slot, same tokens |
| Decode post-attention RMSNorm inside the gate\|up rows GEMM (`FRT_ORA_GU_ROWS_NORM`) | the persistent gate\|up kernel that carries it on SM120 is off on Thor; the rows GEMM with the norm in front gives the strided norm + GEMM values: 128 fewer kernels per action turn, action turn 84.8 -> 84.1 ms with the sampler |
| Long-row DeltaNet conv: SiLU from two MUFU approximations | equal to the accurate form on every BF16 input (exhaustive check `frt_hy_silu_bf16_mismatches`): prefill -0.5 ms, same values |
| Long-row gated norms: SiLU by table (`FRT_ORA_SILU_TABLE`) | the FP32 SiLU of a BF16 z from 65536 entries filled with the expression's values (the same instruction sequence in both kernels' SASS); the MUFU form differs on 1254 of the 2^32 (y, z) pairs once multiplied, so it is not used here: prefill -0.2 ms, same values |
| Single-stage certified text head | the int4 first stage is compute-bound on 20 SMs (verify round 32.9 -> 35.2 ms with it) |

### Options

| Variable | Default | Meaning |
|---|---|---|
| `FRT_ORA_VISION_MX8_FC1` | 1 | vision fc1 -> fc2 in MXFP8 from the epilogue; 0: BF16 + quantization kernel (the RTX tower's values) |
| `FRT_ORA_VISION_QKV_ROPE` | 1 | vision qkv projection with the RoPE in its epilogue; 0: cuBLASLt + RoPE kernel (same values) |
| `FRT_ORA_VISION_FC2_RES` | 1 | vision fc2 on the epilogue kernel; 0: cuBLASLt (same values) |
| `FRT_ORA_VISION_MERGER_GEMM` | 1 | merger linears on CUTLASS; 0: torch.addmm (same values) |
| `FRT_ORA_SILU_TABLE` | 1 | prefill gated norms take the SiLU from a table of the expression's values; 0: the expression (same values) |
| `FRT_ORA_GU_ROWS_NORM` | 1 | decode post-attention RMSNorm inside the gate\|up rows GEMM; 0: the norm kernel (same values) |
| `FRT_ORA_DECODE_FP4` | 1 | value-changing: 1 = NVFP4 images of the FP8 projections (qkvz, qkv, out, o) on the rows path, or a comma list of kinds; see Correctness |
| `FRT_ORA_DECODE_FP4_ROWS` | 4 | rows calls of at most this many rows take those images: one session's action rows (1) or a shared action turn's (2..4); 16 with scope `all`: also the verification rounds |
| `FRT_ORA_DECODE_FP4_SCOPE` | action | where they are taken: `action` (the action program only) or `all` (any rows call; value-changing for the reasoning text too) |
| `FRT_ORA_FA4_TILES` | 1 | FA4 tiles of the vision / prefill attention (128 x 64 / 128 x 96); 0: FA4's defaults (the values of the exact build) |
| `FRT_HY_WYF_VB` | 32 | state rows per WY scan block (16: measured slower) |
| `FLASHRT_HYBRID_SM110_LIB` | package dir | the library to bind |

The RTX program's `FRT_ORA_*` options apply as well (see [`ora_rtx_sm120.md`](ora_rtx_sm120.md)).

## Tests

```bash
pytest tests/test_ora_thor_registry.py tests/test_ora_rtx_frames.py   # CPU: registration, routing, the frames check
pytest tests/test_hybrid_sm110_kernels.py tests/test_hybrid_sm110_gdn.py tests/test_hybrid_sm110_rowscale.py \
       tests/test_hybrid_sm110_gu_swiglu.py tests/test_hybrid_sm110_res_rowscale.py tests/test_hybrid_sm110_vit.py \
       tests/test_hybrid_sm110_bias_rope.py tests/test_hybrid_sm110_bf16_bias.py tests/test_ora_thor_image.py
FRT_TEST_ORA_POLICY=<Ora-NVFP4> FRT_TEST_ORA_DRAFTER=<Ora-DFlash2-NVFP4> pytest tests/test_ora_thor_model.py
FRT_TEST_ORA_POLICY=<Ora-NVFP4> FRT_TEST_ORA_DRAFTER=<Ora-DFlash2-NVFP4> pytest tests/test_ora_thor_sessions.py  # sessions
FRT_TEST_ORA_POLICY=<Ora-NVFP4> FRT_TEST_ORA_DRAFTER=<Ora-DFlash2-NVFP4> pytest tests/test_ora_rtx_cameras.py   # other cameras
```
