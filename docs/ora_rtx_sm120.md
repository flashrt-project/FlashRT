# Ora on RTX SM120 (native, DFlash 2)

[Ora](https://github.com/amazon-far/Ora) is a 9B vision-language-action policy that reasons in words and controls
two robot arms at 30 Hz. Its decoder is a Qwen3.5-family hybrid: 24 gated DeltaNet layers (16 key / 32 value heads
of 128) and 8 gated attention layers (16 query / 4 KV heads of 256), hidden 4096, MLP 12288. The vision tower has 27
layers (hidden 1152, 16 heads of 72) and a 2 x 2 merger to 4096. Actions are 5 FSQ tokens per step, decoded into a
chunk of joint targets.

Every robot step is one observation turn: three cameras and a 20-d state are prefilled after the episode's
preserved context (about 920 rows), then a route token is chosen among `<think>`, 4096 action ids and task-done.

- **Action route.** Four more action tokens are sampled (top-25 at an adaptive temperature, with the progressive
  repeat guard), the FSQ decoder turns the five into an action chunk, and the observation is evicted.
- **Text route.** Greedy text with DFlash 2 speculative decoding; the turn stays in the context, and the client
  sends the same frame again.

This path runs the whole policy on FlashRT kernels on one RTX 5090. The episode session and the official streaming
server protocol are in the [FlashRT Nexus](https://github.com/LiangSu8899/FlashRT-Nexus) example `examples/ora_robot`.

| Part | Where |
|---|---|
| Kernels added for this model: decode fusions (gate\|up + SiLU, RMSNorm inside the projections), rows FP4 GEMM operand fusions, certified LM-head argmax, fused action sampler and route guard, chunked DeltaNet (WY form), prefill attention, vision attention 16 x 72, vision LayerNorm into MXFP8, DFlash 2 select / bookkeeping | `csrc/hybrid_sm120/` -> `libflashrt_hybrid_sm120.so` (C ABI, `hybrid_sm120.h`) |
| Binding: `Linear` (rows / long rows), `CertHead` | `flash_rt/hybrid_sm120.py` |
| Qwen3.5 decoder rows program, vision tower | `flash_rt/models/qwen3_5/pipeline_rtx.py`, `vision_rtx.py` |
| DFlash 2 drafter (Ora's block layout) | `flash_rt/models/dflash2/drafter_rtx.py` |
| Ora program: token layout, camera preprocessing, FSQ decoder, the step (observe / act / think) as CUDA graphs | `flash_rt/models/ora/` |

## Supported configurations

| Framework | Hardware | Checkpoints | Status |
|---|---|---|---|
| torch | SM 12.0 (RTX 5090 tested; `sm_120a` build) | `Amazon-FAR/Ora-NVFP4` policy (MLP NVFP4 with AWQ pre-quant scales and calibrated activation scales, attention / DeltaNet projections FP8 per row, heads and vision BF16) + `Amazon-FAR/Ora-DFlash2-NVFP4` drafter | validated |

Not supported: other GPUs (the kernels are built for `sm_120a`); more than one episode per model instance (one
resident context). The FP8 and BF16 policy checkpoints are not validated.

## Build

```bash
csrc/hybrid_sm120/build.sh            # -> flash_rt/libflashrt_hybrid_sm120.so (nvcc, sm_120a)
# CUDA toolkits without cuBLAS headers: point CUBLAS_ROOT at a cuBLAS (e.g. the nvidia-cublas-cu12 wheel)
CUBLAS_ROOT=<site-packages>/nvidia/cublas csrc/hybrid_sm120/build.sh
```

Tested with CUDA 12.8 (driver 570) and PyTorch 2.9.1+cu128.

## Usage

### Official streaming server

From an Ora checkout, with FlashRT and FlashRT Nexus on the path:

```bash
python -m examples.ora_robot.serve --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> --port 23171 \
  --camera base_0_rgb=450x600 --camera left_wrist_0_rgb=450x600 --camera right_wrist_0_rgb=450x600
```

The wire protocol, admission and contract fields are the official server's; stations and clients connect unchanged.

### Python

```python
from flash_rt.models.ora.program_rtx import OraRtx

m = OraRtx("<Ora-NVFP4>", "<Ora-DFlash2-NVFP4>", camera_shapes=[(450, 600)] * 3)
m.capture_all()                                   # vision, action turn and verify round as CUDA graphs
m.reset()
route = m.observe(frames, state, prompt="turn the mug right side up")   # 3 HWC uint8 frames, 20-d state
turn = m.act() if m.L.is_action(route) else m.think_spec()
```

`capsule()` / `restore()` snapshot and restore the episode at a turn boundary (the session uses them to run the
re-sent frame's turn speculatively).

### Options

Precision and memory:

| Variable | Default | Meaning |
|---|---|---|
| `FRT_VISION_FP8` | 1 | Vision block GEMMs as MXFP8 W8A8 on cuBLASLt; 0: BF16 |
| `FRT_HY_FP8_LONG` | `w8a8` | Prefill FP8 projections: `w8a8` MXFP8 activations; `w8a16` BF16 activations (a BF16 copy of the weight) |
| `FRT_HY_NVFP4_ACT` | `static` | Prefill / verify NVFP4 activations: the checkpoint's calibrated scale; `dynamic`: per tensor |
| `FRT_ORA_CERT_HEAD` | 1 | Verify rounds: certified argmax of the text head (+1.03 GB); 2: an int4 stage first (+0.63 GB more); 0: the BF16 head |
| `FRT_HY_FP4_UNITS` | 1 | NVFP4 weights get the rows-FP4 copy for W4A4 at 9..16 rows (about the size of the NVFP4 weights); 0: no copy, the 16 verify rows go to cuBLASLt |
| `FRT_ORA_EMBED_CACHE` | 1 | Steady-turn embedding rows on the device (+34 MB); the rest of the table stays in pinned host memory |

Kernel forms (each default is the measured faster form; 0 restores the previous form):

| Variable | Default | Form |
|---|---|---|
| `FRT_HY_ROWS_GU`, `FRT_HY_GU_PERSIST`, `FRT_HY_GU_NORM` | 1, 2, 1 | Decode gate\|up + SiLU in one persistent kernel (2 blocks / SM), the post-attention RMSNorm inside it |
| `FRT_HY_ROWS_NORM` | 1 | Decode input RMSNorm inside the qkvz / qkv projection and the final norm inside the heads (1 row) |
| `FRT_HY_ROWS_XP` | 1 | Rows GEMM reads the next chunk's activations with its weights (one n-tile); 2: every call |
| `FRT_HY_ATTN_DEC`, `FRT_HY_ATTN_NS` | 1, 4 | Decode attention in the one-warp form (3 blocks / SM); verify-row attention with 4 K/V stages |
| `FRT_HY_FP4_FUSED_OPS` | 1 | 9..16-row MLP: RMSNorm + operand quantization, SiLU + operand quantization, one kernel each |
| `FRT_ORA_FUSED_SAMPLER` | 1 | Route guard and each action slot's sampling + guard in one kernel (the Exp(1) draws stay torch's) |
| `FRT_ORA_FUSED_ACCEPT`, `FRT_DF_FAST_SELECT` | 1, 1 | Verify-round bookkeeping and the drafter's top-k / selector walk as kernels |
| `FRT_HY_GDN_WY` | 1 | Prefill DeltaNet in the chunked WY form on tensor cores; 0: row by row |
| `FRT_HY_PREFILL_ATTN`, `FRT_VISION_ATTN72` | 1, 1 | Prefill attention and vision attention on this library's kernels; 0: FA2 / SDPA |

The values below `FRT_HY_ROWS_XP` are bitwise the previous forms except where *Numerics* says otherwise.

## Numerics

The weights are the checkpoint's. By path:

| Path | Arithmetic |
|---|---|
| Decode (1..8 rows: the action turn) | Weight-only: NVFP4 / FP8 codes dequantized exactly to BF16 on tensor cores, BF16 activations, FP32 accumulation |
| Verification (9..16 rows) | MLP W4A4 with the calibrated activation scales (the official verify path), FP8 projections weight-only |
| Prefill (> 16 rows) | cuBLASLt: MLP W4A4 (calibrated scales), FP8 projections W8A8 (MXFP8 activations); per-row FP8 scales applied to the BF16 output |
| Attention | BF16 P, FP32 accumulation and online softmax; splits merged in a fixed order |
| DeltaNet prefill | Chunked WY form: q, k rounded to BF16 (as the official multi-row path), recurrent state FP32 |
| Vision | MXFP8 W8A8 block GEMMs; attention with FP16 P.V per 64-key tile |
| Route | FP32 scores of the 4098 route ids, greedy |
| Action slots | Top-25 sampling at the adaptive temperature with the repeat guard: the official sampler's tokens for the same generator draws (ties and +-0 included) |
| Text | Greedy over BF16-rounded logits; the certified head returns exactly the BF16 head's argmax |

- **Same values everywhere.** The certified head, the fused sampler and route guard, the decode fusions and the
  verify-round kernels give bit for bit the outputs of the paths they replace: tokens, FP32 scores, recurrent /
  conv / KV state and generator state.
- **Changed values.** Vision MXFP8 is a precision change and went through the gate under *Accuracy*. Split /
  merge orders (attention, cuBLASLt split-K) and the BF16 rounding of per-row-scaled outputs change FP32 rounding
  only.
- **Text and the 1-row path.** Text is greedy under the verify rows' numerics. 1-row decoding runs the weight-only
  MLP, so at near ties a 1-row greedy decode can pick another token.

Certified head. An int8 copy of the allowed rows gives coarse scores on FP16 tensor cores. A rigorous bound
(Cauchy-Schwarz on the quantization error, generous FP32 accumulation terms, directed rounding) excludes every row
that cannot reach the winner's BF16 value. The few remaining rows (18 per verify round at the median) get their
exact logits with the BF16 head's own rows-GEMM arithmetic.

## Accuracy

- **Vision MXFP8 gate.** On 82 validation probes, the action error against the recorded future actions moves by
  +0.0012 +- 0.0009 relative to BF16. A BF16 tower whose output is perturbed by 2^-9 moves it by +0.0023 +- 0.0008.
  In the closed loop on seeds 2-4, both towers succeed on the same 7 of 9 episodes.
- **Closed loop.** On the official harness and tasks (the station on the same card), seeds 0-1 succeed on 5 of 6
  episodes, the same count as the official runtime.

## Performance

RTX 5090 32 GB, driver 570, CUDA 12.8, PyTorch 2.9.1. Server step with three 450 x 600 cameras and about 2 K tokens
of context:

| Stage | ms | Floor | Bound by |
|---|---|---|---|
| Vision (3 x 1064 patches) | 10.0 | ~7.4 | FP8 GEMMs at the tensor-core rate; attention at ~74% of the BF16 rate |
| Prefill (~920 rows) | 23.7 | ~18.5 | GEMMs at the tensor-core / L2 rate under the 575 W power cap |
| Action turn (4 sequential rows) | 14.5 | 11.8 | Memory: 4 passes x 5.0 GB at 1.695 TB/s |
| FSQ decode | 0.3 | | |
| DFlash 2 verify round (16 rows + drafter) | 6.23 | ~3.8 | Memory: target weights 2.85 + int8 head 0.6 + drafter 0.4 |

The action turn's GEMMs run at the pure-read rate plus about 1 us per launch. What remains above the floor:
- launch ramps of about 512 GEMMs per turn;
- decode attention at long contexts;
- the DeltaNet decode kernels.

Closed loop: the official harness, tasks and client on seeds 0-1 (6 episodes), with the station on the same card.
The official column is the official TensorRT-LLM serving stack (mixed NVFP4 / FP8, DFlash 2), run on an RTX 5090
host with driver 580.

| | Official | FlashRT native |
|---|---|---|
| Model latency per request p50 / p95 | 95.6 / 102.8 ms | **52.1 / 55.9 ms** |
| p99 / max | 262.3 / 322.2 ms | 146.5 / 249.3 ms |
| First request | 296 ms | 170 ms |
| Chunk underflows (think turns) | 37 (37) | 26 (34) |
| Wall time | 126.63 s | 122.12 s |
| Success | 5/6 | 5/6 |

## Reproducing

```bash
pytest tests/test_hybrid_sm120_{ops,rows_gemm,decode_fusions,cert_head,prefill,dflash2}.py
FRT_TEST_ORA_POLICY=<Ora-NVFP4> FRT_TEST_ORA_DRAFTER=<Ora-DFlash2-NVFP4> pytest tests/test_ora_rtx_model.py
```

The kernel tests use synthetic tensors. The model tests draw their own pictures and check four things:
- speculative text equals serial greedy decoding under the verify numerics;
- the CUDA graphs equal the eager turns;
- the fused paths equal their PyTorch forms;
- `reset` gives the same episode again.
