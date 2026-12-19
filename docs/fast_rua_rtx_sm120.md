# Fast-RUA 27B on RTX SM120 (native, DFlash 2)

Fast-RUA-27B is a Qwen3.5-family vision-language agent that drives a robot through tool calls (`qwen3_xml` form).
Its decoder is hybrid: 48 gated DeltaNet layers and 16 gated attention layers (hidden 5120, 24 query / 4 KV heads
of 256). The vision tower has 27 layers (hidden 1152, 16 heads of 72), and a 2 x 2 merger maps it to 5120.

This path runs the whole model on FlashRT kernels on one RTX 5090. It does greedy speculative decoding with the
model's DFlash 2 drafter. For agent conversations that resend the whole history every turn, it serves through a
[FlashRT Nexus](https://github.com/LiangSu8899/FlashRT-Nexus) resident-prefix session (`docs/agent_session.md`
there). Each turn then only prefills what changed since the last one.

| Part | Where |
|---|---|
| Kernels: rows GEMM (R <= 16, NVFP4 / FP8 weight-only), cuBLASLt long-row GEMM wrapper, rows / ring attention, gated DeltaNet (row recurrence, verification + fold, chunked tensor-core prefill), norms, rotary, DFlash 2 drafter kernels, vision LayerNorm / rotary / quantization | `csrc/hybrid_sm120/` -> `libflashrt_hybrid_sm120.so` (C ABI, `hybrid_sm120.h`) |
| ctypes binding, weight packing, `Linear` | `flash_rt/hardware/blackwell/hybrid_sm120.py` |
| Decoder weights (checkpoint -> packed device tensors) | `flash_rt/models/qwen3_5/weights_rtx.py` |
| Decoder: one resident sequence, rows program (`COMMIT` / `PEEK` / fold) | `flash_rt/models/qwen3_5/pipeline_rtx.py` |
| Speculative cycle (verify, accept, commit, context, draft as one CUDA graph) | `flash_rt/models/qwen3_5/speculative_rtx.py` |
| Vision tower (one CUDA graph per image grid) | `flash_rt/models/qwen3_5/vision_rtx.py` |
| DFlash 2 drafter | `flash_rt/models/dflash2/drafter_rtx.py` |
| PyTorch reference decoder (precision oracle, teacher-forced logits) | `flash_rt/models/qwen3_5/reference_torch.py` |
| Vision tower reference (the transformers module in CUDA graphs; debugging only) | `flash_rt/models/qwen3_5/vision_reference.py` |
| Frontend: chat rendering, images, positions, model primitives | `flash_rt/frontends/torch/fast_rua_rtx.py` |

## Supported configurations

| Framework | Hardware | Target checkpoint | Status |
|---|---|---|---|
| torch | SM 12.0 (RTX 5090 tested; `sm_120a` build) | ModelOpt `MIXED_PRECISION` export: MLP and `lm_head` NVFP4, attention and DeltaNet projections FP8 per tensor, the rest BF16 | validated |

Not supported. These fail before any launch, or are absent:
- Other GPUs. `flash_rt.hardware.blackwell.hybrid_sm120.require_device` raises on anything but SM 12.0, including
  SM 12.1.
- Batch > 1. The frontend holds one resident sequence.
- Sampling. Decoding is greedy, like the official serving script at temperature 0.
- FP8 KV cache. KV is BF16.
- The checkpoint's MTP head, which is ignored.
- Through `flash_rt.load_model`. This model is instantiated directly, like the other text and agent frontends.

## Build

The kernels build as a separate library behind a CMake switch that is off by default. Prefill attention uses the
FA2 C library (`libflashrt_fa2_raw.so`, head dim 256, BF16). Both libraries land in `flash_rt/`:

```bash
cmake -S . -B build-hybrid -G Ninja -DGPU_ARCH=120 -DFLASHRT_SLIM_BUILD=ON \
  -DFLASHRT_ENABLE_HYBRID_SM120=ON \
  -DFLASHRT_ENABLE_NATIVE_CPP=ON -DFA2_ARCH_NATIVE_ONLY=ON -DFA2_HDIMS=256 -DFA2_DTYPES=bf16
cmake --build build-hybrid --target flashrt_hybrid_sm120 flashrt_fa2_raw -j8
PYTHONPATH=. python -m pytest -q tests/test_hybrid_sm120_loader.py \
  tests/test_hybrid_sm120_ops.py tests/test_hybrid_sm120_rows_gemm.py
```

With CUDA 13.0 and 8 jobs, the hybrid library builds in seconds and the FA2 library in about 1.5 min. For kernel work,
`csrc/hybrid_sm120/build.sh` rebuilds only the changed sources of the hybrid library with the same flags.
`FLASHRT_HYBRID_SM120_LIB` and `FLASHRT_FA2_RAW_LIB` point the bindings at libraries elsewhere. Runtime Python
dependencies: `torch`, `transformers` (processor, tokenizer, vision config), `safetensors`, `numpy` and `Pillow`.
The OpenAI-compatible server additionally needs `fastapi` and `uvicorn`.

The unit tests compare these kernels with PyTorch or FP64 references:
- rows attention;
- the DeltaNet conv and recurrence, its verification + lazy fold, and the chunked form;
- the rows GEMM in every format, segment scale and epilogue, including the K split across blocks;
- the long-row path with its activation quantization;
- the vision LayerNorm with MXFP8 output, activation quantization and 2D rotary;
- load-time fail-fast checks.

The drafter kernels (`df_*`, ring attention) and the small decoder kernels (norms, gates, argmax) are checked at
model level instead, in `tests/test_fast_rua_rtx_model.py` on the real checkpoint (pictures drawn by the test):
- the decoder layer by layer against `reference_torch.py`, on the rows path and the long-row path;
- the vision tower against the transformers module in FP32: closer to it than that module in BF16;
- the drafter kernels against `draft_reference`;
- speculative decoding against serial greedy decoding of the target, and graph replay against eager cycles;
- the session primitives: `reset`, a capsule restored after another branch of the conversation ran from it, and the
  capture taken inside one prefill segment (the state at its row; same reply after a restore).

The whole model is checked by the teacher-forcing gate below. `tests/test_fast_rua_rtx_renderer.py` (no GPU) checks
image identity: a file rewritten in place, the same bytes again, a recompute after eviction.

Set `FRT_TEST_HYBRID_CKPT=<checkpoint>` to run the GEMM tests on real checkpoint tensors, and also
`FRT_TEST_DFLASH2_DRAFTER=<drafter>` for the model-level tests (under a minute on an RTX 5090).

## Checkpoints

- **Target.** The ModelOpt mixed-precision export of Fast-RUA-27B (`hf_quant_config.json`: `MIXED_PRECISION`).
  Weights are stored once, in the checkpoint's own layout. NVFP4 block scales are interleaved 128 x 4 at load.
- **Drafter.** The DFlash 2 drafter that the official serving script uses (5 layers, block 8). Its
  `config.json` `dflash_config.target_layer_ids` names the target layers it reads.
- **Draft vocabulary (optional).** An ascending int64 tensor (`.pt` or `.npy`) of token ids that the drafter may
  propose. The drafter's LM head then reads only those rows: 64 K ids read 189 MB instead of 715 MB per cycle.
  Every emitted token is still the target's greedy choice: the vocabulary changes how many drafts are accepted,
  not which tokens can be emitted. On the replay subset the 64 K vocabulary left all 27 replies unchanged (see
  *Speculative decoding* under Numerics for when acceptance can matter). One way to build it:
  1. Tokenize prompts and replies the agent produces in its deployment.
  2. Fill up to 65 536 ids with the lowest remaining ids (BPE merge order roughly follows frequency).

  A vocabulary built without three held-out episodes covered 100% of their output tokens, and their replies were
  unchanged.

## Usage

### OpenAI-compatible server (with a Nexus session)

```bash
PYTHONPATH=<FlashRT>:<Nexus>:<Nexus>/examples PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m fast_rua_agent.server --model <checkpoint> --drafter <drafter> \
  --draft-vocab <draft_vocab.pt> --drafter-fp4 --host 127.0.0.1 --port 8000
```

The server replaces the official vLLM endpoint that the Fast-RUA harness talks to:
- `POST /v1/chat/completions`: tools, non-streaming or SSE; `usage.flashrt_timing` gives render / vision /
  prefill / decode times;
- `GET /v1/models`;
- `GET /health`;
- `GET /v1/session`: admission counters.

Point the harness's base URL at it and keep its served model name (`--served-name`, default `rua`). Startup loads
the model (about 1 min) and runs one warm-up request, which captures the decode and vision graphs. Requests then
run one at a time. For a request that extends the resident conversation, only the new rows are prefilled. For one
that diverges, the session restores the closest capsule (its state captured at a message boundary). Captures cost
no extra prefill pass. The server and SAM3 fit on the same 32 GB card in the LIBERO closed loop.

### Python

```python
from flash_rt.frontends.torch.fast_rua_rtx import FastRuaTorchFrontendRtx

fe = FastRuaTorchFrontendRtx("<checkpoint>", "<drafter>", max_seq=16384,
                             draft_vocab="<draft_vocab.pt>", drafter_fp4=True)
fe.reset()                                    # empty resident sequence
prep = fe.prepare(messages, tools)            # OpenAI-style messages (text + image_url parts), tools
first = fe.prefill(prep, 0)                   # commit prompt rows 0 .. S-1, returns the first token
toks = fe.decode(first, max_tokens=512)       # greedy speculative decode (CUDA graph)
reply = fe.respond(prep, 0, toks, tools)      # {"content", "calls", "finish", ...}
```

An `image_url` is a data URL or a local file (a path or a `file://` URL); other URLs are refused. Images are
identified by content: a data URL by its text, a file by the bytes read when the request is prepared. The grid, the
pixels and the prefix keys all follow that identity, so a file rewritten in place between requests (a camera frame
saved to the same path) is a new image, and a session's prefix match stops before it.

The frontend exposes primitives over its resident sequence:
- `state_regions` / `committed` / `rewind` / `reset`: the state a capsule freezes;
- `prefill(prep, start, cuts, at_cut, cut_sink)`: prefill from `start`, with capture points.

The caller decides what to keep. The Nexus `FastRuaAgent` (`examples/fast_rua_agent/agent.py` in Nexus) is the
reference caller. Without a session, call `reset()` before each unrelated request.

### Options

| Constructor argument | Default | Meaning |
|---|---|---|
| `max_seq` | 16384 | KV and position capacity. A prompt plus 16 rows must fit, and decode stops at the capacity. |
| `prefill_chunk` | 1024 | rows per long-row prefill step |
| `draft_vocab` | `None` (full vocabulary) | token ids the drafter proposes from |
| `drafter_fp4` | `False` | drafter's large weights in NVFP4 instead of FP8. Same acceptance on the replay set; the server examples pass it. |
| `vision` | `"native"` | `native` (FlashRT kernels, BF16 GEMMs), `fp8` (MXFP8 GEMMs, experimental: fails the accuracy gate) or `hf` (reference / debugging only: the transformers module in a CUDA graph) |
| `proj_fp4_src` | `None` | experimental: the BF16 checkpoint, used to quantize the attention / DeltaNet projections to NVFP4 (decode cycle -7%, accuracy at the official server's level, below this path's gate) |

Environment variables. Defaults are the validated configuration; the rest are tuning and diagnosis switches.

| Variable | Default | Meaning |
|---|---|---|
| `FRT_FASTRUA_VISION` | `native` | default of `vision` |
| `FRT_FASTRUA_PROJ_FP4_SRC` | unset | default of `proj_fp4_src` |
| `FLASHRT_HYBRID_SM120_LIB`, `FLASHRT_FA2_RAW_LIB` | in `flash_rt/` | library paths |
| `FRT_GDN_CHUNK_MIN` | 48 | committed DeltaNet runs of this many rows or more use the chunked tensor-core kernel (0: always the row recurrence) |
| `FRT_SPEC_SIDE_FOLD` | 1 | the accepted rows are folded into the DeltaNet states of all layers in one launch, on a side branch of the cycle graph beside the drafter. 0 goes back to `FRT_SPEC_LAZY_FOLD`. Same tokens in every mode. |
| `FRT_SPEC_FOLD_HPB` | 24 | side fold: v-heads per block (48 layers x 48 heads / this = blocks) |
| `FRT_SPEC_LAZY_FOLD` | 1 | with the side fold off: the next cycle's verification folds the accepted rows. 0 folds at the end of each cycle instead (slower). |
| `FRT_HY_PDL` | 1 | programmatic dependent launch for the small kernels |
| `FRT_HY_GEMM_PDL` | 0 | rows GEMMs with PDL (measured slower) |
| `FRT_HY_TPB`, `FRT_HY_KB` | 0 (by shape) | rows GEMM: 16-row tiles per block; K split across blocks |
| `FRT_HY_PREFETCH_MB` | 8 | rows GEMM: L2 prefetch of the next weight (0: off) |
| `FRT_HY_ATTN_SPLITS_PER_SM` | 0.5 | rows attention: key splits per KV head per SM |

## Numerics

- **Rows GEMM (R <= 16: decode, verification, drafter).** The weight is dequantized exactly (E2M1 x E4M3 per 16 x
  FP32 global, or E4M3 x per-tensor scale) to BF16 on the tensor cores. Activations are BF16 and accumulation is
  FP32: the weight-only (A16) reading of the checkpoint. DeltaNet `a` / `b` (BF16 in the checkpoint) join the
  qkvz GEMM as a two-term E4M3 split, whose error is at BF16 rounding.
- **Long rows (prefill chunks).** cuBLASLt runs on the same weights:
  - NVFP4 activations take a per-tensor global scale with E4M3 scales per 16.
  - FP8 weights run as MXFP8: activations take UE8M0 scales per 32, and the weight's per-tensor scale goes into
    alpha.
  - DeltaNet `a` / `b` stay BF16.

  cuBLASLt workspaces belong to the caller: the vision tower on its side stream has its own.
- **DeltaNet.** The recurrent state is FP32 and the conv state BF16. Prefill runs of 48 rows or more use 16-row
  chunks on FP16 tensor cores with FP32 accumulation. Decode and verification use the row recurrence, and
  verification + fold equals committing the accepted rows.
- **Attention.** KV is BF16. Prefill uses FA2 BF16; verification and decode use split-KV rows attention.
  Split reductions run in a fixed order.
- **Vision tower.** BF16 GEMMs with fused bias and residual epilogues, and torch SDPA attention. Relative error
  against FP32 is 1.86%, against 2.38% for the transformers module in BF16.
- **Speculative decoding.** Every emitted token is the target's greedy choice at that position; the drafter decides
  how many tokens a cycle commits. The decode attention sizes its key splits from the live key count, so where the
  cycle boundaries fall can reorder a position's attention sums and flip a near-tie. On the replay set the NVFP4
  drafter weights and the 64 K draft vocabulary changed none of 27 replies; a different drafter (PEAR's DFlash 2,
  much lower acceptance on this model) changed 5 of 45.
- **Determinism.** Replies are bitwise reproducible across processes on the same GPU and build.

## Accuracy

The check is teacher forcing on 16 recorded harness requests (16 episodes, turns 1-7: prompt plus the recorded
reply). At every reply position it compares with the unquantized BF16 checkpoint run through the transformers
model:
- top-1 agreement;
- KL(BF16 || engine) over the top 64 logits;
- flips where the BF16 top-1 / top-2 margin exceeds 1.

The gate is KL <= 0.0035, no flip above margin 1, and top-1 >= 98.5%. Swapping one exact implementation for
another moves top-1 by about ±0.4 pp and KL by about ±0.0003, so differences smaller than that are noise.

| Engine | top-1 vs BF16 | KL vs BF16 | flips, margin > 1 |
|---|---|---|---|
| Official vLLM server (same checkpoint, FP8 KV) | 98.02% (1780 / 1816) | 0.0055 (top-20 logprobs only) | 0 |
| This path, fresh prefill | **98.74%** (1809 / 1832) | **0.0030** | **0** |
| This path, production session (capsules, in-segment captures) | 98.47% (1804 / 1832) | 0.0030 | 0 |

## Performance

Setup:
- RTX 5090 32 GB, driver 580.159.03, CUDA 13.0, PyTorch 2.13.0+cu130, transformers 5.20.2.
- Workload: 144 requests recorded from 18 LIBERO episodes of the Fast-RUA harness (6 tasks x 3 seeds), replayed in
  recorded order, one episode after another. Prompts average 11.07 K tokens, with 512 x 512 pictures of 256 tokens
  each, and turns add new pictures. Replies average 111 tokens; `max_tokens` is 512.
- Batch 1, greedy. Both engines reuse the previous turn's prefix and decode with DFlash 2.

Official baseline: vLLM 0.32.0 with the official `serve_vllm.sh` flags (DFlash 2 with 7 drafts, prefix caching with
mamba align, chunked prefill, `qwen3_xml` tool parser). The only changes are to fit one 32 GB card:
- tensor parallel 1;
- `max_model_len` 16384;
- `max_num_seqs` 1;
- `gpu_memory_utilization` 0.95;
- `max_num_batched_tokens` 2048;
- FP8 KV cache with a 3 GiB KV budget.

Latency is the wall time per request, measured by one streaming HTTP client for both servers:

| Per request | Official vLLM | FlashRT native | Speedup |
|---|---|---|---|
| Mean | 956.0 ms | **468.0 ms** | **2.04x** |
| p50 / p90 | 932.7 / 1288.5 ms | 466.6 / 649.8 ms | 2.00x / 1.98x |
| Slowest request | 1615.6 ms | 954.5 ms | |
| First token | 518.8 ms | 134.0 ms | 3.87x |
| Decode | 3.85 ms/token | 2.91 ms/token | 1.32x |
| Accuracy (top-1 / KL vs BF16) | 98.02% / 0.0055 | 98.74% / 0.0030 | |

Native first-token and decode times come from the in-process replay, which runs the same agent code as the server:
- first token is render + vision + prefill, mean 1039 new rows after 10.0 K reused rows;
- decode averages 4.80 tokens per target cycle, with a cycle of 14.0 ms at 12 K context.

That replay's mean is 464.4 ms per request, so HTTP and serialization add 3.7 ms. Per request, the speedup averages
2.14x (median 1.96x, smallest 1.29x). The two native replays produce the same replies, and both engines produce
111-112 tokens per reply on average.

| Task (requests) | Official vLLM | FlashRT native | Speedup |
|---|---|---|---|
| libero_goal_t0 (26) | 991.5 ms | 501.4 ms | 1.98x |
| libero_goal_t5 (30) | 912.2 ms | 450.7 ms | 2.02x |
| libero_goal_t7 (23) | 935.8 ms | 456.6 ms | 2.05x |
| libero_object_t0 (21) | 954.4 ms | 476.2 ms | 2.00x |
| libero_object_t7 (24) | 959.0 ms | 457.3 ms | 2.10x |
| libero_spatial_t2 (20) | 996.6 ms | 468.1 ms | 2.13x |

### LIBERO closed loop

This uses the official harness with SAM3 on the same card.

The official full configuration and SAM3 do not fit on one 32 GB card together. The official column is therefore
an earlier run of the same harness, tasks and seeds on this machine, served by vLLM without prefix caching or
DFlash 2. Its success rates are comparable; its latency is not the official configuration's latency, which is
the replay above.

| Task | Official (seeds 1-3) | Native (seeds 1-3) | Native (seeds 4-9) |
|---|---|---|---|
| libero_goal_t0 | 3/3 | 3/3 | 5/6 |
| libero_goal_t5 | 0/3 | 1/3 | 0/6 |
| libero_goal_t7 | 3/3 | 3/3 | 5/6 |
| libero_object_t0 | 3/3 | 3/3 | 6/6 |
| libero_object_t7 | 2/3 | 2/3 | 5/6 |
| libero_spatial_t2 | 3/3 | 3/3 | 6/6 |
| **Total** | **14/18** | **15/18** | **27/36** |
| Model latency per call (harness) | 2918 ms | 465 ms | 468 ms |

Seeds 1-3 give the same outcome on 17 of 18 episodes; `libero_goal_t5` seed 1 succeeds only on native. Over seeds
1-9 the native path reaches 42/54. Code versions whose teacher-forcing results lie inside the noise band scored
40-44 of 54 (paired sign test p ≈ 0.22 for the widest pair). Task success at this sample size does not separate
them; the token-level gate does.

### Where the time goes

At 12 K context, a decode cycle (8 verification rows plus the drafter) takes 14.0 ms.
- The weight GEMMs stream at 1.53-1.66 TB/s, which is 90-98% of the card's measured 1.695 TB/s pure-read rate.
- The rest is the serial latency of the DeltaNet and attention chains.
- The estimated floor is about 11.8 ms: the weights at the pure-read rate plus the state traffic.

Prefill:
- cuBLASLt runs FP8 at about 600 TFLOP/s and NVFP4 at about 1.1-1.3 PFLOP/s.
- The chunked DeltaNet takes 90 µs per layer for 1024 rows.
- A 512 x 512 picture (1024 patches) runs through the vision tower in 14.4 ms. It overlaps the text prefill on a
  side stream.

## Reproducing

- Accuracy: `flash_rt/models/qwen3_5/reference_torch.py` gives the teacher-forced BF16 logits. Run the frontend's
  `prefill` over prompt + recorded reply and compare per position.
- Latency: record request bodies with the Nexus server's `FRT_AGENT_DUMP_DIR=<dir>` while the harness runs. Then
  replay them in order with `examples/fast_rua_agent/replay.py` in Nexus against each server (same client, same
  order).
- Closed loop: point the official harness at the server.

The recorded requests are not part of this repository.
