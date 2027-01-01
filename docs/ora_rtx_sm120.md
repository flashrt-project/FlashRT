# Ora on RTX SM120 (native, DFlash 2)

[Ora](https://github.com/amazon-far/Ora) is a 9B vision-language-action policy that reasons in words and drives two
robot arms at 30 Hz. This path runs the whole policy on FlashRT kernels on one SM120 card (RTX 5090, RTX PRO 6000
Blackwell): the vision tower, the Qwen3.5-family hybrid decoder (24 gated DeltaNet + 8 gated attention layers,
hidden 4096), the action sampler and FSQ decoder, and text with the DFlash 2 drafter. Behind the official streaming
server it is a drop-in backend (the session is the [FlashRT Nexus](https://github.com/LiangSu8899/FlashRT-Nexus)
example `examples/ora_robot`).

## Results

Official: the Ora TensorRT-LLM serving stack with the same checkpoints (mixed NVFP4 / FP8, DFlash 2). Both stacks run
behind the official harness, station, tasks and client; latencies are the client's, per request.

### RTX 5090

Same host, seeds 0-4 x 3 tasks (15 episodes), real-time simulator clock.

| | Official | FlashRT | Speedup |
|---|---|---|---|
| Action request, p50 / p95 | 95.1 / 100.6 ms | **51.2 / 54.6 ms** | **1.86x / 1.84x** |
| Request with reasoning text, p50 / p90 | 250.2 / 281.6 ms | **132.0 / 162.0 ms** | **1.90x / 1.74x** |
| All requests, p99 / max | 270.1 / 311.7 ms | 144.1 / 182.3 ms | 1.87x / 1.71x |
| First request of an episode (median) | 304 ms | 171 ms | 1.78x |
| Model time per episode (median) | 12.2 s | 6.7 s | 1.83x |
| Action chunks that arrived late (underflows) | 86 | 71 | |
| **Task success** | **9 / 15** | **11 / 15** | |

| Task (5 seeds each) | Official | FlashRT |
|---|---|---|
| count one into opaque box | 5 / 5 | 5 / 5 |
| in-hand transfer to the other side | 4 / 5 | 4 / 5 (the same seed fails) |
| turn mug right side up | 0 / 5 | 2 / 5 |

Actions are sampled (temperature 0.05 and up), so single episodes flip between runs; there is no task on which the
native path does worse.

### RTX PRO 6000 Blackwell Server Edition

One card on Hugging Face Jobs (600 W, ECC on), both stacks on the same machine, seeds 0-9 x 3 tasks (30 episodes
each; the official seeds 0-4 ran before and 5-9 after the native run). The container has no GPU graphics, so the
simulator renders on the CPU and the station runs in lockstep: the latencies are the model's, and the success
rates are not comparable with the real-time runs above.

| | Official | FlashRT | Speedup |
|---|---|---|---|
| Action request, p50 / p95 | 88.0 / 92.4 ms | **54.7 / 57.4 ms** | **1.61x / 1.61x** |
| Request with reasoning text, p50 / p90 | 241.5 / 282.9 ms | **145.2 / 169.2 ms** | **1.66x / 1.67x** |
| All requests, p99 | 258.4 ms | 155.0 ms | 1.67x |
| First request of an episode (median) | 312 ms | 192 ms | 1.62x |
| Model time per episode (median) | 11.4 s | 7.0 s | 1.63x |
| **Task success** | **22 / 30** | **22 / 30** | |

| Task (10 seeds each) | Official | FlashRT |
|---|---|---|
| count one into opaque box | 10 / 10 | 10 / 10 |
| in-hand transfer to the other side | 8 / 10 | 7 / 10 (seeds 1 and 9 fail in both) |
| turn mug right side up | 4 / 10 | 5 / 10 |

The server edition reads memory at 1.53 TB/s (the RTX 5090: 1.70) and runs its SMs at about 2.3 GHz under this load,
so the native turns, which are bound by weight streaming, take longer than on the 5090, while the official stack's
compute-bound stages gain from the 188 SMs.

Server step (three 450 x 600 cameras, ~2 K tokens of context):

| Stage | Official | FlashRT | Speedup |
|---|---|---|---|
| Vision tower (3 x 1064 patches) | 18.6 ms | 9.7 ms | 1.92x |
| Prefill of the observation (~920 rows) | 51.6 ms | 22.9 ms | 2.25x |
| Action turn (4 tokens) + tail rows | 16.3 + 5.9 ms | 14.3 ms (tail off the critical path) | 1.55x |
| **Step** | **92.0 ms** | **47.2 ms** | **1.95x** |

## Correctness

- **Same semantics.** Cameras, resolution, chunk length, sampling (top-25, adaptive temperature, progressive repeat
  guard), text stops, eviction and the task checks are the official ones; the official server, station and
  evaluator run unchanged.
- **Text at a temperature is the target's own distribution.** With a text temperature the verify round keeps each
  draft with the target's top-k probability of it and otherwise draws from the rest, which is speculative sampling
  for a deterministic draft: accepted tokens and the next token are distributed as samples of the target alone
  (the rule of the official `greedy_draft_accept`; checked on the kernel with every kind of draft). At temperature
  0 the same round gives the certified greedy round's text.
- **The protocol's other turns are the template's.** A turn without the state text, an operator's chat message on
  an observation or as text alone, and a reply without reasoning are rendered token for token as the checkpoint's
  chat template renders them (`tests/test_ora_layout_turns.py`, on the CPU).
- **Exact where the arithmetic is the same.** The certified text head, the fused sampler and route guard, the
  decode fusions and the verify-round kernels give the outputs of the paths they replace bit for bit (tokens, FP32
  scores, recurrent / conv / KV state, generator state). Speculative text equals greedy decoding under the verify
  numerics.
- **Precision changes went through gates.** The MXFP8 vision tower moves the action error on 82 validation probes
  by +0.0012 +- 0.0009 against the BF16 tower, less than a 2^-9 perturbation of the BF16 tower's output does
  (+0.0023 +- 0.0008). Split / merge orders (attention, cuBLASLt split-K) change FP32 rounding only.
- **Closed loop.** The task results above.

## Usage

### Build

```bash
cmake -S . -B build-hybrid -G Ninja -DGPU_ARCH=120 -DFLASHRT_SLIM_BUILD=ON -DFLASHRT_ENABLE_HYBRID_SM120=ON
cmake --build build-hybrid --target flashrt_hybrid_sm120     # -> flash_rt/libflashrt_hybrid_sm120.so
# or, for kernel work (changed sources only): csrc/hybrid_sm120/build.sh
# toolkits without cuBLAS headers: CUBLAS_ROOT=<site-packages>/nvidia/cublas csrc/hybrid_sm120/build.sh
```

Tested with CUDA 12.8 (driver 570, PyTorch 2.9.1) and CUDA 13.0 (driver 580, PyTorch 2.12).

### Official streaming server

From an Ora checkout, with FlashRT on the path:

```bash
python <FlashRT-Nexus>/examples/ora_robot/serve.py --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> --port 23171 \
  --camera base_0_rgb=450x600 --camera left_wrist_0_rgb=450x600 --camera right_wrist_0_rgb=450x600
```

### Python

```python
from flash_rt.models.ora.program_rtx import OraRtx

m = OraRtx("<Ora-NVFP4>", "<Ora-DFlash2-NVFP4>", camera_shapes=[(450, 600)] * 3)
m.capture_all()                                   # vision, action turn and verify round as CUDA graphs
m.reset()
route = m.observe(frames, state, prompt="turn the mug right side up")   # 3 HWC uint8 frames, 20-d state
turn = m.act() if m.L.is_action(route) else m.think_spec()
```

`capsule()` / `restore()` snapshot and restore the episode at a turn boundary. A turn that would not fit in
`max_seq` (default 16384 rows) raises `token_limit`, as the official runtime does.

### Text at a temperature, operator chat, proprioception off

```python
m.set_text_sampling(0.1, 10)                      # later text turns: top-10 samples at T = 0.1 (0: greedy)
turn = m.think_spec(temperature=0.6, top_k=10)    # or per turn (think / think_begin take the same)

route = m.observe(frames, None)                   # a robot turn without the state text (proprioception off)

m.observe(frames, state, text="What is on the table?", reply="think")     # an operator's message on an observation:
reply = m.think_spec(keep_done=False)                                     # the text route is forced; no task-done
m.observe(None, None, text="and the other arm?", reply="think")           # a follow-up of text alone (no cameras)
m.observe(frames, state, text="One word: ready?", reply="direct")         # a reply without reasoning
```

A text temperature makes every text token a sample of the `top_k` (1 to 64) BF16-rounded scores, drawn from the
device generator (a session's own stream when it has one; a capsule restores it). `frt_hy_text_sample` does a verify
block in two kernels: the masked top k of each row, then per row the draft kept with the target's probability or a
draw without it; its settings and uniforms are device values, so one captured round (`"spec_s"`) serves every
setting. The sampler reads the full text head where the greedy round reads the certified copy: a verify round takes
6.85 ms instead of 6.20 ms on an RTX 5090. The whole vocabulary at a temperature (`top_k` 0) is not sampled.

Chat turns are turns of the same sequence, preserved like reasoning turns. A turn whose rows fit the prefill
buffer (the cameras with about a hundred tokens of text at the default size, more with `max_turn_rows`) is one
chunk; a longer task prompt or chat message is appended in chunks of the buffer.

### Uploaded media, other cameras, authored turns, a turn's own action top-k

```python
tokens = m.vision_embed(patches, [(gh, gw), ...])            # vision tokens of media of any size
m.observe_prefix(ids, pos3, segments, [(row, tokens)], forced=None)   # a turn the host prepared; then think_spec(...)
m.observe(frames_of_other_sizes, state, other_cameras=True)  # an episode with its own cameras
m.observe(frames, state); m.append_assistant(token_ids)      # an assistant turn written by someone else
m.act(top_k=5)                                               # this action turn at another top-k than the model's
```

A chat with an uploaded image or video is lowered by the checkpoint's own adapter on the host (how a video is
sampled, the turn's tokens and M-RoPE positions, which rows leave attention after their step: FlashRT-Nexus
`examples/ora_robot/media.py` calls Ora's functions for it). The program takes the result: `observe_prefix` appends
the rows in chunks of the prefill buffer, so a turn may be longer than one; a segment that is not kept leaves
attention once appended (a video's earlier temporal patches, as in training) while the DeltaNet state keeps every
row; kept rows go into the drafter context. `vision_embed` is the tower for media of any size
(`models/ora/vision_any.py`): the camera tower's arithmetic as plain PyTorch on its BF16 weights (shared, no second
copy), on every card. Against the camera tower on its BF16 kernel path it differs by rounding order only (1.4 %
relative after the 27 blocks, cosine 0.99996).

Frames of other sizes than the program's cameras take the same general path when `other_cameras=True` (their own
preprocessing, `vision_embed`, the model's route as in `observe()`); a robot turn appended in several chunks is kept
whole on a text route and evicted whole on an action route. Three 360 x 480 cameras on an RTX 5090: 52 ms per action
request behind the server (the program's own cameras: 47 to 59 ms). `append_assistant` appends an authored
assistant turn after its observation without decoding. `act(top_k=)` runs the action slots eagerly at that top-k;
the captured graph keeps the model's.

### Several episodes on one model

```python
sessions = [m.new_session(seed=i) for i in range(3)]      # an episode state each; own random stream
m.capture_action_batches(sessions)                        # optional: graphs of the shared action turns
m.activate(sessions[0]); m.reset_session(seed=7)          # bind the model to a session; start its episode
route = m.observe(frames, state, prompt=...)
m.activate(sessions[1]); ...                              # switch between units
results = m.act_batch([sessions[0], sessions[1]])         # both action turns in shared weight passes
m.activate(sessions[0]); m.act_finish()                   # then each session's tail rows
```

One set of weights, kernels and CUDA graphs serves N episodes (`models/ora/sessions_rtx.py`). The graphs address
the episode state through fixed buffers; `activate()` parks the active session's state and loads another's
(recurrent / conv state, the K / V rows in use, sampling state, the last tower output, a text turn's progress;
0.4 ms at ~2 K rows; the drafter context follows lazily, 0.8 ms). Sessions may be switched between units:
`observe()` (followed at once by `think_begin()` on a text route), `act()`, `think_round()`, `think_end()`
(`think_spec()` is the loop of the three).

`act_batch()` runs the action tokens of 2 to 4 sessions with one row each: the projections, MLPs and the action
head read their weights once for all rows, the state kernels and the sampler run per row on that session's own
buffers (nothing is copied). Up to 4 rows a decode row has exactly the bits of a 1-row call, so a shared action turn
equals `act()` bit for bit. Action tokens of one session take 16.5 ms on an RTX PRO 6000; of 2 / 3 / 4 sessions
together 18.8 / 20.7 / 22.9 ms.

The action temperature belongs to its session (`set_action_sampling` changes the active session's; it is parked
and loaded with it; a new base restarts the adaptive temperature at it, as the official backend does). A text
turn's sampling options are part of its progress and travel with the session. The action top-k is the model's: every session's sampling buffers are sized for it and the
shared action turns are built for it, so it is fixed from the first `new_session()` on (set it before, or with
`action_top_k=` at construction).

Scheduling several robots on these units (deadlines, reasoning one round at a time, shared action turns) is
FlashRT Nexus' stage scheduler: `docs/robot_fleet.md` and `examples/ora_robot` there. On one RTX PRO 6000 with the
reference station in real time, two robots get their action chunks in 56 ms (median; 5 of 119 chunks per episode
late, as with one robot) and three in 81 ms (10 late); the Ora SGLang and TensorRT-LLM servers take 190 / 173 ms
with two robots and 245 / 273 ms with three, with 110-119 chunks late. Four episodes on the model take 16.9 GiB
(one: 14.7 GiB).

### Supported configurations

| Hardware | Checkpoints | Status |
|---|---|---|
| SM 12.0 (RTX 5090, RTX PRO 6000 Blackwell Server Edition tested; `sm_120a` build) | `Amazon-FAR/Ora-NVFP4` policy + `Amazon-FAR/Ora-DFlash2-NVFP4` drafter | validated |

Not supported: other GPUs; the FP8 and BF16 policy checkpoints (not validated).

## How it works

| Part | Where |
|---|---|
| Kernels added for Ora: decode fusions (gate\|up + SiLU, RMSNorm inside the projections), rows FP4 GEMM and its operand fusions, certified LM-head argmax, fused action sampler and route guard, chunked DeltaNet (WY form), prefill attention, vision attention 16 x 72, vision LayerNorm into MXFP8, DFlash 2 select / bookkeeping | `csrc/hybrid_sm120/` (shared with Fast-RUA) |
| Per-model paths: `LinearOptions`, `DecoderOptions` (Ora's are `ora_options()`) | `flash_rt/hardware/blackwell/hybrid_sm120.py`, `flash_rt/models/qwen3_5/pipeline_rtx.py` |
| Ora program: token layout, cameras, vision tower, FSQ decoder, the step (observe / act / think) as CUDA graphs | `flash_rt/models/ora/` |
| DFlash 2 drafter (Ora's export: mask embedding, causal sliding layers, full-context layer, draft vocabulary) | `flash_rt/models/dflash2/drafter_rtx.py` |

Numerics by path:

| Path | Arithmetic |
|---|---|
| Decode (1..8 rows: the action turn) | Weight-only: NVFP4 / FP8 codes dequantized exactly to BF16, BF16 activations, FP32 accumulation |
| Verification (9..16 rows) | MLP W4A4 with the checkpoint's calibrated activation scales (the official verify path) |
| Prefill (> 16 rows) | MLP W4A4 (calibrated scales), FP8 projections W8A8 (MXFP8 activations) |
| DeltaNet prefill | Chunked WY form on tensor cores, q / k in BF16 (as the official multi-row path), FP32 state |
| Vision | MXFP8 W8A8 GEMMs; attention with FP16 P.V per 64-key tile |
| Text | Greedy over BF16-rounded logits; the certified head returns exactly the BF16 head's argmax while reading an int8 copy plus the few rows its error bound cannot exclude. At a temperature: top-k samples of the same scores from the full head, speculative sampling against the drafts |

Where the remaining time goes (floors from the bytes each stage must read and the tensor-core rate under the
575 W cap): action turn 14.3 ms vs ~11.8 (4 passes over 5.0 GB of weights), prefill 22.9 vs ~18.5, vision 9.7 vs
~7.4, DFlash 2 verify round (16 rows + drafter) 6.8 vs ~3.8 ms.

### Options

Environment variables that change Ora's paths (defaults: the measured faster form; 0 restores the previous one):

| Variable | Default | Meaning |
|---|---|---|
| `FRT_VISION_FP8` | 1 | Vision GEMMs MXFP8 W8A8; 0: BF16 |
| `FRT_ORA_CERT_HEAD` | 1 | Certified text head (+1.03 GB); 2: an int4 stage first (+0.63 GB more); 0: the BF16 head |
| `FRT_ORA_FP4_UNITS` | 1 | W4A4 rows FP4 GEMM at 9..16 rows (a copy about the size of the NVFP4 weights); 0: cuBLASLt for the 16 verify rows |
| `FRT_ORA_NVFP4_ACT`, `FRT_ORA_FP8_LONG` | `static`, `w8a8` | NVFP4 activation scales (`dynamic`: per tensor); long-row FP8 activations (`w8a16`: BF16) |
| `FRT_ORA_ROWS_GU`, `FRT_ORA_GU_NORM`, `FRT_ORA_ROWS_NORM` | 1 | Decode gate\|up + SiLU in one kernel, the RMSNorms inside the GEMM kernels |
| `FRT_ORA_FP4_FUSED_OPS` | 1 | 9..16-row MLP: norm + operand quantization, SiLU + operand quantization, one kernel each |
| `FRT_ORA_GDN_WY`, `FRT_ORA_PREFILL_ATTN`, `FRT_VISION_ATTN72` | 1 | Prefill DeltaNet, prefill attention and vision attention on this library's kernels |
| `FRT_ORA_FUSED_SAMPLER`, `FRT_ORA_FUSED_ACCEPT`, `FRT_ORA_FAST_SELECT` | 1 | Sampler + guard, verify-round bookkeeping and the drafter's top-k walk as kernels |
| `FRT_ORA_EMBED_CACHE` | 1 | Steady-turn embedding rows on the device (+34 MB); the table stays in pinned host memory |
| `FRT_ORA_HOST_AHEAD` | 0 | The host's part of a robot turn beside the device's: `observe(act=True)` launches the action program as soon as it has read an action route, `act()` launches its bookkeeping behind the tail instead of after its wait (same values) |

## Tests

```bash
pytest tests/test_hybrid_sm120_*.py tests/test_hybrid_text_sample.py   # kernels against PyTorch / FP64 references
FRT_TEST_ORA_POLICY=<Ora-NVFP4> pytest tests/test_ora_layout_turns.py  # CPU: the turns against the chat template
FRT_TEST_ORA_POLICY=<Ora-NVFP4> FRT_TEST_ORA_DRAFTER=<Ora-DFlash2-NVFP4> pytest tests/test_ora_rtx_model.py \
  tests/test_ora_rtx_sessions.py tests/test_ora_rtx_text_chat.py tests/test_ora_rtx_media.py
```

The model tests draw their own pictures: speculative text equals serial greedy decoding under the verify numerics;
the CUDA graphs equal the eager turns; the fused paths equal their PyTorch forms; `reset` repeats an episode; turns
near `max_seq` stop with `token_limit` and never write past it. The session tests advance three sessions unit by
unit in random orders, and share their action turns, and compare with each session's solo run bit for bit (tokens,
actions, every verify round's drafts, the whole state after every unit); they also check that leaving any one item
out of the session state is detected; the temperature stays with its session and the top-k cannot change once
sessions exist, with and without the action graphs. The text and chat tests (the program of the card, SM 12.0 to
SM 8.0): the sampler's round at temperature 0 is the certified greedy round; text at a temperature follows the
generator state, eager and from the graph; chat replies are text, never hold task-done and are preserved, on an
observation, as text alone and without reasoning; sessions with sampled text and chat turns equal their solo runs.
The sampling kernel's tests compare every decision with a NumPy reference at vocabulary scale and check that the
token's distribution is the target's whatever the draft. The media tests: `vision_embed` against the camera tower;
a chat turn given as a prepared prefix gives the text `observe()` gives, also in several segments, with a segment
that leaves attention and with more rows than a prefill chunk; a robot turn as a prefix takes the route and the
action of `observe()`; frames of other cameras (a reasoning turn kept whole, an action turn evicted whole); an
authored assistant turn; an action turn at other top-k values with the graph captured.
