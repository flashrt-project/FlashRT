# RDT2-FM on SM90 (H100)

RDT2-FM (`robotics-diffusion-transformer/RDT2-FM`) is a flow-matching
vision-language-action model: a fine-tuned Qwen2.5-VL-7B backbone whose
per-layer K/V cache conditions a 14-layer action expert (dim 1024,
SwiGLU FFN 2816, 8 Q / 4 KV heads x 128, GQA 2:1). One `infer()` runs
the VLM prefill once, then 5 Euler flow-matching steps over 24 action
tokens + 4 register tokens, and returns the (24, 20) action chunk,
unnormalized.

This binding is BF16 pointer-pipeline inference on Hopper: per-layer
GEMMs through `bf16_nt_bias` (cuBLASLt TN, fp32 accumulate), the two
attention sites through the vendored FA2 BF16 hdim128 forward, fused
adaLN / gate-residual / SwiGLU / Euler elementwise kernels, and five
captured CUDA graphs (one per denoise step). Image/instruction
preprocessing, the Qwen2.5-VL prefill and action unnormalize stay on
the upstream RDT2 modules; the expert denoise loop does not.

Only the FM (flow-matching) variant is bound. The upstream release
exposes no distilled 1-step runner (`RDTDistillRunner` is commented
out in `models/rdt_runner.py`), so only the 5-step flow path is
implemented and validated. RDT2-VQ (RVQ action tokenizer +
autoregressive decode) is a follow-up.

## What is refused, and what is not validated

* `(rdt2, torch, rtx_sm90)` is the only routed combination; every
  other hardware raises in `resolve_pipeline_class`. The frontend also
  hard-checks compute capability (9, 0) at construction.
* The config gate (`_validate_config`) hard-asserts the RDT2-FM deploy
  contract before any weight is read: 1-frame history, 24-action
  chunk, 2 cameras, action/state dim 20, the expert kwargs
  (hidden 1024, depth 14, 8/4 heads, 4 register tokens, eps 1e-5,
  multiple_of 256, no ffn multiplier, flash attention), `mlp3x_silu`
  act/state adaptors, 5 inference timesteps, `selected_layers`
  `[0..13]` (expert layer i cross-attends to VLM layer i), and no
  `lang_adaptor`/`img_adaptor` (the FM path consumes the VLM K/V cache
  directly). Drift raises `ValueError`.
* Checkpoint drift raises before graph capture: the only tensors the
  spec may leave unread are `cond_norm.weight`, `cross_attn.wkv.weight`
  and `cross_attn.norm_k.weight` per layer — the ck/cv cache path never
  touches them. Anything else unread, or any spec key missing, raises.
* Padded VLM attention masks raise (batch-1 deploy contract); cache
  lengths above `max_ctx` (default 2048) raise.
* Not validated: other checkpoints of the family, the VQ variant,
  other camera counts/resolutions, batch > 1, task-success rates on a
  real robot. The parity readings below use seeded synthetic camera
  frames and state; they prove numerical equivalence of the pipeline,
  not policy quality.

## Build

```bash
git clone --depth 1 --branch v4.4.2 https://github.com/NVIDIA/cutlass.git third_party/cutlass
cmake -S . -B build -DGPU_ARCH=90 -DCMAKE_BUILD_TYPE=Release \
      -DFA2_HDIMS='128' -DFA2_DTYPES='bf16' -G Ninja
cmake --build build -j
```

The RDT2 package (Apache-2.0, `thu-ml/RDT2`) must be importable: add
the checkout to `PYTHONPATH` or point `FLASH_RT_RDT2_ROOT` (or
`RDT2_ROOT`) at the checkout root containing
`models/rdt_inferencer.py`. Its inference dependencies (transformers,
flash-attn, omegaconf, safetensors, ...) are listed in the upstream
`requirements.txt`.

Three artifacts are needed:

* `robotics-diffusion-transformer/RDT2-FM` — the flow expert;
* `robotics-diffusion-transformer/RDT2-VQ` — the fine-tuned
  Qwen2.5-VL-7B backbone shared by both RDT2 variants;
* `robotics-diffusion-transformer/RVQActionTokenizer` — the action
  normalizer `.pt`.

## Use

Construct RDT2 through the pipeline resolver below.
`load_model(config="rdt2")` is not wired up yet.

```python
from flash_rt.hardware import resolve_pipeline_class

cls = resolve_pipeline_class("rdt2", "torch", "rtx_sm90")
fe = cls("<ckpt>/RDT2-FM",
         vlm_checkpoint="<ckpt>/RDT2-VQ",
         normalizer_path="<ckpt>/RVQActionTokenizer/umi_normalizer_wo_downsample_indentity_rot.pt",
         model_config="<RDT2 checkout>/configs/rdt/post_train.yaml")
out = fe.infer({
    "images": {"left_stereo": left_rgb, "right_stereo": right_rgb},
    "state": raw_state_20,
}, "fold the clothes")
actions = out["actions"]      # (24, 20) unnormalized, cpu fp32
```

`infer(seed=...)` overrides the noise seed (default 42);
`use_cuda_graph=False` runs the identical pointer pipeline eagerly.
`calibrate(observation, instruction)` warms the kernels and captures
the graphs. Graphs are keyed by the VLM K/V cache length and evicted
when it changes (e.g. a longer instruction). The K/V slabs are
rewritten per `infer()` through stable backend pointers, so a state or
image change at the same cache length reuses the capture. Sequential
calls may use a non-default CUDA stream. A single frontend owns
mutable buffers and does not support concurrent requests.

To check stream ordering on H100 with the same checkpoint:

```bash
FLASH_RT_RDT2_ROOT=<RDT2 checkout> \
    python benchmarks/rdt2_sm90_validate.py \
    --checkpoint <ckpt>/RDT2-FM --vlm <ckpt>/RDT2-VQ \
    --normalizer <normalizer.pt> --config <post_train.yaml> \
    --mode stream-order
```

The check alternates two different proprio states at a fixed
instruction, image and seed, compares default-stream and
non-default-stream actions for eager and graph execution, checks that
the captured graphs are reused, and that a longer instruction evicts
and recaptures the graphs bit-exactly.

## What the binding lowers

The expert consumes the VLM per-layer K/V cache directly (no language
or image adaptor): the eager upstream prefill produces 14 layers of
(1, 4, L, 128) K and V, staged into stable per-layer slabs; each
expert layer runs two unmasked FA2 calls — `rdt_self` (28x28 over
action + register tokens) and `rdt_cross` (28 x L into the staged
cache). GQA maps q head h to kv head h // 2, the upstream `repeat_kv`
grouping (CPU-tested against SDPA `enable_gqa`). The expert has no
RoPE; per-head QK RMSNorm (dim 128) runs as row-batched `rms_norm`.

Weight transforms are layout-only, no transposes (GEMM weights are
consumed as stored, `nn.Linear` `(out, in)`):

* the interleaved self-attention `wkv` is split exactly like upstream
  `view(bs, seq, n_kv_heads, head_size, 2).unbind(-1)`;
* the adaLN modulation chunks are reordered from upstream
  `[shift, scale, gate] x 3 sites` into the kernel's
  `[scale | shift | gate]` row layout, and each site's style is
  produced by its own (28, 3072, 2048) GEMM on a contiguous weight
  slice so the styled-RMSNorm kernel reads a contiguous style row;
* the FinalLayer 2-chunk style is reordered and zero-padded to the
  same triple layout (gate = 0).

Bias-free expert linears run through `bf16_nt_bias` against a shared
zero bias: adding 0.0 in the fp32 epilogue is exact identity, and the
bias runner carries the fp32 split-K reduction scheme the plain
runner lacks.

Per-step conditioning (bf16-accumulated t -> fp32 sinusoidal -> bf16
-> embedder MLP, concat with the state-adaptor output, SiLU) is
precomputed eagerly on the spec weights in the upstream op order; the
hot loop per step is 14 layers x (3 style GEMMs, 3 styled RMS norms,
3 gated residuals, 2 attention calls, 9 projection/FFN GEMMs, 1
SwiGLU) plus the entry adaptors, the final layer and one Euler update.

## Readings

H100 80GB HBM3, CUDA 12.8 (nvcc V12.8.93), driver 570.124.06,
torch 2.8.0+cu128, python 3.12.11, transformers 4.51.3, flash-attn
2.8.3. Checkpoint `RDT2-FM/pytorch_model.bin` (975,438,675 bytes, 292
tensors; the spec covers the 250 expert tensors the K/V-cache path
reads, leaving exactly the 42 unused kv-path tensors). Batch 1, two
480x640 stereo cameras (seeded synthetic pixels), seeded 20-D state,
24-action chunk, 5 Euler steps, seed 42, ctx_len 807.

| mode | denoise (5 steps) median | end-to-end median | peak mem |
|---|---|---|---|
| CUDA graph replay | 9.79 ms | 86.84 ms | 16.73 GiB |
| eager pointer pipeline | 147.95 ms | 226.76 ms | 16.73 GiB |

Graph speedup on the denoise loop: 15.11x; end-to-end 2.61x.
End-to-end includes the eager Qwen2.5-VL prefill + K/V staging
(~76.9 ms median). Frontend construction (VLM + expert load, spec
extraction, constants, buffers, first capture): ~36.4 s.

Numerical parity vs the upstream `RDTRunner.predict_action` (same
checkpoint, observation, instruction and seeded initial noise; BF16
both sides; upstream reference denoise 113.5 ms eager):

* step-0 noisy-action input: bit-exact (max abs 0.0);
* per-step action velocity: max abs <= 0.0390625, cosine >= 0.9999737;
* per-step noisy-action inputs stay within max abs 0.015625 through
  step 4;
* final unnormalized actions (24, 20): max abs 0.005859375, mean abs
  0.0006911, cosine 0.9999961 (pass criterion >= 0.995);
* CUDA-graph vs eager final actions: bit-exact (max abs 0.0).

Stream ordering: eager and graph replay are bit-exact across
default/side streams and across state changes at the same cache
length (graph reuse); a longer instruction changes ctx_len 807 -> 815
and the recapture stays bit-exact with the eager pipeline.

All deltas are bf16-ulp-scale and come from the documented arithmetic
differences: single-rounding fused styled-RMSNorm / gate-residual /
Euler vs upstream bf16 intermediates, FA2 vs SDPA accumulation order,
cuBLASLt vs torch GEMM algorithm choice.

## Validation

```bash
FLASH_RT_RDT2_ROOT=<RDT2 checkout> \
    python benchmarks/rdt2_sm90_validate.py \
    --checkpoint <ckpt>/RDT2-FM --vlm <ckpt>/RDT2-VQ \
    --normalizer <normalizer.pt> --config <post_train.yaml> --mode all
python -m pytest tests/test_rdt2_sm90_routing.py tests/test_sm90_routing.py -q
```

The routing/spec/layout/launch-order/schedule tests run without a GPU
or checkpoint; the benchmark needs an H100 and the three artifacts
above.

## Attribution

The model architecture, weight layout, deploy preprocessing,
normalization and schedule semantics are adapted from `thu-ml/RDT2`
(Apache-2.0); the adapted files carry attribution headers. The
Qwen2.5-VL backbone derives from QwenLM/Qwen2.5-VL (Apache-2.0). See
the upstream `LICENSE` for the full attribution chain.