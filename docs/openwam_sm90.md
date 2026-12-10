# OpenWAM-alpha on SM90 (H100)

OpenWAM-alpha (`OpenWAM-Alpha-Sim-LIBERO`) is a dual-system world-action
model: a Wan2.2-TI2V-5B video DiT (dim 3072, FFN 14336, 30 layers,
24 heads x 128) joint-attention-coupled to a 30-layer ActionDiT (dim
1024, FFN 4096, attention projected to 3072). One `infer()` denoises a
33-frame 384x320 video latent window and a 32-step action chunk
together on the sync 10-step flow schedule, and returns the 10 active
LIBERO eef action dimensions, unnormalized.

This binding is BF16 pointer-pipeline inference on Hopper: per-layer
GEMMs through `bf16_nt_bias` (cuBLASLt TN, fp32 accumulate), the four
attention sites through the vendored FA2 BF16 hdim128 forward, fused
adaLN / gate-residual / RoPE / Euler elementwise kernels, and ten
captured CUDA graphs (one per denoise step). Text encoding (umT5-xxl),
the first-frame VAE encode and the optional video decode stay on the
upstream OpenWAM modules; the DiT denoising loop does not.

## What is refused, and what is not validated

* `(openwam, torch, rtx_sm90)` is the only routed combination; every
  other hardware raises in `resolve_pipeline_class`. The frontend also
  hard-checks compute capability (9, 0) at construction.
* The config gate (`_validate_config`) hard-asserts the LIBERO deploy
  contract before any weight is read: `mutual` +
  `first_frame_causal` masks, `joint_self_attn` dual-system variant,
  unified action dim 80 with `unify_action_map ["0-9"]`, eef mode,
  min-max normalization, multiview 384x320, 33 frames, the Wan2.2-TI2V
  DiT kwargs (dim/ffn/layers/heads/eps/patch size, fused VAE embedding,
  separated timestep) and shift 5.0 on both streams. Drift raises
  `ValueError`.
* Not validated: other resolutions/frame counts, other checkpoints of
  the family, async denoise, CFG, task-success rates on LIBERO. The
  parity readings below use seeded synthetic camera frames (no LIBERO
  eval frames ship with the checkpoint); they prove numerical
  equivalence of the graph, not policy quality.

## Build

```bash
git clone --depth 1 --branch v4.4.2 https://github.com/NVIDIA/cutlass.git third_party/cutlass
cmake -S . -B build -DGPU_ARCH=90 -DCMAKE_BUILD_TYPE=Release \
      -DFA2_HDIMS='128' -DFA2_DTYPES='bf16' -G Ninja
cmake --build build -j
```

The OpenWAM package (Apache-2.0, `OpenWAM-Official/OpenWAM`) must be
importable: `pip install -e <checkout>` or point
`FLASH_RT_OPENWAM_ROOT` (or `OPENWAM_ROOT`) at the checkout root. Its
inference dependencies (transformers, diffusers, ftfy, einops,
sentencepiece, omegaconf, safetensors, ...) are listed in its
`pyproject.toml`.

## Use

Construct OpenWAM through the pipeline resolver below.
`load_model(config="openwam")` is not wired up yet.

```python
from flash_rt.hardware import resolve_pipeline_class

cls = resolve_pipeline_class("openwam", "torch", "rtx_sm90")
fe = cls("<ckpt>/OpenWAM-Alpha-Sim-LIBERO")     # config.yaml + safetensors + stats + tokenizer
fe.set_prompt("pick up the black bowl and place it on the plate")
out = fe.infer({
    "images": {"head_camera": head_pil, "left_wrist_camera": wrist_pil},
    "state": raw_eef_10,
})
actions = out["actions"]                        # (32, 10) unnormalized eef
```

`infer(seed=...)` overrides the noise seed (default 42);
`decode_video=True` also VAE-decodes the generated window through the
upstream decoder; `use_cuda_graph=False` runs the identical pointer
pipeline eagerly. `calibrate(observation)` warms the kernels and
captures the graphs. Graphs are keyed by the compact context length
(text prefix + 1 proprio token) and evicted when it changes.
Each frontend retains only the most recent prompt embedding. Sequential
calls may use a non-default CUDA stream. A single frontend owns mutable
buffers and does not support concurrent requests.

To check stream ordering on H100 with the same checkpoint:

```bash
python benchmarks/openwam_sm90_validate.py --checkpoint /path/to/checkpoint --mode stream-order
```

The check alternates two different proprio contexts at a fixed prompt,
image and seed. It compares default-stream and non-default-stream actions
for eager and graph execution and checks that the captured graphs are reused.

## What the binding lowers

The `mutual` + `first_frame_causal` mask decomposes exactly into two
unmasked FA2 calls per layer: `owam_ff` (120x120 first-frame video
self-attention) and `owam_joint` (q = 992 video[120:] + 32 action
tokens, kv = 1112). Cross-attention to the compact text+proprio context
runs as `wan_cross` (1080 x ctx) and `act_cross` (32 x ctx); cross K/V
are cached per layer by an eager context forward (4 GEMMs + 2 RMS
norms per layer) once per `infer()`.

Video state lives in the head's token layout: `(f h w)` tokens of
192 features in `(ph, pw, c)` order — the exact inverse of upstream
`dit.unpatchify`. The Conv3d patch weight is permuted to
`(3072, 192)` so patchify is one `bf16_nt_bias` GEMM (mathematically
identical to the upstream Conv3d; `tests/test_openwam_sm90_routing.py`
checks it against `F.conv3d` on CPU). GEMM weights are consumed as
stored (`nn.Linear` `(out, in)`); the spec applies no transposes.

Per-step time conditioning (sinusoidal -> MLP -> modulation) is
precomputed eagerly on the spec weights in the upstream op order; the
hot loop is 30 layers x (6 adaLN, 6 gated/plain residuals, 4 RoPE,
4 attention, 16 GEMMs, 2 GELU) plus the head, the token Euler step with
first-frame clamp, and the split active/inactive action Euler.

## Readings

H100 80GB HBM3, CUDA 12.8, torch 2.8.0+cu128, driver
570.124.06, checkpoint `checkpoint_step_10690.safetensors` (2089
tensors; the spec covers all 1651 DiT tensors). Batch 1, LIBERO
384x320 two-camera composite, 33 frames -> 32-action horizon, 10 sync
steps, shift 5.0, seed 42, compact ctx_len 20.

| mode | denoise (10 steps) median | end-to-end median | peak mem |
|---|---|---|---|
| CUDA graph replay | 229.7 ms | 288.3 ms | 23.79 GiB |
| eager pointer pipeline | 1059.8 ms | 1104.9 ms | 23.79 GiB |

Graph speedup on the denoise loop: 4.61x. End-to-end includes the
first-frame VAE encode (~17.6 ms) and the eager context forward
(~35.0 ms). Frontend construction (full checkpoint load + spec
extraction + constants + buffers): ~196 s; steady-state weight
footprint ~23.8 GiB.

Numerical parity vs the upstream `JointInferenceEngine` (same
checkpoint, observation, seed; BF16 both sides):

* step-0 input latents (noise + VAE encode + clamp): bit-exact;
* per-step video velocity: max abs <= 0.2344, cosine >= 0.999932;
* per-step action velocity (10 active dims): max abs <= 0.03125,
  cosine >= 0.999984;
* final unnormalized actions (32, 10): max abs 0.0078125, mean abs
  0.00119, cosine 0.9999937;
* CUDA-graph vs eager final actions: bit-exact (max abs 0.0).

All deltas are bf16-ulp-scale and come from the documented arithmetic
differences: fp32 RoPE kernel vs upstream float64 complex rotation,
single-rounding fused adaLN/Euler vs upstream bf16 intermediates,
cuBLASLt patchify GEMM vs cuDNN Conv3d, FA2 vs SDPA accumulation.

## Validation

```bash
FLASH_RT_OPENWAM_ROOT=<OpenWAM checkout> \
    python benchmarks/openwam_sm90_validate.py \
    --checkpoint <ckpt>/OpenWAM-Alpha-Sim-LIBERO --mode all
python -m pytest tests/test_openwam_sm90_routing.py tests/test_sm90_routing.py -q
```

The routing/spec/mask/launch-order tests run without a GPU or
checkpoint; the benchmark needs an H100 and the checkpoint.

## Attribution

The model architecture, weight layout, deploy preprocessing,
normalization and schedule semantics are adapted from
`OpenWAM-Official/OpenWAM` (Apache-2.0); the adapted files carry
attribution headers. The Wan2.2 video DiT derives from
Wan-Video/Wan2.2 (Apache-2.0). See the upstream `LICENSE`/`NOTICE`
for the full attribution chain.