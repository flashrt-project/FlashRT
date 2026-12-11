# DreamZero-AgiBot on SM90 (H100)

DreamZero (`GEAR-Dreams/DreamZero-AgiBot`) is a 14B-class joint
video+action world-action model: a causal Wan2.1-I2V DiT (dim 5120, FFN
13824, 40 layers, 40 heads x 128) with an action/state register, run
autoregressively in 2-latent-frame chunks. One `infer()` prefills the
new observation frames into a per-layer KV cache, then denoises a
2-frame 352x640 video latent window and a 48-step action chunk together
on the 16-step UniPC flow schedule (8 DiT forwards, CFG 5.0 on video),
and returns the (48, 32) normalized AgiBot action chunk.

This binding is BF16 pointer-pipeline inference on Hopper: per-layer
GEMMs through `bf16_nt_bias` (cuBLASLt TN, fp32 accumulate), the three
attention sites through the vendored FA2 BF16 hdim128 forward, fused
adaLN / gate-residual / RoPE / GELU elementwise kernels, and eight
captured CUDA graphs (4 AR cache positions x 2 CFG branches). Text
encoding (umT5-xxl), CLIP image encode, the Wan2.1 VAE encode, the eval
transform chain and the UniPC scheduler stay on the upstream DreamZero
modules (Apache-2.0); the DiT denoising loop does not.

## Licensing gate (hard)

This port loads ONLY the Apache-2.0 `GEAR-Dreams/DreamZero-AgiBot`
checkpoint. The DROID checkpoint is **CC-BY-NC-4.0 (non-commercial)**
and is refused: `_validate_checkpoint` runs before any weight is read
and requires the metadata to contain exactly the `agibot` embodiment
(3 cameras: top_head / hand_left / hand_right) and the config to match
the AgiBot deploy contract. DROID, mixed co-training and any
config-drift checkpoint raise `ValueError`. No differently licensed
checkpoint is silently substituted. The benchmark materializes the Wan
component init files from the same AgiBot shards, so the whole path is
Apache-2.0 and offline (no Wan-AI download).

## What is refused, and what is not validated

* `(dreamzero, torch, rtx_sm90)` is the only routed combination; every
  other hardware raises in `resolve_pipeline_class`. The frontend also
  hard-checks compute capability (9, 0) at construction.
* The config gate hard-asserts the AgiBot deploy contract: action_dim
  32, action_horizon 48, max_state_dim 64, num_frames 33,
  num_frame_per_block 2, and the DiT kwargs (dim 5120 / ffn 13824 /
  40 layers / 40 heads / in 36 / out 16 / frame_seqlen 880 / i2v /
  max_chunk_size 4 / num_action_per_block 48 / num_state_per_block 1).
  Drift raises `ValueError`.
* Not validated: other resolutions/frame counts, other checkpoints of
  the family (DROID is refused outright), the dynamic DiT-step cache
  schedule, task-success rates on AgiBot. The parity readings below use
  seeded synthetic camera frames; they prove numerical equivalence of
  the graph, not policy quality.

## Build

```bash
git clone --depth 1 --branch v4.4.2 https://github.com/NVIDIA/cutlass.git third_party/cutlass
cmake -S . -B build -DGPU_ARCH=90 -DCMAKE_BUILD_TYPE=Release \
      -DFA2_HDIMS='128' -DFA2_DTYPES='bf16' -G Ninja
cmake --build build -j
```

The DreamZero package (Apache-2.0, `dreamzero0/dreamzero`) must be
importable: `pip install -e <checkout>` or point
`FLASH_RT_DREAMZERO_ROOT` (or `DREAMZERO_ROOT`) at the checkout root
(the directory containing `groot`). Its inference dependencies
(transformers, diffusers, einops, sentencepiece, omegaconf, hydra-core,
safetensors, tianshou, ...) are listed in its `pyproject.toml`. The
umT5-xxl tokenizer files (`google/umt5-xxl`, Apache-2.0) must be
available locally; pass `tokenizer_dir`.

## Use

Construct DreamZero through the pipeline resolver below.
`load_model(config="dreamzero")` is not wired up yet.

```python
from flash_rt.hardware import resolve_pipeline_class

cls = resolve_pipeline_class("dreamzero", "torch", "rtx_sm90")
fe = cls("<ckpt>/DreamZero-AgiBot", tokenizer_dir="/path/to/umt5-xxl")
out = fe.infer({
    "video.top_head": head_frames,        # (T, 480, 640, 3) uint8
    "video.hand_left": left_frames,
    "video.hand_right": right_frames,
    "state.left_arm_joint_position": la,  # (1, 7) float32
    "state.right_arm_joint_position": ra, # (1, 7)
    "state.left_effector_position": le,   # (1, 1)
    "state.right_effector_position": re,  # (1, 1)
    "state.head_position": head,          # (1, 2)
    "state.waist_pitch": wp,              # (1, 1)
    "state.waist_lift": wl,               # (1, 1)
    "language": "pick up the object",
})
actions = out["actions"]                  # (48, 32) normalized action chunk
```

`infer(seed=...)` overrides the noise seed (default 1140);
`use_cuda_graph=False` runs the identical pointer pipeline eagerly.
`calibrate(observation)` warms the kernels and captures the graphs.
Graphs are keyed by AR cache position (880/2640/4400/6160 rows) and
captured lazily on first use; prefills always run eagerly. The frontend
carries AR state across calls (start frame, KV cache, CLIP features,
first-frame latents) exactly like the upstream policy head; a language
change, a 1-frame window, or reaching local_attn_size 9 resets it. A
single frontend owns mutable buffers and does not support concurrent
requests.

## What the binding lowers

KV-cache inference runs ONE unmasked self-attention per layer
(`dz_self`): q = [new video 1760, action+state register 49], kv =
[cached observation video K/V (0..6160 rows), new video K/V, register
K/V]. Only video K/V are cached; the register rides the slab tail and
is overwritten by the next prefill; denoised video never enters the
cache. The blockwise-causal masks apply only in training / no-cache
paths. Two I2V cross-attentions (`dz_cross_txt` 512, `dz_cross_img`
257) are summed before the o projection (upstream
`WanI2VCrossAttention`); their K/V are cached per layer per branch by
an eager context forward (4 GEMMs + 2 RMS norms per layer) once per
`infer()`.

Video state lives in the head's token layout: `(f h w)` tokens of 64
features in `(ph, pw, c)` order — the exact inverse of upstream
`CausalWanModel.unpatchify`. The Conv3d patch weight is permuted to
`(5120, 144)` so patchify is one `bf16_nt_bias` GEMM over the 36-channel
[x; y] concat (mathematically identical to the upstream Conv3d;
`tests/test_dreamzero_sm90_routing.py` checks it against `F.conv3d` on
CPU). CategorySpecificLinear `bmm` weights fold to `F.linear` layout
(embodiment id forced to 0). GEMM weights are consumed as stored
(`nn.Linear` `(out, in)`); the spec applies no transposes.

Per-step time conditioning (sinusoidal -> MLP -> modulation) is
precomputed eagerly on the spec weights in the upstream op order; only
3 distinct token timesteps exist (video / action / state=action), so
every adaLN / gate runs as three broadcast ranges. The hot loop is 40
layers x (6 adaLN, 6 gated/plain residuals, 2 RoPE, 3 attention, 8
GEMMs, 1 GELU) plus the head and the action decoder. CFG combine and
the UniPC step run eagerly between graph replays (the scheduler math is
elementwise, so the token layout is carried through it).

## Readings

_Pending GPU validation on H100 (see `benchmarks/dreamzero_sm90_validate.py`)._

## Validation

```bash
FLASH_RT_DREAMZERO_ROOT=<dreamzero checkout> \
    python benchmarks/dreamzero_sm90_validate.py \
    --checkpoint <ckpt>/DreamZero-AgiBot \
    --tokenizer <local umt5-xxl dir> --mode all
python -m pytest tests/test_dreamzero_sm90_routing.py tests/test_sm90_routing.py -q
```

The routing/spec/attention/launch-order/config-gate tests run without a
GPU or checkpoint; the benchmark needs an H100 and the checkpoint.

## Attribution

The model architecture, weight layout, deploy preprocessing,
normalization, KV-cache semantics and schedule are adapted from
`dreamzero0/dreamzero` (Apache-2.0); the adapted files carry attribution
headers. The Wan2.1 video DiT derives from Wan-Video/Wan2.1
(Apache-2.0). The AgiBot checkpoint is Apache-2.0; the DROID checkpoint
(CC-BY-NC-4.0) is explicitly refused. See the upstream `LICENSE`/
`NOTICE` for the full attribution chain.