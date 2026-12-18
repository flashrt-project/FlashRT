# Experimental Fast-RUA 27B target on RTX 5090

This draft covers the language target in the mixed Fast-RUA-27B-Real checkpoint. It implements text ID input, one-row decode, causal eight-row evaluation and greedy verification of **supplied** candidate IDs. The visual tower, image position mapping, DFlash2 candidate generation and robot control remain outside this target. Keep the public VLA API disabled until those components and precision checks are complete.

**Validation status** — host checks only. No native GPU token, precision, speed or LIBERO success result is available. The earlier [Nexus simulation](https://github.com/LiangSu8899/FlashRT-Nexus/tree/feat/resident-prefix-admission/scenarios/fast_rua) uses a [pinned vLLM experiment](https://github.com/flashrt-project/FlashRT/tree/d0ea14546d0ac67b85b05a0cddd540e0dc3316cb/examples/blackwell/fast_rua). Keep that checkout separate. Its timing data cannot establish FlashRT performance.

## Check a prepared target on CPU

Use a private Python environment with PyTorch and safetensors. Run from the repository root. The header check opens local shards and reads the scalar scales. Neither command creates a CUDA context or launches a simulator.

```bash
export PYTHONPATH="$PWD"
export TARGET=/path/to/Fast-RUA-27B-Real-mixed
python -m unittest discover -s tests -p test_fast_rua_rtx.py
CUDA_VISIBLE_DEVICES="" python examples/blackwell/fast_rua/check_target.py "$TARGET"
```

The tested conversion has 17 shards, 1,846 target tensors and 802 scalar scales. The loader excludes the visual tower. It checks shapes, dtypes, positive finite scales and the shared gate/up scale before uploading weights.

## Prepare weights only when needed

The converter expects local copies of [Fast-RUA-27B-Real](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real) and [the reference layout](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4). Check the respective licenses. Conversion uses CUDA, requires more than 45 GiB of free disk and writes to a new directory.

```bash
python examples/blackwell/fast_rua/quantize.py \
  --source /path/to/Fast-RUA-27B-Real --reference /path/to/Qwen3.8-27B-NVFP4 \
  --output "$TARGET"
```

The converter recomputes weight scales and takes activation ranges from the reference. The FP8 projections use those ranges. The NVFP4 path quantizes activations by group with FlashRT kernels. Fresh calibration on Fast-RUA observations and comparisons against the unquantized model remain open.

## Optional device check

Follow [the build instructions](../../../docs/INSTALL.md) in an isolated environment. Use the full SM120 build with NVFP4, Qwen hybrid kernels and vendored causal FA2 at head dimension 256. A slim build omits required bindings. The following check loads the decoder on an idle 32 GB card and evaluates a short text sequence. It requests no model download, draft service, camera, simulator or suite.

```bash
python examples/blackwell/fast_rua/check_target.py "$TARGET" --gpu-token-test
```

The device check compares greedy token IDs across direct execution, fixed-position graph replay and target verification. It compares the first continuation after prefix selection with serial decode. Passing those checks still requires independent reference-token and per-layer error measurements before release.

```python
from flash_rt.hardware import resolve_pipeline_class

Target = resolve_pipeline_class("fast_rua", "torch", "rtx_sm120")
model = Target("/path/to/Fast-RUA-27B-Real-mixed", max_seq=2048, enable_verify=True)
pending = model.predict([1511, 257, 312])
accepted, bonus = model.verify(pending, [703, 88, 14, 52, 17, 83, 51])
model.reset()
```

The example supplies arbitrary candidate IDs to exercise the verifier. Use a single CUDA stream and one sequence per instance. The frontend owns a preallocated buffer set, BF16 KV, FP32 recurrent state, BF16 convolution state and an optional seven-prefix scratch region (about 1.01 GiB). A verification step commits the pending token plus the accepted prefix. KV beyond the new cursor is invisible. The next append overwrites that tail. The optional graph is valid at position zero for one fixed shape. Later positions execute explicit kernel calls.

## Source and execution path

| Stage | Implementation |
| --- | --- |
| Route | `flash_rt/hardware/__init__.py` resolves only `fast_rua / torch / rtx_sm120` |
| Checkpoint | `flash_rt/frontends/torch/_fast_rua_rtx_spec.py` owns WEIGHT_SPEC and the device upload. NVFP4 E2M1 packed bytes use E4M3 block scales and multiplicative `weight_scale_2`. Qwen offset norms are folded once. |
| Ownership | `flash_rt/frontends/torch/fast_rua_rtx.py` owns scratch, state, stream, shape capture and the existing Qwen36 RTX attention geometry. |
| Forward | `flash_rt/models/fast_rua/pipeline_rtx.py` uses device addresses with the caller's stream. No framework operators or tensor allocations in the model forward. |
| 48 linear layers | Static FP8 NT projections, BF16 AB96, causal convolution, QKV broadcast, FP32-state gated DeltaNet, gated RMSNorm |
| 16 full layers | Split query/gate, per-head RMSNorm, 64-channel partial RoPE, causal FA2 at 24 Q heads and 4 KV heads, output gating |
| 64 MLPs and untied head | Fused residual RMSNorm packing, merged NVFP4 gate/up, fused SiLU packing, small-M warp-split projection, residual add and final token selection |
| Verify | Post-layer taps at 5, 19, 33, 47 and 61. Greedy prefix selection restores the saved convolution and recurrent rows together. Candidate generation remains external. |

A complete closed-loop integration still needs vision parity, a separately verified DFlash2 proposal path, interruption tests, and an explicit serving boundary to Nexus. No changes to the runtime or execution ABI are required by this draft.
