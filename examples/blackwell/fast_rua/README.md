# Fast-RUA 27B on a single RTX 5090

This opt-in example is the producer for the [Nexus LIBERO scenario](https://github.com/LiangSu8899/FlashRT-Nexus/tree/feat/resident-prefix-admission/scenarios/fast_rua). The scenario starts and stops the model and SAM3 for you. Use that entry point to see an actual closed-loop episode.

The target is **Fast-RUA-27B-Real**, with a mixed local quantization and the Qwen3.8-27B-DFlash2 draft. The model emits Python tool calls. vLLM owns weight execution, prefix matching and recurrent state. FlashRT's Python RTC runner prepares tool continuations in the host. Nexus decides when a speculative job can run and whether its result still belongs to the current action. This example supports offline simulation only.

## Prepare a checkout

Use Linux x86-64, Python 3.12, CUDA 13 with NVCC and a dedicated 32 GB RTX 5090 on physical GPU 0. Allow space for two source checkpoints, the draft, the 19.63 GiB conversion, simulator assets and JIT caches. Begin with an empty project directory. All Python installs below target private environments.

```bash
set -euo pipefail
export ROOT="$PWD"
git clone --branch feat/feedback-gated-action-handoff https://github.com/flashrt-project/FlashRT.git
git clone --branch feat/resident-prefix-admission https://github.com/LiangSu8899/FlashRT-Nexus.git
export EX="$ROOT/FlashRT/examples/blackwell/fast_rua"
python3.12 -m venv "$ROOT/engine"
"$ROOT/engine/bin/python" -m pip install uv
"$ROOT/engine/bin/uv" pip install --python "$ROOT/engine/bin/python" \
  --override "$EX/overrides.txt" -r "$EX/requirements.txt"
```

The override file records the tested stack's deliberate departures from the wheel metadata, especially Transformers and FlashInfer. Use a dedicated environment for this combination. The integration uses specific internal streaming and hybrid cache APIs. The producer checks the attention source hash and rejects an untested build. Keep this environment separate from a production vLLM installation. If the hash fails, verify the installed wheel and local patches before enabling the path.

## Prepare local weights

Read the upstream terms and obtain access to [SAM3](https://huggingface.co/facebook/sam3) first. Use a Hugging Face login with the required access for downloads only. Set the cache before calling the CLI. No checkpoints are distributed here.

```bash
export HF_HOME="$ROOT/hf"
mkdir -p "$ROOT/weights"
hf="$ROOT/engine/bin/hf"
"$hf" download Haodong082399/Fast-RUA-27B-Real --local-dir "$ROOT/weights/real"
"$hf" download RadixArk/Qwen3.8-27B-NVFP4 --local-dir "$ROOT/weights/reference"
"$hf" download z-lab/Qwen3.8-27B-DFlash2 --local-dir "$ROOT/weights/draft"
"$hf" download facebook/sam3 sam3.pt --local-dir "$ROOT/weights/sam"
"$ROOT/engine/bin/python" "$EX/quantize.py" \
  --source "$ROOT/weights/real" --reference "$ROOT/weights/reference" \
  --output "$ROOT/weights/mixed"
```

Skip conversion if you already have this mixed checkpoint. The converter reads all 1,184 Fast-RUA tensors. It borrows the reference format and input scales, recomputes weight scales and packs the MLP and output head into NVFP4. Selected attention projections use FP8. The vision tower stays BF16. It requires more than 45 GiB of free disk at conversion time and refuses to overwrite a directory. Accuracy relative to full precision has not been established.

## Run

Continue with the [Nexus setup and one-episode command](https://github.com/LiangSu8899/FlashRT-Nexus/blob/feat/resident-prefix-admission/scenarios/fast_rua/README.md#run-one-episode). No second server is needed. For a standalone text and image API on loopback, use a fresh directory and run this process alone.

```bash
"$ROOT/engine/bin/python" "$EX/server.py" --model "$ROOT/weights/mixed" \
  --draft "$ROOT/weights/draft" --run "$ROOT/standalone" --port 23483
# In another terminal
curl -fsS http://127.0.0.1:23483/v1/models
```

The standalone API does not drive the robot. The Nexus host enables the feedback socket after service readiness. Do not share this server between clients. The process temporarily installs scheduler hooks and an image decoder cache for one session at a time. Keep the Unix socket and trace directory private. Logs can contain prompts, generated code and images.

## Producer layout

| Module | Responsibility |
| --- | --- |
| `server.py` | Local vLLM plugin metadata, engine shape, device checks and loopback service |
| `rua_engine/bridge.py`, `duplex.py` | Verify message prefix, send deltas, abort on new observations, keep each episode salted |
| `retention.py`, `rollback.py`, `residency.py` | Protect exact hybrid prefix hits, validate real hash and token matches, return references under pressure |
| `attention.py`, `edges.py` | Guarded SM120 eight-row verification and DFlash2 edge scoring with native fallback for other shapes |
| `vision.py` | Host-pinned SAM3 block storage with pressure-sensitive GPU retention |

The 16K context uses FP8 KV, an aligned Mamba cache, one main session and one speculative request. The default KV reservation is 4,290,515,328 bytes including 256 MiB above the earlier pool. A declined branch leaves the foreground policy in control. The reclaim path tries ordinary pages before recurrent pages, then retries the native allocator with all borrowed space returned. The image service can keep up to four blocks in spare GPU memory. It releases those optional blocks below 512 MiB free. The driver cannot protect against a competing process allocating memory after startup.

[Measured history, paired times and caveats](https://github.com/LiangSu8899/FlashRT-Nexus/blob/feat/resident-prefix-admission/scenarios/fast_rua/PERFORMANCE.md) distinguish earlier experiments from this source snapshot. Run the CPU lease tests with `python -m unittest discover -s "$EX" -p test_residency.py`.

## Upstream projects

The service configuration follows [Fast-RUA](https://github.com/roboterax/Fast-RUA/tree/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/serving). The attention adapter selects the installed [vLLM](https://github.com/vllm-project/vllm) Triton path within this process. The segmentation process subclasses the pinned Fast-RUA service and uses [SAM3](https://github.com/facebookresearch/sam3). Check each upstream license before use or redistribution.
