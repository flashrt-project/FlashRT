"""Launch one loopback-only SM120 Fast-RUA DFlash2 producer."""

import argparse
import hashlib
import json
import os
import sys
from importlib import metadata, util
from pathlib import Path

BASE_KV = 4_022_079_872
ATTENTION_SHA = "a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1"


def preflight(model, draft):
    if not __debug__:
        raise RuntimeError("Run without -O. This integration requires runtime checks.")
    if metadata.version("vllm").split("+")[0] != "0.32.0":
        raise RuntimeError("This process-local adapter targets vLLM 0.32.0")
    root = Path(util.find_spec("vllm").origin).parent
    attention = root / "v1/attention/ops/triton_unified_attention.py"
    if hashlib.sha256(attention.read_bytes()).hexdigest() != ATTENTION_SHA:
        raise RuntimeError(f"Untested Triton attention source: {attention}")
    for path in (model, draft):
        if not (path / "config.json").is_file() or not any(path.glob("*.safetensors")):
            raise ValueError(f"Incomplete checkpoint {path}")
    cfg = json.loads((model / "config.json").read_text())
    if "quantization_config" not in cfg or not (model / "tokenizer.json").is_file():
        raise ValueError("Expected the mixed 27B checkpoint created by quantize.py")
    import torch

    if torch.cuda.get_device_capability() != (12, 0) or "5090" not in torch.cuda.get_device_name():
        raise RuntimeError("This preset is validated on one RTX 5090 (SM120)")
    free, total = torch.cuda.mem_get_info()
    if free < 30 * 2**30:
        raise RuntimeError(f"Requires an idle 32 GB RTX 5090. Free {free / 2**30:.2f} GiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["model", "draft", "run"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--port", type=int, default=23483)
    parser.add_argument("--kv-extra-mib", type=int, choices=[0, 256], default=256)
    args = parser.parse_args()
    model, draft, run = args.model.resolve(), args.draft.resolve(), args.run.resolve()
    preflight(model, draft)
    for sub in ["work", "logs", "cache", "tmp"]:
        (run / sub).mkdir(mode=0o700, parents=True, exist_ok=True)
    if len(os.fsencode(run / "work/duplex.sock")) >= 108:
        raise ValueError("Choose a shorter run directory for the Unix socket")
    plugin = run / "work" / "plugin"
    info = plugin / "flashrt_rua-1.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: flashrt-rua\nVersion: 1\n")
    (info / "entry_points.txt").write_text(
        "[vllm.general_plugins]\nrua_flashrt = rua_engine.bridge:register\n"
    )
    env = dict(
        os.environ,
        RUA_RUN=str(run),
        VLLM_PLUGINS="rua_flashrt",
        PYTHONPATH=os.pathsep.join([str(plugin), str(Path(__file__).resolve().parent)]),
        VLLM_HOST_IP="127.0.0.1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        VLLM_CACHE_ROOT=str(run / "work/bengine"),
        TMPDIR=str(run / "tmp"),
        XDG_CACHE_HOME=str(run / "cache"),
        CUDA_CACHE_PATH=str(run / "cache/cuda"),
        TRITON_CACHE_DIR=str(run / "cache/triton"),
        TORCHINDUCTOR_CACHE_DIR=str(run / "cache/ind"),
        TOKENIZERS_PARALLELISM="false",
        MAX_JOBS="4",
        TORCHINDUCTOR_COMPILE_THREADS="3",
        OMP_NUM_THREADS="4",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    spec = dict(
        method="dflash",
        attention_backend="TRITON_ATTN",
        num_speculative_tokens=7,
        draft_sample_method="probabilistic",
        model=str(draft),
    )
    graph = dict(cudagraph_mode="FULL_AND_PIECEWISE", cudagraph_capture_sizes=[1, 8])
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model),
        "--served-model-name",
        "rua",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "16384",
        "--max-num-seqs",
        "2",
        "--max-num-batched-tokens",
        "1024",
        "--gpu-memory-utilization",
        "0.95",
        "--limit-mm-per-prompt",
        '{"image":10}',
        "--skip-mm-profiling",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_xml",
        "--reasoning-parser",
        "qwen3",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--generation-config",
        "vllm",
        "--override-generation-config",
        '{"temperature":0.0,"top_p":1.0,"max_new_tokens":768}',
        "--mamba-cache-mode",
        "align",
        "--block-size",
        "128",
        "--safetensors-load-strategy",
        "prefetch",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--compilation-config",
        json.dumps(graph),
        "--speculative-config",
        json.dumps(spec),
        "--kv-cache-dtype",
        "fp8",
        "--kv-cache-memory-bytes",
        str(BASE_KV + args.kv_extra_mib * 2**20),
        "--no-scheduler-reserve-full-isl",
        "--no-enable-log-requests",
        "--middleware",
        "rua_engine.duplex.Duplex",
        "--prefix-match-unit",
        "32",
        "--enable-mamba-shared-prefix-checkpoint",
        "--attention-backend",
        "TRITON_ATTN",
    ]
    os.execve(sys.executable, cmd, env)


if __name__ == "__main__":
    main()
