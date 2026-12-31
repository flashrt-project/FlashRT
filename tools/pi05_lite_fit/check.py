"""Check the three Python environments before starting long Pi0.5 Lite runs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


def check_simulator():
    from rollout import LIMITS, _init_sim, _sim_config

    with tempfile.TemporaryDirectory() as folder:
        _init_sim(_sim_config(Path(folder)))
        from libero.libero import benchmark

        suites = benchmark.get_benchmark_dict()
        for name in LIMITS:
            key = name if name == "libero_10" else "libero_" + name
            suite = suites[key]()
            for i in range(10):
                if len(suite.get_task_init_states(i)) < 50 or not Path(suite.get_task_bddl_file_path(i)).is_file():
                    raise ValueError(f"missing initial states or task definition for {key} task {i}")


def check_model(checkpoint, tokenizer):
    import safetensors
    import sentencepiece
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((11, 0), (12, 0)):
        raise RuntimeError("the Lite reproduction requires SM110 or SM120")
    if sentencepiece.SentencePieceProcessor(model_proto=tokenizer.read_bytes()).vocab_size() <= 0:
        raise ValueError("invalid PaliGemma tokenizer")
    stats = json.loads((checkpoint / "assets/physical-intelligence/libero/norm_stats.json").read_text())[
        "norm_stats"
    ]
    for k, n in (("actions", 7), ("state", 8)):
        if any(len(stats[k][q]) < n for q in ("q01", "q99")):
            raise ValueError(f"incomplete {k} quantiles")
    with safetensors.safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as f:
        keys = f.keys()
        if not keys or any(f.get_slice(k).get_dtype() != "F32" for k in keys):
            raise ValueError("use the FP32 conversion of pi05_libero")


def check_policy(tokenizer, use_fa4=False):
    env = os.environ.get("FLASH_RT_PALIGEMMA_TOKENIZER")
    if not env or not Path(env).samefile(tokenizer):
        raise ValueError("forward FLASH_RT_PALIGEMMA_TOKENIZER to the policy environment")
    import numpy as np
    import sentencepiece
    import torch

    from flash_rt.core.utils.pi05_prompt import format_pi05_prompt
    from flash_rt.frontends.torch._pi05_fused_lite_weights import lite_tokenizer
    from flash_rt.models.pi05.adaptive import Adaptive, digest

    # Some OpenPI versions expect the caller to pad the eight physical state coordinates.
    text, state = "pick up the black bowl", np.zeros(8, dtype=np.float32)
    sp = sentencepiece.SentencePieceProcessor(model_proto=tokenizer.read_bytes())
    expected = sp.encode(format_pi05_prompt(text, state), add_bos=True)
    tokenize, tokenizer_sha256 = lite_tokenizer()
    if tokenizer_sha256 != digest(tokenizer):
        raise RuntimeError("the active policy tokenizer differs from the supplied PaliGemma model")
    if list(tokenize(text, max_len=200, state=state)) != expected:
        raise RuntimeError("wrong state tokens, use a separate FlashRT environment and --openpi-python")
    if torch.cuda.get_device_capability() == (11, 0):
        from flash_rt.models.pi05 import pipeline_thor_lite as lite

        lite.Pipeline(use_fa4)
    else:
        if use_fa4:
            raise ValueError("--use-fa4 is only available on Thor")
        from flash_rt.models.pi05 import pipeline_rtx_fused_lite as lite
    lite.load_kernels()
    Adaptive({"actions": {"q01": [-1.0] * 7, "q99": [1.0] * 7}})


def check_openpi():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import transformers
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from transformers.models.siglip import check

    if (
        transformers.__version__ != "4.53.2"
        or not check.check_whether_transformers_replace_is_installed_correctly()
        or not callable(PI0Pytorch.sample_actions)
    ):
        raise RuntimeError("use the OpenPI PyTorch environment with patched Transformers 4.53.2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-fa4", action="store_true")
    parser.add_argument("component", choices=("simulator", "policy", "openpi"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    if args.component == "simulator":
        check_simulator()
    else:
        if args.checkpoint is None or args.tokenizer is None:
            parser.error("pass --checkpoint and --tokenizer")
        check_model(args.checkpoint, args.tokenizer)
        if args.component == "policy":
            check_policy(args.tokenizer, args.use_fa4)
        else:
            check_openpi()
    print("Checked", args.component)
