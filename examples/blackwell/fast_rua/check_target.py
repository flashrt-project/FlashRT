"""Check headers by default. Only --gpu-token-test loads the target into device memory."""

import argparse
from pathlib import Path

from flash_rt.frontends.torch._fast_rua_rtx_spec import WEIGHT_SPEC, inspect_checkpoint
from flash_rt.hardware import resolve_pipeline_class


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--gpu-token-test", action="store_true")
    p.add_argument("--tokens", type=int, nargs=8, help="eight text IDs for the optional GPU check")
    args = p.parse_args()
    frontend = resolve_pipeline_class("fast_rua", "torch", "rtx_sm120")
    if not args.gpu_token_test:
        shards, scales = inspect_checkpoint(args.checkpoint)
        print(
            f"{len(shards)} shards, {len(WEIGHT_SPEC)} target tensors, {len(scales)} scalar scales"
        )
        return

    import torch

    tokens = args.tokens or [1511, 257, 312, 703, 88, 14, 52, 17]
    with torch.cuda.stream(torch.cuda.Stream()):
        engine = frontend(args.checkpoint, max_seq=32, enable_verify=True)
        engine.predict(tokens)
        expected = engine._buffers["next"].cpu().tolist()
        if not torch.isfinite(engine._buffers["logits"]).all().item():
            raise RuntimeError("Non-finite target logits")
        engine.reset()
        engine.capture(rows=8)
        engine.predict(tokens)
        if engine._buffers["next"].cpu().tolist() != expected:
            raise RuntimeError("Graph replay changed a greedy token")
        engine.reset()
        matches, bonus = engine.verify(tokens[0], tokens[1:])
        n = next((i for i, t in enumerate(tokens[1:]) if t != expected[i]), 7)
        if (matches, bonus, engine.position) != (n, expected[n], n + 1):
            raise RuntimeError("Target verification disagrees with the greedy block")
        after = engine.predict([bonus])
        engine.reset()
        for i in range(n + 1):
            actual = engine.predict([tokens[i]])
            if actual != expected[i]:
                raise RuntimeError(f"Serial and block target disagree at row {i}")
        if engine.predict([bonus]) != after:
            raise RuntimeError("Continuation after prefix selection disagrees with serial decode")
        print("Target-only check passed", dict(next_ids=expected, matched=n, continuation=after))


if __name__ == "__main__":
    main()
