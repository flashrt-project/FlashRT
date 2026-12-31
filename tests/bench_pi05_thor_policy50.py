"""Measure a LeRobot PI05Policy on Thor with ``--policy.runtime=flashrt`` against its own forward pass.

Needs LeRobot with the policy runtime API. FLASHRT_THOR_FA4=0 measures without FlashAttention-4.
"""
import argparse
import json
import time
from unittest.mock import patch

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.runtime import prepare_policy_runtime


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("observations")
    p.add_argument("--out", required=True)
    p.add_argument("--precision", choices=("fp8", "nvfp4"), default="nvfp4")
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--iters", type=int, default=160)
    args = p.parse_args()
    torch.manual_seed(1213)
    np.random.seed(1213)
    cfg = PreTrainedConfig.from_pretrained(args.checkpoint, cli_overrides=["--device=cuda", "--compile_model=false"])
    cfg.runtime, cfg.runtime_kwargs, cfg.text_tokenizer_name = "flashrt", {"precision": args.precision}, "unused"
    cfg.validate_features()
    cameras = [k for k in cfg.image_features if "empty_camera" not in k]
    assert len(cameras) == 2 and cfg.chunk_size == 50 and cfg.num_inference_steps == 10
    data = dict(np.load(args.observations, allow_pickle=False))
    # Strictly load the checkpoint before timing. Avoid spending minutes
    # initializing parameters that will all be replaced on the Jetson CPU.
    loaded = []
    original_load = PI05Policy.load_state_dict

    def checked_load(model, state, *a, **kw):
        result = original_load(model, state, *a, **kw)
        loaded.append(not result.missing_keys and not result.unexpected_keys)
        return result

    from transformers.initialization import no_init_weights
    with no_init_weights(), patch.object(PI05Policy, "load_state_dict", checked_load):
        policy = PI05Policy.from_pretrained(args.checkpoint, config=cfg, strict=True).eval()
    if loaded != [True]:
        raise RuntimeError("Expected one complete LeRobot checkpoint load")

    @torch.no_grad()
    def run(i, blank=False):
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        ids = torch.from_numpy(data[f"ids_{i}"]).long()[None].cuda()
        im = torch.from_numpy(data[f"views_{i}"]).cuda().float().permute(0, 3, 1, 2) / 255
        batch = {k: im[c:c+1] * (0 if blank else 1) for c, k in enumerate(cameras)}
        batch["observation.language.tokens"] = ids
        batch["observation.language.attention_mask"] = torch.ones_like(ids, dtype=torch.bool)
        noise = torch.from_numpy(data[f"noise_{i}"])[None].cuda()
        a = policy.predict_action_chunk(batch, noise=noise)[0].float().cpu().numpy()
        torch.cuda.synchronize()
        return a, (time.perf_counter_ns() - t) / 1e6

    run(0)
    reference = np.stack([run(i)[0] for i in range(8)])
    print("eager reference", reference.shape, flush=True)
    policy = prepare_policy_runtime(policy, cfg, mode="inference")
    run(0, blank=True)
    actual = np.stack([run(i)[0] for i in range(8)])
    fe = policy._flashrt_frontend
    assert fe.num_views == 2 and fe.Sa == 50 and fe.steps == 10
    assert actual.shape == reference.shape == (8, 50, 7) and np.isfinite(actual).all()
    for i in range(args.warmup):
        run(i % 8)
    changed, durations = 0, []
    for j in range(args.iters):
        i = (3 * j + 1) % 8
        a, dt = run(i)
        changed += int(not np.array_equal(a, actual[i]))
        durations.append(dt)

    def cosine(a, b):
        x, y = (v.astype(np.float64).reshape(8, -1) for v in (a, b))
        return (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)

    c = cosine(actual, reference)
    np.savez(args.out, actions=actual, reference=reference, ms=durations, cosine=c)
    print("RESULT", json.dumps(dict(precision=args.precision, computes=fe.effective_precision(), prefix=fe.Se,
        steps=fe.steps, rows=fe.Sa, views=fe.num_views,
        warmup=args.warmup, n=len(durations), changed=changed,
        p50=float(np.median(durations)), p95=float(np.percentile(durations, 95)),
        cos=c.tolist(), mean=float(c.mean()), worst=float(c.min()),
        last10=float(cosine(actual[:, -10:], reference[:, -10:]).mean()),
        mae=float(np.abs(actual - reference).mean()),
        grip=int(np.count_nonzero(np.signbit(actual[:, :, 6]) != np.signbit(reference[:, :, 6]))))))


if __name__ == "__main__":
    main()
