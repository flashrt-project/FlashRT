"""Run the compiled OpenPI timing loop or serve one π0.5 rollout worker."""
import base64
import json
import sys
import time

import numpy as np


def openpi_policy(rollout):
    import torch
    from deployment_scripts.trt_model_forward import install_attention_mask_dtype_fix
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.policies import policy_config
    from openpi.training import config

    cfg = config.get_config("pi05_libero")
    if cfg.model.pytorch_compile_mode != "max-autotune" or torch._dynamo.config.disable:
        raise RuntimeError("Expected OpenPI torch.compile with max-autotune")
    policy = policy_config.create_trained_policy(cfg, "/models/pi05", pytorch_device="cuda")
    install_attention_mask_dtype_fix(policy._model)
    if rollout:
        tokenizer = PaligemmaTokenizer(max_len=cfg.model.max_token_len)
        transform, decode = policy._input_transform, policy._output_transform

        def text_only(obs):
            inputs = transform(obs)
            tokens, mask = tokenizer.tokenize(obs["prompt"], state=None)
            inputs.update(tokenized_prompt=tokens, tokenized_prompt_mask=mask)
            return inputs

        def clipped(outputs):
            outputs["actions"] = np.clip(outputs["actions"], -1, 1)
            return decode(outputs)

        policy._input_transform = text_only
        policy._output_transform = clipped
    return policy


def infer(policy, obs):
    noise = np.random.randn(10, 32).astype(np.float16).astype(np.float32)
    return np.asarray(policy.infer(obs, noise=noise)["actions"])


def benchmark():
    import torch
    from deployment_scripts.pi05_inference import create_synthetic_example

    policy = openpi_policy(False)
    example = create_synthetic_example("pi05_libero")
    for _ in range(8):
        policy.infer(example)
    with np.load("/bench/input.npz") as data:
        rows = [{"observation/image": data[f"img_{i}"],
                 "observation/wrist_image": data[f"wrist_{i}"],
                 "observation/state": data[f"state_{i}"].astype(np.float32),
                 "prompt": "pick up the black bowl and place it on the plate"}
                for i in range(8)]
    for i in range(200):
        infer(policy, rows[i % 8])
    for i, row in enumerate(rows):
        np.random.seed(20261007 + i)
        actions = infer(policy, row)
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid action chunk")
    samples = []
    for i in range(1000):
        torch.cuda.synchronize()
        start = time.perf_counter()
        infer(policy, rows[i % 8])
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    print(f"OpenPI max-autotune: median {np.median(samples):.2f} ms, P95 {np.percentile(samples, 95):.2f} ms")


def serve(backend):
    if backend == "openpi":
        policy = openpi_policy(True)
    elif backend == "flashrt":
        import flash_rt
        import flash_rt.frontends.torch.pi05_thor as frontend
        from flash_rt.core.utils.actions import unnormalize_actions

        # Reproduce the rollout decoder in this process only.
        def clipped(actions, stats):
            return unnormalize_actions(np.clip(actions, -1, 1), stats)

        frontend.unnormalize_actions = clipped
        policy = flash_rt.load_model("/models/pi05", config="pi05", framework="torch",
                                     hardware="thor", num_views=2, autotune=3, use_fp4=True,
                                     use_fp4_decoder=True, use_fa4=True, awq_alpha=0.5)
    else:
        raise ValueError(backend)
    for line in sys.stdin:
        seed, prompt, payload = json.loads(line)
        views = np.frombuffer(base64.b64decode(payload), np.uint8).reshape(2, 224, 224, 3).copy()
        np.random.seed(seed)
        if backend == "flashrt":
            actions = policy.predict(images=list(views), prompt=prompt)
        else:
            actions = infer(policy, {"observation/image": views[0], "observation/wrist_image": views[1],
                                     "observation/state": np.zeros(8, np.float32), "prompt": prompt})
        actions = np.asarray(actions)
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid action chunk")
        print("PI05_ACTION " + json.dumps(actions.tolist()), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "benchmark":
        benchmark()
    else:
        serve(sys.argv[1])
