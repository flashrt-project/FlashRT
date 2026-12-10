"""Reproduce the OpenWAM-alpha SM90 (H100) BF16 readings: first light,
numerical parity against the upstream OpenWAM deploy engine, and
graph-vs-eager latency.

One process per mode:

  first-light  the weight spec against the real checkpoint header, the
               routing table entry, a full frontend construction, prompt
               encoding and the compact cross-attention context;
  numerics     the upstream ``JointInferenceEngine`` and the FlashRT
               frontend on the same observation and seed: per-step video
               and action velocities, per-step input latents, final
               unnormalized actions, and CUDA-graph vs eager replay;
  latency      20 timed ``infer`` calls per mode (graph replay, then the
               identical pointer pipeline eagerly), batch 1, LIBERO
               384x320 two-camera composite, 33-frame window -> 32-action
               horizon, 10 sync denoise steps.

    FLASH_RT_OPENWAM_ROOT=<OpenWAM checkout> \
        python benchmarks/openwam_sm90_validate.py \
        --checkpoint <OpenWAM-Alpha-Sim-LIBERO dir> --mode all

Without real LIBERO frames the observation is seeded random camera
pixels plus a seeded 10-D raw eef state: enough for numerical parity
(both engines consume the identical tensors) and latency, not a
benchmark of task success. This generates offline actions only and
never drives a robot.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import time

import numpy as np
import torch

PROMPT = ("pick up the black bowl between the plate and the ramekin "
          "and place it on the plate")


def make_obs(seed: int = 1234) -> dict:
    from PIL import Image

    rng = np.random.default_rng(seed)
    head = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    wrist = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    return {
        "images": {"head_camera": head, "left_wrist_camera": wrist,
                   "right_wrist_camera": None},
        "state": rng.uniform(-1.0, 1.0, 10).astype(np.float32),
        "prompt": PROMPT,
    }


def stats(a, b) -> dict:
    a = a.detach().float().flatten()
    b = b.detach().float().flatten()
    d = (a - b).abs()
    return {"max_abs": d.max().item(), "mean_abs": d.mean().item(),
            "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).item()}


def env_report() -> dict:
    return {"device": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "cuda": torch.version.cuda}


def first_light(ckpt: str) -> dict:
    from safetensors import safe_open

    from flash_rt.frontends.torch._openwam_sm90_spec import build_spec
    from flash_rt.hardware import resolve_pipeline_class

    st = glob.glob(os.path.join(ckpt, "checkpoint_step_*.safetensors"))
    assert len(st) == 1, st
    with safe_open(st[0], framework="pt") as f:
        header_keys = set(f.keys())
    spec = build_spec()
    spec_keys = set()
    for block in spec.blocks:
        for i in range(block.num_layers):
            for item in block.items:
                spec_keys.add(item.key.format(i=i))
    for item in spec.singletons:
        spec_keys.add(item.key)
    missing = sorted(spec_keys - header_keys)
    assert not missing, f"spec keys absent from checkpoint: {missing[:5]}"

    cls = resolve_pipeline_class("openwam", "torch", "rtx_sm90")
    t0 = time.perf_counter()
    fe = cls(ckpt)
    fe.set_prompt(PROMPT)
    ctx_len = fe._encode_context([0.0] * 10)
    torch.cuda.synchronize()
    out = {"checkpoint": st[0], "header_tensors": len(header_keys),
           "spec_keys": len(spec_keys), "missing_from_checkpoint": missing,
           "frontend": cls.__name__, "load_seconds": fe._load_seconds,
           "wall_seconds": time.perf_counter() - t0, "ctx_len": ctx_len,
           "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30,
           **env_report()}
    print(json.dumps(out, indent=2))
    return out


def numerics(ckpt: str) -> dict:
    import flash_rt.frontends.torch.openwam_sm90 as fm

    fm._ensure_openwam_importable()
    from omegaconf import OmegaConf

    from openwam.deploy.engine import JointInferenceEngine
    from openwam.deploy.model_loader import load_from_checkpoint_dir
    from openwam.deploy.obs_preprocess import ObsPreprocessor
    from openwam.deploy.server import merge_deploy_cfg

    obs_raw = make_obs()
    cfg, arch = load_from_checkpoint_dir(ckpt, device="cuda")
    deploy = OmegaConf.create({
        "inference": {"denoise_steps": 10, "denoise_mode": "sync"},
        "optimization": {"decode_video": False},
    })
    engine = JointInferenceEngine(cfg=merge_deploy_cfg(cfg, deploy),
                                  architecture=arch)
    obs = ObsPreprocessor.from_cfg(cfg).preprocess(dict(obs_raw))

    rec = []
    orig_forward = arch.forward

    def rec_forward(*args, **kwargs):
        out = orig_forward(*args, **kwargs)
        v, a = out
        rec.append({"a_in": args[0].clone(), "v_in": kwargs["latents"].clone(),
                    "v": v.clone(), "a": a.clone()})
        return out

    arch.forward = rec_forward
    cond = {"prompt": obs["prompt"], "first_frame_image": [obs["image"]],
            "proprio": obs["state"], "num_frames": 33, "video_num_frames": 33,
            "height": 384, "width": 320, "seed": 42, "denoise_steps": 10,
            "denoise_mode": "sync", "tiled": True}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ref = engine.generate(cond)
    torch.cuda.synchronize()
    ref_ms = (time.perf_counter() - t0) * 1e3
    arch.forward = orig_forward
    assert len(rec) == 10, len(rec)

    fe = fm.OpenwamTorchFrontendRtxSm90(ckpt, use_cuda_graph=False)
    fe.set_prompt(PROMPT)
    snaps = []
    orig_step = fm.openwam_step_forward

    def rec_step(*args, **kwargs):
        snaps.append({"v_in": fe._vid_lat.clone(), "a_in": fe._act_a.clone()})
        orig_step(*args, **kwargs)
        snaps[-1]["v"] = fe._vel_v.clone()
        snaps[-1]["a"] = fe._vel_a.clone()

    fm.openwam_step_forward = rec_step
    rt = fe.infer(dict(obs_raw), seed=42)
    fm.openwam_step_forward = orig_step
    assert len(snaps) == 10, len(snaps)

    to_lat = fm._tokens_to_latent
    steps = []
    for k in range(10):
        r, s = rec[k], snaps[k]
        steps.append({
            "step": k,
            "vel_video": stats(r["v"], to_lat(s["v"].unsqueeze(0), 9)),
            "vel_action_active": stats(r["a"][..., :10], s["a"]),
            "in_video_latents": stats(r["v_in"],
                                      to_lat(s["v_in"].unsqueeze(0), 9)),
            "in_action_active": stats(r["a_in"][0, :, :10], s["a_in"]),
        })
    a_ref = ref["actions"]
    if a_ref.shape[-1] == 80:
        a_ref = a_ref[:, :10]
    final = stats(torch.from_numpy(a_ref), torch.from_numpy(rt["actions"]))

    fe.use_cuda_graph = True
    fe._graphs = []
    fe._graph_ctx_len = None
    rt_g = fe.infer(dict(obs_raw), seed=42)
    graph_vs_eager = stats(torch.from_numpy(rt["actions"]),
                           torch.from_numpy(rt_g["actions"]))
    out = {"checkpoint": ckpt, "seed": 42, "steps": 10,
           "reference_generate_ms": ref_ms,
           "per_step": steps, "final_actions": final,
           "graph_vs_eager_final_actions": graph_vs_eager,
           "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30,
           **env_report()}
    print(json.dumps(out, indent=2))
    return out


def latency(ckpt: str, n: int = 20) -> dict:
    from flash_rt.hardware import resolve_pipeline_class

    cls = resolve_pipeline_class("openwam", "torch", "rtx_sm90")
    fe = cls(ckpt, use_cuda_graph=True)
    fe.set_prompt(PROMPT)
    obs = make_obs()
    fe.calibrate(dict(obs))
    fe.infer(dict(obs))

    def phase(label):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        rows = []
        t0 = time.perf_counter()
        for _ in range(n):
            out = fe.infer(dict(obs), return_metadata=True)
            rows.append(out["_timing"])
        wall = (time.perf_counter() - t0) * 1e3 / n
        return {"mode": label, "n": n,
                "denoise_ms_median": statistics.median(r["denoise_ms"] for r in rows),
                "denoise_ms_mean": statistics.mean(r["denoise_ms"] for r in rows),
                "total_ms_median": statistics.median(r["total_ms"] for r in rows),
                "total_ms_mean": statistics.mean(r["total_ms"] for r in rows),
                "prep_ms_median": statistics.median(r["prep_ms"] for r in rows),
                "context_ms_median": statistics.median(r["context_ms"] for r in rows),
                "wall_ms_per_call": wall,
                "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30,
                "ctx_len": out["ctx_len"]}

    graph = phase("cuda_graph")
    fe.use_cuda_graph = False
    fe._graphs = []
    fe._graph_ctx_len = None
    fe.infer(dict(obs))
    eager = phase("eager")
    out = {"batch": 1, "horizon_actions": 32, "frames": 33,
           "resolution": "384x320", "cameras": "head + left_wrist (right null)",
           "denoise_steps": 10, "seed": 42, "graph": graph, "eager": eager,
           "speedup_denoise": eager["denoise_ms_median"] / graph["denoise_ms_median"],
           **env_report()}
    print(json.dumps(out, indent=2))
    return out


def stream_order(ckpt: str) -> dict:
    """Check context refresh on the caller's stream without timing inference."""
    from flash_rt.hardware import resolve_pipeline_class

    cls = resolve_pipeline_class("openwam", "torch", "rtx_sm90")
    fe = cls(ckpt, use_cuda_graph=False)
    fe.set_prompt(PROMPT)
    obs_a = make_obs()
    obs_b = dict(obs_a, state=-obs_a["state"])
    observations = (obs_a, obs_b)
    default = torch.cuda.default_stream(fe.device)
    side = torch.cuda.Stream(device=fe.device)

    def run(stream, case):
        with torch.cuda.stream(stream):
            return fe.infer(observations[case], seed=42, return_metadata=True)

    baselines = [run(default, case) for case in (0, 1)]
    if np.array_equal(baselines[0]["actions"], baselines[1]["actions"]):
        raise AssertionError("Different proprio contexts must yield distinct actions")
    for case in (0, 1, 0):
        np.testing.assert_array_equal(run(side, case)["actions"], baselines[case]["actions"])

    fe.use_cuda_graph = True
    graph_a = run(default, 0)
    graphs = fe._graphs
    if not graphs:
        raise AssertionError("Expected denoise graph capture")
    graph_b = run(default, 1)
    for eager_result, graph_result in zip(baselines, (graph_a, graph_b)):
        np.testing.assert_array_equal(graph_result["actions"], eager_result["actions"])
    for case in (0, 1, 0):
        got = run(side, case)
        assert fe._graphs is graphs, "Expected reuse of the original graph capture"
        assert got["ctx_len"] == graph_a["ctx_len"]
        expected = (graph_a, graph_b)[case]["actions"]
        np.testing.assert_array_equal(got["actions"], expected)

    result = {"eager": "bit-exact", "graph_replay": "bit-exact",
              "ctx_len": graph_a["ctx_len"], **env_report()}
    print(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mode", choices=("first-light", "numerics", "latency", "stream-order", "all"),
                    default="all")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default=None, help="write the JSON report here")
    args = ap.parse_args()

    report = {}
    if args.mode in ("first-light", "all"):
        report["first_light"] = first_light(args.checkpoint)
    if args.mode in ("numerics", "all"):
        report["numerics"] = numerics(args.checkpoint)
    if args.mode in ("latency", "all"):
        report["latency"] = latency(args.checkpoint, args.repeats)
    if args.mode == "stream-order":
        report["stream_order"] = stream_order(args.checkpoint)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()