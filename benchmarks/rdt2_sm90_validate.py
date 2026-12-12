"""Reproduce the RDT2-FM SM90 (H100) BF16 readings: first light,
numerical parity against the upstream RDT2 inferencer, and
graph-vs-eager latency.

One process per mode:

  first-light  the weight spec against the real RDT2-FM checkpoint
               header, the routing table entry, a full frontend
               construction, the VLM prefill + K/V staging, and one
               full action-chunk generation (shape check);
  numerics     the upstream ``RDTRunner.predict_action`` (eager, the
               frontend's kept reference) and the FlashRT pointer
               pipeline on the same observation, instruction and
               seeded initial noise: per-step action velocities,
               per-step noisy-action inputs, final unnormalized
               actions, and CUDA-graph vs eager replay;
  latency      20 timed ``infer`` calls per mode (graph replay, then
               the identical pointer pipeline eagerly), batch 1,
               two 480x640 stereo cameras, 24-action chunk, 5 Euler
               denoise steps;
  stream-order caller-stream correctness: eager and graph replay
               bit-exact across default/side streams and across
               context refreshes (state change, instruction change).

    FLASH_RT_RDT2_ROOT=<RDT2 checkout> HF_ENDPOINT=https://hf-mirror.com \
        python benchmarks/rdt2_sm90_validate.py \
        --checkpoint <RDT2-FM dir> --vlm <RDT2-VQ dir> \
        --normalizer <normalizer.pt> --config <post_train.yaml> --mode all

Without real robot frames the observation is seeded random camera
pixels plus a seeded 20-D raw state: enough for numerical parity (both
paths consume the identical tensors) and latency, not a benchmark of
task success. This generates offline actions only and never drives a
robot. The upstream RDT2-FM release exposes no distilled 1-step runner
(``RDTDistillRunner`` is commented out), so only the 5-step flow path
is validated.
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

INSTRUCTION = "fold the clothes"


def make_obs(seed: int = 1234) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "images": {
            "left_stereo": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8),
            "right_stereo": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8),
        },
        "state": rng.uniform(-1.0, 1.0, 20).astype(np.float32),
    }


def stats(a, b) -> dict:
    a = a.detach().float().flatten()
    b = b.detach().float().flatten()
    d = (a - b).abs()
    return {"max_abs": d.max().item(), "mean_abs": d.mean().item(),
            "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).item()}


def env_report() -> dict:
    import transformers
    return {"device": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__}


def _frontend_cls():
    from flash_rt.hardware import resolve_pipeline_class
    return resolve_pipeline_class("rdt2", "torch", "rtx_sm90")


def first_light(args) -> dict:
    from flash_rt.frontends.torch._rdt2_sm90_spec import NUM_LAYERS, build_spec

    st = glob.glob(os.path.join(args.checkpoint, "*.safetensors"))
    header_keys: set[str] = set()
    if st:
        from safetensors import safe_open
        for path in st:
            with safe_open(path, framework="pt") as f:
                header_keys |= set(f.keys())
    else:
        # The RDT2-FM release ships a single pytorch_model.bin.
        st = glob.glob(os.path.join(args.checkpoint, "pytorch_model*.bin"))
        assert st, f"no safetensors or .bin weights in {args.checkpoint}"
        for path in st:
            sd = torch.load(path, map_location="cpu", weights_only=True)
            header_keys |= set(sd.keys())
            del sd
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
    expected_unused = {
        f"model.blocks.{i}.{name}"
        for i in range(NUM_LAYERS)
        for name in ("cond_norm.weight", "cross_attn.wkv.weight",
                     "cross_attn.norm_k.weight")}
    unused = header_keys - spec_keys
    assert unused == expected_unused, (
        f"checkpoint drift: unexpected {sorted(unused - expected_unused)}, "
        f"missing {sorted(expected_unused - unused)}")

    cls = _frontend_cls()
    t0 = time.perf_counter()
    fe = cls(args.checkpoint, vlm_checkpoint=args.vlm,
             normalizer_path=args.normalizer, model_config=args.config)
    obs = make_obs()
    out = fe.infer(obs, INSTRUCTION, return_metadata=True)
    torch.cuda.synchronize()
    assert tuple(out["actions"].shape) == (24, 20), out["actions"].shape
    assert out["actions"].dtype == torch.float32
    assert torch.isfinite(out["actions"]).all()
    report = {"checkpoint_files": [os.path.basename(p) for p in st],
              "header_tensors": len(header_keys),
              "spec_keys": len(spec_keys),
              "unused_kv_path_tensors": len(unused),
              "missing_from_checkpoint": missing,
              "frontend": cls.__name__, "load_seconds": fe._load_seconds,
              "wall_seconds": time.perf_counter() - t0,
              "ctx_len": out["ctx_len"],
              "actions_shape": list(out["actions"].shape),
              "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30,
              **env_report()}
    print(json.dumps(report, indent=2))
    return report


def numerics(args) -> dict:
    import flash_rt.frontends.torch.rdt2_sm90 as fm
    import flash_rt.models.rdt2.pipeline_sm90 as pipe

    obs = make_obs()
    fe = fm.Rdt2TorchFrontendRtxSm90(
        args.checkpoint, vlm_checkpoint=args.vlm,
        normalizer_path=args.normalizer, model_config=args.config,
        keep_reference=True, use_cuda_graph=False)

    # ── upstream reference: eager RDTRunner.predict_action ──
    pol = fe._inferencer.policy
    if hasattr(pol, "_orig_mod"):
        pol = pol._orig_mod
    images = [obs["images"][c] for c in fe._camera_names]
    kv, mask = fe._inferencer.encode_image_and_instruction(images, INSTRUCTION)
    proprio = torch.from_numpy(obs["state"]).reshape(1, 1, -1).to(
        fe.device, dtype=torch.bfloat16)
    gen = torch.Generator(device=fe.device).manual_seed(42)
    act0 = torch.randn(1, 24, 20, device=fe.device, dtype=torch.bfloat16,
                       generator=gen)

    rec_vel, rec_act = [], []
    orig_model_forward = pol.model.forward
    orig_adaptor_forward = pol.act_adaptor.forward

    def rec_model(x, t, **kwargs):
        out = orig_model_forward(x, t, **kwargs)
        rec_vel.append({"t": t.detach().clone(), "v": out.detach().clone()})
        return out

    def rec_adaptor(a):
        rec_act.append(a.detach().clone())
        return orig_adaptor_forward(a)

    pol.model.forward = rec_model
    pol.act_adaptor.forward = rec_adaptor
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ref = pol.predict_action(lang_kv_cache=kv, lang_attn_mask=mask,
                             img_tokens=None, state_tokens=proprio,
                             noisy_action=act0.clone())
    torch.cuda.synchronize()
    ref_ms = (time.perf_counter() - t0) * 1e3
    pol.model.forward = orig_model_forward
    pol.act_adaptor.forward = orig_adaptor_forward
    assert len(rec_vel) == 5 and len(rec_act) == 5

    # ── FlashRT eager pipeline, recording the same quantities ──
    snaps = []
    orig_step = pipe.rdt2_step_forward
    fm_step = fm.rdt2_step_forward

    def rec_step(*a, **kw):
        snaps.append({"a_in": fe._act.clone()})
        fm_step(*a, **kw)
        snaps[-1]["v"] = fe._vel[:24].clone()

    fm.rdt2_step_forward = rec_step
    rt = fe.infer(obs, INSTRUCTION, seed=42)
    fm.rdt2_step_forward = orig_step
    assert len(snaps) == 5

    steps = []
    for k in range(5):
        steps.append({
            "step": k,
            "t_upstream": rec_vel[k]["t"].float().flatten().tolist(),
            "velocity": stats(rec_vel[k]["v"][0], snaps[k]["v"]),
            "noisy_action_in": stats(rec_act[k][0], snaps[k]["a_in"]),
        })
    ref_final = fe._normalizer["action"].unnormalize(
        ref.detach().float().cpu())
    final = stats(ref_final[0], rt["actions"])

    # ── graph replay must be bit-exact with the eager pipeline ──
    fe.use_cuda_graph = True
    fe._graphs = []
    fe._graph_ctx_len = None
    rt_g = fe.infer(obs, INSTRUCTION, seed=42)
    graph_vs_eager = stats(rt["actions"], rt_g["actions"])
    report = {"seed": 42, "steps": 5,
              "reference_predict_action_ms": ref_ms,
              "per_step": steps, "final_actions": final,
              "graph_vs_eager_final_actions": graph_vs_eager,
              "pass_cosine_ge_0.995": final["cosine"] >= 0.995,
              "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30,
              **env_report()}
    print(json.dumps(report, indent=2))
    return report


def latency(args, n: int = 20) -> dict:
    cls = _frontend_cls()
    fe = cls(args.checkpoint, vlm_checkpoint=args.vlm,
             normalizer_path=args.normalizer, model_config=args.config,
             use_cuda_graph=True)
    obs = make_obs()
    fe.calibrate(obs, INSTRUCTION)
    fe.infer(obs, INSTRUCTION)

    def phase(label):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        rows = []
        t0 = time.perf_counter()
        for _ in range(n):
            out = fe.infer(obs, INSTRUCTION, return_metadata=True)
            rows.append(out["_timing"])
        wall = (time.perf_counter() - t0) * 1e3 / n
        return {"mode": label, "n": n,
                "denoise_ms_median": statistics.median(r["denoise_ms"] for r in rows),
                "denoise_ms_mean": statistics.mean(r["denoise_ms"] for r in rows),
                "context_ms_median": statistics.median(r["context_ms"] for r in rows),
                "total_ms_median": statistics.median(r["total_ms"] for r in rows),
                "total_ms_mean": statistics.mean(r["total_ms"] for r in rows),
                "wall_ms_per_call": wall,
                "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30,
                "ctx_len": out["ctx_len"]}

    graph = phase("cuda_graph")
    fe.use_cuda_graph = False
    fe._graphs = []
    fe._graph_ctx_len = None
    fe.infer(obs, INSTRUCTION)
    eager = phase("eager")
    report = {"batch": 1, "horizon_actions": 24, "cameras": 2,
              "resolution": "480x640 per camera", "denoise_steps": 5,
              "seed": 42, "graph": graph, "eager": eager,
              "speedup_denoise": eager["denoise_ms_median"] / graph["denoise_ms_median"],
              "speedup_total": eager["total_ms_median"] / graph["total_ms_median"],
              **env_report()}
    print(json.dumps(report, indent=2))
    return report


def stream_order(args) -> dict:
    cls = _frontend_cls()
    fe = cls(args.checkpoint, vlm_checkpoint=args.vlm,
             normalizer_path=args.normalizer, model_config=args.config,
             use_cuda_graph=False)
    obs_a = make_obs()
    obs_b = dict(obs_a, state=-obs_a["state"])
    observations = (obs_a, obs_b)
    default = torch.cuda.default_stream(fe.device)
    side = torch.cuda.Stream(device=fe.device)

    def run(stream, case, instruction=INSTRUCTION):
        with torch.cuda.stream(stream):
            return fe.infer(observations[case], instruction, seed=42,
                            return_metadata=True)

    baselines = [run(default, case) for case in (0, 1)]
    if torch.equal(baselines[0]["actions"], baselines[1]["actions"]):
        raise AssertionError("Different states must yield distinct actions")
    for case in (0, 1, 0):
        torch.testing.assert_close(run(side, case)["actions"],
                                   baselines[case]["actions"], rtol=0, atol=0)

    fe.use_cuda_graph = True
    graph_a = run(default, 0)
    graphs = fe._graphs
    if not graphs:
        raise AssertionError("Expected denoise graph capture")
    graph_b = run(default, 1)
    for eager_result, graph_result in zip(baselines, (graph_a, graph_b)):
        torch.testing.assert_close(graph_result["actions"],
                                   eager_result["actions"], rtol=0, atol=0)
    for case in (0, 1, 0):
        got = run(side, case)
        assert fe._graphs is graphs, "Expected reuse of the original graph capture"
        assert got["ctx_len"] == graph_a["ctx_len"]
        expected = (graph_a, graph_b)[case]["actions"]
        torch.testing.assert_close(got["actions"], expected, rtol=0, atol=0)

    # A longer instruction changes the VLM cache length: the capture must
    # be evicted and recaptured, still matching the eager pipeline.
    long_instruction = INSTRUCTION + " carefully, then place them in the basket"
    fe.use_cuda_graph = False
    fe._graphs = []
    fe._graph_ctx_len = None
    eager_long = run(default, 0, long_instruction)
    fe.use_cuda_graph = True
    graph_long = run(default, 0, long_instruction)
    assert graph_long["ctx_len"] != graph_a["ctx_len"]
    torch.testing.assert_close(graph_long["actions"], eager_long["actions"],
                               rtol=0, atol=0)

    report = {"eager": "bit-exact", "graph_replay": "bit-exact",
              "ctx_len": graph_a["ctx_len"],
              "ctx_len_long_instruction": graph_long["ctx_len"],
              "recapture_on_ctx_change": "bit-exact", **env_report()}
    print(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="RDT2-FM dir")
    ap.add_argument("--vlm", required=True, help="Qwen2.5-VL (RDT2-VQ) dir")
    ap.add_argument("--normalizer", required=True, help="normalizer .pt")
    ap.add_argument("--config", required=True, help="RDT2 deploy yaml")
    ap.add_argument("--mode", choices=("first-light", "numerics", "latency",
                                       "stream-order", "all"), default="all")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default=None, help="write the JSON report here")
    args = ap.parse_args()

    report = {}
    if args.mode in ("first-light", "all"):
        report["first_light"] = first_light(args)
    if args.mode in ("numerics", "all"):
        report["numerics"] = numerics(args)
    if args.mode in ("latency", "all"):
        report["latency"] = latency(args, args.repeats)
    if args.mode in ("stream-order", "all"):
        report["stream_order"] = stream_order(args)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()