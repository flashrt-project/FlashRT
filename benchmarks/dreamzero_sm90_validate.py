"""Reproduce the DreamZero-AgiBot SM90 (H100) BF16 readings: first light,
numerical parity against the upstream DreamZero deploy policy, and
graph-vs-eager latency.

One process per mode:

  first-light  the weight spec against the real checkpoint index, the
               routing table entry, a full frontend construction and one
               warm-up infer (graph capture included);
  numerics     the upstream ``GrootSimPolicy.lazy_joint_forward_causal``
               and the FlashRT frontend on the same seeded synthetic
               observation and seed 1140: per-DiT-step video and action
               velocities (cond + uncond), per-step input latents, final
               normalized actions, and CUDA-graph vs eager replay;
  latency      20 timed ``infer`` calls per mode (graph replay, then the
               identical pointer pipeline eagerly), batch 1, AgiBot
               3-camera 640x480 -> 352x640 grid, 8-frame window -> 48-action
               horizon, 16 UniPC steps (8 DiT forwards), CFG 5.0.

    FLASH_RT_DREAMZERO_ROOT=<dreamzero checkout> \
        python benchmarks/dreamzero_sm90_validate.py \
        --checkpoint <DreamZero-AgiBot dir> \
        --tokenizer <local google/umt5-xxl dir> --mode all

The upstream reference needs the Wan component .pth files only as
structural init (the checkpoint state dict overwrites them); this script
materializes them from the SAME Apache-2.0 AgiBot shards so no Wan-AI
download happens. The DROID checkpoint (CC-BY-NC-4.0) is refused by the
frontend gate and must not be passed here.

Without real AgiBot frames the observation is seeded random camera
pixels plus seeded raw joint state: enough for numerical parity (both
engines consume the identical tensors) and latency, not a benchmark of
task success. This generates offline actions only and never drives a
robot.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np
import torch

LANGUAGE = "pick up the object from the table and place it in the basket"
_STATE_DIMS = {
    "left_arm_joint_position": 7, "right_arm_joint_position": 7,
    "left_effector_position": 1, "right_effector_position": 1,
    "head_position": 2, "waist_pitch": 1, "waist_lift": 1,
}


def make_obs(seed: int = 1234, t: int = 8) -> dict:
    rng = np.random.default_rng(seed)
    obs = {f"video.{cam}": rng.integers(0, 256, (t, 480, 640, 3),
                                        dtype=np.uint8)
           for cam in ("top_head", "hand_left", "hand_right")}
    for key, dim in _STATE_DIMS.items():
        obs[f"state.{key}"] = rng.uniform(-1.0, 1.0, (1, dim)).astype(np.float32)
    obs["language"] = LANGUAGE
    return obs


def stats(a, b) -> dict:
    a = a.detach().float().flatten()
    b = b.detach().float().flatten()
    d = (a - b).abs()
    return {"max_abs": d.max().item(), "mean_abs": d.mean().item(),
            "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).item()}


def env_report() -> dict:
    return {"device": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "cuda": torch.version.cuda}


def materialize_components(ckpt: str, out_dir: str) -> list[str]:
    """Write the 3 Wan component .pth files from the AgiBot shards.

    Upstream ``WANPolicyHead.__init__`` unconditionally loads these via
    ``ensure_file``; the full checkpoint state dict then overwrites every
    value, so the files only need the right keys/shapes. Sourcing them
    from the AgiBot shards keeps the whole path Apache-2.0 and offline.
    """
    from safetensors import safe_open

    os.makedirs(out_dir, exist_ok=True)
    fnames = {"text": "models_t5_umt5-xxl-enc-bf16.pth",
              "img": "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
              "vae": "Wan2.1_VAE.pth"}
    paths = {name: os.path.join(out_dir, fn) for name, fn in fnames.items()}
    if not all(os.path.exists(p) for p in paths.values()):
        index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))
        shards = sorted({os.path.join(ckpt, f) for f in index["weight_map"].values()})
        prefixes = {"action_head.text_encoder.": "text",
                    "action_head.image_encoder.model.": "img",
                    "action_head.vae.model.": "vae"}
        dicts: dict[str, dict] = {"text": {}, "img": {}, "vae": {}}
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as h:
                for key in h.keys():
                    for pref, name in prefixes.items():
                        if key.startswith(pref):
                            dicts[name][key[len(pref):]] = h.get_tensor(key)
        for name, p in paths.items():
            torch.save(dicts[name], p)
    return [
        f"action_head_cfg.config.text_encoder_cfg.text_encoder_pretrained_path={paths['text']}",
        f"action_head_cfg.config.image_encoder_cfg.image_encoder_pretrained_path={paths['img']}",
        f"action_head_cfg.config.vae_cfg.vae_pretrained_path={paths['vae']}",
        # The DiT init weights come from the full AgiBot checkpoint state dict
        # (from_pretrained), so skip the Wan-AI DiT download entirely: keeps the
        # reference path Apache-2.0 and offline.
        "action_head_cfg.config.skip_component_loading=True",
    ]


def upstream_policy(ckpt: str, tokenizer: str, overrides: list[str]):
    import torch.distributed as dist

    from groot.vla.model.n1_5.sim_policy import GrootSimPolicy
    from groot.vla.data.schema import EmbodimentTag

    # The upstream UniPC step is @torch.compile'd with one_graph=True. The
    # simulator path does not run groot.experiment.base's cache-limit bump,
    # so torch 2.8's default recompile_limit=8 aborts the 16-step schedule
    # with FailOnRecompileLimitHit. The FlashRT frontend sets the same limit
    # in its constructor; set it before the reference is built as well.
    # (cache_size_limit and recompile_limit are aliases in torch >= 2.8.)
    torch._dynamo.config.cache_size_limit = 1000
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 1000

    if not dist.is_initialized():
        # The upstream policy needs an initialized process group; pick a free
        # port so concurrent/retried validation runs cannot collide.
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}",
                                rank=0, world_size=1)
    return GrootSimPolicy(
        embodiment_tag=EmbodimentTag("agibot"), model_path=ckpt,
        device="cuda", model_config_overrides=overrides,
        tokenizer_path_override=tokenizer)


def reset_ar(fe) -> None:
    fe.current_start_frame = 0
    fe._language = None
    fe._cache_rows = [0, 0]
    fe._clip_feas = None
    fe._ys = None
    fe._first_latent = None


def first_light(ckpt: str, tokenizer: str) -> dict:
    from flash_rt.frontends.torch._dreamzero_sm90_spec import build_spec
    from flash_rt.hardware import resolve_pipeline_class

    index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))
    header_keys = set(index["weight_map"].keys())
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

    cls = resolve_pipeline_class("dreamzero", "torch", "rtx_sm90")
    t0 = time.perf_counter()
    fe = cls(ckpt, tokenizer_dir=tokenizer)
    out0 = fe.infer(make_obs(), return_metadata=True)
    torch.cuda.synchronize()
    out = {"checkpoint": ckpt, "header_tensors": len(header_keys),
           "spec_keys": len(spec_keys), "missing_from_checkpoint": missing,
           "frontend": cls.__name__, "load_seconds": fe._load_seconds,
           "warmup_infer_ms": out0["_timing"]["total_ms"],
           "graphs_captured": len(fe._graphs),
           "actions_shape": list(out0["actions"].shape),
           "wall_seconds": time.perf_counter() - t0,
           "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30,
           **env_report()}
    print(json.dumps(out, indent=2))
    return out


def numerics(ckpt: str, tokenizer: str, work_dir: str) -> dict:
    import flash_rt.frontends.torch.dreamzero_sm90 as fm
    from tianshou.data import Batch

    # Upstream's experiment base raises the dynamo cache so the @torch.compile'd
    # UniPC update can specialize per timestep; GrootSimPolicy alone does not, so
    # set it here for the reference run too.
    torch._dynamo.config.cache_size_limit = 1000
    fm._ensure_dreamzero_importable()
    wan_pth = os.path.join(work_dir, "wan_pth")
    overrides = materialize_components(ckpt, wan_pth)
    obs = make_obs()

    # Resolve the Wan component init files from the materialized Apache shards
    # by name. The nested pretrained_path overrides are dropped by upstream's
    # config.from_dict, so patch ensure_file directly: this keeps the reference
    # offline (no Wan-AI download) without touching the shipped frontend.
    import groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf as wh
    _orig_ensure = wh.ensure_file

    def _local_ensure(path, hf_filename, repo_id=wh.WAN_HF_REPO_ID):
        local = os.path.join(wan_pth, hf_filename)
        if os.path.exists(local):
            return local
        return _orig_ensure(path, hf_filename, repo_id)

    wh.ensure_file = _local_ensure

    # ── upstream reference, per-DiT-call recorder ──
    policy = upstream_policy(ckpt, tokenizer, overrides)
    wh.ensure_file = _orig_ensure
    head = policy.trained_model.action_head
    rec = []
    # Upstream encodes the raw action into a 5120-wide register *inside*
    # _forward_blocks; capture it so the comparison is encoded-vs-encoded
    # (not raw 32-dim noise vs FlashRT's 5120-wide register row).
    enc_a, enc_s = [], []
    h_a = head.model.action_encoder.register_forward_hook(
        lambda m, i, o: enc_a.append(o.detach().clone()))
    h_s = head.model.state_encoder.register_forward_hook(
        lambda m, i, o: enc_s.append(o.detach().clone()))
    orig_fi = head.model._forward_inference

    def rec_fi(x, timestep, *args, **kwargs):
        v, a, caches = orig_fi(x, timestep, *args, **kwargs)
        rec.append({"x_in": x.clone(),
                    "a_in": kwargs["action"].clone()
                    if kwargs.get("action") is not None else None,
                    "v": v.clone(),
                    "a": a.clone() if a is not None and a.numel() > 1 else None})
        return v, a, caches

    head.model._forward_inference = rec_fi
    final_ref = {}
    orig_lazy = policy.trained_model.lazy_joint_video_action_causal

    def rec_lazy(*args, **kwargs):
        pred = orig_lazy(*args, **kwargs)
        final_ref["action_pred"] = pred["action_pred"].clone()
        return pred

    policy.trained_model.lazy_joint_video_action_causal = rec_lazy
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ref_batch, _ = policy.lazy_joint_forward_causal(Batch(obs=dict(obs)))
    torch.cuda.synchronize()
    ref_ms = (time.perf_counter() - t0) * 1e3
    head.model._forward_inference = orig_fi
    policy.trained_model.lazy_joint_video_action_causal = orig_lazy
    h_a.remove()
    h_s.remove()
    n_prefill = 2                       # start-0 prefill, cond + uncond
    assert len(rec) == n_prefill + 16, len(rec)
    assert len(enc_a) == len(enc_s) == 16, (len(enc_a), len(enc_s))

    # Free the upstream reference before loading the FlashRT frontend: both
    # resident would exceed 80 GiB. rec/final_ref are independent clones.
    del policy, head, ref_batch, orig_fi, orig_lazy, rec_fi, rec_lazy
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # ── FlashRT eager, per-forward recorder ──
    fe = fm.DreamzeroTorchFrontendRtxSm90(ckpt, tokenizer_dir=tokenizer,
                                         use_cuda_graph=False)
    snaps = []
    orig_step = fm.dreamzero_step_forward

    def rec_step(fvk, gemm, bufs, w, attn, **kw):
        b, vr = kw["branch"], kw["vid_rows"]
        # Capture the register rows BEFORE the forward: they hold the raw
        # action/state encoder output here (``_stage_register`` runs
        # eagerly just before ``_run_forward``). After the forward those
        # same rows are the *transformed* register, which is not what the
        # upstream encoder hooks (``enc_a``/``enc_s``) produce.
        a_in = (fe._x[vr:vr + kw["reg_rows"]].clone()
                if kw["reg_rows"] else None)
        orig_step(fvk, gemm, bufs, w, attn, **kw)
        snaps.append({"x_in": fe._x_tok[:vr].clone(),
                      "a_in": a_in,
                      "v": fe._vel_v[b].clone(),
                      "a": fe._vel_a[b].clone() if kw["reg_rows"] else None})

    fm.dreamzero_step_forward = rec_step
    rt = fe.infer(dict(obs), seed=1140)
    fm.dreamzero_step_forward = orig_step
    assert len(snaps) == n_prefill + 16, len(snaps)

    to_lat = fm._tokens_to_latent
    steps = []
    for k in range(8):
        rc, ru = rec[n_prefill + 2 * k], rec[n_prefill + 2 * k + 1]
        sc, su = snaps[n_prefill + 2 * k], snaps[n_prefill + 2 * k + 1]
        steps.append({
            "step": k,
            "vel_video_cond": stats(rc["v"], to_lat(sc["v"].unsqueeze(0), 2)),
            "vel_video_uncond": stats(ru["v"], to_lat(su["v"].unsqueeze(0), 2)),
            "vel_action_cond": stats(rc["a"], sc["a"].unsqueeze(0)),
            "in_video_latents": stats(rc["x_in"],
                                      to_lat(sc["x_in"].unsqueeze(0), 2)),
            "in_action_features": stats(enc_a[2 * k][0], sc["a_in"][:48]),
            "in_state_features": stats(enc_s[2 * k][0], sc["a_in"][48:49]),
        })
    final = stats(final_ref["action_pred"][0].cpu(), torch.from_numpy(rt["actions"]))

    # ── graph replay vs eager (same AR trajectory) ──
    reset_ar(fe)
    fe.use_cuda_graph = True
    fe._graphs = {}
    # The upstream reference ran a torch.compile(reduce-overhead) UniPC step
    # inside torch.inference_mode(); on torch 2.8 that poisons subsequent
    # torch.cuda.graph capture ("inplace update to inference tensor outside
    # InferenceMode"). Capturing under inference_mode is the documented
    # workaround and is numerically identical for this pure-inference path.
    with torch.inference_mode():
        rt_g = fe.infer(dict(obs), seed=1140)
    graph_vs_eager = stats(torch.from_numpy(rt["actions"]),
                           torch.from_numpy(rt_g["actions"]))
    out = {"checkpoint": ckpt, "seed": 1140, "dit_steps": 8,
           "reference_infer_ms": ref_ms,
           "per_step": steps, "final_normalized_actions": final,
           "graph_vs_eager_final_actions": graph_vs_eager,
           "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30,
           **env_report()}
    print(json.dumps(out, indent=2))
    return out


def latency(ckpt: str, tokenizer: str, n: int = 20) -> dict:
    from flash_rt.hardware import resolve_pipeline_class

    cls = resolve_pipeline_class("dreamzero", "torch", "rtx_sm90")
    fe = cls(ckpt, tokenizer_dir=tokenizer, use_cuda_graph=True)
    obs = make_obs()
    fe.calibrate(dict(obs))
    reset_ar(fe)
    fe.infer(dict(obs))

    def phase(label):
        reset_ar(fe)
        fe.infer(dict(obs))             # warm the AR position under test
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
                "prefill_ms_median": statistics.median(r["prefill_ms"] for r in rows),
                "prep_ms_median": statistics.median(r["prep_ms"] for r in rows),
                "total_ms_median": statistics.median(r["total_ms"] for r in rows),
                "total_ms_mean": statistics.mean(r["total_ms"] for r in rows),
                "wall_ms_per_call": wall,
                "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2**30}

    graph = phase("cuda_graph")
    fe.use_cuda_graph = False
    fe._graphs = {}
    eager = phase("eager")
    out = {"batch": 1, "horizon_actions": 48, "frames_window": 8,
           "resolution": "3x640x480 -> 352x640 grid", "cameras": 3,
           "unipc_steps": 16, "dit_steps": 8, "cfg_scale": 5.0, "seed": 1140,
           "graph": graph, "eager": eager,
           "speedup_denoise": eager["denoise_ms_median"] / graph["denoise_ms_median"],
           **env_report()}
    print(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True,
                    help="local google/umt5-xxl tokenizer directory")
    ap.add_argument("--work-dir", default="/tmp/dreamzero_validate")
    ap.add_argument("--mode", choices=("first-light", "numerics", "latency", "all"),
                    default="all")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default=None, help="write the JSON report here")
    args = ap.parse_args()

    report = {}
    if args.mode in ("first-light", "all"):
        report["first_light"] = first_light(args.checkpoint, args.tokenizer)
    if args.mode in ("numerics", "all"):
        report["numerics"] = numerics(args.checkpoint, args.tokenizer,
                                      args.work_dir)
    if args.mode in ("latency", "all"):
        report["latency"] = latency(args.checkpoint, args.tokenizer,
                                    args.repeats)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()