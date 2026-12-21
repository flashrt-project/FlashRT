"""The batched FP8 Pi0.5 pass (``flash_rt.hosts.lerobot._pi05_batch``) and the frontend's entry to it.

What this file protects:

  * the refusals: a frontend whose single pass the batch does not compute
    (another pipeline class, BF16 or NVFP4, INT8, the stochastic sampler,
    the denoise trace, prefix features, pooled vision, guidance) is refused
    by name, and a build without the batch's entry points says which;
  * a row is independent of the other rows: the same observation gives the
    same bits whatever shares the pass with it (at the same count and
    prefix rows), and two copies of one observation in a pass give the same
    bits;
  * one observation computed over every text slot is the single pass's
    fixed-shape pipeline bit for bit (the same shapes, so the same GEMM
    algorithms from the shared runner and the same attention splits): the
    layout, the rotary rows, the slabs, the styles, the scales and the
    prompt's rows are the single pass's;
  * a row computes what the single pass computes: per row, the batched
    result is far closer to the single pass's result for that row than to
    the single pass's result for another row (at a batch's own shapes the
    GEMM algorithms and the attention split are the batch's, not the same
    bits);
  * the calibration is the frontend's: a new calibration reaches the batch,
    and the previous one brings the previous bits back;
  * more rows than a pass takes run in several passes;
  * a weight reload reaches the batch: what it derives from the weights
    (the position embedding over its views, the decoder styles) is taken
    again, so it computes what a batch built after the reload computes, and
    the single pass's own copy of the position embedding is taken again too
    (one observation over every text slot is still its bits).

The GPU tests need CUDA, a build with FLASHRT_ENABLE_PERIODIC_STYLE_NORMS
and FLASHRT_ENABLE_PI05_FUSED_BF16, and the pi05_libero PyTorch checkpoint
(``PI05_LIBERO_PYTORCH_CHECKPOINT``).

Run::

    python -m pytest tests/test_pi05_fp8_batch.py -v
"""

from __future__ import annotations

import gc
import os
import types

import numpy as np
import pytest
import torch

from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline
from flash_rt.hosts.lerobot._pi05_batch import check_frontend, missing_entries

CKPT_PI05 = os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT", "<ckpts>/pi05_libero_pytorch")


def _has_batch_build():
    try:
        from flash_rt import flash_rt_fa2, flash_rt_kernels
    except ImportError:
        return False
    return not missing_entries(flash_rt_kernels, flash_rt_fa2)


requires_gpu_ckpt = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.path.isdir(CKPT_PI05) and _has_batch_build()),
    reason=f"needs CUDA, the batch's kernels in the build and the pi05 ckpt at {CKPT_PI05}")

FP8 = {"fp8": True, "int8": False, "prefix": "fp8", "decoder": "fp8", "decoder_kernel": "cublaslt"}


# ── refusals (host) ───────────────────────────────────────────────────

def _frontend(**overrides):
    precision = dict(FP8, **overrides.pop("precision", {}))
    base = dict(_pipeline_cls=Pi05Pipeline, effective_precision=lambda: precision, _vision_pool_factor=1)
    base.update(overrides)
    return types.SimpleNamespace(**base)


def test_an_fp8_frontend_on_the_single_pass_is_taken():
    check_frontend(_frontend())
    check_frontend(_frontend(precision={"decoder_kernel": "skinny"}))   # the batch runs the library GEMMs


@pytest.mark.parametrize("overrides, words", [
    ({"_pipeline_cls": object}, "Pi05Pipeline"),
    ({"precision": {"fp8": False, "prefix": "bf16", "decoder": "bf16"}}, "FP8 prefix and decoder"),
    ({"precision": {"prefix": "nvfp4"}}, "FP8 prefix and decoder"),
    ({"precision": {"decoder": "nvfp4"}}, "FP8 prefix and decoder"),
    ({"precision": {"int8": True}}, "FP8 prefix and decoder"),
    ({"_sde": True}, "stochastic sampler"),
    ({"_denoise_trace": True}, "denoise trace"),
    ({"_prefix_features": True}, "prefix features"),
    ({"_isomorphic": True}, "train_isomorphic"),
    ({"_vision_pool_factor": 2}, "vision_pool_factor"),
    ({"_rl_config": {"cfg_beta": 1.5}}, "guidance"),
    ({"attn_backend": types.SimpleNamespace(_fa2_sites={"siglip": True, "encoder": False, "decoder": True})},
     "FlashAttention-2"),
])
def test_what_the_batch_does_not_compute_is_refused(overrides, words):
    with pytest.raises(ValueError, match=words):
        check_frontend(_frontend(**overrides))


def test_without_a_calibration_the_frontend_says_so():
    from flash_rt.hosts.lerobot._pi05_frontend import HostPi05Mixin
    assert "no calibration" in HostPi05Mixin.batch_refusal(_frontend(holds_calibration=False))


def test_a_build_without_the_entry_points_names_them():
    missing = missing_entries(types.SimpleNamespace(pi05_iso_qkv_split_rope_slab=1), None)
    assert "ada_rms_norm_style_fp8_periodic" in missing and "flash_rt_fa2.fwd_bf16_seqused" in missing
    assert "pi05_iso_qkv_split_rope_slab" not in missing


def test_ids_outside_the_embedding_table_are_refused_before_the_batch_is_staged(monkeypatch):
    from flash_rt.hosts.lerobot._pi05_batch import Pi05Fp8Batch

    class Staging(Exception):
        pass

    def staged():
        raise Staging

    monkeypatch.setattr(torch.cuda, "current_stream", staged)            # the first thing the staging does
    batch = types.SimpleNamespace(B=4, V=2, H=50, U=512, T=48, P=560,
                                  fe=types.SimpleNamespace(embedding_weight=torch.zeros(10, 4)))
    images, noise = torch.zeros(2, 2, 224, 224, 3), torch.zeros(2, 50, 32)
    with pytest.raises(Staging):                                         # the bounds themselves go through
        Pi05Fp8Batch.run(batch, images, [[0, 9], [9]], noise)
    for prompts in ([[2, 3], [-1]], [[2, 10], [3]]):
        with pytest.raises(ValueError, match="embedding table"):
            Pi05Fp8Batch.run(batch, images, prompts, noise)


# ── the pass (GPU, checkpoint) ────────────────────────────────────────

def _views(seed):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.uniform(-1.0, 1.0, (2, 224, 224, 3)).astype(np.float32)).cuda()


def _ids(seed, length):
    rng = np.random.default_rng(seed)
    return [2] + rng.integers(100, 200_000, length - 1).tolist()


def _noise(n, seed):
    return torch.randn((n, 50, 32), generator=torch.Generator().manual_seed(seed)).cuda()


def _cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(a @ b / (a.norm() * b.norm()))


@pytest.fixture(scope="module")
def frontend():
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx as _Native
    from flash_rt.hosts.lerobot._pi05_frontend import host_frontend_class
    Pi05TorchFrontendRtx = host_frontend_class(_Native)   # the frontend as a host drives it
    gc.collect()
    torch.cuda.empty_cache()
    fe = Pi05TorchFrontendRtx(CKPT_PI05, num_views=2, chunk_size=50, use_fp8=True, state_prompt_mode="fixed",
                              prefix_precision="fp8", decoder_precision="fp8", decoder_kernel="cublaslt")
    fe.calibrate_samples([{"prompt_tokens": _ids(100 + i, 40 + i), "image_tensors": _views(100 + i)}
                          for i in range(3)])
    yield fe
    batch = getattr(fe, "_fp8_batch", None)
    if batch is not None:
        batch.release()
    del fe
    gc.collect()
    torch.cuda.empty_cache()


def _pass(fe, rows, noise):
    views = torch.stack([_views(s) for s, _ in rows])
    return fe.infer_normalized_batch(views, [_ids(s, n) for s, n in rows], noise=noise)


@requires_gpu_ckpt
def test_one_observation_over_every_text_slot_is_the_single_pass_bit_for_bit(frontend):
    from flash_rt.core.utils.pi05_prompt import PI05_STATE_PROMPT_MAX_LEN
    from flash_rt.hosts.lerobot._pi05_batch import Pi05Fp8Batch
    fe = frontend
    batch = Pi05Fp8Batch(fe, 1, PI05_STATE_PROMPT_MAX_LEN)
    try:
        for seed, length in ((41, 37), (42, 55), (43, 61)):
            noise = _noise(1, seed)
            fe.set_prompt_tokens(_ids(seed, length))
            single = fe.infer_normalized({"image_tensors": _views(seed)}, noise=noise[0])
            batched = batch.run(_views(seed)[None], [_ids(seed, length)], noise, prefix_rows=batch.P)
            torch.cuda.synchronize()
            assert torch.equal(single.view(torch.int16), batched[0].view(torch.int16)), (seed, length)
    finally:
        batch.release()


@requires_gpu_ckpt
def test_a_row_does_not_depend_on_the_rows_beside_it(frontend):
    fe = frontend
    noise = _noise(3, 1)
    a = _pass(fe, [(1, 44), (2, 47), (3, 41)], noise)
    b = _pass(fe, [(1, 44), (7, 47), (8, 45)], torch.cat([noise[:1], _noise(2, 9)]))   # same count, same longest prompt
    torch.cuda.synchronize()
    assert torch.equal(a[0], b[0])
    assert not torch.equal(a[1], b[1])                       # the comparison sees a change
    twice = _pass(fe, [(4, 43), (4, 43)], torch.cat([noise[:1], noise[:1]]))
    assert torch.equal(twice[0], twice[1])
    again = _pass(fe, [(1, 44), (2, 47), (3, 41)], noise)
    assert torch.equal(a, again)


@requires_gpu_ckpt
def test_a_batched_row_computes_what_the_single_pass_computes(frontend):
    fe = frontend
    rows = [(11, 38), (12, 46), (13, 52), (14, 41)]
    noise = _noise(4, 3)
    batched = _pass(fe, rows, noise).float()
    single = []
    for j, (s, n) in enumerate(rows):
        fe.set_prompt_tokens(_ids(s, n))
        single.append(fe.infer_normalized({"image_tensors": _views(s)}, noise=noise[j]).float())
    for j in range(4):
        matched = _cos(batched[j], single[j])
        other = max(_cos(batched[j], single[k]) for k in range(4) if k != j)
        assert matched > 0.999, (j, matched)
        assert 1.0 - other > 20 * (1.0 - matched), (j, matched, other)


@requires_gpu_ckpt
def test_a_new_calibration_reaches_the_batch_and_the_old_one_comes_back(frontend):
    fe = frontend
    rows, noise = [(21, 40), (22, 44)], _noise(2, 5)
    before = _pass(fe, rows, noise)
    state = fe.calibration_state()
    wider = dict(state, scales={k: v * 1.25 for k, v in state["scales"].items()})
    fe.load_calibration_state(wider)
    changed = _pass(fe, rows, noise)
    fe.load_calibration_state(state)
    back = _pass(fe, rows, noise)
    torch.cuda.synchronize()
    assert not torch.equal(before, changed)
    assert torch.equal(before, back)


@requires_gpu_ckpt
def test_more_rows_than_a_pass_takes_run_in_several_passes(frontend, monkeypatch):
    fe = frontend
    rows, noise = [(31, 40), (32, 44), (33, 42)], _noise(3, 7)
    whole = _pass(fe, rows, noise)
    monkeypatch.setattr(fe, "BATCH_ROWS_MAX", 2)
    fe._fp8_batch.release()
    fe._fp8_batch = None
    split = _pass(fe, rows, noise)
    first = _pass(fe, rows[:2], noise[:2])
    last = _pass(fe, rows[2:], noise[2:])
    torch.cuda.synchronize()
    assert split.shape == whole.shape
    assert torch.equal(split, torch.cat([first, last]))
    fe._fp8_batch.release()
    fe._fp8_batch = None


# One tensor of each family the batch reads from the weights: the vision position embedding (its own copy), the time MLP
# (the decoder styles), an FP8 SigLIP and an FP8 action-expert projection, a BF16 action projection's bias.
RELOADED = [
    "paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.position_embedding.weight",
    "time_mlp_out.weight",
    "paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.3.mlp.fc1.weight",
    "paligemma_with_expert.gemma_expert.model.layers.9.mlp.down_proj.weight",
    "action_in_proj.bias",
]


@requires_gpu_ckpt
def test_a_weight_reload_reaches_the_batch(frontend):
    from safetensors.torch import load_file
    from flash_rt.core.utils.pi05_prompt import PI05_STATE_PROMPT_MAX_LEN
    from flash_rt.hosts.lerobot._pi05_batch import Pi05Fp8Batch
    from flash_rt.executors.torch_weights import _autodetect_strip_prefix
    fe = frontend
    rows, noise = [(51, 40), (52, 45)], _noise(2, 13)
    before = _pass(fe, rows, noise)
    state = load_file(os.path.join(CKPT_PI05, "model.safetensors"))
    prefix = _autodetect_strip_prefix(set(state))
    g = torch.Generator().manual_seed(0)
    for name in RELOADED:
        w = state[prefix + name].float()
        state[prefix + name] = (w * 1.1 + 0.05 * w.std() * torch.randn(w.shape, generator=g)).to(state[prefix + name].dtype)
    try:
        fe.reload_weights(state)
        after = _pass(fe, rows, noise)                  # the batch built before the reload
        fe._fp8_batch.release()
        fe._fp8_batch = None
        fresh = _pass(fe, rows, noise)                  # a batch built after it
        torch.cuda.synchronize()
        assert not torch.equal(before, after)
        assert torch.equal(after, fresh)
        one = Pi05Fp8Batch(fe, 1, PI05_STATE_PROMPT_MAX_LEN)
        try:
            ids = _ids(53, 44)
            fe.set_prompt_tokens(ids)
            single = fe.infer_normalized({"image_tensors": _views(53)}, noise=noise[0])
            batched = one.run(_views(53)[None], [ids], noise[:1], prefix_rows=one.P)
            torch.cuda.synchronize()
            assert torch.equal(single.view(torch.int16), batched[0].view(torch.int16))
        finally:
            one.release()
    finally:
        del state
        fe.reload_weights(CKPT_PI05)
    assert torch.equal(_pass(fe, rows, noise), before)
