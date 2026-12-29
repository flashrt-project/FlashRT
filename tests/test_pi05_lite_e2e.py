"""Real Pi0.5 Lite graph and switch checks on RTX 5090.

Set PI05_LIBERO_PYTORCH_CHECKPOINT and PI05_LITE_DIR. Fixed graphs are
internal references for checking the device-selected continuations.
"""

from __future__ import annotations

import ctypes as ct
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from flash_rt.core.utils.actions import unnormalize_actions
from flash_rt.models.pi05 import adaptive
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05 import pipeline_rtx_fused_lite as A
from flash_rt.runtime.kernel_graph import StreamLaunches
from flash_rt.runtime.kernel_launch import check, driver

torch = pytest.importorskip("torch")
from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as W

CHECKPOINT = os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT")
LITE = os.environ.get("PI05_LITE_DIR")
STORE = Path(LITE) / "lite.pt" if LITE else None
HEADS = Path(LITE) / "heads" if LITE else None
STAGE = "a"
OBS = os.environ.get("OBS", Path(__file__).resolve().parents[1] / "examples/thor/assets/pi05_libero.npz")
PROMPT = "pick up the black bowl and place it on the plate"
# Both sides of every tile transition in the two short-prompt and state-prompt regimes.
LENGTHS = sorted({1, 13, 149, 157, 200, *range(16, 200, 16), *range(17, 200, 16)})
pytestmark = pytest.mark.skipif(
    not CHECKPOINT or not STORE or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="set PI05_LIBERO_PYTORCH_CHECKPOINT and PI05_LITE_DIR on SM120",
)


@pytest.fixture(scope="module")
def frames():
    with np.load(OBS, allow_pickle=False) as data:
        return [({"image": data[f"img_{i}"], "wrist_image": data[f"wrist_{i}"]}, data[f"state_{i}"])
                for i in range(int(data["n"]))]


def _make(frames, **options):
    from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import (
        _FusedFrontend,
    )
    fe = _FusedFrontend(CHECKPOINT, lite_store=STORE, **options)
    # Keep 256-byte alignment. Catch writes into even a few bytes of the front or back padding.
    guards = []
    for key, x in fe._buffers.items():
        raw = torch.full((x.numel() + 512,), 0xa5, dtype=torch.uint8, device=fe.device)
        fe._buffers[key] = raw[256:-256].zero_()
        guards.extend([raw[:256], raw[-256:]])
    fe.set_prompt(PROMPT)
    fe.calibrate(frames[0][0])
    return fe, guards


@pytest.fixture(scope="module")
def fixed(frames):
    return _make(frames)


def _tables(fe):
    graph = fe._graph(fe.current_prompt_len)
    return next(t for g, t in fe._prompt_pipeline_cache.values() if g is graph)


def _serial(fe, code, *, buffers=None, tables=None, arguments=None):
    """Reuse the last host inputs. No PDL, switch, or intermediate host copies."""
    args = fe._arguments if arguments is None else arguments
    args = dict(args, expert=adaptive._steps(args["expert"], code))
    layout = A.Layout(fe.current_prompt_len, STAGE)
    if tables is None:
        tables = {k: v.data_ptr() for k, v in _tables(fe).items()}
    if buffers is None:
        buffers = {k: v.data_ptr() for k, v in fe._buffers.items()}
    host = fe._host
    torch.cuda.synchronize()
    A.policy(StreamLaunches(fe._stream.cuda_stream), fe._kernels, buffers, args, tables, layout,
             host={"inputs": host.input_address(0), "actions": host.output_address, "done": host.done_address})
    fe._stream.synchronize()


def _raw(fe):
    fe._stream.synchronize()
    return fe._buffers["a_x"].view(torch.float32)[:320].reshape(10, 32).cpu().numpy().copy()


def _cache(fe, tokens):
    """Compare every live key, value and scale in logical order. Masked lanes are unspecified."""
    rows = 256 + tokens
    units = (rows + 31) // 32
    size = 18 * units * 32
    b = fe._buffers
    keys = b["a_keys"][:size * 256].view(18, units * 4, 8, 8, 4, 2, 4).permute(0, 1, 3, 2, 5, 4, 6)
    values = b["a_values"][:size * 256].view(18, 32, units, 8, 4, 2, 4).permute(0, 2, 5, 4, 6, 1, 3)
    scales = [b[name][:size * 4] for name in ("a_key_scale", "a_value_scale")]
    return [x.reshape(18, units * 32, -1)[:, :rows].clone() for x in (keys, values, *scales)]


def _check_rows(fe):
    layout = A.Layout(fe.current_prompt_len, STAGE)
    b = fe._buffers
    scores = b["v_scores"].view(torch.float32).cpu().numpy()
    assert np.isfinite(scores).all()
    rows = np.concatenate([np.argsort(-s, kind="stable")[:keep] + i * 256
                           for i, (s, keep) in enumerate(zip(scores.reshape(2, 256), (96, 160)))])
    scores[256:] += fe._arguments["rows"]["bias"]
    rows = rows[np.lexsort((rows, scores[rows]))]
    indices = np.concatenate([rows, np.arange(512, layout.full_rows)])
    kept = b["v_kept"].view(torch.int32)[:layout.tiles * 16].cpu().numpy()
    np.testing.assert_array_equal(kept[:layout.rows], indices)
    assert (kept[layout.rows:] == -1).all()
    # Check the graph's actual compact rotary map, including both cameras and the text.
    angles = torch.stack(W.rope(layout.full_rows, 0, fe.device), -1).flatten(-2)
    turns = W._by_rows(angles[torch.as_tensor(indices, device=fe.device)]).half().contiguous().view(torch.uint8).flatten()
    assert torch.equal(b["l_turns"][:turns.numel()], turns)
    expected = torch.stack(W.rope(10, layout.full_rows, fe.device), -1)
    assert torch.equal(_tables(fe)["rope"][:10], expected)
    # Match the packed rows and their sums to the tower's output, without floating-point reconstruction.
    index = torch.as_tensor(rows, device=fe.device)
    sums = b["v_attention_squares"].view(torch.int64)
    assert torch.equal(b["v_moved_squares"].view(torch.int64), sums[index])
    full = b["v_operand"].view(9, 32, 2, 576).transpose(1, 2)
    moved = b["v_moved_operand"].view(9, 16, 2, 576).transpose(1, 2)
    for start, end, groups, size in ((0, 512, 2, 16), (512, 576, 1, 4)):
        def dense(t, start=start, end=end, groups=groups, size=size):
            return t[..., start:end].reshape(9, 2, -1, groups, 16, size).transpose(2, 3).flatten(3, 4)
        assert torch.equal(dense(full)[:, :, :, index], dense(moved))


def _request(fe, tokens, obs):
    ids = np.resize(fe._test_prompt, tokens)
    fe._set_tokens(ids, state=tokens > 100)
    noise = np.random.default_rng(tokens).standard_normal((10, 32), dtype=np.float32)
    output = fe.infer(obs, noise=noise, return_noise=True)
    np.testing.assert_array_equal(noise, output["noise"])
    raw = _raw(fe)
    assert np.isfinite(raw).all() and output["actions"].shape == (10, 7)
    np.testing.assert_array_equal(output["actions"], unnormalize_actions(raw, fe.norm_stats)[:, :7])
    return raw


@torch.no_grad()
def test_every_tile_boundary_replay_and_serial(fixed, frames):
    fe, guards = fixed
    fe.set_prompt(PROMPT)
    fe._test_prompt = fe._tokens[:fe.current_prompt_len].copy()
    expected = {}
    for n in LENGTHS:
        expected[n] = _request(fe, n, frames[n % len(frames)][0])
        _check_rows(fe)
        assert _tables(fe)["turns"].numel() == ((512 + n + 15) // 16) * 16 * 256
        cache = _cache(fe, n)
        _serial(fe, "0123456789")
        np.testing.assert_array_equal(_raw(fe), expected[n])
        for k, (got, want) in enumerate(zip(_cache(fe, n), cache)):
            assert torch.equal(got, want), (n, k)
    assert (torch.cat(guards) == 0xa5).all()
    # Reuse the same workspaces across arbitrary length changes. Change the
    # canaries to catch reads that would affect a live value.
    for guard in guards:
        guard.fill_(0x5a)
    torch.cuda.synchronize()
    for n in np.random.default_rng(120).permutation(LENGTHS * 3):
        np.testing.assert_array_equal(_request(fe, int(n), frames[int(n) % len(frames)][0]), expected[n])
    assert (torch.cat(guards) == 0x5a).all()


def _check_branch(fe, obs, noise, state, window):
    result = fe.infer(obs, noise=noise)
    actual = _raw(fe)
    saved = fe._buffers["a_x"].view(torch.float32)[324:].reshape(10, 7).cpu().numpy().copy()
    _serial(fe, "0")
    first = _raw(fe)[:, :7]
    np.testing.assert_array_equal(saved, first)
    lo, hi = np.float32(fe._adaptive.lo), np.float32(fe._adaptive.hi)
    gripper = (first[:, 6] + np.float32(1)) * np.float32(0.5) * (hi - lo + np.float32(1e-6)) + lo

    def risk(x):
        return int(not np.isfinite(x).all() or (np.abs(x) < 0.8).any() or x.min() < 0 < x.max())

    index = risk(gripper) + (risk(gripper[:5]) if window == 5 else 0)
    code = adaptive.schedules(state, window)[index]
    assert result["path"] == code and result["steps"] == len(code)
    _serial(fe, code)
    expected = _raw(fe)
    if index == 0:
        heads = fe._adaptive.heads
        if heads is None:
            expected[:, :6] += (0.15 if state else 0.1) * (expected[:, :6] - first[:, :6])
        else:
            h = fe._buffers["a_residual"].view(torch.float32).view(-1, 1024)[:10]
            squares = fe._buffers["a_end_stats"].view(torch.int64).view(-1, 16)[:10, 1:2]
            norm = (h * torch.rsqrt(squares.float() / (1024 * 1048576) + 1e-6)).cpu().numpy()
            features = np.concatenate([first, expected[:, :7] - first, noise, norm], axis=1)
            w = heads[code].cpu().numpy()
            expected[:, :6] += features.astype("d") @ w[:, :1070].T + w[:, 1070]
        np.testing.assert_array_equal(actual[:, 6:], expected[:, 6:])
        np.testing.assert_allclose(actual[:, :6], expected[:, :6], atol=2e-6, rtol=2e-6)
    else:
        np.testing.assert_array_equal(actual, expected)
    return code, first[:, 6]


@pytest.mark.skipif(not adaptive._LIBRARY.is_file(), reason="requires flash_rt_pi05_adaptive")
@torch.no_grad()
def test_device_switch_against_fixed_paths(frames):
    fe, guards = _make(frames, denoise_schedule="adaptive", adaptive_window=5, adaptive_readout=HEADS)
    router = fe._adaptive
    low, high = (np.asarray(fe.norm_stats["state"][k], np.float32)[:8] for k in ("q01", "q99"))
    for state in (False, True):
        candidate = None
        for i, (obs, raw) in enumerate(frames):
            fe.set_prompt(PROMPT, state=(raw - low) / (high - low + 1e-6) * 2 - 1 if state else None)
            noise = np.random.default_rng(i).standard_normal((10, 32), dtype=np.float32)
            _, g = _check_branch(fe, obs, noise, state, 5)
            # To force six steps, zero a later value outside the entire early
            # range. An interior value can make the first five change sign.
            gap = np.maximum(g[:5].min() - g[5:], g[5:] - g[:5].max())
            j = gap.argmax()
            if candidate is None or gap[j] > candidate[0]:
                ids = fe._tokens[:fe.current_prompt_len].copy()
                candidate = (float(gap[j]), float(g[5 + j]), obs, noise, ids)
        assert candidate is not None and candidate[0] > 1e-5, "need a distinct late gripper excursion"
        distance, pivot, obs, noise, ids = candidate
        fe._set_tokens(ids, state=state)
        # Same IDs, same length, both prompt modes must get distinct graphs.
        live = fe._graph(len(ids))
        fe._set_tokens(ids, state=not state)
        assert live is not fe._graph(len(ids))
        fe._set_tokens(ids, state=state)
        assert live is fe._graph(len(ids))
        # A test-only change to the predicate's affine transform forces every
        # continuation, without changing the model or the actual output scale.
        choices = [(1., 1.001, "069" if state else "0479"), (-0.001, 0.001, "0123456789")]
        slope = 2 / distance
        lo = -(pivot + 1) * slope
        choices.append((lo, lo + 2 * slope - 1e-6, "035789"))
        for window in (5, 10):
            paths = {s: adaptive.schedules(s, window) for s in (False, True)}
            for lo, hi, code in choices:
                with patch.object(router, "lo", lo), patch.object(router, "hi", hi), patch.object(router, "paths", paths), \
                        patch.object(fe, "_prompt_pipeline_cache", {}):
                    got, _ = _check_branch(fe, obs, noise, state, window)
                    assert got == ("0123456789" if code == "035789" and window == 10 else code)
    assert (torch.cat(guards) == 0xa5).all()


def _at_end(tensor, cleanup):
    """Make a device copy between unmapped pages, with at most 255 bytes of trailing slack."""
    lib, u64, nbytes = driver(), ct.c_uint64, ct.c_size_t
    dev = tensor.device.index
    prop = (ct.c_int * 8)(1, 0, 1, dev)
    access = (ct.c_int * 3)(1, dev, 3)
    granularity = nbytes()
    check(lib.cuMemGetAllocationGranularity(ct.byref(granularity), prop, 0), "device page size")
    page, used = granularity.value, tensor.numel() * tensor.element_size()
    mapped = ((used + page - 1) // page) * page
    size, room, handle = nbytes(mapped + 2 * page), u64(), u64()
    check(lib.cuMemAddressReserve(ct.byref(room), size, nbytes(0), u64(0), u64(0)), "reserve guard pages")
    cleanup.callback(lib.cuMemAddressFree, room, size)
    address = u64(room.value + page)
    check(lib.cuMemCreate(ct.byref(handle), nbytes(mapped), prop, u64(0)), "backing memory")
    cleanup.callback(lib.cuMemRelease, handle)
    check(lib.cuMemMap(address, nbytes(mapped), nbytes(0), handle, u64(0)), "map backing memory")
    cleanup.callback(lib.cuMemUnmap, address, nbytes(mapped))
    check(lib.cuMemSetAccess(address, nbytes(mapped), access, nbytes(1)), "allow GPU access")
    start = address.value + ((mapped - used) // 256) * 256
    assert tensor.is_contiguous()
    check(lib.cuMemcpyDtoD_v2(u64(start), u64(tensor.data_ptr()), nbytes(used)), "copy into guarded memory")
    return start


@torch.no_grad()
def test_compact_storage_against_guard_pages(fixed, frames):
    """Check all changed workspaces and both narrow product sizes at the ends of mappings."""
    fe, _ = fixed
    fe.set_prompt(PROMPT)
    ids = fe._tokens[:fe.current_prompt_len].copy()
    with ExitStack() as cleanup:
        torch.cuda.synchronize()
        buffers = {k: _at_end(torch.zeros_like(x), cleanup) for k, x in fe._buffers.items()}
        weights = {x.data_ptr(): x for x in fe._weights._kept}
        layers = list(fe._arguments["language"])
        for i in (0, 16):
            layer = layers[i] = dict(layers[i])
            for key in ("up", "down"):
                ptr = layer[key]["weight"]
                layer[key] = dict(layer[key], weight=_at_end(weights[ptr], cleanup))
        args = dict(fe._arguments, language=layers)
        for n in (200, 1, 17, 149, 193, 16, 32, 65, 129, 157):
            fe._set_tokens(np.resize(ids, n))
            fe.infer(frames[n % len(frames)][0], noise=np.random.default_rng(n).standard_normal((10, 32), dtype=np.float32))
            expected = _raw(fe)
            with ExitStack() as temp:
                tables = {k: _at_end(t, temp) for k, t in _tables(fe).items()}
                _serial(fe, "0123456789", buffers=buffers, tables=tables, arguments=args)
            actual = torch.empty((10, 32), dtype=torch.float32, device=fe.device)
            check(driver().cuMemcpyDtoD_v2(ct.c_uint64(actual.data_ptr()), ct.c_uint64(buffers["a_x"]),
                                          ct.c_size_t(P.NOISE_BYTES)), "read guarded actions")
            torch.cuda.synchronize()
            np.testing.assert_array_equal(actual.cpu().numpy(), expected)


@pytest.mark.skipif(not adaptive._LIBRARY.is_file(), reason="requires flash_rt_pi05_adaptive")
def test_lite_public_entry_point(frames):
    """Route through load_model without a process-wide kernel-mode change."""
    import flash_rt
    model = flash_rt.load_model(CHECKPOINT, config="pi05", hardware="rtx_sm120", pi05_lite=LITE)
    assert model.pipeline._pipeline is A
    assert model.pipeline._adaptive.heads.keys() == {"0479", "069"}
    model.set_prompt(PROMPT)
    model.calibrate([pair for pair, _ in frames])
    lo, hi = [np.array(model.pipeline.norm_stats["state"][k][:8], np.float32) for k in ("q01", "q99")]
    for i, use_state in enumerate([False, True, False]):
        obs, state = frames[i % len(frames)]
        norm = (state - lo) / (hi - lo + 1.e-6) * 2 - 1 if use_state else None
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1158 + i)
            y = model.predict(obs, prompt=PROMPT, state=norm)
            torch.random.default_generator.manual_seed(1158 + i)
            ref = model.pipeline.infer(obs)
        assert model.pipeline._state_prompt is use_state
        assert ref["path"] in adaptive.schedules(use_state, 5) and ref["steps"] == len(ref["path"])
        assert y.shape == (10, 7) and y.dtype == np.float32 and np.isfinite(y).all()
        np.testing.assert_array_equal(y, ref["actions"])
