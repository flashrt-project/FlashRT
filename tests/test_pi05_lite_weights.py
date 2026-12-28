"""CPU tests for Lite selection, compact export, calibration and store validation."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as fused
from flash_rt.frontends.torch import _pi05_fused_lite_weights as weights
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05 import pipeline_rtx_fused_lite as A

# Some CUDA images also ship a site-package named tools.
_spec = importlib.util.spec_from_file_location(
    "fit_pi05_lite", Path(__file__).resolve().parents[1] / "tools/fit_pi05_lite.py",
)
fit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fit)


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _selector():
    return {"direction": torch.ones(P.V_WIDTH), "bias": 0.125}


def _data():
    return {"format": weights.FORMAT, "checkpoint": "0" * 64, "rows": _selector(), "scored_in": 24,
            "quotas": (96, 160), "ffn": {i: {"kept": torch.arange(width).int().flip(0)}
                                         for i, width in enumerate(A.STAGES["a"])}}


def _store(tmp_path, raw, stage="a"):
    path = tmp_path / "test.pt"
    torch.save(raw, path)
    return weights.Store(path, "cpu", stage)


@pytest.mark.parametrize("bias", (0.0, 0.5, -6.5, 3.4e38))
def test_selector_breaks_ties_on_original_indices(bias):
    scores = (torch.arange(512) % 7).float().flip(0)
    scores[1::7] = torch.inf
    scores[257::17] = torch.nan
    actual = weights.select_rows(scores, bias)
    scores[~torch.isfinite(scores)] = -torch.inf
    rows = []
    for start, count in ((0, 96), (256, 160)):
        rows.extend(sorted(range(start, start + 256), key=lambda i: (-float(scores[i]), i))[:count])
    scores[256:] = (scores[256:] + bias).clamp_max(torch.finfo(torch.float32).max)
    assert list(actual.tolist()) == sorted(rows, key=lambda i: (float(scores[i]), i))
    expected = torch.cat((torch.arange(96), 256 + torch.arange(160)))
    assert torch.equal(weights.select_rows(torch.full((512,), torch.nan)), expected)


@pytest.mark.parametrize("direction", [torch.ones(1152), torch.stack([torch.ones(1152), -torch.ones(1152)])])
def test_raw_selector_for_row_ablation_only(tmp_path, direction):
    raw = {"direction": direction, "bias": 0.2}
    store = _store(tmp_path, raw, "rows")
    assert store.channels == (16384,) * 17 and store.rows["bias"] == 0.2
    assert torch.equal(store.rows["direction"], direction.expand(2, 1152))
    with pytest.raises(ValueError, match="calibration"):
        _store(tmp_path, raw)


@pytest.mark.parametrize("direction", [torch.ones(32), torch.zeros(1152), torch.full((1152,), torch.nan),
                                       torch.ones((2, 1152), dtype=torch.int32), torch.ones(3, 1152)])
def test_bad_selector_rejected(direction):
    with pytest.raises(ValueError):
        weights.selector({"direction": direction})


@pytest.mark.parametrize("stage", ("rows", "body", "a"))
def test_compaction_and_stage_controls(stage, tmp_path):
    data = _data()
    data["attention"] = {17: {"v": torch.full((P.HEAD, P.L_WIDTH), 0.5, dtype=torch.float16)}}
    store = _store(tmp_path, data, stage)
    x = torch.arange(P.L_FFN).float()
    layer = {"up": x[:, None], "gate": x[:, None] + 1, "down": x[None] + 2}
    for i, width in enumerate(A.STAGES[stage]):
        candidate = store.language_layer(layer, i)
        ids = data["ffn"][i]["kept"] if width != P.L_FFN else torch.arange(P.L_FFN)
        assert torch.equal(candidate["up"][:, 0], x[ids])
        assert torch.equal(candidate["gate"][:, 0], x[ids] + 1)
        assert torch.equal(candidate["down"][0], x[ids] + 2)
    assert torch.equal(layer["up"][:, 0], x)
    out = store.attention_layer({"v": torch.tensor(1)}, 17)
    assert out["v"].dtype == torch.float32 and (out["v"] == 0.5).all()


@pytest.mark.parametrize("bad", ("layer", "index", "duplicate", "width", "unit", "data", "attention", "nan", "quota"))
def test_invalid_store_rejected_before_cuda(tmp_path, bad):
    raw = _data()
    if bad == "layer":
        del raw["ffn"][3]
    elif bad == "index":
        raw["ffn"][2]["kept"][9] = P.L_FFN
    elif bad == "duplicate":
        raw["ffn"][16]["kept"][3] = raw["ffn"][16]["kept"][2]
    elif bad == "width":
        raw["ffn"][16]["kept"] = torch.arange(3040)
    elif bad in ("unit", "data"):
        down = torch.zeros(3072 * P.L_WIDTH * 9 // 16, dtype=torch.uint8)
        if bad == "data":
            down[1030] = 0xff
        raw["ffn"][16].update(down=down, unit=math.inf if bad == "unit" else 2.0)
    elif bad == "attention":
        raw["attention"] = {17: {"q": torch.ones(1)}}
    elif bad == "nan":
        raw["attention"] = {16: {"k": torch.full((P.HEAD, P.L_WIDTH), torch.nan)}}
    elif bad == "quota":
        raw["quotas"] = (128, 128)
    with pytest.raises(ValueError):
        _store(tmp_path, raw)


def test_checkpoint_digest_follows_used_tensors(tmp_path):
    tensors = {fused._TOKEN_TABLES[0]: torch.arange(12).view(3, 4).bfloat16(),
               "action_out_proj.weight": torch.ones(4), "unused.lm_head.weight": torch.zeros(1)}
    # The frontend state reader itself imports the Linux CUDA runtime.
    checkpoint = SimpleNamespace(_prefix="", _names=set(tensors),
                                 _reader=SimpleNamespace(get_tensor=tensors.__getitem__))
    data = _data()
    data["checkpoint"] = weights.fingerprint(checkpoint)
    store = _store(tmp_path, data)
    store.verify(checkpoint)
    tensors["unused.lm_head.weight"][0] += 1
    store.verify(checkpoint)
    tensors["action_out_proj.weight"][0] += 1
    with pytest.raises(ValueError, match="different checkpoint"):
        store.verify(checkpoint)


@pytest.mark.parametrize("n,k", ((32, 128), (96, 384), (64, 768), (32, 3072), (32, 16128)))
def test_packed_weights_match_official_codes(n, k):
    x = torch.randn(n, k, generator=torch.Generator().manual_seed(n + k))
    c, s, unit = fused.quantize_nvfp4(x)
    value = torch.tensor(fused._E2M1)[(c & 7).long()] * torch.where(c >= 8, -1., 1.)
    expected = value * fused._scale_values(s).repeat_interleave(16, -1) * unit
    assert torch.equal(weights.unpack_wide(*fused.wide_weight(x), n, k), expected)


@pytest.mark.parametrize("rows,width", ((17, 256), (41, 128), (3, 3072), (5, 16128)))
def test_actual_activation_decoding_and_padding(rows, width):
    tiles = (rows + 15) // 16
    numbers = torch.arange(tiles * 16 * width).view(tiles * 16, -1)
    codes = ((numbers + numbers // 19) % 16).byte()
    scales = (numbers[:, ::16] % 122).byte()
    c = codes.view(tiles, 16, width // 128, 2, 2, 32)
    pairs = (c[..., ::2] | c[..., 1::2] << 4).permute(2, 0, 3, 4, 1, 5).flatten(3)
    s = scales.view(tiles, 16, width // 128, 2, 4).permute(2, 0, 3, 1, 4)
    packed = torch.cat((pairs, s.flatten(3)), -1).flatten()
    expected = (torch.tensor(fused._E2M1)[(codes & 7).long()] * torch.where(codes >= 8, -1., 1.)
                * fused._scale_values(scales).repeat_interleave(16, -1))[:rows]
    assert torch.equal(fit.operand(packed, rows, width), expected)
    ids = torch.tensor([rows - 1, 0, 1])
    assert torch.equal(fit.operand(packed, rows, width, ids), expected[ids])
    y = torch.randn(rows, width, generator=torch.Generator().manual_seed(width)).half()
    data = fused._by_rows(y).contiguous().view(torch.uint8).flatten()
    assert torch.equal(fit.residual(data, rows, width), 8 * y.float())


@pytest.mark.parametrize("stage", ("rows", "body", "a"))
def test_original_rotary_tables_and_ffn_plans(stage):
    for n in (1, 13, 16, 17, 32, 33, 64, 65, 128, 129, 144, 145, 149, 157, 192, 193, 200):
        shape = A.Layout(n, stage)
        tables = weights.prompt_tables(shape, "cpu")
        full = fused.prompt_tables(P.Layout(n), "cpu")
        assert torch.equal(tables["turns"], full["turns"])
        assert torch.equal(tables["rope"], full["rope"])
        for i, ffn in enumerate(shape.ffn):
            if ffn is None:
                assert tables["plan"].tolist() == shape.up_plan()
            else:
                assert tables[f"plan_{i}"].tolist() == ffn.plan()


def test_calibration_tracks_noncontiguous_positions(monkeypatch, tmp_path):
    store = _store(tmp_path, _selector(), "rows")
    ids = torch.arange(13)
    x = torch.randn(512, 1152, generator=torch.Generator().manual_seed(123))
    full = torch.arange(525).float()[:, None]

    def tower(checkpoint, frames, tap):
        for i in range(27):
            tap(i, [x if i == 24 else x.flip(0)])
        return {"language": []}, [full]

    def see(layer, residual, largest, last, *, turns):
        pos = residual[:, 0].long()
        assert torch.equal(pos[-13:], torch.arange(512, 525))
        assert torch.equal(pos[:256], weights.select_rows((x * fused._rms_scale(x)).sum(1), 0.125))
        expected = fused.rope(525, 0, "cpu")
        assert all(torch.equal(t, ref[pos]) for t, ref in zip(turns, expected))
        return residual

    class Checkpoint:
        device = "cpu"

        def language_layer(self, index):
            return {}

    monkeypatch.setattr(fused, "_measure_vision", tower)
    monkeypatch.setattr(fused, "_language_layer", see)
    assert len(weights.measure(Checkpoint(), [(None, ids)], store)["language"]) == 18


def test_ffn_fit_disables_grad_after_input_loading(monkeypatch, tmp_path):
    # Probe the first step after selector_inputs returns, without loading weights or using CUDA.
    def checkpoint(*args):
        assert not torch.is_grad_enabled()
        raise FileNotFoundError("test checkpoint")

    monkeypatch.setattr(fit, "selector_inputs", lambda *_: ([], [], [], {}))
    monkeypatch.setattr(fused, "Checkpoint", checkpoint)
    args = SimpleNamespace(rows=None, frames=None, limit=1, checkpoint=tmp_path, device="cpu")
    with torch.enable_grad():
        with pytest.raises(FileNotFoundError, match="test checkpoint"):
            fit.run(args)
        assert torch.is_grad_enabled()


@pytest.mark.parametrize("rows,k", ((9, 16), (16, 16), (31, 16)))
def test_ridge_agrees_with_direct_normal_equations(rows, k):
    rng = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, k, dtype=torch.float64, generator=rng)
    y = torch.randn(rows, 5, dtype=torch.float64, generator=rng)
    w0 = torch.randn(5, k, dtype=torch.float64, generator=rng)
    importance = torch.rand(rows, dtype=torch.float64, generator=rng)
    model = fit.Ridge(x, y, w0, importance)
    gram = x.T @ (importance[:, None] * x)
    for damp in (0.03, 0.3):
        prior = torch.eye(k, dtype=x.dtype) * gram.diagonal().mean() * damp
        ref = torch.linalg.solve(gram + prior, x.T @ (importance[:, None] * y) + prior @ w0.T).T
        assert torch.allclose(model.solve(damp), ref, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("group", (1, 2, 16))
def test_projection_energy_within_groups(group):
    rng = torch.Generator().manual_seed(100 + group)
    x = torch.randn(32, 64, generator=rng)
    down = torch.randn(16, 64, generator=rng)
    importance = torch.rand(32, generator=rng)
    scores = []
    for i in range(0, 64, group):
        contribution = x[:, i:i + group] @ down[:, i:i + group].T
        scores.append(float((contribution.square() * importance[:, None]).sum()))
    keep = sorted(range(len(scores)), key=lambda j: (-scores[j], j))[:32 // group]
    expected = [k for j in sorted(keep) for k in range(j * group, (j + 1) * group)]
    assert fit.channel_indices(x, down, 32, group=group, importance=importance).tolist() == expected


def test_prompt_modes_never_split_between_train_and_holdout():
    records = [{"pictures": torch.full((2, 224, 224, 3), j % 4, dtype=torch.uint8),
                "ids": torch.arange(13 if j < 4 else 149), "demo_episode": j % 4,
                "demo_validation": j % 4 == 2, "demo_manifest_sha256": "demo"} for j in range(8)]
    train, valid = fit.split(records)
    assert train == [0, 1, 3, 4, 5, 7] and valid == [2, 6]
    with pytest.raises(ValueError, match="both training and validation"):
        fit.split([records[0], records[4]])
    records[2]["pictures"] = records[0]["pictures"]
    with pytest.raises(ValueError, match="disjoint"):
        fit.split(records)


def test_runtime_gate_up_pairing_and_packed_down(tmp_path):
    raw = _data()
    raw["ffn"][16].update(down=torch.zeros(3072 * P.L_WIDTH * 9 // 16, dtype=torch.uint8), unit=0.125)
    store = _store(tmp_path, raw)
    instance = weights.Weights.__new__(weights.Weights)
    instance._store, instance._kept = store, []
    products = []

    def inspect(tensor):
        products.append(tensor.clone())
        return (len(products), 1.)

    instance._wide = inspect
    up = torch.arange(P.L_FFN).float()[:, None]
    layer = {k: torch.ones(1, 1) for k in ("q", "k", "v", "o", "norm1", "norm2")}
    layer.update(gate=up + 10000, up=up, down=up.T)
    got = instance._language_layer(layer, 16)
    expected = up[raw["ffn"][16]["kept"]].reshape(-1, 8)
    assert torch.equal(products[-1].view(-1, 2, 8), torch.stack([expected + 10000, expected], dim=1))
    assert got["down"] == (instance._kept[0].data_ptr(), 0.125)
    assert instance._kept[0].numel() == 3072 * P.L_WIDTH * 9 // 16
    assert instance._language_layer(layer, 17).keys() == {"norm1", "qkv"}


def test_runtime_scales_true_rms_direction_once(monkeypatch, tmp_path):
    raw = {"direction": torch.arange(2 * 1152).float().reshape(2, 1152), "bias": 1.75}
    store = _store(tmp_path, raw, "rows")

    def init(self, checkpoint, grid):
        self.device, self._kept = "cpu", []

    monkeypatch.setattr(fused.Weights, "__init__", init)
    monkeypatch.setattr(fused.Weights, "arguments", lambda self, gains: {})
    loaded = weights.Weights(None, (), store)
    args = loaded.arguments({})["rows"]
    assert args["bias"] == raw["bias"]
    for i, direction in enumerate(loaded._kept):
        assert args["directions"][i] == direction.data_ptr()
        assert torch.equal(direction, fused._by_columns(raw["direction"][i] * 8))


@pytest.mark.parametrize("layer,length", [(0, 13), (15, 17), (16, 149), (16, 200)])
def test_layer_replay_calls_the_serving_kernels_and_keeps_validation_separate(layer, length):
    # Use real per-stage layouts and node builders, replacing CUDA launches by
    # a recorder. No CUDA import or kernel binary is needed.
    seen = []

    class Record:
        def __init__(self, name):
            self.name = name

        def launch(self, stream, *, grid, **kwargs):
            seen.append((self.name, grid, kwargs))

    r = fit.Replay.__new__(fit.Replay)
    r.device, r.stream, r.tables = "cpu", 0, {}
    r.frames = [{"ids": torch.arange(length)}]
    r.kernels = {k: Record(k) for k in A.KERNELS}
    r.w = {"language": [{"qkv": {}, "attention": {}, "output": {}, "up": {"weight": 0}, "down": {}} for _ in range(17)]}
    r.workspace = {name: torch.zeros(1) for name in A.BUFFERS}
    r.b = {name: t.data_ptr() for name, t in r.workspace.items()}
    own = {name: torch.ones(1) for name in fit.Replay.persistent}
    addr = {**r.b, **{key: v.data_ptr() for key, v in own.items()}}
    r.states = [(own, addr, torch.arange(5), torch.ones(5))]
    _, _, full = r._ffn(layer, 0, "rows", output=True)
    assert [x[0] for x in seen] == [full.qkv, "lite_attention", full.output, full.up]
    seen.clear()
    _, _, narrow = r._ffn(layer, 0, "a")
    assert len(seen) == 1 and seen[0][0] == f"lite_ffn_up_{narrow.ffn[layer].up[0]}"
    assert seen[0][2]["all_groups"] == A.STAGES["a"][layer] // 16
    seen.clear()
    r._ffn(layer, 0, "a", down=True, shadow=True)
    assert len(seen) == 2 and seen[-1][0] == narrow.down
    assert seen[-1][2]["stages"] == A.STAGES["a"][layer] // 128
    assert seen[-1][2]["residual"] == r.b["l_residual"] != addr["l_residual"]
    assert all(r.workspace[k].item() == 1 for k in own)
    r._ffn(layer, 0, "a", down=True)
    assert seen[-1][2]["residual"] == addr["l_residual"]


def test_replay_alignment_uses_per_frame_ids_and_true_scales():
    """Place bytes by the CUDA address formula, independently of the reshape decoder."""
    n = 13
    layout = A.Layout(n)
    ids = torch.tensor([0, 7, 8, 15, 16, 95, 96, 255, 256, layout.rows - 1])
    data = torch.zeros(P._operand(layout.tiles, P.L_WIDTH), dtype=torch.uint8)
    expected = torch.empty(len(ids), P.L_WIDTH)
    # One 16-element group has eight bytes of codes and one scale. Its
    # two eight-element halves are consecutive within a sixteen-byte piece.
    for j, row in enumerate(ids.tolist()):
        tile, within = divmod(row, 16)
        for g in range(P.L_WIDTH // 16):
            stage, group = divmod(g, 8)
            base = 1152 * (stage * layout.tiles + tile) + 576 * (group >> 2)
            at = base + ((group >> 1) & 1) * 256 + within * 16 + (group & 1) * 8
            scale = base + 512 + within * 4 + (group & 3)
            data[scale] = 56 + 8 * ((j + g) % 2)
            pair = (j + g) % 8
            data[at:at + 8] = 0xA0 | pair
            expected[j, 16 * g:16 * (g + 1):2] = fused._E2M1[pair] * (1 + (j + g) % 2)
            expected[j, 16 * g + 1:16 * (g + 1):2] = -(1 + (j + g) % 2)
    own = {"l_operand": data,
           "l_attention_squares": torch.full((layout.rows,), 4 * P.L_WIDTH * 2**20, dtype=torch.int64).view(torch.uint8)}
    r = fit.Replay.__new__(fit.Replay)
    r.frames = [{"ids": torch.arange(n)}] * 2
    r.gains = {"language": [{"qkv": 2.0, "o": 8.0}]}
    r.workspace = {"l_hidden": data}
    r.states = []
    for i in range(2):
        pos = torch.cat((torch.arange(96) + 8 * i, torch.arange(160) + 300, torch.arange(512, 512 + n)))
        if i:
            pos[:256] = pos[:256].flip(0)
        state = {**own, "v_kept": pos.int().view(torch.uint8)}
        r.states.append((state, {}, ids, torch.ones(len(ids))))
    assert not torch.equal(r.positions(0), r.positions(1))
    for i in range(2):
        original = r.positions(i, selected=False)
        assert torch.equal(original[256:], torch.arange(512, 512 + n))
        assert torch.equal(r.positions(i), original[ids])
        assert torch.equal(r.qkv_input(0, i), expected / 4)
        assert torch.equal(r.o_input(0, i), expected / 8)
        assert torch.equal(r.qkv_input(0, i, selected=False)[ids], expected / 4)
        assert torch.equal(r.o_input(0, i, selected=False)[ids], expected / 8)
