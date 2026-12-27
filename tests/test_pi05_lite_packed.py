"""Offline compact FFNs. Exercise the actual quantizer at reduced aligned widths."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as fused
from flash_rt.frontends.torch import _pi05_fused_lite_weights as weights
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05.adaptive import digest

_spec = importlib.util.spec_from_file_location(
    "pack_pi05_lite", Path(__file__).resolve().parents[1] / "tools/pack_pi05_lite.py",
)
packer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(packer)


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    # Keep 17 layers and all packing/dispatch paths. Reduce matrix sizes so
    # the suite also runs without a CUDA library, device or actual checkpoint.
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(P, "L_WIDTH", 128)
        patch.setattr(P, "L_FFN", 384)
        patch.setattr(weights, "STAGES", {"a": (256,) * 16 + (128,), "body": (256,) * 16 + (384,),
                                          "rows": (384,) * 17})
        rng = torch.Generator().manual_seed(515)
        params = {c: torch.randn(128, 128, generator=rng) for c in "qo"}
        params.update({c: torch.randn(256, 128, generator=rng) for c in "kv"})
        params.update({c: torch.randn(384, 128, generator=rng) for c in ("gate", "up")})
        params.update(down=torch.randn(128, 384, generator=rng), norm1=torch.ones(128), norm2=torch.ones(128))
        tensors = {fused._TOKEN_TABLES[0]: torch.zeros(32, 128), **params}
        ck = SimpleNamespace(device="cpu", _reader=SimpleNamespace(get_tensor=tensors.__getitem__),
                             _prefix="", _names=set(tensors), language_layer=lambda i: dict(params))
        sha = weights.fingerprint(ck)
        data = {"format": weights.FORMAT, "checkpoint": sha, "fit": {"checkpoint": sha}, "scored_in": 24,
                "quotas": (96, 160), "rows": {"direction": torch.randn(2, 1152, generator=rng), "bias": -0.25},
                "ffn": {}, "attention": {1: {"v": params["v"] * 0.75}}}
        for i, width in enumerate(weights.STAGES["a"]):
            indices = torch.randperm(384, generator=rng)[:width].int()
            item = data["ffn"][i] = {"kept": indices}
            if i % 2 == 0:
                # Deliberately differ from the original Down. Overwriting a
                # calibrated product with direct pruning must fail this test.
                product, unit = fused.wide_weight(2 * params["down"][:, indices.long()])
                item.update(down=product, unit=unit)
        folder = tmp_path_factory.mktemp("plan-a-pack")
        source, target = folder / "fit.pt", folder / "deploy.pt"
        torch.save(data, source)
        report = packer.pack(ck, source, target, digest(source))
        try:
            yield ck, source, target, report
        finally:
            torch.set_num_threads(old_threads)


def test_preserves_all_fitted_down_products_and_metadata(example):
    ck, source, target, report = example
    assert report == json.loads(target.with_suffix(".pack.json").read_text())
    assert report["source_sha256"] == digest(source) and report["output_sha256"] == digest(target)
    assert len(report["verified_layers"]) == 17
    original = weights.Store(source, "cpu")
    packed = weights.Store(target, "cpu", source_sha256=digest(source))
    packed.verify(ck)
    assert not original.products
    assert all(("down" in packed.products[i]) == bool(i % 2) for i in range(17))
    assert packer._verify(ck, original, packed) == report["verified_layers"]


def _runtime_products(store, ck, i):
    instance = weights.Weights.__new__(weights.Weights)
    instance._store, instance._kept, instance.device = store, [], ck.device
    called = []

    def inspect(x):
        called.append(x.shape)
        data, unit = fused.wide_weight(x)
        return instance._keep(data), unit

    instance._wide = inspect
    layer = instance._language_layer(ck.language_layer(i), i)
    buffers = {x.data_ptr(): x for x in instance._kept}
    return {name: (buffers[layer[name][0]], layer[name][1]) for name in ("up", "down", "qkv", "o")}, called


@pytest.mark.parametrize("stage", ("a", "body", "rows"))
@pytest.mark.parametrize("i", (0, 1, 15, 16))
def test_runtime_matches_unpacked_byte_for_byte(example, stage, i):
    ck, source, target, _ = example
    old, new = (weights.Store(path, "cpu", stage) for path in (source, target))
    uses = weights.STAGES[stage][i] != P.L_FFN
    assert (new.compact(i) is not None) == uses
    expect, _ = _runtime_products(old, ck, i)
    got, calls = _runtime_products(new, ck, i)
    assert len(calls) == (2 if uses else 4)  # prepacked FFNs avoid both quantizer calls
    for key, (data, unit) in expect.items():
        assert torch.equal(got[key][0], data) and got[key][1] == unit
    left, right = (store.language_layer(ck.language_layer(i), i) for store in (old, new))
    assert all(torch.equal(left[k], right[k]) for k in left)


@pytest.mark.parametrize("bad", ["shape", "dtype", "missing", "extra", "scale", "unit", "nan", "source", "provenance",
                                 "down", "up", "kept", "direction", "attention", "checksum"])
def test_invalid_pack_rejected_even_on_the_rows_control(example, tmp_path, bad):
    _, _, path, _ = example
    data = torch.load(path, weights_only=True)
    container = data["packed_ffn"]
    item = container["products"][0]
    if bad == "shape":
        item["up"] = item["up"].reshape(2, -1)
    elif bad == "dtype":
        item["up"] = item["up"].to(torch.int16)
    elif bad == "missing":
        del container["products"][16]
    elif bad == "extra":
        item.update(down=data["ffn"][0]["down"], down_unit=1.)
    elif bad == "scale":
        item["up"][1024] = 127
    elif bad == "unit":
        item["up_unit"] = 0
    elif bad == "nan":
        item["up_unit"] = float("nan")
    elif bad == "source":
        container["source_sha256"] = "b" * 64
    elif bad == "provenance":
        data["fit"]["checkpoint"] = "c" * 64
    elif bad == "down":
        data["ffn"][0]["down"][0] ^= 1
    elif bad == "up":
        item["up"][0] ^= 1
    elif bad == "kept":
        data["ffn"][0]["kept"] = data["ffn"][0]["kept"].flip(0)
    elif bad == "direction":
        data["rows"]["direction"][0, 0] += 0.25
    elif bad == "attention":
        data["attention"][1]["v"][0, 0] += 0.25
    elif bad == "checksum":
        container["packed_sha256"] = "0" * 64
    broken = tmp_path / "changed.pt"
    torch.save(data, broken)
    with pytest.raises(ValueError):
        weights.Store(broken, "cpu", "rows")


def test_source_and_destination_guards(example, tmp_path):
    ck, source, target, _ = example
    out = tmp_path / "new.pt"
    with pytest.raises(ValueError, match="source-sha256"):
        packer.pack(ck, source, out, "f" * 64)
    with pytest.raises(ValueError, match="requested source"):
        weights.Store(target, "cpu", source_sha256="e" * 64)
    with pytest.raises(ValueError, match="original Lite"):
        packer.pack(ck, target, out)
    with pytest.raises(FileExistsError):
        packer.pack(ck, source, target)
    assert not out.exists()


def test_checkpoint_shape_and_finite_guards(example, tmp_path):
    ck, source, _, _ = example
    for shape, value in (((384, 127), 1.), ((384, 128), float("inf"))):
        bad = SimpleNamespace(**vars(ck))
        bad.language_layer = lambda i, shape=shape, value=value: {**ck.language_layer(i), "gate": torch.full(shape, value)}
        with pytest.raises(ValueError, match="invalid checkpoint FFN"):
            packer.pack(bad, source, tmp_path / "bad.pt")
    assert not (tmp_path / "bad.pt").exists()


def test_offline_verifier_compares_actual_gate_up(example):
    ck, source, path, _ = example
    unpacked = weights.Store(source, "cpu")
    packed = weights.Store(path, "cpu")
    item = packed.products[0]
    item["up"] = item["up"].clone()
    item["up"][0] ^= 1
    with pytest.raises(ValueError, match="NVFP4 byte"):
        packer._verify(ck, unpacked, packed)
