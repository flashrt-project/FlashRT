"""Prepack the 17 compact Lite FFNs without changing the runtime arithmetic.

    python tools/pack_pi05_lite.py --checkpoint /path/to/pi05 \
        --store fit/lite.pt --out deploy/lite.pt [--source-sha256 TRUSTED_SHA]

This is an offline conversion. The original v1 data remains in the file, so
gain calibration sees the same FP32 tensors. Fitted Down projections already
in the store are reused. Every new product is checked against the original
load-time quantization after a round trip to disk. Keep the .pack.json receipt
with the output and compare its SHA-256 before deploying. Adaptive readouts
are bound to whole files. Refit them for this store via fit_pi05_lite_heads.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as fused
from flash_rt.frontends.torch import _pi05_fused_lite_weights as weights
from flash_rt.models.pi05.adaptive import digest


def _reference(checkpoint, store, i):
    """The original selected channels, interleaving, quantizer and product layout."""
    layer = checkpoint.language_layer(i)
    dims = (fused.P.L_FFN, fused.P.L_WIDTH)
    for key in ("gate", "up", "down"):
        x = layer[key]
        if x.shape != (dims[::-1] if key == "down" else dims) or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"invalid checkpoint FFN L{i}.{key}")
    narrow = store.language_layer(layer, i, packed=True)
    up, up_unit = fused.wide_weight(fused._in_turns(narrow["gate"], narrow["up"]))
    down = narrow["down"]
    if not isinstance(down, tuple):
        down = fused.wide_weight(down)
    return (up.cpu(), up_unit), (down[0].cpu(), down[1])


def _verify(checkpoint, original, converted):
    """Compare bytes and full-precision tensor units, including every preserved Down."""
    layers = []
    for i, width in enumerate(original.channels):
        current = converted.compact(i)
        if (current is None or width != converted.channels[i]
                or not torch.equal(original.ffn[i]["kept"], converted.ffn[i]["kept"])):
            raise ValueError(f"compact layout mismatch at L{i}")
        record = {"index": i, "width": width, "down_reused": "down" in original.ffn[i]}
        for name, expected, actual in zip(("up", "down"), _reference(checkpoint, original, i), current, strict=True):
            data, unit = actual
            if expected[1] != unit or not torch.equal(expected[0], data):
                raise ValueError(f"NVFP4 byte or unit mismatch at L{i}.{name}")
            record[name] = {"bytes": data.numel(), "unit": unit,
                            "sha256": hashlib.sha256(memoryview(data.numpy())).hexdigest()}
        layers.append(record)
    return layers


@torch.no_grad()
def pack(checkpoint, source, out, expected_source=None):
    source, out = Path(source), Path(out)
    receipt = out.with_suffix(".pack.json")
    if out == receipt or out.exists() or receipt.exists():
        raise FileExistsError("choose a new deployment file and receipt")
    sha = digest(source)
    if expected_source is not None and expected_source != sha:
        raise ValueError("source store does not match --source-sha256")
    store = weights.Store(source, checkpoint.device, stage="a")
    if store.products:
        raise ValueError("use the original Lite store as the source")
    store.verify(checkpoint)
    data = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    if (not isinstance(data.get("fit", {}), dict) or data.get("fit", {}).get("checkpoint", store.checkpoint) != store.checkpoint
            or set(data["ffn"]) != set(store.ffn)):
        raise ValueError("source fit disagrees with the model or FFN layout")
    products = {}
    for i in range(len(store.channels)):
        (up, up_unit), (down, down_unit) = _reference(checkpoint, store, i)
        products[i] = {"up": up, "up_unit": up_unit}
        if "down" not in store.ffn[i]:
            products[i].update(down=down, down_unit=down_unit)
    checksum = weights.packed_digest(store, sha, products)
    data["packed_ffn"] = {"format": weights.PACKED, "source_sha256": sha,
                          "packed_sha256": checksum, "products": products}

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        target = Path(tmp) / "packed.pt"
        with target.open("xb") as stream:
            torch.save(data, stream)
        exported = weights.Store(target, checkpoint.device, stage="a", source_sha256=sha)
        if exported.checkpoint != store.checkpoint:
            raise ValueError("deployment checkpoint mismatch")
        layers = _verify(checkpoint, store, exported)
        if digest(source) != sha:
            raise ValueError("source file changed during conversion")
        report = {"format": weights.PACKED, "checkpoint": store.checkpoint, "source_sha256": sha,
                  "packed_sha256": checksum, "output_sha256": digest(target), "verified_layers": layers,
                  "source_bytes": source.stat().st_size, "output_bytes": target.stat().st_size,
                  "packer_sha256": digest(__file__), "torch": str(torch.__version__), "cuda": torch.version.cuda}
        summary = Path(tmp) / "receipt.json"
        summary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        # Atomic publication, with no overwrite if a second job raced us.
        os.link(target, out)
        os.link(summary, receipt)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="model directory or model.safetensors")
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-sha256", help="require this trusted digest of the original .pt")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    ck = args.checkpoint / "model.safetensors" if args.checkpoint.is_dir() else args.checkpoint
    torch.set_num_threads(1)
    with torch.autocast(torch.device(args.device).type, enabled=False):
        report = pack(fused.Checkpoint(str(ck), torch.device(args.device)), args.store, args.out, args.source_sha256)
    print("VERIFIED", len(report["verified_layers"]), "FFNs", report["output_bytes"], report["output_sha256"], flush=True)


if __name__ == "__main__":
    main()
