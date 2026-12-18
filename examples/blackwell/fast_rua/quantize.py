"""Fast-RUA only. Reference provides layout and scalar activation ranges, never weights."""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

parser = argparse.ArgumentParser(description=__doc__)
for key in ("source", "reference", "output"):
    parser.add_argument("--" + key, required=True, type=Path)
opt = parser.parse_args()
src, base, out = opt.source, opt.reference, opt.output
if not __debug__:
    raise RuntimeError("Do not disable validation with -O")
if out.exists():
    raise FileExistsError(f"Choose a new output directory: {out}")
out.parent.mkdir(parents=True, exist_ok=True)


def read(p):
    return json.loads(p.read_text())


def dump(p, d):
    p.write_text(json.dumps(d, indent=2))


def parts(p):
    idx = read(p / "model.safetensors.index.json")["weight_map"]
    fs = {n: safe_open(p / n, framework="pt") for n in set(idx.values())}
    return {k: fs[n] for k, n in idx.items()}


a = parts(src)
b = parts(base)
assert len(a) == 1184 and not set(a) - set(b)
assert shutil.disk_usage(out.parent).free > 45 * 2**30
out.mkdir(mode=0o700)
assert not (out / "config.json").exists()
t = time.monotonic()


def scale(w):
    return max(float(w.cuda().abs().amax()), 1e-8)


def pack(w, g):
    x = w.cuda().float().view(-1, 16)
    sf = (x.abs().amax(1) / (6 * g)).clamp(max=448).to(torch.float8_e4m3fn)
    z = x / (sf.float()[:, None] * g).clamp_min_(1e-12)
    codes = torch.bucketize(z.abs(), cuts).to(torch.uint8)
    # Ties to even for E2M1.
    codes += ((z.abs() == cuts[codes.long().clamp(max=6)]) & ((codes & 1) > 0) & (codes < 7)).byte()
    codes |= (z < 0).byte() << 3
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).reshape(w.shape[0], -1)
    return packed.cpu(), sf.reshape(w.shape[0], -1).cpu()


cuts = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device="cuda")
buf = {}
size = 0
mapping = {}
files = []
total = 0


def flush():
    global size, buf
    name = f"model-{len(files) + 1:05}.safetensors"
    save_file(buf, out / name, metadata={"format": "pt"})
    files.append(name)
    mapping.update(dict.fromkeys(buf, name))
    print(
        "shard",
        name,
        len(mapping),
        round(total / 2**30, 3),
        "GiB",
        round(time.monotonic() - t, 1),
        "s",
    )
    buf = {}
    size = 0


def add(k, w):
    global size, total
    assert list(w.shape) == b[k].get_slice(k).get_shape(), k
    buf[k] = w.contiguous()
    size += w.nbytes
    total += w.nbytes


for k, f in a.items():
    w = f.get_tensor(k)
    stem = k.rsplit(".", 1)[0]
    sk = stem + ".weight_scale"
    ik = stem + ".input_scale"
    gk = sk + "_2"
    if k.endswith(".weight") and sk in b:
        act = b[ik].get_tensor(ik)
        assert act.numel() == 1 and math.isfinite(act.item()) and act.item() > 0
        add(ik, act)
        if gk in b:
            peak = max(scale(v) for v in w.split(8192))
            if ".gate_proj." in k or ".up_proj." in k:
                mate = (
                    k.replace(".gate_proj.", ".up_proj.")
                    if ".gate_proj." in k
                    else k.replace(".up_proj.", ".gate_proj.")
                )
                peak = max(peak, scale(a[mate].get_tensor(mate)))
            g = peak / (448 * 6)
            pieces = [pack(v, g) for v in w.split(4096)]
            add(k, torch.cat([p[0] for p in pieces]))
            add(sk, torch.cat([p[1] for p in pieces]))
            add(gk, torch.tensor(g, dtype=torch.float32))
            del pieces
        else:
            g = scale(w) / 448
            add(k, (w.cuda().float() / g).clamp_(-448, 448).to(torch.float8_e4m3fn).cpu())
            add(sk, torch.tensor(g, dtype=torch.float32))
    else:
        add(k, w)
    if size >= 2**30:
        flush()
if buf:
    flush()
assert set(mapping) == {k for k in b if not k.startswith("mtp.")}, set(b) - set(mapping)
cfg = read(src / "config.json")
cfg["quantization_config"] = read(base / "config.json")["quantization_config"]
cfg["text_config"]["mtp_num_hidden_layers"] = 0
for p in src.iterdir():
    if p.name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "processor_config.json",
        "chat_template.jinja",
    ):
        shutil.copyfile(p, out / p.name)
shutil.copyfile(base / "hf_quant_config.json", out / "hf_quant_config.json")
dump(out / "model.safetensors.index.json", dict(metadata={"total_size": total}, weight_map=mapping))
dump(out / "config.json", cfg)
print("DONE", len(mapping), total, time.monotonic() - t)
