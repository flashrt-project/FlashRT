"""Pi0.5 dense, unpruned FP32 teacher for local calibration only."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as fw

from .common import normalized, tgf, turns

C = "cuda"


def layers(c, i, family):
    if family == "v":
        layer = c.vision_layer(i)
        layer["qkv"] = tuple(torch.cat(a) for a in zip(*(layer.pop(x) for x in "qkv")))
    else:
        layer = (c.language_layer if family == "l" else c.expert_layer)(i)
        layer["qkv"] = torch.cat([layer.pop(q) for q in "qkv"])
        layer["gu"] = torch.cat([layer.pop("gate"), layer.pop("up")])
        if family == "l" and i == 17:
            layer["qkv"] = layer["qkv"][2048:].clone()
            for key in ("gu", "o", "down"):
                del layer[key]
    return layer


def action_bounds(ck):
    stats = json.loads((ck / "assets/physical-intelligence/libero/norm_stats.json").read_text())["norm_stats"][
        "actions"
    ]
    return tuple(torch.tensor(stats[k][:7], dtype=torch.float32, device=C) for k in ("q01", "q99"))


class Teacher:
    def __init__(self, ck, tokens):
        ck = Path(ck)
        cpu = fw.Checkpoint(str(ck / "model.safetensors"), torch.device("cpu"))
        name = next(n for n in fw._TOKEN_TABLES if cpu._prefix + n in cpu._names)
        table = cpu._reader.get_tensor(cpu._prefix + name)
        if table.dtype != torch.float32:
            raise ValueError("the dense teacher requires the FP32 Pi0.5 checkpoint")
        # Read only the vocabulary rows referenced by these calibration prompts.
        idx = torch.unique(torch.cat([torch.as_tensor(ids, dtype=torch.long) for ids in tokens]))
        self.table = table[idx].cuda()
        self.remap = torch.full((int(idx[-1]) + 1,), -1, dtype=torch.long, device=C)
        self.remap[idx.cuda()] = torch.arange(len(idx), device=C)
        self.reader = c = fw.Checkpoint(str(ck / "model.safetensors"), torch.device(C))
        self.patch = c.patches()
        self.vis = [layers(c, i, "v") for i in range(27)]
        self.lang = [layers(c, i, "l") for i in range(18)]
        self.exp = [layers(c, i, "e") for i in range(18)]
        self.end = c.vision_end()
        self.ends = c.expert_ends()
        self.rope = fw.rope(740, 0, C)
        self.times = {}
        self.lo, self.hi = action_bounds(ck)

    def dot(self, family, i, key, x, b=None):
        layer = getattr(self, {"v": "vis", "l": "lang", "e": "exp"}[family])[i]
        w = layer[key][0] if family == "v" else layer[key]
        y = F.linear(x, w)
        return y if b is None else y + b

    def vision(self, images, record=None):
        w, b, emb = self.patch
        p = (torch.as_tensor(images, device=C).float() / 127.5 - 1).flatten(0, 1).permute(0, 3, 1, 2)
        x = F.conv2d(p, w, b, stride=14).flatten(2).transpose(1, 2) + emb
        for i, l in enumerate(self.vis):
            if record is not None:
                record(i, x)
            a = normalized(x) * l["norm1"][0] + l["norm1"][1]
            q, k, v = self.dot("v", i, "qkv", a, l["qkv"][1]).unflatten(-1, (3, 16, 72)).permute(2, 0, 3, 1, 4)
            m = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(-2)
            x = x + self.dot("v", i, "o", m, l["o"][1])
            a = normalized(x) * l["norm2"][0] + l["norm2"][1]
            h = F.gelu(self.dot("v", i, "up", a, l["up"][1]), approximate="tanh")
            x = x + self.dot("v", i, "down", h, l["down"][1])
        norm, pr = self.end
        return F.linear(normalized(x) * norm[0] + norm[1], *pr).view(-1, 512, 2048)

    def prefix(self, img, ids, hook=None, gate=None):
        B = img.shape[0]
        n = ids.shape[-1]
        x = torch.cat([img, self.table[self.remap[ids]].float() * math.sqrt(2048)], dim=1)
        pos = torch.arange(x.shape[1], device=C)[None].expand(B, -1)
        out = []
        for i, l in enumerate(self.lang):
            if hook:
                x, pos = hook(i, x, pos)
            cs = tuple(v[pos] for v in self.rope)
            qkv = self.dot("l", i, "qkv", normalized(x) * l["norm1"])
            k, v = qkv[..., -512:].chunk(2, -1)
            k = turns(k, cs)
            bias = None if gate is None else gate(i, pos)
            out.append((k, v, bias))
            if i == 17:
                break
            q = turns(qkv[..., :2048].unflatten(-1, (8, 256)), tuple(t[:, :, None] for t in cs))
            score = (q.flatten(1, 2) @ k.transpose(-1, -2)) * (1 / 16)
            prob = (score if bias is None else score + bias[:, None]).softmax(-1)
            h = (prob @ v).view_as(x)
            x = x + self.dot("l", i, "o", h)
            a = normalized(x) * l["norm2"]
            x = x + self.dot("l", i, "down", tgf(self.dot("l", i, "gu", a)))
        return out, 512 + n

    def style(self, t):
        if t in self.times:
            return self.times[t]
        period = 0.004 * 1000 ** torch.linspace(0, 1, 512, device=C, dtype=torch.float64)
        theta = t * 2 * math.pi / period
        z = torch.cat([theta.sin(), theta.cos()]).float()
        for k in ["time_mlp_in", "time_mlp_out"]:
            z = F.silu(F.linear(z, *self.ends[k]))
        st = []
        for l in self.exp:
            row = []
            for k, proj in [("style1", "qkv"), ("style2", "gu")]:
                scale, shift, g = F.linear(z, *l[k]).chunk(3)
                row.append((1 + scale, l[proj] @ shift, g))
            st.append(row)
        sc, sh, _ = F.linear(z, *self.ends["style"]).chunk(3)
        self.times[t] = (st, 1 + sc, sh)
        return self.times[t]

    def velocity(self, x, cache, t):
        kv, rows = cache
        B, N = x.shape[:2]
        if torch.is_tensor(rows):
            idx = rows[:, None] + torch.arange(10, device=C)
            own = tuple(v[idx][:, None] for v in self.rope)
        else:
            own = tuple(v[rows : rows + 10] for v in self.rope)
        r = F.linear(x, *self.ends["action_in_proj"])
        st, sc, sh = self.style(t)
        for i, ((s1, b1, g1), (s2, b2, g2)) in enumerate(st):
            K, V, bias = kv[i]
            q, k, v = self.dot("e", i, "qkv", normalized(r) * s1, b1).split([2048, 256, 256], -1)
            q = turns(q.unflatten(-1, (8, 256)), tuple(u.unsqueeze(-2) for u in own)).flatten(2, 3)
            k = turns(k, own)
            p = (q.flatten(1, 2) @ K.transpose(-1, -2)).view(B, N, 80, -1)
            if bias is not None:
                p = p + bias[:, None, None] * 16
            pp, po = (
                (torch.cat([p, q @ k.transpose(-1, -2)], -1) * (1 / 16))
                .softmax(-1)
                .split([K.shape[-2], 10], -1)
            )
            h = (pp.flatten(1, 2) @ V).view(B, N, 80, 256) + po @ v
            r = r + g1 * self.dot("e", i, "o", h.view(B, N, 10, 2048))
            a = tgf(self.dot("e", i, "gu", normalized(r) * s2, b2))
            r = r + g2 * self.dot("e", i, "down", a)
        return F.linear(normalized(r) * sc + sh, *self.ends["action_out_proj"])

    def solve(self, cache, noise, sched=10, trace=None):
        x = torch.as_tensor(noise, device=C)
        if isinstance(sched, int):
            n = sched
            sched = []
            t = np.float32(1.0)
            for _ in range(n):
                sched.append((float(t), 1 / n))
                t -= np.float32(1 / n)
        for t, dt in sched:
            v = self.velocity(x, cache, t)
            if trace is not None:
                trace.append((x, v))
            x = x - dt * v
        return x

    def phys(self, x):
        return (x[..., :7] + 1) * 0.5 * (self.hi - self.lo + 1.0e-6) + self.lo
