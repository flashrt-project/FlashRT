"""Single-sequence SM120 DFlash2. Each replacement is gated by shape and measured equality."""

import json
import os
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

root = Path(os.environ["RUA_RUN"])


@triton.jit
def edges(P, S, I, L, H, A, O, B: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, 16)
    prev = tl.load(I + tl.maximum(r - 1, 0) * 16 + i)
    prev = tl.where(r == 0, tl.load(A), prev)
    cur = tl.load(I + r * 16 + i)
    acc = tl.full((16, 16), 0, tl.float32)
    for k in tl.static_range(256 // B):
        h = k * B + tl.arange(0, B)
        x = tl.load(P + prev[:, None] * 256 + h[None, :])
        v = tl.load(H + r * 256 + h)
        m = (x.to(tl.float32) * v[None, :].to(tl.float32)).to(tl.bfloat16)
        n = tl.load(S + cur[:, None] * 256 + h[None, :])
        acc = tl.dot(m, tl.trans(n), acc)
    out = acc.to(tl.bfloat16).to(tl.float32) + tl.load(L + r * 16 + i)[None, :]
    tl.store(O + r * 256 + i[:, None] * 16 + i[None, :], out)


def edge(p, s, i, l, h, a, b, w):
    o = torch.empty((1, 7, 16, 16), dtype=l.dtype, device=l.device)
    edges[(7,)](p, s, i, l, h, a, o, b, num_warps=w)
    return o


def shape_edge(p, s, i, l, h, a):
    return (
        tuple(i.shape) == (1, 7, 16)
        and tuple(l.shape) == tuple(i.shape)
        and tuple(h.shape) == (1, 7, 256)
        and p.shape[1] == s.shape[1] == 256
        and a.numel() == 1
        and all(v.is_contiguous() for v in (p, s, i, l, h, a))
        and p.dtype == s.dtype == h.dtype == torch.bfloat16
        and l.dtype == torch.float32
        and p.is_cuda
    )


seen = set()


def note(name, v):
    if name in seen:
        return
    seen.add(name)
    with (root / "logs/activated.jsonl").open("a") as f:
        print(
            json.dumps(
                dict(
                    pid=os.getpid(),
                    t=time.time(),
                    name=name,
                    spec=[(list(q.shape), list(q.stride()), str(q.dtype)) for q in v],
                )
            ),
            file=f,
        )


def activate():
    import vllm.model_executor.models.qwen3_dflash2 as m

    if getattr(m, "rua_installed", False):
        return
    m.rua_installed = True
    config = {"edge": (256, 2)}
    reg = m.direct_register_custom_op
    if config["edge"]:
        std = m._score_edges

        def runedge(
            p: torch.Tensor,
            s: torch.Tensor,
            i: torch.Tensor,
            l: torch.Tensor,
            h: torch.Tensor,
            a: torch.Tensor,
        ) -> torch.Tensor:
            if shape_edge(p, s, i, l, h, a):
                note("edge", [p, s, i, l, h, a])
                return edge(p, s, i, l, h, a, *config["edge"])
            note("edge_default", [p, s, i, l, h, a])
            return std(p, s, i, l, h, a, 16)

        def fake(p, s, i, l, h, a):
            return l.new_empty((*i.shape, i.shape[-1]))

        reg(op_name="rua_edges", op_func=runedge, fake_impl=fake)

        def score(p, s, i, l, h, a, k):
            if k != 16:
                return std(p, s, i, l, h, a, k)
            return torch.ops.vllm.rua_edges(p, s, i, l, h, a)

        m._score_edges = score
