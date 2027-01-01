"""The decoder over BF16 weights (the unquantized release's shapes, random values, four layers): its optional kernels
give the program's own bits. No checkpoint needed."""
import dataclasses
import sys
import os

import pytest
import torch

BF16 = torch.bfloat16
CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
pytestmark = pytest.mark.skipif(CAP not in ((10, 0), (11, 0), (12, 0)), reason="needs an SM 10.0, 11.0 or 12.0 GPU")
MAX_ROWS = 1088


def _geometry():
    from flash_rt.models.qwen3_5.weights_rtx import Geometry
    kinds = ("linear_attention",) * 3 + ("full_attention",)
    return Geometry(hidden=4096, layers=4, layer_types=kinds, heads=16, kv_heads=4, head_dim=256, rotary_dim=64,
                    rope_theta=1e7, mrope_section=(11, 11, 10), lin_k_heads=16, lin_v_heads=32, lin_k_dim=128,
                    lin_v_dim=128, conv_k=4, inter=12288, vocab=4096, eps=1e-6)


def _weights(hy, scaled=False, ab_packed=False):
    """scaled: the down projections carry a per-column input scale. ab_packed: [q k v | z | a | b] as one weight."""
    from flash_rt.models.qwen3_5.weights_rtx import DecoderWeights, LayerWeights
    g = _geometry()
    gen = torch.Generator(device="cuda").manual_seed(11)
    r = lambda *s, k=1.0: torch.randn(*s, device="cuda", generator=gen) * k
    w = lambda n, k: ((r(n, k) * (0.7 / k ** 0.5)).to(BF16), None, 1.0)
    pack = lambda *parts: [hy.pack_segments(hy.BF16, list(parts))]
    H, I, C, V = g.hidden, g.inter, g.lin_qkv, g.lin_v
    norm = lambda n: r(n, k=0.1).to(BF16)
    layers = []
    for kind in g.layer_types:
        L = LayerWeights(kind=kind, in_norm=norm(H), post_norm=norm(H), gu=pack(w(I, H), w(I, H)), down=pack(w(H, I)))
        if scaled:
            L.down_pqs = (torch.rand(I, device="cuda", generator=gen) + 0.5).to(BF16)
        if kind == "linear_attention":
            four = (w(C, H), w(V, H), w(32, H), w(32, H))
            L.qkvz, L.ab_terms = pack(*four) if ab_packed else pack(*four[:2]) + pack(*four[2:]), 1
            L.conv_w = r(C, 4, k=0.4).to(BF16)
            L.norm_w = (r(128, k=0.1) + 1).to(BF16)
            L.neg_exp_a = -torch.rand(32, device="cuda", generator=gen) * 8
            L.dt_bias = r(32)
            L.out = pack(w(H, V))
        else:
            L.qkv = pack(w(g.attn_q, H), w(g.attn_kv, H), w(g.attn_kv, H))
            L.q_norm, L.k_norm = norm(256), norm(256)
            L.o = pack(w(H, 4096))
        layers.append(L)
    inv = (1.0 / (g.rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))).cuda()
    return DecoderWeights(geo=g, embed=r(g.vocab, H).to(BF16), layers=layers, final_norm=norm(H),
                          head=pack(w(g.vocab, H)), inv_freq=inv)


@pytest.fixture(scope="module")
def target():
    """(hybrid layer, make(weights, **options)) of this card's decoder with the program's options."""
    if CAP == (12, 0):
        from flash_rt.hardware.blackwell import hybrid_sm120 as hy
        from flash_rt.models.ora.program_rtx import ora_options
        from flash_rt.models.qwen3_5.pipeline_rtx import HybridDecoderRtx
        if not hy.available():
            pytest.skip("libflashrt_hybrid_sm120 is not built")
        hy.lib()

        def make(w, **kw):
            return HybridDecoderRtx(w, 2048, prefill_chunk=MAX_ROWS, opt=dataclasses.replace(ora_options(), **kw))
        return hy, make
    if CAP == (10, 0):
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_100a")          # as OraSm100 sets them for FA4
        os.environ.setdefault("FLASH_ATTENTION_ARCH", "sm_110a")
        from flash_rt.hardware.blackwell import hybrid_sm100 as m
        from flash_rt.models.ora.pipeline_sm100 import HybridDecoderSm100 as Dec, ora_sm100_options as options
    else:
        from flash_rt.hardware.thor import hybrid_sm110 as m
        from flash_rt.models.ora.pipeline_thor import ora_thor_options as options
        from flash_rt.models.qwen3_5.pipeline_thor import HybridDecoderThor as Dec
    if not m.available():
        pytest.skip("the hybrid library of this card is not built")
    hy = m.bind()
    from flash_rt.hardware.thor.attn_backend_ora import ThorAttnBackendOra, make_ora_attention_spec

    def make(w, **kw):
        g = w.geo
        spec = make_ora_attention_spec(vision_groups=[(0, 1, 64)], vision_heads=16, vision_head_dim=72, vision_layers=1,
                                       heads=g.heads, kv_heads=g.kv_heads, head_dim=g.head_dim, attn_layers=1,
                                       max_rows=MAX_ROWS, max_seq=2048, prefill_fa4={"tile_mn": (128, 96)})
        return Dec(w, max_seq=2048, prefill_chunk=MAX_ROWS, opt=dataclasses.replace(options(), **kw),
                   attn=ThorAttnBackendOra(spec))
    return hy, make


STATE = ("h", "k_cache", "v_cache", "conv_state", "rec_state")


def _run(dec, rows, last_row_out=False):
    """Rows appended call by call; the hidden rows of every call and the state at the end."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    dec.reset()
    out = []
    for R in rows:
        dec.h[:R] = torch.randn(R, dec.g.hidden, device="cuda", generator=gen).to(BF16)
        dec.run(dec.rows(R, 0, last_row_out=last_row_out and R > 16))
        out.append(dec.h[: 1 if last_row_out and R > 16 else R].clone())
        dec.kv_len.add_(R)
        dec.pos.add_(R)
        dec.host_len += R
    torch.cuda.synchronize()
    return out + [getattr(dec, k).clone() for k in STATE[1:]]


def _same(a, b):
    assert len(a) == len(b)
    for i, (x, y) in enumerate(zip(a, b)):
        assert bool(torch.isfinite(x).all()), f"part {i} is not finite: the comparison would say nothing"
        assert torch.equal(x, y), f"part {i}: {int((x != y).sum())} of {x.numel()} values differ"


@pytest.mark.parametrize("scaled", [False, True])
def test_long_state_kernels(target, monkeypatch, scaled):
    """DecoderOptions.long_state: a prefill of 917 and of 1069 rows and decode rows after it, with each kernel alone and
    with all of them, against the kernels written for a few rows -- and the calls that were made."""
    hy, make = target
    w = _weights(hy, scaled)
    calls = []
    real = hy.call
    monkeypatch.setattr(hy, "call", lambda name, *a: (calls.append(name), real(name, *a))[1])
    kinds = ("norm", "silu") if CAP == (12, 0) else ("norm", "silu", "gated", "conv")
    long = {"norm": "frt_hy_rmsnorm_rows", "silu": "frt_hy_silu_mul_rows", "gated": "frt_hy_gated_norm_rs",
            "conv": "frt_hy_gdn_conv_run_rs"}
    rows = (917, 1, 1069, 3)
    dec = make(w, long_state=(), long_umma=())   # (a target's own long-row kernels would take the conv with them)
    ref = _run(dec, rows)
    assert not set(calls) & set(long.values())
    for on in [(k,) for k in kinds] + [kinds]:
        dec.opt.long_state = on
        for lro in ((False, True) if on == kinds else (False,)):
            if lro:
                dec.opt.long_state = ()
                ref_l = _run(dec, rows, True)
                dec.opt.long_state = on
            calls.clear()
            _same(ref_l if lro else ref, _run(dec, rows, lro))
            assert {k for k in kinds if long[k] in calls} == set(on)


@pytest.mark.parametrize("scaled", [False, True])
def test_activation_inside_the_products(target, monkeypatch, scaled):
    """LinearOptions.rows_silu (inside the down product) and rows_swiglu (in the gate|up product's epilogue):
    committed rows, verification rows and a fold, against the activation kernel."""
    hy, make = target
    s100 = sys.modules.get("flash_rt.hardware.blackwell.hybrid_sm100")
    if s100 is not None:   # the shared rows GEMM throughout: the cluster kernel's BF16 products have other bits
        monkeypatch.setattr(s100, "UMMA_CLUSTER", s100.UMMA_CLUSTER & ~4)
    w = _weights(hy, scaled)
    calls = []
    real = hy.call
    monkeypatch.setattr(hy, "call", lambda name, *a: (calls.append(name), real(name, *a))[1])
    lin = dataclasses.replace(make(w).opt.linear, rows_silu=0, rows_swiglu=0)   # (whatever the environment sets)
    outs = []
    for kw in ({}, dict(rows_silu=4), dict(rows_silu=16), dict(rows_swiglu=4), dict(rows_swiglu=16),
               dict(rows_silu=16, rows_swiglu=1)):
        dec = make(w, linear=dataclasses.replace(lin, **kw))
        n = max(kw.values(), default=0)
        seq = []
        for R in (1, 2, 3, 4, 8, 9, 12, 16):
            calls.clear()
            seq += _run(dec, (40, R, 1))          # 40 rows: the activation kernel; R and 1 rows: inside up to n rows
            assert sum(k.startswith("frt_hy_silu_mul") for k in calls) == 4 * (1 + (R > n) + (n == 0))
        gen = torch.Generator(device="cuda").manual_seed(4)
        dec.h[:16] = torch.randn(16, 4096, device="cuda", generator=gen).to(BF16)
        dec.run(dec.rows(16, hy.PEEK))
        seq.append(dec.h[:16].clone())
        dec.run(dec.fold(torch.tensor([5], dtype=torch.int32, device="cuda")))
        torch.cuda.synchronize()
        outs.append(seq + [dec.conv_state.clone(), dec.rec_state.clone()])
    for o in outs[1:]:
        _same(outs[0], o)


def test_packed_gates(target):
    """The DeltaNet's a | b projection packed with q k v | z (weights_rtx.bf16_ab_packed): the decoder runs on it, and its
    first rows move by rounding only -- a and b take other partial sums, nothing else does
    (tests/test_hybrid_bf16_ab_packed.py)."""
    hy, make = target
    outs = [_run(make(_weights(hy, ab_packed=p)), (917, 1, 3, 1)) for p in (False, True)]
    for i, (x, y) in enumerate(zip(*outs)):
        assert bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all())
        cos = torch.nn.functional.cosine_similarity(x.double().flatten(), y.double().flatten(), dim=0)
        assert float(cos) > 0.999, f"part {i}: cosine {float(cos)}"
