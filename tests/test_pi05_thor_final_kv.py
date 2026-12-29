"""Final projection guards and direct output checks for Pi0.5 on Thor."""
from pathlib import Path
import runpy
from unittest.mock import Mock

import pytest


pipeline = runpy.run_path(str(
    Path(__file__).resolve().parents[1] / "flash_rt/models/pi05/pipeline_thor_fp4.py"
))


@pytest.mark.parametrize("rows", [526, 782])
@pytest.mark.parametrize("horizon", [10, 50])
def test_final_kv_guard(rows, horizon):
    dims = dict(Se=rows, total_keys=rows + horizon, D=2048, NH=8, HD=256, L=18)
    scratch = {"rowops_v5": 7}
    enabled = pipeline["_final_kv_only"]
    assert not enabled(dims, {}, scratch, {})
    dims["final_kv_only"] = True
    assert enabled(dims, {}, scratch, {16: {"qkv": {}}})
    for overrides in (dict(D=1024), dict(Se=270, total_keys=280), dict(HD=128),
                      dict(NH=4), dict(L=17), dict(total_keys=rows + 11)):
        assert not enabled({**dims, **overrides}, {}, scratch, {})
    for name in ("qkv_swap", "qkv_lt"):
        assert not enabled(dims, {}, {name: True}, {})
    for name in ("Kc8", "Vc8"):
        assert not enabled(dims, {name: 1}, scratch, {})
    assert not enabled(dims, {}, scratch, {17: {"qkv": {}}})


def test_projection_window():
    project = pipeline["_qkv_projection"]
    base = 0x100000
    assert project(base, False) == (base, 2048, 2560)
    ptr, q, stride = project(base, True)
    assert (ptr, q, stride) == (base + 2048 * 2048, 0, 512)
    assert ptr + stride * 2048 == base + 2560 * 2048


@pytest.mark.parametrize("rows,compact", [(526, True), (782, True), (270, False), (526, False)])
def test_encoder_launches(rows, compact):
    """Check all call sites without loading weights or launching the extension."""
    kernels, fp4 = Mock(), Mock()
    kernels.cutlass_fp8_sq.return_value = 0
    kernels.qkv_split_rope_kvcache_fp16_vec.return_value = 0
    fp4.pi05_l2_touch_fork.return_value = 0
    dims = dict(Se=rows, total_keys=rows + 10, D=2048, H=16384, NH=8, HD=256, L=18,
                enc_l2_touch=1, enc_l2_touch_mask=1, final_kv_only=compact)
    names = "x x_fp8 qkv logits attn_out o_fp8 gate hid_fp8 fg ctx l2_touch_sink"
    bufs = {name: index for index, name in enumerate(names.split(), 1)}
    weights = dict(act_scales=16, alpha_host=[1.0] * 72, rope=32, Kc=48, Vc=64,
                   qkv_w_bytes=[2560 * 2048] * 18,
                   qkv_w=[(i + 1) << 24 for i in range(18)],
                   o_w=[80] * 18, gate_w=[96] * 18, down_w=[112] * 18)
    pipeline["encoder_forward_with_fp4_subset"](
        None, kernels, fp4, bufs, weights, dims, stream=7, fp4_scratch={"rowops_v5": 0}
    )
    projections = [c.args for c in kernels.cutlass_fp8_sq.call_args_list
                   if c.args[2] == bufs["qkv"]]
    splits = kernels.qkv_split_rope_kvcache_fp16_vec.call_args_list
    assert len(projections) == len(splits) == 18
    assert kernels.attention_qkv_fp16.call_count == 17
    for layer in range(18):
        short = compact and layer == 17
        width = 512 if short else 2560
        ptr = weights["qkv_w"][layer] + (2048 * 2048 if short else 0)
        assert projections[layer][1:6] == (ptr, bufs["qkv"], rows, width, 2048)
        assert splits[layer].args[5:] == (
            rows, width - 512, 256, 256, width, layer * (rows + 10) * 256, 256, 7
        )
    assert fp4.pi05_l2_touch_fork.call_args.args[0] == [(ptr, width * 2048)]


@pytest.mark.parametrize("rows", [526, 782])
def test_final_kv_thor(rows):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0):
        pytest.skip("Requires Thor SM110")
    from flash_rt import flash_rt_pi05_thor as ext

    rng = torch.Generator(device="cuda").manual_seed(42)
    def weight(n):
        return torch.randn(n, 2048, device="cuda", generator=rng).to(torch.float8_e4m3fn)

    x, w = weight(rows), weight(2560)
    kwargs = dict(dtype=torch.float16, device="cuda")
    full = torch.empty((rows, 2560), **kwargs)
    compact = torch.full((rows + 1, 512), 33.0, **kwargs)
    rope = torch.randn(rows, 256, generator=rng, **kwargs)
    keys = rows + 10
    stream = torch.cuda.current_stream().cuda_stream

    def project(out, compact_kv):
        ptr, q, width = pipeline["_qkv_projection"](w.data_ptr(), compact_kv)
        assert ext.pi05_cutlass_fp8_sq(
            x.data_ptr(), ptr, out.data_ptr(), rows, width, 2048, 1.0, 0.0, stream
        ) == 0
        query = torch.full((rows, 2048), 33.0, **kwargs)
        k = torch.full((18, keys, 256), 33.0, **kwargs)
        v = torch.full_like(k, 33.0)
        assert ext.pi05_qkv_split_rope_kvcache_fp16_vec(
            out.data_ptr(), rope.data_ptr(), query.data_ptr(), k.data_ptr(), v.data_ptr(),
            rows, q, 256, 256, width, 17 * keys * 256, 256, stream
        ) == 0
        return k, v, query

    ref_k, ref_v, _ = project(full, False)
    k, v, query = project(compact, True)
    for a, b in ((compact[:-1], full[:, 2048:]), (k, ref_k), (v, ref_v)):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert (compact[-1] == 33.0).all() and (query == 33.0).all()
    for t in (k, v):
        assert (t[:17] == 33.0).all() and (t[17, rows:] == 33.0).all()
