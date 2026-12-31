"""Schedule contracts and fixed-shape parity for the Pi0.5 Thor kernels."""
from pathlib import Path
import runpy

import pytest


schedule = runpy.run_path(str(
    Path(__file__).resolve().parents[1] / "flash_rt/models/pi05/thor_schedule.py"
))


@pytest.mark.parametrize("rows", [526, 782])
def test_prefetch_consumer_and_cache_pitch(rows):
    spans = {"qw": (1310720, 163840), "ow": (1048576, 131072),
             "gwil": (4194304, 524288), "dw": (2097152, 262144)}
    weights = dict(fp4_bytes=spans, sa=1 << 32, sf=2 << 32, Kc=3 << 32, Vc=4 << 32)
    for index, key in enumerate(spans):
        for j, kind in enumerate(("fp4", "sfb")):
            weights[key + "_" + kind] = [((5 + 2*index + j) << 32) + (i << 24)
                                          for i in range(18)]
    units = [unit for step in range(10)
             for unit in schedule["prefetch_units"](weights, rows, step)]
    assert len(units) == 180 and units[-1] == []
    for index, unit in enumerate(units[:-1], 1):
        assert len(unit) == 12
        layer = index % 18
        for pos, key in ((0, "sa"), (7, "sf")):
            assert unit[pos] == (weights[key] + index * 61440, 61440)
        for pos, key in ((3, "Kc"), (4, "Vc")):
            start = weights[key] + layer * (rows + 10) * 512
            assert unit[pos] == (start, rows * 512)
        for pos, key in ((1, "qw"), (5, "ow"), (8, "gwil"), (10, "dw")):
            assert unit[pos] == (weights[key + "_fp4"][layer], spans[key][0])
            assert unit[pos+1] == (weights[key + "_sfb"][layer], spans[key][1])


@pytest.fixture
def device():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0):
        pytest.skip("Requires Thor SM110")
    from flash_rt import flash_rt_pi05_thor as ext

    return torch, ext, torch.cuda.current_stream().cuda_stream


def test_decoder_nine_pairs(device):
    torch, ext, stream = device
    rng = torch.Generator(device="cuda").manual_seed(708)

    def packed(m):
        return (torch.randint(0, 256, (m, 512), device="cuda", dtype=torch.uint8, generator=rng),
                torch.full((max(m, 128), 64), 0x20, dtype=torch.uint8, device="cuda"))

    x, sx = packed(10)
    w, sw = packed(2560)
    args = [t.data_ptr() for t in (x, sx, w, sw)]
    ref = torch.empty((10, 2560), device="cuda", dtype=torch.float16)
    actual = torch.full((11, 2560), 17., device="cuda", dtype=torch.float16)
    ext.pi05_set_pdl(True)
    assert ext.pi05_cutlass_fp4_gemm_variant(
        28, *args, ref.data_ptr(), 10, 2560, 1024, 1., 0., stream) == 0
    ext.pi05_qkv_nine(*args, actual.data_ptr(), stream)
    assert (actual[10] == 17.).all()
    assert torch.equal(actual[:10].view(torch.int16), ref.view(torch.int16))


def test_reject_unknown_rows(device):
    _, ext, stream = device
    with pytest.raises(ValueError, match="782 rows"):
        ext.pi05_mixed_gu(527, 0, 0, 0, 0, 0, 0, 0, stream)


@pytest.mark.parametrize("rows", [526, 560, 712, 782])
def test_encoder_compact_store(device, rows):
    torch, ext, stream = device
    rng = torch.Generator(device="cuda").manual_seed(526)
    pitch = (rows + 127) // 128 * 128

    def packed(n):
        return (torch.randint(0, 256, (n, 1024), device="cuda", dtype=torch.uint8, generator=rng),
                torch.full((n, 128), 0x18, device="cuda", dtype=torch.uint8))

    x, sx = packed(pitch)
    w, sw = packed(32768)
    dummy = torch.empty((rows, 16384), device="cuda", dtype=torch.uint8)
    args = [t.data_ptr() for t in (x, sx, w, sw, dummy)]
    ref = torch.full((pitch+1, 8192), 17, device="cuda", dtype=torch.uint8)
    scales = torch.full((pitch+1, 1024), 17, device="cuda", dtype=torch.uint8)
    result, sf = ref.clone(), scales.clone()
    ext.pi05_set_pdl(True)
    assert ext.pi05_cutlass_fp4_gemm_geglu_il_hw_nod(
        *args, ref.data_ptr(), scales.data_ptr(), rows, 32768, 2048, stream) == 0
    for _ in range(2):
        result.fill_(17)
        sf.fill_(17)
        ext.pi05_mixed_gu(rows, *args, result.data_ptr(), sf.data_ptr(), stream)
        assert (result[rows:] == 17).all() and (sf[pitch] == 17).all()
        assert torch.equal(result, ref)
        assert torch.equal(sf, scales)


@pytest.mark.parametrize("keys", [536, 792])
def test_decoder_attention(device, keys):
    torch, ext, stream = device
    rng = torch.Generator(device="cuda").manual_seed(114)
    def tensor(n):
        return torch.randn(n, 256, device="cuda", dtype=torch.float16, generator=rng)

    q, k, v = tensor(80), tensor(keys), tensor(keys)
    scores = torch.empty((81, keys), device="cuda", dtype=torch.float16)
    scores[-1].fill_(17)
    expected = torch.softmax((q.float() @ k.float().T * 0.0625).half().float(), dim=-1)
    expected = (expected.half().float() @ v.float()).half()
    plan = ext.pi05_attention_plan()
    for _ in range(2):
        out = q.clone()
        ext.pi05_decoder_attention(plan, out.data_ptr(), k.data_ptr(), v.data_ptr(),
                                    scores.data_ptr(), keys, stream)
        torch.testing.assert_close(out, expected, rtol=0.002, atol=0.0005)
        assert (scores[-1] == 17).all()


def test_quantize_v2(device):
    torch, ext, stream = device
    x = torch.linspace(-600, 600, 8192, device="cuda", dtype=torch.float16)
    y = torch.empty_like(x, dtype=torch.uint8)
    unit = torch.ones(1, device="cuda", dtype=torch.float32)
    assert ext.pi05_quantize_fp8_v2(x.data_ptr(), y.data_ptr(), unit.data_ptr(), x.numel(), stream) == 0
    expected = x.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(y, expected)


def test_preloaded_action_head_matches_serial(device):
    torch, ext, stream = device
    rng = torch.Generator(device="cuda").manual_seed(901)
    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=rng, dtype=torch.float16)
    x, style, w, bias, noise = rand(10, 1024), rand(10, 3072), rand(1024, 32), rand(32), rand(10, 32)

    def run(preload):
        xn, gate, result = torch.empty_like(x), torch.empty_like(x), noise.clone()
        args = [t.data_ptr() for t in (x, style, xn, gate, w, bias, result)]
        if preload:
            ext.pi05_action_out_10x1024(*args, -0.1, stream)
        else:
            assert ext.pi05_adarms_action_out_fp16(*args, 10, 1024, 32, -0.1, stream) == 0
        return xn, gate, result

    for expected, actual in zip(run(False), run(True)):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("rows", [526, 782])
@pytest.mark.parametrize("horizon", [10, 50])
def test_schedule_replay_on_caller_stream(device, rows, horizon):
    import numpy as np
    from flash_rt.models.pi05.thor_schedule import ThorSchedule

    torch, _, _ = device
    plan = ThorSchedule(rows, horizon)
    assert (plan.decoder is None) == (horizon == 50)
    schedule = plan.replay_io
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        noise = torch.empty((horizon, 32), dtype=torch.float16, device="cuda")
        graph = torch.cuda.CUDAGraph()
        noise.zero_()
        noise.neg_()
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            noise.neg_()
        values = np.arange(horizon * 32, dtype=np.float16).reshape(horizon, 32)
        schedule.replay(graph, noise, values)
        first = schedule.actions()
        schedule.replay(graph, noise, -values)
        second = schedule.actions()

    assert first.dtype == second.dtype == np.float32
    np.testing.assert_array_equal(first, -values)
    np.testing.assert_array_equal(second, values)
    assert not np.shares_memory(first, second)


@pytest.mark.parametrize("rows", [10, 50])
def test_resident_gu_tile_ownership(device, rows):
    """Check all four visits, including the ten CTAs with a final tile."""
    torch, ext, stream = device
    kw = {"device": "cuda", "dtype": torch.uint8}
    # Packed E2M1 ones with E4M3 scales 1/32 give a dot product of 1.
    # Negate Up on alternating visits to expose swapped ring stages.
    x = torch.full((rows, 512), 0x22, **kw)
    w = torch.full((8192, 512), 0x22, **kw)
    weights = w.view(64, 128, 512)
    weights[18:36, 1::2] = 0xAA
    weights[54:, 1::2] = 0xAA
    sx = torch.full((128, 64), 0x10, **kw)
    sw = torch.full((8192, 64), 0x10, **kw)
    packed = torch.full((rows + 1, 64, 32), 0x55, **kw)
    scales = torch.full((65, 32, 4, 4), 0x55, **kw)
    ext.pi05_resident_gu(*(t.data_ptr() for t in (x, sx, w, sw, packed, scales)), stream, rows)

    # GELU(1) / 6 rounds to 0.140625. Its normalized magnitude rounds to 6.
    assert (packed[:rows, :18] == 0x77).all()
    assert (packed[:rows, 18:36] == 0xFF).all()
    assert (packed[:rows, 36:54] == 0x77).all()
    assert (packed[:rows, 54:] == 0xFF).all()
    assert (packed[rows] == 0x55).all()
    expected = torch.full_like(scales, 0x55)
    for row in range(rows):
        expected[:64, row % 32, row // 32, :] = 0x21
    assert torch.equal(scales, expected)
