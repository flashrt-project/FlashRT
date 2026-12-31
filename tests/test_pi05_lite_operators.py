"""Numerical tests for Pi0.5 Lite on SM120, independent of graph capture.

The selector and projection tests check the *bytes* that move, including the scales, physical positions, and padding.
The narrow FFN tests decode the new layouts and compute in FP64 on what is actually stored. Compact attention uses the
same arithmetic as the uncompressed kernels, so its results must match bit for bit. The single-term expert is checked
against the original 17-unit kernel with zero-weight units inserted before its own keys. Optional checkpoint tests use
the first channels of real layers 0 and 16 to exercise the layouts. Policy accuracy requires a separate replay.
"""
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from flash_rt.frontends.torch import _pi05_fused_nvfp4_weights as W
from flash_rt.models.pi05 import pipeline_rtx_fused_nvfp4 as P
from flash_rt.models.pi05 import pipeline_rtx_fused_lite as A

CHECKPOINT = os.environ.get("PI05_LIBERO_PYTORCH_CHECKPOINT")
E2M1 = (0., 0.5, 1., 1.5, 2., 3., 4., 6.)
RECORD = 2 * P.WEIGHT_UNIT + 32 * P.HEAD + 64


@pytest.fixture(scope="module")
def kernels():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    fvk = pytest.importorskip("flash_rt.flash_rt_kernels")
    if not hasattr(fvk, "pi05_fused_nvfp4_kernels"):
        pytest.skip("build with FLASHRT_ENABLE_PI05_FUSED_NVFP4")
    torch.zeros(1, device="cuda")
    return A.load_kernels()


def _run(kernel, grid=None, **args):
    ptrs = {k: v.data_ptr() if torch.is_tensor(v) else v for k, v in args.items()}
    kernel.launch(torch.cuda.current_stream().cuda_stream, grid=grid, **ptrs)
    torch.cuda.synchronize()


def _random(*shape, seed=0, scale=1.):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, generator=g, device="cuda", dtype=torch.float32) * scale


def _bytes(n, fill=0x55):
    return torch.full((n,), fill, device="cuda", dtype=torch.uint8)


def _panels(x):
    return W._by_rows(x).half().contiguous()


def _rows(x, rows, n):
    return x.view(n // 16, -1, 8, 4, 2, 2, 2).permute(1, 4, 2, 0, 5, 3, 6).reshape(-1, n)[:rows]


def _squares(x, tiles):
    sums = (x.double().square().sum(-1) * 2**20).round().long()
    return F.pad(sums, (0, tiles * 16 - len(x))).contiguous()


def _numbers(packed, scales):
    c = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    values = torch.tensor(E2M1, dtype=torch.float64, device=c.device)
    return values[(c & 7).long()] * torch.where(c >= 8, -1., 1.) * W._scale_values(scales).repeat_interleave(16, -1)


def _decode(units, rows, k):
    """The activation layout is distinct from the weight layout, even for square matrices."""
    u = units.view(k // 128, -1, 2, 576)
    c = u[..., :512].reshape(k // 128, -1, 2, 2, 16, 16).permute(1, 4, 0, 2, 3, 5).reshape(-1, k // 2)
    s = u[..., 512:].reshape(k // 128, -1, 2, 16, 4).permute(1, 3, 0, 2, 4).reshape(-1, k // 16)
    return _numbers(c[:rows], s[:rows])


def _weight(packed, unit, k):
    """Undo the two different lane permutations in wide_weight, then include its global multiplier."""
    u = packed.view(k // 128, -1, 2, 1152)
    c = u[..., :1024].reshape(k // 128, -1, 2, 2, 8, 4, 2, 2, 4)
    c = c.permute(1, 3, 6, 4, 0, 2, 7, 5, 8).reshape(-1, k // 2)
    s = u[..., 1024:].reshape(k // 128, -1, 2, 8, 4, 4).permute(1, 4, 3, 0, 2, 5).reshape(-1, k // 16)
    return _numbers(c, s) * unit


def _operand(x):
    """Pack independently. The wide activation kernels round the block maximum to BF16 before computing the scale."""
    rows, k = x.shape
    tiles = (rows + 15) // 16
    blocks = F.pad(x.float(), (0, 0, 0, tiles * 16 - rows)).view(tiles * 16, k // 16, 16)
    scale = W._scale_codes(blocks.abs().amax(-1).bfloat16().float() / 6)
    by = W._scale_values(scale)[..., None]
    v = torch.where(by > 0, blocks / by.clamp_min(1e-30), 0.).clamp(-6, 6)
    a = v.abs()
    codes = torch.where(a < 2, (a * 2).round(), torch.where(a < 4, a.round() + 2, (a / 2).round() + 4)).byte()
    codes |= (v < 0).byte() << 3
    codes = codes.view(tiles, 16, k // 128, 2, 2, 32)
    two = (codes[..., 0::2] | codes[..., 1::2] << 4).permute(2, 0, 3, 4, 1, 5)
    s = scale.view(tiles, 16, k // 128, 2, 4).permute(2, 0, 3, 1, 4)
    return torch.cat([two.flatten(3), s.flatten(3)], -1).contiguous()


def _check_rounding(got, exact, agreement=0.96, ratio=1.02):
    """Bound both the count of changed codes and the extra error vs exact arithmetic followed by NVFP4 rounding."""
    want = _decode(_operand(exact), *exact.shape)
    same = float((got == want).double().mean())
    relative = float((got - exact).norm() / (want - exact).norm())
    assert same > agreement and relative < ratio, (same, relative)


@pytest.mark.parametrize("view", [0, 1])
def test_v24_direction(kernels, view):
    x = _random(512, 1152, seed=1, scale=3.).half()
    direction = _random(1152, seed=view + 2)
    scores = torch.full((512 + 16,), -7., device="cuda")
    _run(kernels["lite_row_scores_1152"], residual=_panels(x), squares=_squares(x * 8, 32),
         direction=W._by_columns(direction).contiguous(), eps=P.EPS, scores=scores, first_tile=16 * view, all_tiles=32)
    expected = (x.double() @ direction.double()) / ((8 * x.double()).square().mean(-1) + P.EPS).sqrt()
    mine = slice(256 * view, 256 * view + 256)
    assert (scores[mine] - expected[mine]).abs().max() < 2e-5 * expected[mine].abs().max()
    assert (scores[:mine.start] == -7).all() and (scores[mine.stop:] == -7).all()


@pytest.mark.parametrize("words", [1, 13, 16, 17, 149, 157, 200])
@pytest.mark.parametrize("case", ["ties", "equal", "nonfinite", "overflow"])
def test_choice(kernels, words, case):
    """Equal scores prefer lower indices within a view and in the merged order, including at the two cutoffs."""
    scores = np.random.default_rng(words).integers(-40, 40, 512).astype(np.float32) / 8
    bias = 0.375
    if case == "equal":
        scores.fill(1.)
        bias = 0.
    elif case == "nonfinite":
        scores[:256] = np.nan
        scores[256::2], scores[257::4] = np.inf, -np.inf
    elif case == "overflow":
        scores[::3] = np.finfo(np.float32).max
        bias = float(np.finfo(np.float32).max)
    kept = torch.full((512,), -99, dtype=torch.int32, device="cuda")
    _run(kernels["lite_row_choice"], scores=torch.from_numpy(scores).cuda(), kept=kept, keep_first=96,
         keep_second=160, bias=bias, words=words)
    scores[~np.isfinite(scores)] = -np.inf
    chosen = []
    for view, count in enumerate((96, 160)):
        chosen += sorted(range(view * 256, (view + 1) * 256), key=lambda i: (-scores[i], i))[:count]
    with np.errstate(over="ignore"):
        scores[256:] = np.minimum(scores[256:] + np.float32(bias), np.finfo(np.float32).max)
    want = sorted(chosen, key=lambda i: (scores[i], i)) + list(range(512, 512 + words))
    want += [-1] * (-len(want) % 16)
    assert kept[:len(want)].tolist() == want and (kept[len(want):] == -99).all()


@pytest.mark.parametrize("words", [1, 13, 17, 149, 200])
def test_compaction_and_projection(kernels, words):
    """Project 512 then gather, or move 256 packed rows then project. The text region must remain untouched."""
    tiles, full = (256 + words + 15) // 16, (512 + words + 15) // 16
    r = np.random.default_rng(words)
    ids = np.concatenate([r.choice(256, 96, replace=False), r.choice(256, 160, replace=False) + 256])
    r.shuffle(ids)
    keep = torch.from_numpy(np.concatenate([ids, np.arange(512, 512 + words)])).cuda()
    kept = F.pad(keep.int(), (0, tiles * 16 - len(keep)), value=-1)
    turns = torch.stack(W.rope(512 + words, 0, "cuda"), -1).flatten(-2)
    out = _bytes(tiles * 16 * 512 + 64)
    _run(kernels["lite_row_turns"], (tiles, 1, 1), kept=kept, turns=_panels(turns),
         output=out, all_tiles=full, output_tiles=tiles)
    assert torch.equal(out[:-64].view(torch.float16), _panels(turns[keep]).flatten()) and (out[-64:] == 0x55).all()

    x = _random(512, 1152, seed=4, scale=3.)
    packed, sums = _operand(x * 60), _squares(x, 32)
    moved, compact_sums = _bytes(9 * 16 * 1152 + 64), _bytes(256 * 8 + 64)
    _run(kernels["lite_operand_move"], (16, 1, 1), kept=kept, operand=packed, squares=sums, operand_out=moved,
         squares_out=compact_sums, stages=9, all_tiles=32, output_tiles=16)
    assert torch.equal(moved[:-64], _operand(x[keep[:256]] * 60).flatten())
    assert torch.equal(compact_sums[:-64].view(torch.int64), sums[keep[:256]])
    assert (moved[-64:] == 0x55).all() and (compact_sums[-64:] == 0x55).all()

    weight, unit = W.wide_weight(_random(2048, 1152, seed=5, scale=1152**-0.5))
    constants = W._by_columns(0.3 * _random(2048, seed=6)).contiguous()
    scale = W._by_columns(1 + 0.2 * _random(2048, seed=7)).contiguous() * 8
    projected = []
    for name, n, stride, source, stats in (("vision_end", 32, full, packed, sums), ("lite_vision_end", 16, tiles, moved, compact_sums)):
        residual, operand = _bytes(128 * stride * 512), _bytes(16 * stride * 1152)
        total = torch.zeros(stride * 16, device="cuda", dtype=torch.int64)
        _run(kernels[name], (128, 1, 1), input=source, weight=weight, gain=unit * 0.1, input_squares=stats, eps=P.EPS,
             constants=constants, residual=residual, scale=scale, output=operand, squares=total, tiles=n,
             all_tiles=n, output_tiles=stride)
        assert (residual.view(128, stride, -1)[:, n:] == 0x55).all()
        assert (operand.view(16, stride, -1)[:, n:] == 0x55).all() and not total[16 * n:].any()
        projected.append((_rows(residual.view(torch.float16), 16 * n, 2048), _decode(operand, 16 * n, 2048), total[:16 * n]))
    for original, compact in zip(*projected):
        assert torch.equal(original[keep[:256]], compact)


def _ffn_case(kernels, words, channels, layer=None):
    layout = A.Layout(words)
    rows, tiles = layout.rows, layout.tiles
    shape = A.Ffn(channels, tiles)
    t, _, passes = shape.up
    residual = _random(rows, 2048, seed=7, scale=4.)
    op = _operand(_random(rows, 2048, seed=rows, scale=20.))
    if layer is None:
        gate_up = _random(2 * channels, 2048, seed=6, scale=2048**-0.5)
        down = _random(2048, channels, seed=5, scale=channels**-0.5)
    else:
        gate_up = W._in_turns(layer["gate"][:channels], layer["up"][:channels])
        down = layer["down"][:, :channels].contiguous()
    packed, unit = W.wide_weight(gate_up)
    hidden = _bytes(tiles * channels // 128 * 1152 + 256)
    counts = torch.full((256,), 99, dtype=torch.int32, device="cuda")
    plan = torch.tensor(shape.plan(), dtype=torch.int64, device="cuda").to(torch.uint32)
    _run(kernels[f"lite_ffn_up_{t}"], (shape.blocks, 1, 1), input=op, weight=packed, alpha=unit * 0.05,
         alpha_up=unit * 0.05 * 8, input_squares=_squares(residual, 48), eps=P.EPS, output=hidden, plan=plan,
         all_tiles=tiles, passes=passes, clear_counts=counts, all_groups=channels // 16)
    assert (counts == 0).all() and (hidden[-256:] == 0x55).all()
    both = _weight(packed, unit, 2048).view(-1, 2, 8, 2048)
    x = _decode(op, rows, 2048)
    norm = (residual.double().square().mean(-1, keepdim=True) + P.EPS).rsqrt().half().double()
    gate, up = (x @ both[:, i].reshape(-1, 2048).T * norm * 0.05 for i in range(2))
    got = _decode(hidden[:-256], rows, channels)
    _check_rounding(got, F.gelu(gate, approximate="tanh") * up * 8)
    del gate, up, both, packed

    second, unit = W.wide_weight(down)
    panel = _panels(residual)
    by = 8 * (1 + 0.2 * _random(2048, seed=8))
    out = _bytes(tiles * 16 * 1152 + 256)
    sums = torch.zeros(tiles * 16 + 8, dtype=torch.int64, device="cuda")
    parts = _bytes(7 * tiles * 64 * 512 + 256)
    _run(kernels[layout.down], input=hidden, weight=second, gain=unit * 0.3, parts=parts, counts=counts,
         residual=panel, scale=W._by_columns(by).contiguous(), output=out, squares=sums,
         all_tiles=tiles, stages=channels // 128, first_tile=0)
    delta = got @ _weight(second, unit, channels).T * 0.3
    exact = residual.half().double() + delta
    # Split-K communicates partial sums in seven bits. Compare with the full double-precision sum before NVFP4 rounding.
    new = _rows(panel, rows, 2048).double()
    assert (new - exact).norm() < 0.02 * delta.norm() + 0.002 * exact.norm()
    _check_rounding(_decode(out[:-256], rows, 2048), new * by)
    assert ((sums[:rows] - _squares(8 * new, tiles)[:rows]).abs() < 2e-3 * sums[:rows]).all()
    assert (out[-256:] == 0x55).all() and (parts[-256:] == 0x55).all() and not sums[16 * tiles:].any()


@pytest.mark.parametrize("words,channels", [(13, 16128), (17, 3072), (49, 3072), (65, 16128), (96, 16128),
                                           (97, 3072), (129, 3072), (149, 16128), (157, 3072), (200, 16128)])
def test_narrow_ffn(kernels, words, channels):
    _ffn_case(kernels, words, channels)


@pytest.mark.skipif(not CHECKPOINT, reason="set PI05_LIBERO_PYTORCH_CHECKPOINT to the converted checkpoint directory")
@pytest.mark.parametrize("i,channels", [(0, 16128), (16, 3072)])
def test_checkpoint_ffn_layout(kernels, i, channels):
    checkpoint = W.Checkpoint(Path(CHECKPOINT) / "model.safetensors", "cuda")
    _ffn_case(kernels, 13, channels, checkpoint.language_layer(i))



def _record_values(records, rows):
    """Decode the NVFP4 keys and per-panel INT8 values in a prefix record, independent of the expert conversion."""
    r = records[:((rows + 31) // 32) * RECORD].view(-1, RECORD)
    key = torch.arange(32, device=r.device)[:, None]
    q, piece, pair = key % 8, (key // 8) % 2, key // 16
    col = torch.arange(0, 256, 2, device=r.device)[None]
    unit, block = (col // 64) * 1152, (col // 16) % 4
    offset = unit + pair * 512 + (q * 4 + 2 * (block % 2) + (col // 8) % 2) * 16
    packed = r[:, offset + piece * 8 + (block // 2) * 4 + (col % 8) // 2]
    scale = r[:, (unit + 1024 + q * 16 + (pair * 2 + piece) * 4 + block)[:, ::8]]
    keys = _numbers(packed, scale).reshape(-1, 256)[:rows]
    col = torch.arange(256, device=r.device)[None]
    offset = 4608 + col * 32 + (2 * (q // 2) + pair) * 4 + piece * 2 + (q % 2)
    scale = r[:, 12800:].contiguous().view(torch.float32).double().repeat_interleave(16, dim=-1)
    values = r.view(torch.int8)[:, offset] * scale[:, None, :]
    return keys, values.reshape(-1, 256)[:rows]


def _attention_reference(kernels, layout, query, records, got):
    rows, steps = layout.rows, layout.steps
    key, value = _record_values(records, rows)
    q = _decode(query, rows, 2048).view(rows, 8, 256)
    mixed = (torch.einsum("ihd,jd->hij", q, key) * (4 / 16 / 60 / 60)).softmax(-1)
    exact = torch.einsum("hij,jd->ihd", mixed, value).flatten(1) * 30
    _check_rounding(_decode(got, rows, 2048), exact, agreement=0.9, ratio=1.05)

    # Only the physical number of 32-row groups fits here. Verify both layouts and their different INT8 scales.
    k, v = (_bytes(steps * 32 * 256 + 64) for _ in range(2))
    ks, vs = (torch.full((steps * 32 + 16,), -99., device="cuda") for _ in range(2))
    gain = torch.tensor([0.5], device="cuda")
    _run(kernels["prefix_keys_values"], (steps, 1, 1), records=records, layer_bytes=layout.layer_records,
         gains=gain, keys=k, key_scale=ks, values=v, value_scale=vs)
    assert (k[-64:] == 0x55).all() and (v[-64:] == 0x55).all()
    assert (ks[-16:] == -99.).all() and (vs[-16:] == -99.).all()
    kc = k[:-64].view(torch.int8).view(steps * 4, 8, 8, 4, 2, 4).permute(0, 2, 1, 4, 3, 5).reshape(-1, 256)
    vc = v[:-64].view(torch.int8).view(32, steps, 8, 4, 2, 4).permute(1, 4, 3, 5, 0, 2).reshape(-1, 256)
    for codes, scales, expected in ((kc, ks, key * 0.5), (vc, vs, value)):
        step = scales[:rows, None].double()
        assert (step > 0).all() and ((codes[:rows] * step - expected).abs() <= 0.501 * step).all()


@pytest.fixture(scope="module")
def attention_weights():
    return [W.wide_weight(_random(n, 2048, seed=n, scale=2048**-0.5)) for n in (2560, 2048)]


@pytest.mark.parametrize("words", [1, 13, 16, 17, 32, 33, 64, 65, 128, 129, 144, 145, 149, 157, 192, 193, 200])
@pytest.mark.parametrize("qkv_tiles", [2, 4])
def test_compact_layer(kernels, attention_weights, words, qkv_tiles):
    """Check full and KV-only QKV, attention and output against the unmodified kernels on the identical compact input."""
    layout = A.Layout(words, qkv_tiles=qkv_tiles)
    rows, tiles = layout.rows, layout.tiles
    (qkv, uq), (output, uo) = attention_weights
    x = _random(rows, 2048, seed=words, scale=4.)
    indices = torch.cat((torch.arange(0, 512, 2, device="cuda"), torch.arange(512, 512 + words, device="cuda")))
    turns = _panels(torch.stack(W.rope(512 + words, 0, "cuda"), -1).flatten(-2)[indices])
    clear = torch.ones(tiles * 16 + 8, device="cuda", dtype=torch.int64)
    # Match Weights.arguments: compensate for the QKV input gain before applying the query/key output gains.
    # Omitting the division inflates logits 3600x and saturates the kernel's exponent (the sum would overflow).
    args = {"input": _operand(x * 60), "weight": qkv, "alpha": uq / 60, "input_squares": _squares(x, tiles + 8), "eps": P.EPS,
            "turns": turns, "query_gain": 60., "key_gain": 60., "all_tiles": tiles, "clear_sums_of": clear}
    qkv_results = []
    for name, grid, more in (("prefix_qkv_6x4", (20 * ((tiles + 5) // 6), 1, 1), {}),
                             (layout.qkv, layout.grids[layout.qkv], {"first_tile": 0}),
                             (layout.kv, layout.grids[layout.kv], {"first_tile": 0})):
        clear.fill_(1)
        query, records = _bytes(16 * tiles * 1152 + 64), _bytes(A.LAYER_RECORDS + 64, fill=0)
        if name != "prefix_qkv_6x4" and tiles % 2:
            start = (layout.steps - 1) * RECORD
            records[start + 4608:start + 12800].view(-1, 2, 4)[:, 1, :].fill_(0x55)
        _run(kernels[name], grid, **args, queries=query, records=records, first_strip=32 if name == layout.kv else 0, **more)
        assert (query[-64:] == 0x55).all() and not records[layout.steps * RECORD:].any()
        assert not clear[:-8].any() and (clear[-8:] == 1).all()
        qkv_results.append((query, records))
    q, kv = qkv_results[0]
    assert torch.equal(q, qkv_results[1][0]) and (qkv_results[2][0] == 0x55).all()
    # Odd tile counts leave 16 rows of the final V tile without a corresponding operand. The full-width kernel may
    # write arbitrary bytes there. Compare every K byte and every V scale, even for the partial last 32-row group.
    def live(record):
        if tiles % 2 == 0:
            return record
        record = record.clone()
        start = (layout.steps - 1) * RECORD
        record[start + 4608:start + 12800].view(-1, 2, 4)[:, 1, :].zero_()
        return record

    # Both compact kernels must actively zero the otherwise unused half before taking the shared scale.
    expected_record = live(kv)
    assert torch.equal(expected_record, qkv_results[1][1]) and torch.equal(expected_record, qkv_results[2][1])
    outputs = []
    compact = {"first_tile": 0, "first_key": 0, "leave": (tiles + 3) // 4 - 2}
    for name, more in (("prefix_attention", {}), ("lite_attention", compact)):
        clear.fill_(1)
        out = _bytes(16 * tiles * 1152 + 64)
        actual = kv if name == "prefix_attention" else qkv_results[1][1]
        _run(kernels[name], layout.grids["lite_attention"], queries=q, records=actual, scale=4 * P.LOG2E / 16 / 60 / 60,
             gain=30., output=out, rows=rows, clear_sums_of=clear, **more)
        assert not clear[:-8].any() and (clear[-8:] == 1).all() and (out[-64:] == 0x55).all()
        outputs.append(out)
    assert torch.equal(*outputs) and (outputs[0][:-64] != 0x55).any()
    if words in (13, 149, 200):
        _attention_reference(kernels, layout, q[:-64], qkv_results[1][1], outputs[1][:-64])
    by = W._by_columns(1 + 0.2 * _random(2048, seed=8)).contiguous() * 8
    after = []
    for name, grid, more in (("prefix_attention_output_4x4", (16 * ((tiles + 3) // 4), 1, 1), {}),
                             (layout.output, layout.grids[layout.output], {"first_tile": 0, "behind": 0})):
        r = _panels(x)
        out = _bytes(16 * tiles * 1152 + 64)
        sums = torch.zeros(tiles * 16 + 8, device="cuda", dtype=torch.int64)
        _run(kernels[name], grid, input=outputs[0], weight=output, gain=uo * 0.02, residual=r, scale=by, output=out,
             squares=sums, all_tiles=tiles, **more)
        assert not sums[-8:].any() and (out[-64:] == 0x55).all()
        after.append((r, out, sums))
    assert all(torch.equal(left, right) for left, right in zip(*after))


@pytest.mark.parametrize("units", range(9, 16))
def test_short_expert_values(kernels, units):
    """Insert null prefix units before the BF16 self-attention term, adjusting both the row pitch and head stride."""
    g = torch.Generator(device="cuda").manual_seed(257 + units)

    def codes(*shape):
        return torch.randint(0, 256, shape, device="cuda", generator=g, dtype=torch.uint8)

    values = codes(32, units, 256)
    own = _random(32, 128, seed=42).bfloat16().contiguous()
    prefix_weights = codes(8, units, 320)
    own_weights = _random(8, 160, seed=43).bfloat16().contiguous().view(torch.uint8)
    stats = _random(8, 10, 2, units + 1, seed=44).abs() + 0.01
    stats[:, :, 0] *= 1.e-5
    results = []
    for n in (units, 17):
        pitch = (n + 4) // 4 * 4
        table = torch.zeros(8, 10, 2, pitch, device="cuda", dtype=torch.float32)
        table[..., :units], table[..., n] = stats[..., :units], stats[..., -1]
        weights = torch.zeros(8, n + 1, 320, device="cuda", dtype=torch.uint8)
        weights[:, :units], weights[:, n] = prefix_weights, own_weights
        packed = torch.cat([weights.flatten(1), table.view(torch.uint8).flatten(1)], 1)
        v = F.pad(values, (0, 0, 0, n - units))
        output = _bytes(P.EXPERT_OPERAND + 64)
        _run(kernels[f"expert_attention_values_{n}"], value=v, own_value=own, weights=packed, output=output)
        assert (output[-64:] == 0x55).all() and (output[:-64] != 0x55).any()
        results.append(output)
    assert torch.equal(*results)


def test_gate_up_tile_specializations(kernels):
    """Compare all nine tile specializations with the same packed slices of an unpruned Gate/Up, including tail pass bands."""
    layout = A.Layout(49, "rows")  # 20 tiles. Full-width Gate/Up also has four tail groups.
    tiles, rows = layout.tiles, layout.rows
    gen = torch.Generator(device="cuda").manual_seed(186)
    packed = torch.randint(0, 256, (16, 1024, 2, 1152), generator=gen, dtype=torch.uint8, device="cuda")
    packed[..., 1024:] = 0x38  # UE4M3 scale of one for every weight block
    x = _random(rows, 2048, seed=96, scale=4.)
    counts = torch.full((256,), -1, dtype=torch.int32, device="cuda")
    args = {"input": _operand(x * 8), "alpha": 1. / 1024, "alpha_up": 1. / 128, "input_squares": _squares(x, 48),
            "eps": P.EPS, "all_tiles": tiles, "clear_counts": counts}
    original = _bytes(128 * tiles * 1152)
    plan = torch.tensor(layout.up_plan(), device="cuda", dtype=torch.int64).to(torch.uint32)
    _run(kernels[layout.up], weight=packed, output=original, plan=plan, passes=layout.passes, next_weight=0, **args)
    assert (original != 0x55).any() and not counts.any()
    for t in range(4, 13):
        # 5 strips of rows require 5 passes at width 16128. Use the 3072-wide layer (160 CTAs) for that case.
        bands = (tiles + t - 1) // t
        width = 3072 if bands > 4 else 16128
        passes = (width // 96 * bands + 169) // 170
        shape = type("ForcedTile", (A.Ffn,), {"up": (t, bands, passes)})(width, tiles)
        plan = torch.tensor(shape.plan(), device="cuda", dtype=torch.int64).to(torch.uint32)
        got = _bytes(width // 128 * tiles * 1152 + 64)
        counts.fill_(-1)
        _run(kernels[f"lite_ffn_up_{t}"], (shape.blocks, 1, 1), weight=packed[:, :width // 16].contiguous(), output=got,
             plan=plan, passes=passes, all_groups=width // 16, **args)
        assert not counts.any() and (got[-64:] == 0x55).all()
        assert torch.equal(got[:-64], original[:got.numel() - 64]), t
