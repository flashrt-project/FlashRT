"""The device JPEG decode (libflashrt_hybrid_sm100, csrc/hybrid_sm100/jpeg_rgb.cu) against PIL, bit for bit: the
samplings, sizes that are not whole MCUs, qualities; the entropy decode on the device and on the host; streams outside
the plain case are not taken."""
import io

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                                reason="needs an SM 10.0 GPU")
Image = pytest.importorskip("PIL.Image")


@pytest.fixture(scope="module")
def dec():
    from flash_rt.hardware.blackwell import hybrid_sm100, jpeg_rgb
    hybrid_sm100.bind()
    return jpeg_rgb.JpegRgb(images=3, max_pixels=1100 * 1100)


def _picture(h, w, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "noise":           # every block at full swing: the largest coefficients an encoder writes
        return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    if kind == "blocks":          # hard chroma edges: what the upsampling filter decides
        s = rng.integers(0, 256, (-(-h // 7), -(-w // 5), 3), dtype=np.uint8)
        return np.ascontiguousarray(np.kron(s, np.ones((7, 5, 1), np.uint8))[:h, :w])
    y, x = np.mgrid[0:h, 0:w]     # a smooth scene with texture
    base = np.stack([127 + 120 * np.sin(x / 37.0 + seed), 127 + 120 * np.cos(y / 23.0), 127 + 100 * np.sin((x + y) / 51.0)], -1)
    return np.clip(base + rng.normal(0, 12, (h, w, 3)), 0, 255).astype(np.uint8)


def _jpeg(a, **kw):
    out = io.BytesIO()
    Image.fromarray(a).save(out, format="JPEG", **kw)
    return out.getvalue()


def _reference(data):
    return torch.from_numpy(np.array(Image.open(io.BytesIO(data), formats=("JPEG",))))


@pytest.mark.parametrize("size", [(540, 960), (360, 640), (450, 600), (16, 16), (17, 33), (131, 77), (8, 9), (1080, 1000)])
@pytest.mark.parametrize("kind", ["noise", "blocks", "scene"])
@pytest.mark.parametrize("subsampling", [2, 1, 0])   # 4:2:0, 4:2:2, 4:4:4
def test_pixels_are_libjpegs(dec, size, kind, subsampling):
    h, w = size
    for q in (85, 30, 100):
        data = _jpeg(_picture(h, w, kind, seed=h + w + q), quality=q, subsampling=subsampling)
        got = dec.decode([data])[0]
        assert got is not None, "a plain baseline JPEG must be taken"
        ref = _reference(data)
        assert got.shape == ref.shape and got.dtype == torch.uint8
        assert torch.equal(got.cpu(), ref), (size, kind, subsampling, q, int((got.cpu() != ref).sum()))


def test_camera_frames_are_entropy_decoded_on_the_device(dec):
    """The station's frames (quality 85, 4:2:0, textured): the whole decode on the device, three at a time."""
    datas = [_jpeg(_picture(h, w, kind, i), quality=85)
             for i, ((h, w), kind) in enumerate((((540, 960), "scene"), ((360, 640), "blocks"), ((360, 640), "scene")))]
    before = dict(dec.counts)
    for _ in range(3):
        for g, d in zip(dec.decode(datas), datas):
            assert g is not None and torch.equal(g.cpu(), _reference(d))
    assert dec.counts["device"] - before["device"] == 9 and dec.counts["host"] == before["host"]


def test_every_path_gives_the_same_pixels(dec):
    """Entropy decode on the device and on the host (forced by the number of rounds, restart markers, a small scan),
    with fewer passes than the picture needs in a round: the frames are PIL's every time."""
    from flash_rt.hardware.blackwell import jpeg_rgb
    a = _picture(540, 960, "noise", 7)
    cases = [(_jpeg(a, quality=85), {}), (_jpeg(a, quality=85, optimize=True), {}),
             (_jpeg(a, quality=85, restart_marker_rows=1), {}), (_jpeg(_picture(96, 96, "scene", 8), quality=85), {})]
    for passes, rounds in ((8, 4), (2, 6), (1, 1), (2, 0)):
        d = jpeg_rgb.JpegRgb(images=3, max_pixels=1100 * 1100, passes=passes, rounds=rounds)
        for data, _ in cases:
            got = d.decode([data])[0]
            assert got is not None and torch.equal(got.cpu(), _reference(data)), (passes, rounds, d.counts)
        assert d.counts["reference"] == 0
        if rounds == 0:
            assert d.counts["device"] == 0


def test_streams_outside_the_plain_case_are_not_taken(dec):
    a = _picture(64, 64, "scene", 4)
    plain = _jpeg(a, quality=85)
    assert dec.decode([_jpeg(a, quality=85, progressive=True)])[0] is None
    assert dec.decode([_jpeg(a[..., 0], quality=85)])[0] is None            # one component
    assert dec.decode([plain[: len(plain) // 2]])[0] is None                # truncated
    assert dec.decode([b"not a jpeg at all"])[0] is None
    out = io.BytesIO()
    Image.fromarray(a).convert("CMYK").save(out, format="JPEG")
    assert dec.decode([out.getvalue()])[0] is None
    big = _picture(540, 960, "scene", 5)
    cut = _jpeg(big, quality=85)
    assert dec.decode([cut[: len(cut) * 2 // 3]])[0] is None                # truncated, a scan the device takes
    assert dec.decode([plain])[0] is not None


def test_a_decode_launched_on_one_thread_and_finished_on_another(dec):
    """begin() + finish(): decode()'s frames whoever finishes the batch and however many rounds it needs (a noise
    picture takes more than one), with host-decoded and refused images among them. A batch begun while the last one is
    open finishes it first: both keep their frames."""
    from concurrent.futures import ThreadPoolExecutor
    noise = _picture(540, 960, "noise", 7)
    cams = [_jpeg(_picture(h, w, kind, i), quality=85)
            for i, ((h, w), kind) in enumerate((((540, 960), "scene"), ((360, 640), "blocks"), ((360, 640), "scene")))]
    batches = [cams, [_jpeg(noise, quality=85)] * 2, cams[::-1],
               [cams[0], _jpeg(noise, quality=85, restart_marker_rows=1), _jpeg(noise, quality=85, progressive=True)]]
    refs = {d: None if b == 3 and i == 2 else _reference(d) for b, ds in enumerate(batches) for i, d in enumerate(ds)}
    with ThreadPoolExecutor(1) as ex:
        for rep in range(25):
            opened = [dec.begin(ds) for ds in batches]
            assert [b.open for b in opened] == [False, False, False, True]
            for ds, b in zip(batches, opened):
                got = ex.submit(b.finish).result()
                assert b.finish() is got and len(got) == len(ds)
                for g, d in zip(got, ds):
                    assert (g is None) == (refs[d] is None) and (g is None or torch.equal(g.cpu(), refs[d])), rep
            one = dec.begin(batches[rep % 2])
            assert all(torch.equal(g.cpu(), refs[d]) for g, d in zip(ex.submit(one.finish).result(), batches[rep % 2]))


def test_a_request_makes_no_frame_allocation(dec, monkeypatch):
    """A frame's buffer is the decoder's: frames that are held stay apart, a frame that was let go gives its buffer to
    a later one of its size, and once a server's few observations have been decoded no decode calls torch.empty."""
    from flash_rt.hardware.blackwell import jpeg_rgb
    cams = [_jpeg(_picture(h, w, "scene", i), quality=85) for i, (h, w) in enumerate(((540, 960), (360, 640), (360, 640)))]
    refs = [_reference(d) for d in cams]
    held = [dec.decode(cams) for _ in range(3)]            # the observations a server holds at a time
    assert len({f.data_ptr() for fs in held for f in fs}) == 9
    calls = []
    real = jpeg_rgb.torch.empty
    monkeypatch.setattr(jpeg_rgb.torch, "empty", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    for _ in range(20):
        held.pop(0)                                        # the oldest one is let go ...
        kept = {f.data_ptr() for fs in held for f in fs}
        held.append(dec.decode(cams))                      # ... and the next one has its buffers
        assert not {f.data_ptr() for f in held[-1]} & kept
        assert all(torch.equal(f.cpu(), r) for fs in held for f, r in zip(fs, refs))
    assert calls == []


def test_reserved_buffers_serve_a_fleets_first_frames(monkeypatch):
    """reserve(): the frame buffers of several robots' held observations are there before the first decode."""
    from flash_rt.hardware.blackwell import jpeg_rgb
    d = jpeg_rgb.JpegRgb(images=3, max_pixels=1100 * 1100)
    shapes = ((540, 960), (360, 640), (360, 640))
    cams = [_jpeg(_picture(h, w, "scene", i), quality=85) for i, (h, w) in enumerate(shapes)]
    refs = [_reference(c) for c in cams]
    d.decode(cams)                                           # (the kernels' own first-use memory)
    d.reserve(shapes, frames=8)
    calls = []
    real = jpeg_rgb.torch.empty
    monkeypatch.setattr(jpeg_rgb.torch, "empty", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    held = [d.decode(cams) for _ in range(8)]                # sixteen 360 x 640 frames held: the two cameras of that size
    assert calls == [] and len({f.data_ptr() for fs in held for f in fs}) == 24
    assert all(torch.equal(f.cpu(), r) for fs in held for f, r in zip(fs, refs))
