"""Fast-RUA frontend image identity (no GPU, no checkpoint): the grid, the pixels and the prefix keys of an image
all follow its content. A file rewritten in place (a camera frame saved to the same path) is a new image; the
same bytes again are a cache hit; a recompute after eviction decodes the bytes of the request, not the file as it
is later. The processor is a stand-in with the checkpoint's patch geometry whose pixel values are the image's own
pixels."""
from __future__ import annotations

import base64
import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")
pytest.importorskip("transformers")

from flash_rt.frontends.torch.fast_rua_rtx import FastRuaRenderer  # noqa: E402

IMAGE_TOKEN, IM_START, USER = 9, 1, 2
PATCH, MERGE = 16, 2


class _ImageProcessor:
    patch_size, merge_size = PATCH, MERGE
    size = {"shortest_edge": PATCH * PATCH, "longest_edge": 1 << 22}

    def __init__(self):
        self.calls = 0

    def __call__(self, images, return_tensors="pt", device=None):
        self.calls += 1
        a = np.asarray(images[0], dtype=np.float32)
        h, w = (a.shape[0] // PATCH) * PATCH, (a.shape[1] // PATCH) * PATCH   # no resampling in the stand-in
        return {"pixel_values": torch.from_numpy(a[:h, :w].copy()).reshape(-1, 3 * PATCH * PATCH)}


class _Tokenizer:
    def convert_tokens_to_ids(self, t):
        return IM_START

    def encode(self, t, add_special_tokens=False):
        return [USER]


class _Processor:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.image_processor = _ImageProcessor()


def _renderer():
    return FastRuaRenderer(_Processor(), IMAGE_TOKEN, MERGE, device="cpu")


def _png(size, seed) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _expected(png: bytes):
    return _ImageProcessor()(images=[Image.open(io.BytesIO(png)).convert("RGB")])["pixel_values"]


def _keys(r, img):
    """Prefix keys of [<|im_start|> user <image tokens> text] holding one image."""
    _, grid, _ = img
    n = int(grid.prod()) // (MERGE * MERGE)
    ids = torch.tensor([IM_START, USER] + [IMAGE_TOKEN] * n + [5, 6], dtype=torch.int64)
    return r.layout(ids, [img]).keys


@pytest.mark.parametrize("as_url", [False, True], ids=["path", "file-url"])
def test_file_rewritten_in_place_is_a_new_image(tmp_path, as_url):
    r = _renderer()
    f = tmp_path / "frame.png"
    url = f.as_uri() if as_url else str(f)
    a, b = _png((32, 32), 0), _png((64, 64), 1)
    f.write_bytes(a)
    pix_a, grid_a, hash_a = img_a = r._image(url)
    assert grid_a.tolist() == [1, 2, 2]
    assert torch.equal(pix_a(), _expected(a))
    keys_a = _keys(r, img_a)

    f.write_bytes(b)                                   # same path, new picture
    pix_b, grid_b, hash_b = img_b = r._image(url)
    assert grid_b.tolist() == [1, 4, 4]
    assert hash_b != hash_a
    assert torch.equal(pix_b(), _expected(b))
    assert not np.array_equal(_keys(r, img_b)[2:3], keys_a[2:3])   # the prefix diverges at the image

    f.write_bytes(_png((32, 32), 2))                   # same size, new picture: same grid, new identity
    pix_c, grid_c, hash_c = r._image(url)
    assert grid_c.tolist() == grid_a.tolist() and hash_c not in (hash_a, hash_b)
    assert torch.equal(pix_c(), _expected(_png((32, 32), 2)))


def test_same_bytes_hit_the_cache(tmp_path):
    r = _renderer()
    f = tmp_path / "frame.png"
    a = _png((32, 32), 0)
    f.write_bytes(a)
    _, _, h1 = r._image(str(f))
    calls = r.proc.image_processor.calls
    f.write_bytes(a)                                   # rewritten with the same picture
    pix, _, h2 = r._image(str(f))
    assert h2 == h1 and r.proc.image_processor.calls == calls
    assert torch.equal(pix(), _expected(a))


@pytest.mark.parametrize("size", [(32, 32), (40, 40)], ids=["on-device", "cpu-worker"])
def test_recompute_after_eviction_uses_the_request_bytes(tmp_path, size):
    """The pixels of a request are its bytes even when the cache entry was evicted and the file changed since
    (40 x 40 is resized: the CPU-worker path)."""
    r = _renderer()
    f = tmp_path / "frame.png"
    a = _png(size, 0)
    f.write_bytes(a)
    pix_a, _, _ = r._image(str(f))
    f.write_bytes(_png(size, 1))
    pix_a()                                            # finish a pending worker
    r._pix_cache.clear()                               # evicted
    assert torch.equal(pix_a(), _expected(a))


def test_data_url_identity():
    r = _renderer()
    png = _png((32, 32), 0)
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    _, _, h1 = r._image(url)
    calls = r.proc.image_processor.calls
    pix, _, h2 = r._image(url)
    assert h2 == h1 and r.proc.image_processor.calls == calls
    assert torch.equal(pix(), _expected(png))
    other = "data:image/png;base64," + base64.b64encode(_png((32, 32), 1)).decode()
    assert r._image(other)[2] != h1


def test_remote_urls_are_refused():
    with pytest.raises(ValueError):
        _renderer()._image("https://example.com/frame.png")
