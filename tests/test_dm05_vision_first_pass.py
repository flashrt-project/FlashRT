"""DM05's vision tower before its FP8 sites are calibrated: every norm writes the operand the product behind it reads.
CPU only."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

try:
    from flash_rt.models.dm05 import vision as native
except (ImportError, OSError) as exc:
    pytest.skip(f"the tower does not import here: {exc}", allow_module_level=True)

ROWS, WIDTH = 4, 8


class _Kernels:
    """Records what is launched and with which arguments."""

    def __init__(self, calls):
        self._calls = calls

    def __getattr__(self, name):
        return lambda *args: self._calls.append((name, args))


def test_every_norm_has_an_output(monkeypatch):
    calls = []
    kernels = _Kernels(calls)
    monkeypatch.setattr(native, "fvk", kernels)
    tower = object.__new__(native.NativeVision)
    buffer = lambda: torch.zeros(ROWS, WIDTH)       # noqa: E731
    for name in ("pixels", "patches", "x", "xn", "qkv", "attn", "tmp", "h", "pooled", "pooled_n", "out", "pos",
                 "w_patch", "b_patch", "post_w", "post_b", "mm_norm_w", "mm_proj_w"):
        setattr(tower, name, buffer())
    names = ("ln1_w", "ln1_b", "qkv_w", "qkv_b", "o_w", "o_b", "ln2_w", "ln2_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")
    tower.layers = [{name: buffer() for name in names} for _ in range(2)]
    tower.__dict__.update(gemm=SimpleNamespace(), ext=kernels, fp8={}, S=ROWS, D=WIDTH, FF=2 * WIDTH, L=2, nv=1, img=2,
                          P=1, patch_feat=3, eps=1e-6, grid=2, pool=2, tok_per_view=1, out_dim=WIDTH, proj_eps=1e-6)
    tower._attention = lambda stream: calls.append(("attention", (tower.qkv.data_ptr(),)))
    tower._fused_ready = lambda: False

    tower.forward(0)

    norms = [i for i, (name, _) in enumerate(calls) if name == "layer_norm"]
    assert len(norms) == 2 * len(tower.layers) + 1
    for i in norms:
        written, (_, (read, *_)) = calls[i][1][3], calls[i + 1]
        assert written == read == tower.xn.data_ptr()
