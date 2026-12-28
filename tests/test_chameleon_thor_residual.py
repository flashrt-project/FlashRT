"""Every attention and FFN output enters the Chameleon Thor residual once.

The forward functions take raw pointers, so they run here against stand-in
kernels that only follow one buffer: a GEMM leaves an update in
``o_proj_out``, and a residual kernel moves it into ``x``. Adding the same
update again, or losing one, fails. No GPU, native extension or checkpoint is
needed.
"""
import importlib
import itertools
import sys
import types

import pytest

pytest.importorskip("torch")

LAYERS = 3
MODULE = "flash_rt.models.chameleon.pipeline_thor"


class Pointer(int):
    """An address that also stands for a per-layer list of addresses."""

    _next = itertools.count(1 << 20, 1 << 12)

    def __new__(cls):
        return super().__new__(cls, next(cls._next))

    def __getitem__(self, layer):
        return Pointer()


class Pointers(dict):
    def __missing__(self, name):
        self[name] = Pointer()
        return self[name]


class Kernels:
    def __init__(self, bufs):
        self.x, self.update = bufs["x"], bufs["o_proj_out"]
        self.pending, self.added = False, 0

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def call(*args, **kwargs):
            if name.startswith("residual_add"):
                assert args[:2] == (self.x, self.update)
                assert self.pending, f"{name} adds an update the residual already has"
                self.pending, self.added = False, self.added + 1
            elif self.update in args and not name.startswith("clamp"):
                assert not self.pending, f"{name} overwrites an update that was never added"
                self.pending = True
            return 0

        return call

    def copy(self, dst, src, *args, **kwargs):
        """The FP16 path parks its Q projection in ``o_proj_out`` and copies it out."""
        if src == self.update:
            self.pending = False


class Attention:
    def get_slot_ptrs(self, site, layer):
        return Pointers()

    def kv_row_ptrs(self, site, layer, pos):
        return Pointer(), Pointer()

    def run(self, *args, **kwargs):
        pass

    run_decode = run


@pytest.fixture
def pipeline(monkeypatch):
    before, stubbed = set(sys.modules), False
    try:
        importlib.import_module("flash_rt.flash_rt_kernels")
    except ImportError:
        name = "flash_rt.flash_rt_kernels"
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        stubbed = True
    try:
        yield importlib.import_module(MODULE)
    except (ImportError, OSError) as error:
        pytest.skip(f"{MODULE} does not import here: {error}")
    finally:
        if stubbed:
            for name in set(sys.modules) - before:
                if name.startswith("flash_rt."):
                    del sys.modules[name]


EVERY = frozenset(range(LAYERS))
PATHS = {
    "dynamic-fp8": ("chameleon_forward", {"dynamic_fp8_layers": EVERY}),
    "dynamic-fp8-nvfp4-ffn": ("chameleon_forward", {"dynamic_fp8_layers": EVERY, "fp4_ffn_layers": frozenset({0})}),
    "static-fp8": ("chameleon_forward", {}),
    "decode": ("chameleon_decode_step", {"pos": 5}),
    "fp16": ("chameleon_forward_fp16", {}),
}


@pytest.mark.parametrize("path", PATHS)
def test_each_update_enters_the_residual_once(monkeypatch, pipeline, path):
    function, options = PATHS[path]
    bufs = Pointers()
    kernels = Kernels(bufs)
    monkeypatch.setattr(pipeline, "_fvk_fp4", kernels)
    monkeypatch.setattr(pipeline, "_gpu_copy", kernels.copy)
    dims = {"Se": 16, "D": 64, "Dff": 128, "L": LAYERS, "H": 4, "Hd": 16}
    arguments = [kernels, kernels, bufs, Pointers(), dims]
    if function != "chameleon_forward_fp16":
        arguments.append(Pointers())

    getattr(pipeline, function)(*arguments, attn=Attention(), **options)

    assert kernels.added == 2 * LAYERS and not kernels.pending
