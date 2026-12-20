"""One architecture's hybrid library per process (flash_rt.hardware.blackwell.hybrid_sm120: load / claim, and
flash_rt.hardware.rtx.hybrid_sm80.bind), with the libraries simulated: no GPU, no build.

The ctypes layer keeps one library handle and one PDL switch for the process. A model of another architecture must
not replace them under a model that is running: binding is refused in both directions, before anything changes.
"""
import types

import pytest

from flash_rt.hardware.blackwell import hybrid_sm120 as hy
from flash_rt.hardware.rtx import hybrid_sm80


class FakeLib:
    """What ctypes.CDLL gives: any entry is there and takes argtypes / restype."""

    def __init__(self, path):
        self._name = str(path)

    def __getattr__(self, name):
        if name.startswith("_"):               # (entries are frt_hy_*; marks like _sm80_bound are set, not found)
            raise AttributeError(name)
        f = types.SimpleNamespace(argtypes=None, restype=None, name=name)
        setattr(self, name, f)
        return f


@pytest.fixture
def libs(tmp_path, monkeypatch):
    """Nothing bound, a library file per architecture, ctypes.CDLL simulated, an SM 8.0 card for the SM80 binding."""
    paths = {}
    for name in ("sm120", "sm120_variant", "sm80"):
        paths[name] = tmp_path / f"libflashrt_hybrid_{name}.so"
        paths[name].write_bytes(b"")
    monkeypatch.setattr(hy, "_LIB", None)
    monkeypatch.setattr(hy, "_BACKEND", None)
    monkeypatch.setattr(hy, "PDL", 1)
    monkeypatch.setattr(hy.ctypes, "CDLL", FakeLib)
    monkeypatch.setenv("FLASHRT_HYBRID_SM120_LIB", str(paths["sm120"]))
    monkeypatch.setenv("FLASHRT_HYBRID_SM80_LIB", str(paths["sm80"]))
    monkeypatch.setattr(hybrid_sm80, "require_device", lambda device=None: None)
    return {k: str(v) for k, v in paths.items()}


def test_sm120_then_sm80_is_refused_and_changes_nothing(libs):
    hy.claim("sm120")                                                  # an SM 12.0 model is running
    first = hy.lib()
    quant = first.frt_hy_lt_quant
    assert (hy.bound_backend(), hy.PDL, first._name) == ("sm120", 1, libs["sm120"])
    with pytest.raises(RuntimeError, match="built for sm120.*a sm80 model cannot be bound"):
        hybrid_sm80.bind()
    assert hy.lib() is first and hy.bound_backend() == "sm120"       # the handle the running model calls through
    assert hy.PDL == 1                                                 # its launch setting
    assert first.frt_hy_lt_quant is quant                             # its quantizer entries (SM80 refuses them)
    assert not getattr(first, "_sm80_bound", False)


def test_sm80_then_sm120_is_refused_and_changes_nothing(libs, monkeypatch):
    hybrid_sm80.bind()                                                 # an SM 8.0 model is running
    first = hy.lib()
    assert (hy.bound_backend(), hy.PDL, first._name) == ("sm80", 0, libs["sm80"])
    with pytest.raises(RuntimeError, match="built for sm80.*a sm120 model cannot be bound"):
        hy.load(libs["sm120"])                                         # an explicit bind of the SM 12.0 library
    with pytest.raises(RuntimeError, match="built for sm80"):
        hy.claim("sm120")                                              # what an SM 12.0 program does first (OraRtx)
    monkeypatch.setattr(hy.torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    with pytest.raises(RuntimeError, match="built for sm80"):
        hy.require_device()                                            # ... and Fast-RUA
    assert hy.lib() is first and (hy.bound_backend(), hy.PDL) == ("sm80", 0)
    with pytest.raises(RuntimeError, match="SM 8.0 has no FP8 / FP4 conversion"):
        hy.call("frt_hy_lt_quant")                                     # still the SM80 binding's refusal


def test_the_programs_claim_their_backend(libs):
    from flash_rt.models.ora.pipeline_rtx_sm80 import OraRtxSm80
    from flash_rt.models.ora.program_rtx import OraRtx
    assert (OraRtx.backend, OraRtxSm80.backend) == ("sm120", "sm80")
    with pytest.raises(RuntimeError, match="no sm80 hybrid library is bound"):
        hy.claim("sm80")                                               # SM80 binds through hybrid_sm80.bind()
    hybrid_sm80.bind()
    hy.claim("sm80")
    with pytest.raises(RuntimeError, match="built for sm80"):
        hy.claim(OraRtx.backend)


def test_rebinding_within_a_backend_stays_possible(libs):
    a = hy.load(libs["sm120"])
    b = hy.load(libs["sm120_variant"])                                 # a variant of the same architecture (A / B)
    assert hy.lib() is b and b is not a and hy.bound_backend() == "sm120"
    hy.claim("sm120")


def test_sm80_bind_twice_is_one_binding(libs):
    hybrid_sm80.bind()
    first = hy.lib()
    hybrid_sm80.bind()
    assert hy.lib() is first and hy.PDL == 0
