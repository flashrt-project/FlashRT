"""Source selection and composition without network access or CUDA binaries."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

import flash_rt
from flash_rt.hosts import _native


@pytest.fixture
def provider(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.delenv("FLASHRT_KERNELS_DIR", raising=False)
    monkeypatch.setattr(_native, "_parts", {})
    monkeypatch.setattr(_native, "_models", set())
    monkeypatch.setattr(_native, "_pair", None)
    monkeypatch.setattr(_native._extensions, "present", lambda name: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for name in _native._PAIR:
        monkeypatch.setitem(sys.modules, "flash_rt." + name, None)
        monkeypatch.setitem(vars(flash_rt), name, None)

    calls = []

    def get_kernel(repo, *, version, trust_remote_code):
        assert version == 4 and trust_remote_code is True
        calls.append(repo)
        role, = [key for key, name in _native._PACKAGES.items() if repo == "flashrt/" + name]
        part = ModuleType(role)
        part.__file__ = role + ".so"
        setattr(part, role, object())
        return SimpleNamespace(_COMPONENT=(_native._SOURCE, 4, role), _load_component=lambda: part)

    monkeypatch.setitem(sys.modules, "kernels", SimpleNamespace(get_kernel=get_kernel))
    return calls


def test_local_build_skips_hub(monkeypatch, provider):
    monkeypatch.setattr(_native._extensions, "present", lambda name: True)
    _native.ensure_native_extensions("pi05")
    assert not provider


@pytest.mark.parametrize("local", _native._PAIR)
def test_partial_build_is_not_mixed(monkeypatch, local, provider):
    monkeypatch.setattr(_native._extensions, "present", lambda name: name == local)
    with pytest.raises(ImportError, match=local):
        _native.ensure_native_extensions("pi05")
    assert not provider


@pytest.mark.parametrize("first,second", [("pi05", "groot_n17"), ("groot_n17", "pi05")])
def test_only_requested_model_and_stable_imports(first, second, provider):
    _native.ensure_native_extensions(first)
    _native.ensure_native_extensions(first)
    assert provider == ["flashrt/flashrt-core-sm120", "flashrt/flashrt-fa2-sm120",
                        "flashrt/flashrt-" + first.replace("_", "-") + "-sm120"]
    core = _native.kernels_for(first)
    # the frontends' own import: the composed module, the core's entries and the model's
    assert sys.modules["flash_rt.flash_rt_kernels"] is core and flash_rt.flash_rt_kernels is core
    assert hasattr(core, "core") and hasattr(core, first) and not hasattr(core, second)
    with pytest.raises(ImportError, match=second):
        _native.kernels_for(second)
    original = getattr(core, first)
    _native.ensure_native_extensions(second)
    assert len(provider) == 4
    assert _native.kernels_for(second) is core and _native.kernels_for(first) is core
    assert getattr(core, first) is original and hasattr(core, second)


def test_failed_composition_is_atomic(monkeypatch, provider):
    monkeypatch.setattr(_native, "_load", lambda role, root: SimpleNamespace(__file__="fake", duplicate=1))
    with pytest.raises(ImportError, match="Duplicate"):
        _native.ensure_native_extensions("pi05")
    assert _native._pair is None and not _native._parts


def test_wrong_revision(monkeypatch, provider):
    monkeypatch.setattr(sys.modules["kernels"], "get_kernel", lambda *a, **kw: SimpleNamespace())
    with pytest.raises(ImportError, match="Incompatible"):
        _native.ensure_native_extensions("pi05")
    assert _native._pair is None


def test_unsupported_device(monkeypatch, provider):
    import torch
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    with pytest.raises(ImportError, match="SM90"):
        _native.ensure_native_extensions("pi05")
    assert not provider


@pytest.mark.parametrize("source,version", [(_native._SOURCE, 1), (_native._SOURCE, 2), (_native._SOURCE, 3), ("old", 4)])
def test_reject_stale_component(monkeypatch, provider, source, version):
    stale = SimpleNamespace(_COMPONENT=(source, version, "core"))
    monkeypatch.setattr(sys.modules["kernels"], "get_kernel", lambda *a, **kw: stale)
    with pytest.raises(ImportError, match="Incompatible"):
        _native.ensure_native_extensions("pi05")
    assert not _native._parts and _native._pair is None


def test_a_model_clashing_with_a_loaded_one_is_refused(monkeypatch, provider):
    _native.ensure_native_extensions("pi05")
    core = _native.kernels_for("pi05")
    before = dict(vars(core))
    monkeypatch.setattr(_native, "_load", lambda role, root: SimpleNamespace(__file__="x", pi05=object()))
    with pytest.raises(ImportError, match="Duplicate"):
        _native.ensure_native_extensions("groot_n17")
    assert vars(core) == before and "groot_n17" not in _native._models
