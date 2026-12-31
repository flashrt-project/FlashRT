"""Where a host's native extensions come from: the order of the sources, the Hub components' composition and the
local build, without network access, a compiler or CUDA binaries."""

import json
import os
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import flash_rt
from flash_rt.hosts import _native


PAIR = ("flash_rt_kernels", "flash_rt_fa2")


class Hub(list):
    """The components asked for; ``published`` are the devices there are any for."""

    published = ("sm120",)


@pytest.fixture
def provider(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.delenv("FLASHRT_KERNELS_DIR", raising=False)
    monkeypatch.setenv("FLASHRT_AUTO_BUILD", "0")
    monkeypatch.setenv("FLASHRT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(_native, "_parts", {})
    monkeypatch.setattr(_native, "_models", set())
    monkeypatch.setattr(_native, "_composed", None)
    monkeypatch.setattr(_native._extensions, "present", lambda name: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(flash_rt, "__path__", list(flash_rt.__path__))
    device(monkeypatch, "rtx_sm120", (12, 0))
    for name in PAIR:
        monkeypatch.setitem(sys.modules, "flash_rt." + name, None)
        monkeypatch.setitem(vars(flash_rt), name, None)

    calls = Hub()

    def get_kernel(repo, *, version, trust_remote_code):
        assert version == 4 and trust_remote_code is True
        calls.append(repo)
        _, name, sm = repo.removeprefix("flashrt/").rsplit("-", 2) if repo.count("-") == 2 else (
            None, *repo.removeprefix("flashrt/flashrt-").rsplit("-", 1))
        if sm not in calls.published:
            raise FileNotFoundError(f"404: {repo}")
        role = name.replace("-", "_")
        part = ModuleType(role)
        part.__file__ = role + ".so"
        setattr(part, role, object())
        return SimpleNamespace(_COMPONENT=(_native._SOURCE, 4, role), _load_component=lambda: part)

    monkeypatch.setitem(sys.modules, "kernels", SimpleNamespace(get_kernel=get_kernel))
    return calls


def device(monkeypatch, arch, capability):
    import torch

    import flash_rt.hardware
    monkeypatch.setattr(flash_rt.hardware, "detect_arch", lambda: arch)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)


def test_local_build_skips_hub(monkeypatch, provider):
    monkeypatch.setattr(_native._extensions, "present", lambda name: True)
    _native.ensure_native_extensions("pi05")
    assert not provider


def test_a_local_build_needs_its_shared_library_too(monkeypatch, provider, tmp_path):
    """On Thor the vision attention is in a library the frontends load by path, and go on without."""
    name, variable = "libfmha_fp16_strided.so", "FLASHRT_FMHA_LIBRARY"
    device(monkeypatch, "thor", (11, 0))
    monkeypatch.setattr(_native._extensions, "present", lambda name: True)
    monkeypatch.setenv(variable, "")
    package, build = tmp_path / "package" / "flash_rt", tmp_path / "a_build"
    for directory in (package, build):
        directory.mkdir(parents=True)
    monkeypatch.setattr(flash_rt, "__path__", [str(package), str(build)])
    with pytest.raises(ImportError, match=f"{name} is not.*fmha_fp16_strided.*{variable}"):
        _native.ensure_native_extensions("pi05")
    (build / name).touch()
    _native.ensure_native_extensions("pi05")
    assert os.environ[variable] == str(build / name)
    (tmp_path / "own.so").touch()
    monkeypatch.setenv(variable, str(tmp_path / "own.so"))      # the one the user names comes first
    _native.ensure_native_extensions("pi05")
    assert os.environ[variable] == str(tmp_path / "own.so") and provider == []


@pytest.mark.parametrize("local", PAIR)
def test_partial_build_is_not_mixed(monkeypatch, local, provider):
    monkeypatch.setattr(_native._extensions, "present", lambda name: name == local)
    with pytest.raises(ImportError, match=local):
        _native.ensure_native_extensions("pi05")
    assert not provider


@pytest.mark.parametrize("first,second", [("pi05", "groot_n17"), ("groot_n17", "pi05")])
def test_only_requested_model_and_stable_imports(first, second, provider):
    _native.ensure_native_extensions(first)
    _native.ensure_native_extensions(first)
    assert provider == ["flashrt/flashrt-" + first.replace("_", "-") + "-sm120", "flashrt/flashrt-core-sm120",
                        "flashrt/flashrt-fa2-sm120"]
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
    monkeypatch.setattr(_native, "_load", lambda role, sm, root: SimpleNamespace(__file__="fake", duplicate=1))
    with pytest.raises(ImportError, match="Duplicate"):
        _native.ensure_native_extensions("pi05")
    assert _native._composed is None and not _native._parts


def test_wrong_revision(monkeypatch, provider):
    monkeypatch.setattr(sys.modules["kernels"], "get_kernel", lambda *a, **kw: SimpleNamespace())
    with pytest.raises(ImportError, match="Incompatible"):
        _native.ensure_native_extensions("pi05")
    assert _native._composed is None


def test_hardware_no_host_pipeline_has_a_build_for_is_refused_first(monkeypatch, provider):
    device(monkeypatch, "amd_rdna4", (12, 0))
    with pytest.raises(ImportError, match="amd_rdna4"):
        _native.ensure_native_extensions("pi05")
    assert not provider


def test_components_published_for_other_hardware_are_found_by_name(monkeypatch, provider):
    """Publishing flashrt-*-sm80 is all it takes: this release asks for it without being told it exists."""
    device(monkeypatch, "rtx_sm80", (8, 0))
    provider.published += ("sm80",)
    monkeypatch.setattr(_native._build, "build", lambda *a: pytest.fail("built"))
    _native.ensure_native_extensions("pi05")
    assert provider == ["flashrt/flashrt-pi05-sm80", "flashrt/flashrt-core-sm80", "flashrt/flashrt-fa2-sm80"]
    assert hasattr(_native.kernels_for("pi05"), "pi05")


def test_a_component_published_for_another_model_is_found_by_name(provider):
    _native.ensure_native_extensions("pi0_new")
    assert provider[0] == "flashrt/flashrt-pi0-new-sm120" and hasattr(_native.kernels_for("pi0_new"), "pi0_new")


def test_a_model_with_a_module_no_component_fills_is_built(provider):
    with pytest.raises(ImportError, match="no component fills flash_rt_qwen3_vl_kernels"):
        _native.ensure_native_extensions("vla_jepa")
    assert not provider


def test_a_second_model_without_a_component_does_not_mix_with_the_hubs(monkeypatch, provider):
    _native.ensure_native_extensions("pi05")
    provider.published = ()
    with pytest.raises(ImportError, match="run groot_n17 in a process of its own"):
        _native.ensure_native_extensions("groot_n17")


def _fake_build(tmp_path, target):
    directory = tmp_path / "built"
    directory.mkdir(exist_ok=True)
    for name in target.modules:
        (directory / (name + ".py")).write_text("built = True\n")
    return directory


def test_without_a_component_the_extensions_are_built_and_imported(monkeypatch, provider, tmp_path):
    device(monkeypatch, "rtx_sm80", (8, 0))
    monkeypatch.setenv("FLASHRT_AUTO_BUILD", "1")
    built = []

    def build(target, sm):
        built.append(sm)
        return _fake_build(tmp_path, target)

    monkeypatch.setattr(_native._build, "build", build)
    monkeypatch.setattr(_native._extensions, "present", lambda name: bool(built))
    monkeypatch.setattr(flash_rt, "__path__", [])       # whatever this checkout has built
    for name in PAIR:                       # really absent, not blocked
        monkeypatch.delitem(sys.modules, "flash_rt." + name)
        monkeypatch.delitem(vars(flash_rt), name)
    _native.ensure_native_extensions("pi05")
    assert built == ["sm80"] and provider == ["flashrt/flashrt-pi05-sm80"]       # one question, no downloads
    from flash_rt import flash_rt_fa2, flash_rt_kernels
    assert flash_rt_kernels.built and flash_rt_fa2.built
    assert _native.kernels_for("pi05") is flash_rt_kernels
    _native.ensure_native_extensions("pi05")            # now they are here
    assert built == ["sm80"] and len(provider) == 1


def test_an_earlier_build_comes_before_the_hub(monkeypatch, provider, tmp_path):
    installed = []
    monkeypatch.setattr(_native._build, "cached", lambda target, sm: tmp_path)
    monkeypatch.setattr(_native, "_install_build", lambda directory, target: installed.append(directory))
    _native.ensure_native_extensions("pi05")
    assert installed == [tmp_path] and not provider


def test_when_nothing_works_the_error_says_why_for_each(monkeypatch, provider):
    device(monkeypatch, "rtx_sm80", (8, 0))
    with pytest.raises(ImportError, match=r"(?s)sm80.*404.*FLASHRT_AUTO_BUILD"):
        _native.ensure_native_extensions("pi05")
    monkeypatch.setenv("FLASHRT_AUTO_BUILD", "1")

    def build(target, sm):
        raise _native._build.BuildError("building needs cmake")

    monkeypatch.setattr(_native._build, "build", build)
    with pytest.raises(ImportError, match=r"(?s)Kernel Hub: .*404.*Build on this machine: building needs cmake"):
        _native.ensure_native_extensions("pi05")
    assert _native._composed is None


def test_a_component_of_other_sources_is_refused_not_built_around(monkeypatch, provider):
    monkeypatch.setenv("FLASHRT_AUTO_BUILD", "1")
    monkeypatch.setattr(_native._build, "build", lambda *a: pytest.fail("built"))
    monkeypatch.setattr(sys.modules["kernels"], "get_kernel", lambda *a, **kw: SimpleNamespace(_COMPONENT=("old", 4, "core")))
    with pytest.raises(ImportError, match="Incompatible"):
        _native.ensure_native_extensions("pi05")


@pytest.mark.parametrize("source,version", [(_native._SOURCE, 1), (_native._SOURCE, 2), (_native._SOURCE, 3), ("old", 4)])
def test_reject_stale_component(monkeypatch, provider, source, version):
    stale = SimpleNamespace(_COMPONENT=(source, version, "core"))
    monkeypatch.setattr(sys.modules["kernels"], "get_kernel", lambda *a, **kw: stale)
    with pytest.raises(ImportError, match="Incompatible"):
        _native.ensure_native_extensions("pi05")
    assert not _native._parts and _native._composed is None


def test_a_model_clashing_with_a_loaded_one_is_refused(monkeypatch, provider):
    _native.ensure_native_extensions("pi05")
    core = _native.kernels_for("pi05")
    before = dict(vars(core))
    monkeypatch.setattr(_native, "_load", lambda role, sm, root: SimpleNamespace(__file__="x", pi05=object()))
    with pytest.raises(ImportError, match="Duplicate"):
        _native.ensure_native_extensions("groot_n17")
    assert vars(core) == before and "groot_n17" not in _native._models


# ── the build ─────────────────────────────────────────────────────────

FAKE_CMAKE = """#!{python}
import pathlib, sys
a = sys.argv[1:]
if a[0] == "-S":
    pathlib.Path(a[3]).mkdir()
    pathlib.Path(a[3], "tree").write_text(a[1])
else:
    tree = pathlib.Path(a[1], "tree").read_text()
    print("[1/2] one\\n[2/2] two")
    if pathlib.Path(tree, "csrc/broken").exists():
        print("x.cu(3): error: no such thing")
        sys.exit(2)
    for name in a[a.index("--target") + 1:]:
        links = pathlib.Path(tree, "csrc/links")
        pathlib.Path(tree, "flash_rt", name + ".cpython.so").write_bytes(links.read_bytes() if links.exists() else b"built")
"""


@pytest.fixture
def source(monkeypatch, tmp_path):
    """A source tree and a toolchain that only pretends."""
    monkeypatch.setenv("FLASHRT_CACHE_DIR", str(tmp_path / "cache"))
    tree = tmp_path / "checkout"
    (tree / "csrc").mkdir(parents=True)
    (tree / "flash_rt").mkdir()
    (tree / "flash_rt" / "__init__.py").write_text("")
    (tree / "CMakeLists.txt").write_text("project(x)")
    (tree / "third_party/cutlass/include/cutlass").mkdir(parents=True)
    (tree / "third_party/cutlass/include/cutlass/cutlass.h").write_text("")
    cmake = tmp_path / "cmake"
    cmake.write_text(FAKE_CMAKE.replace("{python}", sys.executable))
    cmake.chmod(0o755)
    monkeypatch.setenv("FLASHRT_SOURCE_DIR", str(tree))
    monkeypatch.delenv("CUTLASS_DIR", raising=False)
    monkeypatch.setattr(_native._build, "_toolchain", lambda cuda, sm, oldest: {"nvcc": "nvcc", "cmake": str(cmake), "ninja": None})
    return tree


TARGET = _native._targets.TARGETS["rtx_sm80"]


def test_a_build_is_kept_and_leaves_the_sources_alone(source):
    pytest.importorskip("torch")
    before = sorted(source.rglob("*"))
    assert _native._build.cached(TARGET, "sm80") is None
    directory = _native._build.build(TARGET, "sm80")
    assert _native._build.cached(TARGET, "sm80") == directory == _native._build.build(TARGET, "sm80")
    assert sorted(json.loads((directory / "build.json").read_text())["files"]) == [n + ".cpython.so" for n in sorted(PAIR)]
    assert sorted(source.rglob("*")) == before and not (directory / "objects").exists()
    assert _native._build.cached(TARGET, "sm89") is None            # another device's is another build
    (source / "csrc" / "__pycache__").mkdir()                       # Python's, for a module imported from csrc
    (source / "csrc" / "__pycache__" / "a.pyc").write_text("")
    assert _native._build.cached(TARGET, "sm80") == directory
    (source / "csrc" / "kernel.cu").write_text("edited")            # edited sources are another build too
    assert _native._build.cached(TARGET, "sm80") is None


def test_a_failed_build_says_what_failed_and_is_not_kept(source):
    pytest.importorskip("torch")
    (source / "csrc" / "broken").write_text("")
    with pytest.raises(_native._build.BuildError, match=r"(?s)building failed.*no such thing.*build.log"):
        _native._build.build(TARGET, "sm80")
    assert _native._build.cached(TARGET, "sm80") is None
    (source / "csrc" / "broken").unlink()
    assert _native._build.build(TARGET, "sm80")


@pytest.mark.parametrize("linked, refused", [(b"libcublas.so.13\0libcublasLt.so.13\0", False), (b"libcublas.so.11\0", True)])
def test_a_build_linked_with_another_cudas_library_is_refused(source, monkeypatch, linked, refused):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    (source / "csrc" / "links").write_bytes(linked)
    if refused:
        with pytest.raises(_native._build.BuildError, match="linked with cuBLAS 11, and PyTorch has CUDA 13.0"):
            _native._build.build(TARGET, "sm80")
    assert bool(_native._build.cached(TARGET, "sm80") if refused else _native._build.build(TARGET, "sm80")) != refused


def test_the_libraries_are_taken_from_the_compilers_toolkit(source, monkeypatch, tmp_path):
    """Where a distribution's CUDA package is installed too, CMake takes its libraries unless the toolkit is named."""
    pytest.importorskip("torch")
    toolkit = tmp_path / "cuda-13.0"
    for path in (toolkit / "bin" / "nvcc", tmp_path / "ccache"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
        path.chmod(0o755)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "nvcc").symlink_to(toolkit / "bin" / "nvcc")
    (tmp_path / "wrapped").symlink_to(tmp_path / "ccache")
    root = _native._build._toolkit_root
    assert root(str(toolkit / "bin" / "nvcc")) == root(str(tmp_path / "bin" / "nvcc")) == str(toolkit)
    assert root(str(tmp_path / "wrapped")) is None
    tools = {**_native._build._toolchain("13.0", "sm80", ()), "nvcc": str(tmp_path / "bin" / "nvcc")}
    monkeypatch.setattr(_native._build, "_toolchain", lambda cuda, sm, oldest: tools)
    options = json.loads((_native._build.build(TARGET, "sm80") / "build.json").read_text())["options"]
    assert options["CUDAToolkit_ROOT"] == str(toolkit)


def test_a_library_the_toolkit_lacks_is_named():
    said = ["-- Configuring done (2.3s)", "CMake Error at CMakeLists.txt:3326 (target_link_libraries):",
            '  Target "flash_rt_kernels" links to:', "    CUDA::cublas", "  but the target was not found.  Possible reasons:",
            "    * There is a typo in the target name.", "CMake Generate step failed."]
    assert _native._build._errors(said) == said[1:5]


BUILDS = {(model, arch): target for model, targets in {"base": _native._targets.TARGETS, **_native._targets.MODELS}.items()
          for arch, target in targets.items()}


def test_every_group_a_native_build_has_on_by_default_is_decided_here():
    """A group added to CMakeLists.txt with a default of ON is compiled into every host's build until _targets.py says."""
    cmake = (Path(__file__).resolve().parents[1] / "CMakeLists.txt").read_text()
    default_on = set(re.findall(r'^\s*option\(\s*(FLASHRT_\w+)\s+"[^"]*"\s+ON\s*\)', cmake, re.M))
    default_on -= {"FLASHRT_BUILD_FA2_PYTHON_ADAPTER"}              # a target of its own, which no host builds
    assert default_on == set(_native._targets._GROUPS)
    for build, target in BUILDS.items():
        assert default_on <= target.options.keys(), build


@pytest.mark.parametrize("group", ["FLASHRT_ENABLE_QWEN3_FP8_PREFILL", "FLASHRT_ENABLE_MOTUS"])
def test_a_build_with_kernels_cuda_12_refuses_asks_for_cuda_13(group):
    on = {build for build, target in BUILDS.items() if target.options[group] == "ON"}
    assert all(BUILDS[build].toolkit >= (13, 0) for build in on), on


def test_the_toolkit_has_torchs_cuda_major_version(monkeypatch):
    versions = {"/usr/local/cuda-12.4/bin/nvcc": (12, 4), "/usr/local/cuda-12.8/bin/nvcc": (12, 8),
                "/usr/local/cuda-13.0/bin/nvcc": (13, 0)}
    for name in ("CUDACXX", "CUDA_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_native._build.shutil, "which", lambda name: "/usr/local/cuda-13.0/bin/nvcc")
    monkeypatch.setattr(_native._build.pathlib.Path, "glob", lambda self, pattern: [Path(v) for v in versions])
    monkeypatch.setattr(_native._build, "_nvcc_version", versions.get)
    assert _native._build.find_nvcc("12.6", "sm80") == ("/usr/local/cuda-12.4/bin/nvcc", None)
    assert _native._build.find_nvcc("12.6", "sm120") == ("/usr/local/cuda-12.8/bin/nvcc", None)
    assert _native._build.find_nvcc("13.2", "sm80") == ("/usr/local/cuda-13.0/bin/nvcc", None)
    path, why = _native._build.find_nvcc("11.8", "sm80")
    assert path is None and "CUDA 11.x" in why and "13.0" in why
    versions["/usr/local/cuda-12.4/bin/nvcc"] = versions["/usr/local/cuda-12.8/bin/nvcc"] = (12, 3)
    path, why = _native._build.find_nvcc("12.6", "sm80")            # said now, not after ten minutes of compiling
    assert path is None and "12.4 or later" in why and "12.3" in why


def test_downloads_check_certificates_and_find_the_authorities(monkeypatch, tmp_path):
    import ssl
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "none.pem"))         # a Python that knows no authority
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    context = _native._build._trust()
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    if any(Path(p).exists() for p in _native._build.SYSTEM_AUTHORITIES):
        assert context.cert_store_stats()["x509_ca"] > 0
