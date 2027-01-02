"""The fused pipelines of SM120 (csrc/kernels/fused_sm120 and a folder per model): only a build that asks for one compiles its
kernels and binds them, and a pipeline's kernels do not depend on another's being asked for."""

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHARED = ROOT / "csrc/kernels/fused_sm120"
PIPELINES = {                                              # {option: (sources, names of files, name of the bindings, what, chips)}
    "GROOT_N17_FUSED": ("csrc/kernels/groot_n17/sm120", "groot_n17_fused", "groot_n17_fused_kernel", "fused GR00T N1.7 kernels",
                        ("120", "121")),
    "PI05_FUSED_NVFP4": ("csrc/kernels/pi05/sm120", "pi05_fused", "pi05_fused_nvfp4_kernel", "fused NVFP4 Pi0.5 kernels",
                         ("120",))}


@pytest.mark.parametrize("option", PIPELINES)
def test_only_a_build_that_asks_for_them_compiles_the_kernels(option):
    folder, names, bound, what, chips = PIPELINES[option]
    cmake = (ROOT / "CMakeLists.txt").read_text()
    built_for = ", ".join(f"SM{chip}" for chip in chips)
    assert f'option(FLASHRT_ENABLE_{option} "Build the {what} ({built_for})" OFF)' in cmake
    asked = " OR ".join(f'GPU_ARCH STREQUAL "{chip}"' for chip in chips)
    asked = f"({asked})" if len(chips) > 1 else asked
    assert re.search(rf"if\(FLASHRT_ENABLE_{option} AND NOT {re.escape(asked)}\)\s+message\(FATAL_ERROR", cmake)
    depth, inside = 0, None                                # of if(), and where the option's block began
    for line in map(str.strip, cmake.splitlines()):
        depth -= line.startswith("endif(")
        inside = None if inside is not None and (depth < inside or line == "else()" and depth == inside) else inside
        depth += line.startswith("if(")
        if line == f"if(FLASHRT_ENABLE_{option})":
            inside = depth
        assert inside is not None or not re.search(rf"{names}|HAVE_{option}\b", line), line
    sources = sorted((ROOT / folder).glob("*.cu"))
    assert sources
    for path in sources:
        assert cmake.count(str(path.relative_to(ROOT))) == 1, path.name
    bindings = (ROOT / "csrc/bindings.cpp").read_text()
    for part in re.split(rf"#ifdef FLASHRT_HAVE_{option}\n.*?\n#endif", bindings, flags=re.S):
        assert f'"{bound}' not in part


def test_what_the_pipelines_share_is_bound_with_either_of_them():
    bindings = (ROOT / "csrc/bindings.cpp").read_text()
    either = " || ".join(f"defined(FLASHRT_HAVE_{option})" for option in (*PIPELINES, "PI05_THOR_LITE"))
    assert bindings.count(f"#if {either}\n#define FLASHRT_HAVE_FUSED_PIPELINE\n") == 1
    outside = re.sub(rf"#if {re.escape(either)}\n.*?\n#endif", "", bindings, count=1, flags=re.S)
    for part in re.split(r"#ifdef FLASHRT_HAVE_FUSED_PIPELINE\n.*?\n#endif", outside, flags=re.S):
        assert "GraphHostCall" not in part and "fused_sm120" not in part


def test_the_shared_headers_know_no_model():
    headers = sorted(SHARED.iterdir())
    assert len(headers) > 5
    for path in headers:
        assert path.suffix in (".h", ".cuh"), path.name    # nothing there is compiled by itself
        for name in re.findall(r'^#include "(.*?)"', path.read_text(), re.M):
            assert (SHARED / name).is_file(), (path.name, name)
        if path.name != "fused_registry.h":                # which names them for the lists
            assert not re.search(r"groot|pi05", path.read_text(), re.I), path.name
