"""The native names the host adapters rely on still exist.

The adapters in ``flash_rt/hosts`` read internals of the native frontends, which do not know about them. A rename in
the native code would otherwise be seen only on a GPU with a checkpoint. Here, from the sources alone: every
underscore name an adapter reads, calls or overrides is one the adapter's own modules or the native modules it stands
on define, and every kernel entry it calls is bound in the native sources.

Run::

    python -m pytest tests/test_host_native_names.py -v
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HOST = ROOT / "flash_rt/hosts/lerobot"
FRONTENDS = "flash_rt/frontends/torch/"

_GROOT = tuple(FRONTENDS + name for name in (
    "groot_n17_thor.py", "groot_n17_thor_fp8.py", "groot_n17_thor_fp4.py", "groot_n17_rtx.py",
    "groot_n17_rtx_fp16.py", "groot_n17_rtx_fp8.py", "groot_n17_rtx_fp4.py"))
_PI05 = (FRONTENDS + "pi05_rtx.py", FRONTENDS + "pi05_thor.py", FRONTENDS + "pi05_thor_fp4.py",
         "flash_rt/models/pi05/pipeline_rtx*.py", "flash_rt/models/pi05/pipeline_thor*.py")
# an adapter -> the native modules under it, and the host modules whose names it shares
ADAPTERS = {
    "_groot_frontend.py": (_GROOT, ("_groot_thor.py",)),
    "_groot_thor.py": (_GROOT, ("_groot_frontend.py",)),
    "_groot_fused.py": ((*_GROOT, FRONTENDS + "groot_n17_rtx_fused*.py", FRONTENDS + "_groot_n17_fused_weights*.py"), ()),
    "_groot_batch.py": (_GROOT, ("_groot_frontend.py",)),
    "_pi05_frontend.py": (_PI05, ("_pi05_batch.py",)),
    "_pi05_batch.py": (_PI05, ("_pi05_frontend.py",)),
    "_pi05_thor.py": (_PI05, ()),
    "_pi0_frontend.py": ((FRONTENDS + "pi0_rtx.py", "flash_rt/models/pi0/pipeline_rtx.py"), ()),
    "_vla_jepa_frontend.py": ((FRONTENDS + "vla_jepa_rtx.py", FRONTENDS + "_vla_jepa_rtx_spec.py",
                               "flash_rt/models/vla_jepa/pipeline_rtx.py", FRONTENDS + "_qwen3_vl_vision_rtx.py"), ()),
    "_lawam_frontend.py": ((FRONTENDS + "lawam_rtx.py", "flash_rt/models/lawam/pipeline_rtx.py"), ()),
    "_molmoact2_frontend.py": ((FRONTENDS + "molmoact2_rtx.py", "flash_rt/models/molmoact2/*.py"), ()),
    "_xvla_frontend.py": ((FRONTENDS + "xvla_rtx.py", "flash_rt/models/xvla/pipeline_rtx.py"), ()),
    "_pi0_fast_frontend.py": ((FRONTENDS + "pi0fast.py", "flash_rt/models/pi0fast/pipeline.py"), ()),
    "_dm05_frontend.py": ((FRONTENDS + "dm05_rtx.py", "flash_rt/models/dm05/*.py"), ()),
}


def _private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _defined(path: pathlib.Path) -> set:
    """Names a module defines: functions, classes, assigned names and attributes, and names set by string."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            names.add(node.attr)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.add(node.value)               # setattr(self, name, ...), weight specs' Attr("..."), __dict__ keys
        elif isinstance(node, ast.JoinedStr):
            names.add("f:" + "".join(v.value if isinstance(v, ast.Constant) else "\0" for v in node.values))
    return names


def _known(name: str, names: set) -> bool:
    if name in names:
        return True
    patterns = (n[2:] for n in names if n.startswith("f:_"))
    return any(re.fullmatch(".+".join(map(re.escape, p.split("\0"))), name) for p in patterns if p.strip("_\0"))


def _read(path: pathlib.Path) -> dict:
    """The underscore attributes a module reads -> the first line."""
    uses: dict = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and _private(node.attr):
            uses.setdefault(node.attr, node.lineno)
    return uses


def _native(patterns) -> set:
    """What the native modules and the weight specs define."""
    names = set()
    for pattern in (*patterns, FRONTENDS + "_*spec.py", "flash_rt/models/*/*weight_spec*.py"):
        found = list(ROOT.glob(pattern))
        assert found, f"no native module {pattern}"
        for path in found:
            names |= _defined(path)
    return names


@pytest.mark.parametrize("adapter", sorted(ADAPTERS))
def test_the_native_names_an_adapter_reads_exist(adapter):
    natives, shared = ADAPTERS[adapter]
    names = _native(natives).union(*(_defined(HOST / name) for name in (adapter, *shared)))
    gone = {name: line for name, line in _read(HOST / adapter).items() if not _known(name, names)}
    assert not gone, f"{adapter} reads names no native frontend defines any more (name: line): {gone}"


@pytest.mark.parametrize("adapter", sorted(ADAPTERS))
def test_the_kernel_entries_an_adapter_calls_are_bound(adapter):
    bound = set()
    for path in (ROOT / "csrc").rglob("*bindings*.cpp"):
        bound |= set(re.findall(r'\.def\w*\(\s*"(\w+)"', path.read_text()))
    called = set(re.findall(r"\b(?:fvk|fa2)\.([a-z]\w+)", (HOST / adapter).read_text()))
    gone = sorted(name for name in called if name not in bound)
    assert not gone, f"{adapter} calls kernel entries that are not bound: {gone}"


def test_a_name_that_is_gone_is_seen():
    names = _native(ADAPTERS["_groot_thor.py"][0])
    assert _known("_kbb_llm_base", names) and not _known("_kbb_llm_base_renamed", names)
