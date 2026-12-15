"""Source rules that keep csrc/ building with MSVC (native Windows).

Static checks, no GPU or build needed. See docs/BUILDING_WINDOWS.md §5.
GCC accepts both patterns below, so a Linux build cannot catch them; this
test does.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
CSRC = ROOT / "csrc"

_PLAIN_KERNEL_INSTANTIATION = re.compile(r"^[ \t]*template[ \t]+__global__\b", re.M)
_SWITCH_CALL = re.compile(r"\b[A-Z][A-Z0-9_]*_SWITCH\s*\(")


def _sources(*suffixes):
    for path in sorted(CSRC.rglob("*")):
        if path.suffix in suffixes and path.is_file():
            yield path


def test_kernel_instantiations_use_fvk_macro():
    """§5.2: explicit `template __global__ void k<T>(...);` fails under MSVC.

    Write it as FVK_KERNEL_INSTANTIATE(__global__ void k<T>(...)), which
    expands to the same statement on GCC/Clang.
    """
    offenders = []
    for path in _sources(".cu", ".cuh"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in _PLAIN_KERNEL_INSTANTIATION.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            offenders.append(f"{path.relative_to(ROOT)}:{line}")
    assert not offenders, (
        "plain explicit __global__ instantiations (use FVK_KERNEL_INSTANTIATE):\n  "
        + "\n  ".join(offenders))


def test_fvk_macro_argument_has_one_template_argument():
    """A comma inside <...> would split the macro argument."""
    offenders = []
    pat = re.compile(r"FVK_KERNEL_INSTANTIATE\(\s*__global__\s+void\s+\w+<[^>]*,")
    for path in _sources(".cu", ".cuh"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in pat.finditer(text):
            offenders.append(f"{path.relative_to(ROOT)}:{text.count(chr(10), 0, m.start()) + 1}")
    assert not offenders, "\n  ".join(["multi-argument template in FVK_KERNEL_INSTANTIATE:"] + offenders)


def test_no_preprocessor_directive_inside_switch_macro():
    """§5.6: `#if` inside a *_SWITCH(...) macro argument is UB; MSVC rejects it."""
    offenders = []
    for path in _sources(".cu", ".cuh", ".h", ".hpp"):
        lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
        depth, inside = 0, False
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if not inside and not stripped.startswith("#") and _SWITCH_CALL.search(line):
                inside, depth = True, 0
            if inside:
                if stripped.startswith("#"):
                    offenders.append(f"{path.relative_to(ROOT)}:{i}: {stripped}")
                depth += line.count("(") - line.count(")")
                if depth <= 0:
                    inside = False
    assert not offenders, (
        "preprocessor directives inside *_SWITCH(...) arguments:\n  " + "\n  ".join(offenders))
