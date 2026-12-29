"""The vendored FlashAttention-4 sources reach an installed package, where fa4_backend looks for them.

Run::

    python -m pytest tests/test_fa4_packaging.py -v
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = ROOT / "csrc/attention/flash_attn_4_src"


def _files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}


def test_a_built_package_has_the_fa4_sources_and_finds_them(tmp_path):
    subprocess.run([sys.executable, "setup.py", "-q", "egg_info", "--egg-base", str(tmp_path), "build_py",
                    "--build-lib", str(tmp_path / "site")], cwd=ROOT, check=True, capture_output=True)
    installed = tmp_path / "site/flash_rt/hardware/thor/flash_attn_4_src"
    assert "flashrt_fa4/cute/LICENSE" in _files(installed) and _files(installed) == _files(SOURCES)
    found = subprocess.run(
        [sys.executable, "-c", "from importlib.util import *; import sys; s = spec_from_file_location('m', sys.argv[1]);"
         "m = module_from_spec(s); s.loader.exec_module(m); print(m._VENDOR_DIR)",
         str(installed.parent / "fa4_backend.py")], cwd=tmp_path, check=True, capture_output=True, text=True).stdout
    assert pathlib.Path(found.strip()) == installed.resolve()


def test_a_checkout_uses_its_own_sources():
    from flash_rt.hardware.thor import fa4_backend

    assert fa4_backend._VENDOR_DIR == SOURCES
