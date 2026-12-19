"""libflashrt_hybrid_sm120 loading: import boundaries and fail-fast messages (no GPU needed)."""
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hardware.blackwell import hybrid_sm120 as hy


def test_core_import_does_not_load_hybrid():
    code = "import sys, flash_rt; print('flash_rt.hardware.blackwell.hybrid_sm120' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_missing_library_names_the_build_switch(tmp_path):
    with pytest.raises(FileNotFoundError, match="FLASHRT_ENABLE_HYBRID_SM120"):
        hy.load(str(tmp_path / "libflashrt_hybrid_sm120.so"))


def test_library_path_default_is_the_package_directory(monkeypatch):
    import flash_rt
    from pathlib import Path
    monkeypatch.delenv("FLASHRT_HYBRID_SM120_LIB", raising=False)
    assert Path(hy.library_path()) == Path(flash_rt.__file__).resolve().parent / "libflashrt_hybrid_sm120.so"


def test_library_path_from_env(monkeypatch, tmp_path):
    path = str(tmp_path / "custom.so")
    monkeypatch.setenv("FLASHRT_HYBRID_SM120_LIB", path)
    assert hy.library_path() == path
    assert not hy.available()


@pytest.mark.parametrize("cap", [(8, 9), (9, 0), (10, 0), (12, 1)])
def test_other_devices_are_refused(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)
    with pytest.raises(RuntimeError, match="SM 12.0"):
        hy.require_device()


def test_sm120_is_accepted(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    hy.require_device()
