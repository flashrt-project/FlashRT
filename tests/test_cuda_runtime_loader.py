"""Exercise CUDA runtime discovery without requiring a GPU or toolkit."""

import ctypes
import os
import sys

import pytest

from flash_rt.runtime.cuda_libraries import load_cudart


@pytest.mark.parametrize("name", ["libcudart.so", "libcudart.so.13", "libcudart.so.12"])
def test_load_cudart_sonames(monkeypatch, name):
    def load(candidate, mode=0):
        if mode or candidate != name:
            raise OSError(candidate)
        return object()

    monkeypatch.setattr(ctypes, "CDLL", load)
    # Do not share mutable ctypes signatures between CUDA buffer and graph APIs.
    assert load_cudart() is not load_cudart()


@pytest.mark.skipif(not hasattr(os, "RTLD_NOLOAD"), reason="needs RTLD_NOLOAD")
def test_prefer_loaded_runtime_over_another_major(monkeypatch):
    def load(candidate, mode=0):
        if candidate == "libcudart.so.12" and mode == os.RTLD_NOLOAD:
            return 12
        if candidate == "libcudart.so.13" and mode == 0:
            return 13
        raise OSError(candidate)

    monkeypatch.setattr(ctypes, "CDLL", load)
    assert load_cudart() == 12


@pytest.mark.parametrize("directory,major", [("cu13", 13), ("cuda_runtime", 12)])
def test_runtime_wheel_outside_linker_path(monkeypatch, tmp_path, directory, major):
    path = tmp_path / "nvidia" / directory / "lib" / f"libcudart.so.{major}"
    path.parent.mkdir(parents=True)
    path.touch()

    def load(candidate, **kwargs):
        if candidate != str(path):
            raise OSError(candidate)
        return candidate

    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    monkeypatch.setattr(ctypes, "CDLL", load)
    assert load_cudart() == str(path)
    path.unlink()
    with pytest.raises(OSError, match="LD_LIBRARY_PATH.*libcudart.so.13.*libcudart.so.12"):
        load_cudart()
