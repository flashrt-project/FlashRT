"""Without libfmha_fp16_strided.so the vision towers on SM100 and SM110 have no attention: a frontend says so."""

import pathlib

import pytest

import flash_rt
from flash_rt.hardware.thor.vision_attention import load_strided_fmha


class _Kernels:
    """Loads what is named *good*, and says -1 of anything else, as the kernels do."""

    def __init__(self):
        self.asked = []

    def load_fmha_strided_library(self, path):
        self.asked.append(pathlib.Path(path).name)
        return 0 if "good" in path else -1


def test_the_first_library_that_loads_is_taken(tmp_path):
    kernels = _Kernels()
    for name in ("broken.so", "good.so", "good_too.so"):
        (tmp_path / name).touch()
    candidates = ["", None, tmp_path / "not_there.so", tmp_path / "broken.so", tmp_path / "good.so",
                  tmp_path / "good_too.so"]
    assert load_strided_fmha(kernels, candidates) == str(tmp_path / "good.so")
    assert kernels.asked == ["broken.so", "good.so"]


@pytest.mark.parametrize("there", [[], ["broken.so"]])
def test_without_one_it_stops(tmp_path, there):
    for name in there:
        (tmp_path / name).touch()
    with pytest.raises(RuntimeError, match="fmha_fp16_strided.*broken.so"):
        load_strided_fmha(_Kernels(), ["", str(tmp_path / "broken.so")])


def test_the_frontends_load_it_through_this():
    frontends = pathlib.Path(flash_rt.__file__).parent / "frontends"
    sources = {path.relative_to(frontends).as_posix(): path.read_text(encoding="utf-8")
               for path in frontends.rglob("*.py")}
    assert [name for name, text in sources.items() if "load_fmha_strided_library(" in text] == []
    assert sorted(name for name, text in sources.items() if "load_strided_fmha(" in text) == [
        "jax/pi05_thor.py", "jax/pi0_thor.py", "jax/pi0fast.py", "torch/groot_n17_thor.py", "torch/groot_thor.py",
        "torch/pi05_thor.py", "torch/pi0_thor.py", "torch/pi0fast.py"]
