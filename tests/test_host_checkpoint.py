"""The checkpoint directory a host writes for a native frontend out of a policy's weights."""

import json
import os
import signal
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from flash_rt.hosts.lerobot import _checkpoint  # noqa: E402


@pytest.mark.parametrize("in_memory, part", [(True, _checkpoint.PART), (True, 16), (False, 16)])
def test_what_the_frontend_reads_is_what_was_given_and_is_gone_afterwards(monkeypatch, in_memory, part):
    from safetensors import safe_open
    from safetensors.torch import load_file

    monkeypatch.setattr(_checkpoint, "PART", part)
    monkeypatch.setattr(_checkpoint, "_place", lambda size: _checkpoint.SHARED_MEMORY if in_memory else None)
    table = torch.arange(6.0).view(2, 3)
    given = {"a": table, "tied": table, "turned": table.t(), "part": table[:, 1], "scalar": torch.tensor(2.5),
             "none": torch.zeros(0, 3), "odd": torch.arange(3, dtype=torch.uint8), "flag": torch.tensor([True, False]),
             **{str(kind): torch.arange(5).to(kind) for kind in (torch.bfloat16, torch.float16, torch.float64,
                                                                 torch.int64, torch.int32, torch.int16, torch.int8)}}
    with _checkpoint.checkpoint_dir(given, {"k": 1}, {"stats.safetensors": {"s": torch.ones(1)}}) as path:
        file = os.path.join(path, "model.safetensors")
        read = load_file(file)
        assert read.keys() == given.keys()
        for name, value in given.items():
            assert read[name].dtype == value.dtype and torch.equal(read[name], value), name
        with safe_open(file, framework="pt") as f:
            assert torch.equal(f.get_tensor("turned"), table.t())
        assert torch.equal(load_file(os.path.join(path, "stats.safetensors"))["s"], torch.ones(1))
        with open(os.path.join(path, "config.json")) as f:
            assert json.load(f) == {"k": 1}
    assert not os.path.exists(path)


@pytest.mark.parametrize("in_memory", [True, False])
def test_a_process_killed_while_it_loads_leaves_no_weights_behind(tmp_path, in_memory):
    script = f"""
import sys, tempfile, torch
from flash_rt.hosts.lerobot import _checkpoint
tempfile.tempdir = _checkpoint.SHARED_MEMORY = {str(tmp_path)!r}
if not {in_memory}: _checkpoint._available = lambda: 0
with _checkpoint.checkpoint_dir({{"w": torch.ones(1 << 20)}}) as path:
    print(path, flush=True); sys.stdin.read()
"""
    child = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    path = child.stdout.readline().strip()
    assert os.stat(os.path.join(path, "model.safetensors")).st_size > 4 << 20
    child.send_signal(signal.SIGKILL)
    child.wait()
    assert sum(os.lstat(os.path.join(root, name)).st_size for root, _, names in os.walk(tmp_path) for name in names) < 4096


def test_a_disk_that_is_too_full_is_an_error_before_anything_is_written(monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_checkpoint, "_place", lambda size: None)
    monkeypatch.setattr(_checkpoint.os, "posix_fallocate", full)
    with pytest.raises(OSError, match="No space left"), _checkpoint.checkpoint_dir({"w": torch.ones(4)}):
        pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_weights_the_device_is_still_computing_are_waited_for():
    from safetensors.torch import load_file

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        weights = torch.randn(4096, 4096, device="cuda")
        for _ in range(50):
            weights = (weights @ weights).clamp(-1, 1)
    with _checkpoint.checkpoint_dir({"w": weights, "turned": weights.t()}) as path:
        read = load_file(os.path.join(path, "model.safetensors"))
    assert torch.equal(read["w"], weights.cpu()) and torch.equal(read["turned"], weights.t().cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_weights_laid_out_anew_on_the_caller_s_stream_are_waited_for(monkeypatch):
    """A transposed weight is copied into order on the stream the caller is in, which may be behind."""
    from safetensors.torch import load_file

    weights, load = torch.randn(4096, 4096, device="cuda"), torch.ones(4096, 4096, device="cuda")
    expected, contiguous = weights.t().cpu().contiguous(), torch.Tensor.contiguous

    def behind(tensor):
        if tensor.is_cuda and not tensor.is_contiguous():
            for _ in range(100):
                torch.mm(load, load)
        return contiguous(tensor)

    monkeypatch.setattr(torch.Tensor, "contiguous", behind)
    with torch.cuda.stream(torch.cuda.Stream()):
        for _ in range(3):      # the first time, the allocation of the threads' buffers waits for the device by itself
            with _checkpoint.checkpoint_dir({"turned": weights.t()}) as path:
                read = load_file(os.path.join(path, "model.safetensors"))
            assert torch.equal(read["turned"], expected)


def test_shared_memory_is_used_only_where_there_is_plenty(monkeypatch):
    monkeypatch.setattr(_checkpoint.shutil, "disk_usage", lambda path: type("usage", (), {"free": 16 << 30}))
    monkeypatch.setattr(_checkpoint, "_available", lambda: 32 << 30)
    assert _checkpoint._place(7 << 30) == _checkpoint.SHARED_MEMORY
    assert _checkpoint._place(8 << 30) is None
