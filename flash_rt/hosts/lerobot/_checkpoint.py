"""A policy's weights as the checkpoint directory a native frontend reads.

Most native frontends load a checkpoint from a directory. The policy a host hands over is already in memory, and
that is the model to run (a fine-tuned or merged one need not be on disk anywhere), so :func:`checkpoint_dir` writes
its tensors, under the names the frontend reads, to a ``model.safetensors`` for as long as the frontend loads: in
shared memory where there is plenty, else in the temporary directory. The tensors go there in parts, several at a time,
so the host never holds a second copy of the model beside the file, and the file has no name, so nothing is left behind
when the process is killed while it loads.
"""

from __future__ import annotations

import contextlib
import json
import mmap
import os
import pathlib
import shutil
import struct
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

SHARED_MEMORY = "/dev/shm"
WRITERS, PART = 8, 16 << 20     # threads, and the bytes each takes at a time
_DTYPES = {"float64": "F64", "float32": "F32", "float16": "F16", "bfloat16": "BF16", "int64": "I64", "int32": "I32",
           "int16": "I16", "int8": "I8", "uint8": "U8", "bool": "BOOL"}


def _size(tensors: dict) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())


def _available() -> int:
    """Bytes of host memory that can still be taken (shared memory is part of it, whatever its own limit says)."""
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) << 10 for line in f if line.startswith("MemAvailable:"))


def _place(size: int) -> "str | None":
    """A directory in memory for ``size`` bytes, or None (the temporary directory) where that would crowd out the
    copies the frontend makes while it loads: the file, the tensors read from it and what they are converted to."""
    try:
        room = min(shutil.disk_usage(SHARED_MEMORY).free, _available() // 4)
        return SHARED_MEMORY if room > size + (1 << 28) else None
    except OSError:
        return None


def _write(tensors: dict, file, in_memory: bool) -> None:
    """``tensors`` in the safetensors format. The time goes into copying and into the file's fresh pages, which one
    thread does at 1 to 2 GB/s: several write into a mapping of the file, from the device through a buffer each."""
    import numpy as np
    import torch

    order = sorted(tensors, key=lambda name: (-tensors[name].element_size(), name))     # each aligned to its type
    header, end = {}, 0
    for name in order:
        start, end = end, end + _size({name: tensors[name]})
        header[name] = {"dtype": _DTYPES[str(tensors[name].dtype).removeprefix("torch.")],
                        "shape": list(tensors[name].shape), "data_offsets": [start, end]}
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    head = struct.pack("<Q", len(text)) + text
    size = len(head) + end
    if in_memory:
        os.ftruncate(file.fileno(), size)
    else:                                       # a disk that is too full says so here; a write to the mapping could not
        os.posix_fallocate(file.fileno(), 0, size)
    place = np.frombuffer(mmap.mmap(file.fileno(), size), np.uint8)
    place[:len(head)] = np.frombuffer(head, np.uint8)
    for device in {tensor.device for tensor in tensors.values() if tensor.is_cuda}:
        torch.cuda.synchronize(device)          # the threads are not on the stream the caller computes on
    own = threading.local()

    def write(part, at: int) -> None:
        if part.is_cuda:
            if not hasattr(own, "buffer"):
                own.buffer = torch.empty(PART, dtype=torch.uint8, pin_memory=True)
            part = own.buffer[:len(part)].copy_(part)
        np.copyto(place[at:at + len(part)], part.numpy())

    with ThreadPoolExecutor(WRITERS) as pool:
        for name in order:
            at, writes = len(head) + header[name]["data_offsets"][0], []
            weight = tensors[name].detach()
            if not weight.is_contiguous():
                weight = weight.contiguous()
                if weight.is_cuda:              # a copy made just now, on the caller's stream: the same wait again
                    torch.cuda.current_stream(weight.device).synchronize()
            for part in weight.view(-1).view(torch.uint8).split(PART):
                writes.append(pool.submit(write, part, at))
                at += len(part)
            for done in writes:
                done.result()


@contextlib.contextmanager
def checkpoint_dir(tensors: dict, config: "dict | None" = None, files: "dict | None" = None):
    """The path of a directory with ``model.safetensors`` (``tensors``), ``config.json`` (``config``) and ``files``
    (name -> an existing path, or a dict of tensors for a safetensors file of its own). It is gone on exit."""
    with contextlib.ExitStack() as stack:
        root = pathlib.Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="flashrt-policy-")))
        (root / "config.json").write_text(json.dumps(config or {}))
        for name, content in {"model.safetensors": tensors, **(files or {})}.items():
            if isinstance(content, dict):
                place = _place(_size(content))
                file = stack.enter_context(tempfile.TemporaryFile(dir=place))
                _write(content, file, in_memory=place is not None)
                (root / name).symlink_to(f"/proc/{os.getpid()}/fd/{file.fileno()}")
            else:
                (root / name).symlink_to(pathlib.Path(content).resolve())
        yield str(root)


def digest(weights) -> str:
    """A digest of the model's tensors: names, shapes, types and the sum of their bits."""
    import hashlib

    import torch

    h, ints = hashlib.sha256(), {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    for name in sorted(weights.keys()):
        value = weights[name].detach().contiguous()
        bits = value.view(-1).view(ints[value.element_size()])
        total = sum(int(part.sum(dtype=torch.int64)) for part in bits.split(1 << 24))   # (a sum copies its part to int64)
        h.update(f"{name}:{tuple(value.shape)}:{value.dtype}:{total};".encode())
    return h.hexdigest()
