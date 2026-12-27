"""A policy's weights as the checkpoint directory a native frontend reads.

Most native frontends load a checkpoint from a directory. The policy a host hands over is already in memory, and
that is the model to run (a fine-tuned or merged one need not be on disk anywhere), so :func:`checkpoint_dir` writes
its tensors, under the names the frontend reads, to a ``model.safetensors`` for as long as the frontend loads: in
shared memory where that has the room, else in the temporary directory.
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import shutil
import tempfile

SHARED_MEMORY = "/dev/shm"


def _apart(tensors: dict) -> dict:
    """Contiguous host tensors, none of which shares memory with another (the file format stores each on its own)."""
    seen, out = set(), {}
    for name, tensor in tensors.items():
        tensor = tensor.detach().cpu().contiguous()
        start = tensor.untyped_storage().data_ptr()
        out[name] = tensor.clone() if start in seen else tensor
        seen.add(start)
    return out


def _place(size: int) -> "str | None":
    """A directory in memory with room for ``size`` bytes, or None (the temporary directory)."""
    try:
        return SHARED_MEMORY if shutil.disk_usage(SHARED_MEMORY).free > size + (1 << 28) else None
    except OSError:
        return None


@contextlib.contextmanager
def checkpoint_dir(tensors: dict, config: "dict | None" = None, files: "dict | None" = None):
    """The path of a directory with ``model.safetensors`` (``tensors``), ``config.json`` (``config``) and ``files``
    (name -> an existing path, or a dict of tensors for a safetensors file of its own). It is gone on exit."""
    from safetensors.torch import save_file

    size = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    with tempfile.TemporaryDirectory(prefix="flashrt-policy-", dir=_place(size)) as root:
        root = pathlib.Path(root)
        save_file(_apart(tensors), root / "model.safetensors")
        (root / "config.json").write_text(json.dumps(config or {}))
        for name, content in (files or {}).items():
            if isinstance(content, dict):
                save_file(_apart(content), root / name)
            else:
                (root / name).symlink_to(pathlib.Path(content).resolve())
        yield str(root)
