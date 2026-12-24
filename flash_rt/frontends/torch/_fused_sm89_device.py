"""The device the fused SM89 pipelines run on.

The action kernels of both models are launches whose blocks stay on the device and wait for each other's results: a
block per multiprocessor, 128 of them. On a device that cannot hold all of them at once, those that are there would
wait forever for those that are not. So the frontends ask for the one configuration the kernels were made for and
validated on, before they read or launch anything.
"""

from __future__ import annotations

import torch

CAPABILITY, MULTIPROCESSORS = (8, 9), 128                       # RTX 4090


def check_device(pipeline: str, device) -> None:
    """RuntimeError unless ``device`` is SM89 with 128 multiprocessors. ``pipeline``: its name, for the message."""
    has = torch.cuda.get_device_properties(device)
    if (has.major, has.minor) == CAPABILITY and has.multi_processor_count == MULTIPROCESSORS:
        return
    raise RuntimeError(
        f"the fused {pipeline} pipeline for SM89 runs on devices with {MULTIPROCESSORS} multiprocessors (RTX 4090) "
        f"only; {has.name} is SM{has.major}{has.minor} with {has.multi_processor_count}. Its action kernels need all "
        "of their blocks on the device at once and would hang on others; the default tier has no such limit")


__all__ = ["check_device"]
