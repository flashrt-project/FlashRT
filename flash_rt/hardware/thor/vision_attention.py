"""The attention of the vision towers on SM100 and SM110, which is in a shared library of its own."""

from __future__ import annotations

import os


def load_strided_fmha(kernels, candidates) -> str:
    """Load the first of ``candidates`` (paths; empty ones are skipped) that works, and return it.

    There is nothing to fall back to. Without the library ``fmha_strided_full`` leaves its output as it is and returns
    an error code, so the actions would be computed from whatever that buffer holds."""
    tried = [str(path) for path in candidates if path]
    for path in tried:
        if os.path.exists(path) and kernels.load_fmha_strided_library(path) == 0:
            return path
    raise RuntimeError("libfmha_fp16_strided.so, which has the vision tower's attention on this device, was not found "
                       "or does not load. Build the CMake target fmha_fp16_strided. Looked for: " + ", ".join(tried))
