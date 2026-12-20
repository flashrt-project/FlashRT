"""Deterministic input noise shared by the latency and rollout runners."""
import hashlib

import numpy as np


def shared_noise(record_id, seed=20261026, shape=(1, 40, 132)):
    """Generate per-record noise, rounding once to BF16 independently of GPU RNG."""
    key = hashlib.sha256(f"{seed}:{record_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
    value = rng.standard_normal(shape).astype(np.float32)
    bits = value.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).copy()
