"""Extract observation-only LIBERO-10 inputs for reproducible Pi0.5 Lite calibration."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from pi05_lite_fit.inputs import FIELDS, validate


def observations(source):
    with np.load(source, allow_pickle=False) as data:
        obs = {key: data[key] for key in FIELDS}
        validate(obs)
        n = len(obs["images"])
        if "frame_sha" in data:
            expected = data["frame_sha"]
            if len(expected) != n or any(
                hashlib.sha256(x.tobytes()).hexdigest() != h for x, h in zip(obs["images"], expected)
            ):
                raise ValueError("calibration image digest mismatch")
    return obs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    obs = observations(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **obs)
    print(len(obs["images"]), "observations", hashlib.sha256(args.output.read_bytes()).hexdigest())
