"""Device-side selection of one Pi0.5 expert tail on SM110 or SM120."""

from __future__ import annotations

import ctypes as ct
import hashlib
import itertools
import json
import math
from functools import partial
from pathlib import Path

from flash_rt.runtime.kernel_graph import early

from . import pipeline_rtx_fused_nvfp4 as P

_LIBRARY = Path(__file__).resolve().parents[2] / "libflash_rt_pi05_adaptive.so"
# The action buffer holds the Euler state, one 16-byte tag and 10 x 7
# first-estimate coordinates. Only the state and tag go back to the host.
TAG_VALUES = 4
BUFFER_BYTES = P.NOISE_BYTES + 4 * (TAG_VALUES + P.HORIZON * 7)


def schedules(state: bool, window: int = 5) -> tuple[str, ...]:
    """Return paths in CUDA switch order, ending with the uniform ten-step path."""
    if type(window) is not int or window not in (5, 10):
        raise ValueError("adaptive_window must be 5 or 10")
    short = "069" if state else "0479"
    if window == 10:
        return (short, "0123456789")
    return (short, "035789", "0123456789")


def _steps(expert: dict, code: str) -> dict:
    ticks = (*map(int, code), 10)
    steps = [dict(expert["steps"][i], dt=(i - j) / 10) for i, j in itertools.pairwise(ticks)]
    return dict(expert, steps=steps)


def _check(status: int) -> None:
    if status:
        raise RuntimeError(f"building the adaptive Pi0.5 CUDA graph failed with runtime error {status}")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def readout(directory, checkpoint, *, lite_store=None, stage="a", tokenizer_sha256=None):
    """Validate both heads against the checkpoint on this machine before uploading."""
    import numpy as np

    root = Path(directory)
    ck = Path(checkpoint)
    m = json.loads((root / "manifest.json").read_text())
    # Both prefixes have the same readout shape. Only Lite requires a fitted store and tokenizer.
    if lite_store is not None:
        if m.get("plan_a_sha256") != digest(lite_store) or m.get("plan_a_stage") != stage:
            raise ValueError("adaptive readout does not match this Lite store and stage")
        if not m.get("tokenizer_sha256"):
            raise ValueError("Lite manifest missing tokenizer_sha256. Rebuild the heads with fit_pi05_lite_heads.py.")
        if not tokenizer_sha256 or m["tokenizer_sha256"] != tokenizer_sha256:
            raise ValueError("Lite tokenizer digest mismatch. Use the PaliGemma tokenizer used for fitting.")
    elif "plan_a_sha256" in m or "plan_a_stage" in m:
        raise ValueError("a Lite readout requires the matching compressed prefix")
    if (
        m.get("format") != ("pi05-plan-a-adaptive-v1" if lite_store is not None else "pi05-fused-adaptive-v1")
        or m.get("precision") != "nvfp4"
        or m.get("routes") != ["0479", "069"]
        or m.get("features") != 1070
    ):
        raise ValueError("unexpected adaptive readout manifest")
    for name, path in [
        ("readout", root / "readout.npz"),
        ("normalization", ck / "assets/physical-intelligence/libero/norm_stats.json"),
        ("checkpoint", ck / "model.safetensors"),
    ]:
        if digest(path) != m.get(name + "_sha256"):
            raise ValueError(f"adaptive {name} digest mismatch")
    with np.load(root / "readout.npz", allow_pickle=False) as heads:
        if set(heads.files) != {"0479", "069"}:
            raise ValueError("both adaptive readouts are required")
        data = dict(heads)
    for x in data.values():
        if x.shape != (6, 1072) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("invalid adaptive readout matrix")
    return data


class Adaptive:
    """Keep the kernel library live for the lifetime of all graphs of one instance."""

    def __init__(self, stats: dict, window: int = 5):
        self.paths = {state: schedules(state, window) for state in (False, True)}
        self.lo, self.hi = (float(stats["actions"][k][6]) for k in ("q01", "q99"))
        if not (math.isfinite(self.lo) and math.isfinite(self.hi) and self.lo < self.hi):
            raise ValueError("expected increasing finite gripper quantiles")
        try:
            self.lib = ct.CDLL(str(_LIBRARY))
            self._switch = self.lib.pi05_add_switch_v3
        except (OSError, AttributeError) as exc:
            raise RuntimeError(
                "build the flash_rt_pi05_adaptive target to use the adaptive schedule"
            ) from exc
        addr, real = ct.c_void_p, ct.c_float
        out = ct.POINTER(addr)
        self._switch.argtypes = (addr, addr, real, real, ct.c_uint, out, out)
        self._switch.restype = ct.c_int
        self.lib.pi05_add_extrapolation.argtypes = (addr, addr, real, out)
        self.lib.pi05_add_extrapolation.restype = ct.c_int
        self.lib.pi05_add_readout.argtypes = (addr, addr, addr, addr, addr, addr, out)
        self.lib.pi05_add_readout.restype = ct.c_int
        self.heads = None

    def _readout(self, b, code, body):
        node = ct.c_void_p()
        _check(
            self.lib.pi05_add_readout(
                body,
                b["a_x"],
                b["inputs"] + P.NOISE_AT,
                b["a_residual"],
                b["a_end_stats"],
                self.heads[code].data_ptr(),
                ct.byref(node),
            )
        )
        return node

    def _decision(self, x, parent):
        nodes = (ct.c_void_p * 2)()
        count = len(self.paths[False])
        bodies = (ct.c_void_p * count)()
        _check(self._switch(parent, x, self.lo, self.hi, count, nodes, bodies))
        return ct.c_void_p(nodes[0]), ct.c_void_p(nodes[1]), bodies

    def _correction(self, x, factor, body):
        node = ct.c_void_p()
        _check(self.lib.pi05_add_extrapolation(body, x, factor, ct.byref(node)))
        return node

    def finish(self, graph, kernels, b, expert, prompt, layout, host, first, *, state):
        """The caller has evaluated t=1 and decoded a one-step estimate.

        Restore the original noise and decode the same BF16 features with
        the selected Euler increment. Reusing the final projection inputs
        avoids rounding a reconstructed velocity or repeating any transformer
        layers. The switch and return copy use full completion dependencies.
        """
        def continuation(code, body):
            def add(name, after, **kwargs):
                return body.add(
                    kernels[name],
                    after=() if after is None else [early(after)],
                    grid=layout.grids.get(name),
                    **kwargs,
                )

            w = _steps(expert, code)
            start = add("expert_start", None, noise=b["inputs"] + P.NOISE_AT, x=b["a_x"])
            return P._remaining_steps(add, b, w, prompt, layout, start)

        self.branch(graph, kernels, b, host, first, state, continuation)

    def branch(self, graph, kernels, b, host, first, state, continuation):
        """Attach each backend's tail, then the shared low-risk readout and host copy."""
        codes = self.paths[state]

        def tail(code, body):
            node = continuation(code, body)
            if code == codes[0]:
                factor = 0.15 if state else 0.10
                if self.heads is None:
                    body.add_external(partial(self._correction, b["a_x"], factor), after=[node])
                else:
                    body.add_external(partial(self._readout, b, code), after=[node])

        cases = [partial(tail, code) for code in codes]
        end = graph.add_switch(partial(self._decision, b["a_x"]), cases, after=[first])
        graph.add(
            kernels["actions_to_host"],
            after=[end],
            count=P.NOISE_BYTES // 16 + 1,
            input=b["a_x"],
            output=host["actions"],
            done=host["done"],
        )
