"""``--policy.runtime=flashrt``: the entry LeRobot finds through its ``lerobot.runtimes`` entry points.

LeRobot calls :meth:`FlashRTRuntime.prepare` once on a built policy and
uses what it returns in place of the policy. Each policy type maps to a
binding module with an ``attach``; the options are the binding's
(``precision``, ``calibration``, ...), passed through from
``--policy.runtime_kwargs``.

The native extensions are the ones built here, else the Kernel Hub's for this
device, else they are built on this machine (``docs/lerobot_runtime.md``).
"""

from __future__ import annotations

import importlib

# policy type -> the binding module that computes it
BINDINGS = {
    "pi05": "flash_rt.hosts.lerobot.pi05",
    "pi0_fast": "flash_rt.hosts.lerobot.pi0_fast",
    "dm05": "flash_rt.hosts.lerobot.dm05",
    "groot": "flash_rt.hosts.lerobot.groot",
    "pi0": "flash_rt.hosts.lerobot.pi0",
    "vla_jepa": "flash_rt.hosts.lerobot.vla_jepa",
    "xvla": "flash_rt.hosts.lerobot.xvla",
    "lawam": "flash_rt.hosts.lerobot.lawam",
    "molmoact2": "flash_rt.hosts.lerobot.molmoact2",
}

MODES = ("inference",)


class FlashRTRuntime:
    """FlashRT's native pipelines behind a LeRobot policy."""

    name = "flashrt"

    def supports(self, policy_type: str, mode: str = "inference") -> bool:
        return policy_type in BINDINGS and mode in MODES

    def prepare(self, policy, *, mode: str = "inference", sample_batch=None, **options):
        """Return ``policy`` with its chunks computed by FlashRT; refuse what is not computed, with the reason."""
        policy_type = getattr(policy.config, "type", None)
        if policy_type not in BINDINGS:
            raise NotImplementedError(
                f"FlashRT has no LeRobot binding for policy type {policy_type!r}; it binds {sorted(BINDINGS)}")
        if mode not in MODES:
            raise NotImplementedError(f"FlashRT runs LeRobot policies in modes {list(MODES)}, not {mode!r}")
        binding = importlib.import_module(BINDINGS[policy_type])
        return binding.attach(policy, sample_batch=sample_batch, **options)
