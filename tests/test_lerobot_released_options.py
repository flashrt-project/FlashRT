"""Options a released flash-rt took through ``--policy.runtime_kwargs`` are still taken: a config written for it runs.

On the CPU, with a stand-in in the native frontend's place."""

import contextlib
import importlib
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from flash_rt.hosts.lerobot.runtime import BINDINGS  # noqa: E402


def _made_with(name, monkeypatch, **options):
    """The arguments binding ``name`` makes its native frontend with."""
    try:
        binding = importlib.import_module(BINDINGS[name])
        host = importlib.import_module(f"flash_rt.hosts.lerobot._{name}_frontend")
    except (ImportError, OSError) as exc:
        pytest.skip(f"{name} does not import here: {exc}")
    made = []

    def frontend(*args, **kwargs):
        made.append({key: value for key, value in kwargs.items() if isinstance(value, (bool, int, str, type(None)))})
        made[-1]["names"] = sorted(kwargs)
        out = mock.MagicMock()
        if name == "pi05":
            out.effective_precision.return_value = binding.TIERS["fp8"]["expect"]
        return out

    # the class a binding makes, wherever it takes the name from
    for module, attribute in ((host, "host_frontend_class"), (binding, "host_frontend_class"), (binding, "_frontend_class")):
        if hasattr(module, attribute):
            monkeypatch.setattr(module, attribute, lambda native: frontend)
    monkeypatch.setattr(binding, "check_supported", lambda policy: None)
    if hasattr(binding, "checkpoint_dir"):
        monkeypatch.setattr(binding, "checkpoint_dir", lambda *files: contextlib.nullcontext("a directory"))
    if name == "xvla":
        monkeypatch.setattr(binding, "zeroed_channels", lambda space: ())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    policy = mock.MagicMock()
    del policy.model.get_base_model             # no adapter
    try:
        binding.build_frontend(policy, hardware="rtx_sm120", **options)
    except ImportError as exc:
        if "is not built" not in str(exc):
            raise
        pytest.skip(f"{name} needs the native extensions: {str(exc).splitlines()[0]}")
    return made


@pytest.mark.parametrize("name", sorted(BINDINGS))
def test_allow_unverified_is_taken_and_changes_nothing(name, monkeypatch):
    """An option of 0.3.3. The native frontend sees nothing of it."""
    without = _made_with(name, monkeypatch)
    assert len(without) == 1 and "allow_unverified" not in without[0]["names"]
    for value in (True, False):
        assert _made_with(name, monkeypatch, allow_unverified=value) == without


def test_allow_unverified_reaches_the_builder_from_runtime_kwargs(monkeypatch):
    """``--policy.runtime_kwargs='{"precision": "fp8", "allow_unverified": true}'``, as LeRobot hands it over."""
    from flash_rt.hosts.lerobot import _attach
    from flash_rt.hosts.lerobot.runtime import FlashRTRuntime

    seen = []
    monkeypatch.setattr(_attach, "attach", lambda binding, policy, frontend, **options: seen.append(options) or policy)
    policy = mock.MagicMock()
    policy.config.type = "dm05"
    FlashRTRuntime().prepare(policy, precision="fp8", allow_unverified=True)
    assert seen == [{"sample_batch": None, "precision": "fp8", "allow_unverified": True}]
