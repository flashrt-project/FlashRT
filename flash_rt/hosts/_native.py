"""Resolve the two native imports for a host's pipelines before capture.

Where the native build is absent, the Kernel Hub components are composed into
the modules the frontends import as they always do (``flash_rt.flash_rt_kernels``
and ``flash_rt.flash_rt_fa2``): the core component's entries, then each
requested model component's (the model components share no entry with the
core or with each other; a clash is refused). The frontends stay as they are.
"""

import os
import sys
from importlib.util import spec_from_loader
from pathlib import Path
from threading import Lock
from types import ModuleType

from flash_rt import _extensions

_SOURCE = "c09c7dd5a8a39d22fa7b9fa8626343aa5c5f8a35"
_VERSION = 3
_PACKAGES = {
    "core": "flashrt-core-sm120",
    "fa2": "flashrt-fa2-sm120",
    "pi05": "flashrt-pi05-sm120",
    "groot_n17": "flashrt-groot-n17-sm120",
}
_PAIR = ("flash_rt_kernels", "flash_rt_fa2")
_lock = Lock()
_parts = {}
_models = set()
_pair = None


def _load(role, root):
    try:
        import kernels
    except ImportError as exc:
        raise ImportError("Install flash-rt[hub] to load prebuilt FlashRT extensions.") from exc

    name = _PACKAGES[role]
    if root:
        package = kernels.get_local_kernel(Path(root) / name, trust_remote_code=True)
    else:
        package = kernels.get_kernel(f"flashrt/{name}", version=_VERSION, trust_remote_code=True)
    if getattr(package, "_COMPONENT", None) != (_SOURCE, _VERSION, role):
        raise ImportError(f"Incompatible FlashRT component {name}")
    return package._load_component()


def _module(name):
    module = ModuleType("flash_rt." + name)
    module.__spec__ = spec_from_loader(module.__name__, loader=None)
    return module


def _exports(part):
    return {key: value for key, value in vars(part).items() if not key.startswith("_")}


def kernels_for(model):
    """The kernels module ``model``'s frontends compute with (``flash_rt.flash_rt_kernels``)."""
    if _pair is not None and model not in _models:
        raise ImportError(f"FlashRT component {model} was not loaded")
    from flash_rt import flash_rt_kernels

    return flash_rt_kernels


def ensure_native_extensions(model):
    """Prefer the native pair; else compose the Hub components for ``model`` into it."""
    global _pair
    import flash_rt

    with _lock:
        if _pair is None:
            present = [name for name in _PAIR if _extensions.present(name)]
            if len(present) == len(_PAIR):
                return
            if present:
                raise ImportError(f"Incomplete FlashRT build: found only {present[0]}. Build both core and FA2.")
        else:
            for name, mod in zip(_PAIR, _pair):
                if sys.modules.get(mod.__name__) is not mod or vars(flash_rt).get(name) is not mod:
                    raise ImportError("FlashRT provider was replaced after installation")

        import torch

        capability = torch.cuda.get_device_capability()
        if capability != (12, 0) or model not in ("pi05", "groot_n17"):
            raise ImportError(f"No prebuilt FlashRT extensions for {model} on SM{capability[0]}{capability[1]}. "
                              "Build the extensions locally.")
        root = os.environ.get("FLASHRT_KERNELS_DIR")
        if _pair and root != _pair[0]._root:
            raise ImportError("Cannot change FlashRT component source in a running process")
        if model in _parts:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Load FlashRT extensions before graph capture")

        # Prepare all three components before making either import visible.
        parts = dict(_parts)
        for role in ("core", "fa2", model):
            if role not in parts:
                parts[role] = _load(role, root)
        core, fa2 = _pair or tuple(map(_module, _PAIR))
        if not _pair:
            core._root = root
            vars(core).update(_exports(parts["core"]))
            vars(fa2).update(_exports(parts["fa2"]))
            fa2.__file__ = parts["fa2"].__file__
        additions = _exports(parts[model])
        present = _exports(parts["core"]).keys() | {key for m in _models for key in _exports(_parts[m])}
        overlap = additions.keys() & present
        if overlap:
            raise ImportError(f"Duplicate FlashRT entries: {sorted(overlap)}")
        vars(core).update(additions)
        _models.add(model)
        core.__file__ = parts["core"].__file__
        if not _pair:
            _pair = core, fa2
            for name, mod in zip(_PAIR, _pair):
                sys.modules[mod.__name__] = mod
                setattr(flash_rt, name, mod)
        _parts.update(parts)
