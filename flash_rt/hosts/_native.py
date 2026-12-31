"""Give a host's pipelines their native extensions before capture.

The frontends import ``flash_rt.flash_rt_kernels`` and the like, and stay as they are. Where those come from, in order:

1. a build in the package itself (the native way), or one made here before (3);
2. the Kernel Hub: the prebuilt components for this device, ``flashrt/flashrt-<component>-<smXY>``. No list of
   architectures or models is kept: a component published later for another one is found by its name. It is taken when it was
   built from the kernel sources this release goes with (:data:`_SOURCE`, :data:`_VERSION`);
3. a build on this machine, once, into a cache (:mod:`flash_rt.hosts._build`).

When none of them works the error says what each one failed on; nothing falls back to the host's own forward pass.

The Hub components are composed into the modules the frontends import: the core component's entries, then each
requested model component's (the model components share no entry with the core or with each other; a clash is refused).
"""

import logging
import os
import sys
from importlib.util import spec_from_loader
from pathlib import Path
from threading import Lock
from types import ModuleType

from flash_rt import _extensions
from flash_rt.hosts import _build, _targets

logger = logging.getLogger(__name__)

_SOURCE = "c09c7dd5a8a39d22fa7b9fa8626343aa5c5f8a35"
_VERSION = 4
_lock = Lock()
_parts = {}
_models = set()
_built = None           # the Target of the build made here before that this process uses
_composed = None        # module name -> the module composed from Hub components


class Unavailable(ImportError):
    """There is no Kernel Hub component to use here."""


def repo(role, sm):
    """The Kernel Hub name of a component ("fa2", or a model: "groot_n17") for the devices ``sm`` ("sm120")."""
    return f"flashrt-{role.replace('_', '-')}-{sm}"


def _load(role, sm, root):
    try:
        import kernels
    except ImportError as exc:
        raise Unavailable('pip install "flash-rt[hub]" to use prebuilt extensions') from exc

    name = repo(role, sm)
    if root:
        package = kernels.get_local_kernel(Path(root) / name, trust_remote_code=True)
    else:
        try:
            package = kernels.get_kernel(f"flashrt/{name}", version=_VERSION, trust_remote_code=True)
        except Exception as exc:    # not published, not for this torch / CUDA, or not reachable
            said = (str(exc).strip() or type(exc).__name__).splitlines()[0]
            raise Unavailable(f"flashrt/{name} v{_VERSION}: {said}") from exc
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
    if _composed is not None and model not in _models:
        raise ImportError(f"FlashRT component {model} was not loaded")
    from flash_rt import flash_rt_kernels

    return flash_rt_kernels


def ensure_native_extensions(model):
    """Make ``model``'s native extensions importable: the ones here, else the Hub's, else a build (module docstring)."""
    with _lock:
        if _composed is None:
            arch, sm, target = _targets.current(model)
            present = [name for name in target.modules if _extensions.present(name)]
            if len(present) == len(target.modules):
                if _built is not None and not _built.options.items() >= target.options.items():
                    raise ImportError(f"The FlashRT extensions this process loaded were built without {model}'s "
                                      "kernels; run it in a process of its own.")
                _find_libraries(target)
                return
            if present:
                raise ImportError(f"Incomplete FlashRT build: found only {', '.join(present)}. "
                                  f"Build {', '.join(target.modules)}.")
            root = os.environ.get("FLASHRT_KERNELS_DIR")
            if root is None:
                built = _build.cached(target, sm)
                if built is not None:
                    _install_build(built, target)
                    return
            logger.warning("FlashRT: no native extensions here yet; looking for prebuilt ones for %s", sm)
            try:
                _compose(model, sm, target)
                return
            except Unavailable as exc:
                if root is not None:
                    raise
                why = str(exc)
            if not _build.enabled():
                raise ImportError(f"No native FlashRT extensions for {model} on {sm}: no local build; {why}; "
                                  "building is turned off (FLASHRT_AUTO_BUILD).")
            logger.warning("FlashRT: no prebuilt extensions for %s on %s (%s)", model, sm, why)
            try:
                _install_build(_build.build(target, sm), target)
            except _build.BuildError as exc:
                raise ImportError(
                    f"No native FlashRT extensions for {model} on {arch} ({sm}).\n"
                    f"Kernel Hub: {why}\nBuild on this machine: {exc}") from exc
        else:
            import flash_rt

            for name, mod in _composed.items():
                if sys.modules.get(mod.__name__) is not mod or vars(flash_rt).get(name) is not mod:
                    raise ImportError("FlashRT provider was replaced after installation")
            _, sm, target = _targets.current(model)
            try:
                _compose(model, sm, target)
            except Unavailable as exc:
                raise ImportError(f"{exc}. The FlashRT extensions this process loaded are the Kernel Hub's, and a "
                                  f"build does not mix with them; run {model} in a process of its own.") from exc


def _find_libraries(target):
    """The shared libraries of a build in the package, where the frontends look for them. A frontend goes on without
    one, and its attention then computes nothing."""
    import flash_rt

    for name in target.libraries:
        variable = _targets.LIBRARY_VARIABLES[name]
        given = os.environ.get(variable)
        places = [Path(directory) for directory in flash_rt.__path__]
        places = ([Path(given)] if given else []) + [p / name for p in (*places, places[0].parent / "build")]
        found = next((path for path in places if path.is_file()), None)
        if found is None:
            raise ImportError(f"Incomplete FlashRT build: {', '.join(target.modules)} are here, {name} is not. "
                              f"Build {name.removeprefix('lib').removesuffix('.so')} too, or name the file in {variable}.")
        os.environ[variable] = str(found)


def _install_build(directory, target):
    """A build's modules as submodules of the package; its shared libraries where the frontends look for them."""
    global _built
    import flash_rt

    _built = target
    if str(directory) not in flash_rt.__path__:
        flash_rt.__path__.append(str(directory))
    for name in target.libraries:
        os.environ.setdefault(_targets.LIBRARY_VARIABLES[name], str(Path(directory) / name))
    for name in target.modules:
        _extensions.require(name)


def _compose(model, sm, target):
    """Load the Hub components ``model`` still lacks and add them to the modules the frontends import."""
    global _composed
    import torch

    import flash_rt

    uncovered = set(target.modules) - set(target.components.values())
    if uncovered:
        raise Unavailable(f"no component fills {', '.join(sorted(uncovered))}")
    root = os.environ.get("FLASHRT_KERNELS_DIR")
    if _composed and root != next(iter(_composed.values()))._root:
        raise ImportError("Cannot change FlashRT component source in a running process")
    if model in _parts:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Load FlashRT extensions before graph capture")

    # Prepare every component before making any import visible.
    parts = dict(_parts)
    for role in (model, *target.components):        # (the one that may not be published yet first)
        if role not in parts:
            parts[role] = _load(role, sm, root)
    modules = _composed or {name: _module(name) for name in target.components.values()}
    if not _composed:
        for role, name in target.components.items():
            modules[name]._root = root
            vars(modules[name]).update(_exports(parts[role]))
            modules[name].__file__ = parts[role].__file__
    core = modules[target.modules[0]]
    additions = _exports(parts[model])
    core_role = next(iter(target.components))
    present = _exports(parts[core_role]).keys() | {key for m in _models for key in _exports(_parts[m])}
    overlap = additions.keys() & present
    if overlap:
        raise ImportError(f"Duplicate FlashRT entries: {sorted(overlap)}")
    vars(core).update(additions)
    _models.add(model)
    if not _composed:
        _composed = modules
        for name, mod in modules.items():
            sys.modules[mod.__name__] = mod
            setattr(flash_rt, name, mod)
    _parts.update(parts)
