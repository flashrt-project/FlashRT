"""Build the native extensions a host needs on this machine, once, into a cache of their own.

The package and a checkout it may come from are left as they are: the build runs in the cache directory, on links to
the sources, and only its products are kept. A build belongs to the FlashRT version and sources, the GPU architecture,
the Python ABI, torch's CUDA version and the options; any of them changing makes another one.

Environment:

``FLASHRT_AUTO_BUILD=0``     never build
``FLASHRT_CACHE_DIR``        where builds and downloaded sources go (``~/.cache/flash_rt``)
``FLASHRT_SOURCE_DIR``       a FlashRT source tree of this version, instead of a download
``CUTLASS_DIR``              a CUTLASS source tree, instead of a download
``CUDACXX`` / ``CUDA_HOME``  the CUDA toolkit
``FLASHRT_BUILD_JOBS``       files compiled at a time
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import logging
import os
import pathlib
import re
import shutil
import ssl
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time
import urllib.request

logger = logging.getLogger(__name__)

SOURCE_URL = "https://github.com/flashrt-project/FlashRT/archive/refs/tags/v{version}.tar.gz"
CUTLASS_VERSION = "v4.4.2"
CUTLASS_URL = "https://github.com/NVIDIA/cutlass/archive/refs/tags/{version}.tar.gz"
DOWNLOAD_ATTEMPTS = 3
# the CUDA toolkits the kernel sources compile with (docs/INSTALL.md)
OLDEST_TOOLKIT = {"any": (12, 4), "sm120": (12, 8), "sm121": (12, 8)}
SYSTEM_AUTHORITIES = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt")
GB_PER_JOB = 6          # a CUTLASS or FlashAttention file's compile, nvcc's own threads included
_DONE = "build.json"


class BuildError(ImportError):
    """The extensions could not be built here; the message says why and what to do."""


def cache_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("FLASHRT_CACHE_DIR") or "~/.cache/flash_rt").expanduser()


def enabled() -> bool:
    return os.environ.get("FLASHRT_AUTO_BUILD", "1").lower() not in ("0", "off", "false", "no")


def _version() -> str:
    import flash_rt

    return flash_rt.__version__


# ── sources ───────────────────────────────────────────────────────────

def _is_source(path: pathlib.Path) -> bool:
    return (path / "CMakeLists.txt").is_file() and (path / "csrc").is_dir()


def local_source() -> pathlib.Path | None:
    """The sources already on this machine: the ones named, or the checkout this package is imported from."""
    named = os.environ.get("FLASHRT_SOURCE_DIR")
    if named:
        path = pathlib.Path(named).expanduser().resolve()
        if not _is_source(path):
            raise BuildError(f"FLASHRT_SOURCE_DIR={named} is not a FlashRT source tree")
        return path
    import flash_rt

    checkout = pathlib.Path(flash_rt.__file__).resolve().parents[1]
    return checkout if _is_source(checkout) else None


def _source_id(source: pathlib.Path | None) -> str:
    """The release for a downloaded source; the content of the kernel sources for a tree that may have been edited."""
    if source is None:
        return "release"
    h = hashlib.sha256()
    # not the bytecode Python leaves next to the modules it imports from there (flashrt_fa4): it is no source
    files = [source / "CMakeLists.txt"] + sorted(
        p for p in (source / "csrc").rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for path in files:
        h.update(f"{path.relative_to(source)}\0{path.stat().st_size}\0".encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def _trust() -> ssl.SSLContext:
    """Certificates are always checked. Some Pythons (conda's, relocated ones) look for the authorities where there
    are none, so the system's and certifi's lists are read as well."""
    context = ssl.create_default_context()
    lists = [*SYSTEM_AUTHORITIES]
    with contextlib.suppress(ImportError):
        import certifi

        lists.append(certifi.where())
    for path in lists:
        with contextlib.suppress(OSError):          # not on this system
            context.load_verify_locations(path)
    return context


def _fetch(url: str, into: pathlib.Path, marker: str, variable: str) -> pathlib.Path:
    """``url``'s single top-level directory as ``into``, whole or not at all; ``variable`` names one already here."""
    if (into / marker).exists():
        return into
    into.parent.mkdir(parents=True, exist_ok=True)
    logger.warning("FlashRT: downloading %s", url)
    with tempfile.TemporaryDirectory(dir=into.parent) as tmp:
        archive = pathlib.Path(tmp) / "source.tar.gz"
        for attempt in range(DOWNLOAD_ATTEMPTS):
            try:
                with urllib.request.urlopen(url, timeout=120, context=_trust()) as response, open(archive, "wb") as f:
                    shutil.copyfileobj(response, f)
                break
            except (OSError, http.client.HTTPException) as exc:
                if attempt + 1 == DOWNLOAD_ATTEMPTS or getattr(exc, "code", None) == 404:
                    raise BuildError(f"could not download {url}: {exc}. Fetch it another way, unpack it and set "
                                     f"{variable} to its directory.") from exc
                logger.warning("FlashRT: %s; trying again", exc)
        unpacked = pathlib.Path(tmp) / "tree"
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        root, = unpacked.iterdir()
        if not (root / marker).exists():
            raise BuildError(f"{url} has no {marker}")
        shutil.rmtree(into, ignore_errors=True)
        root.rename(into)
    return into


def _cutlass(source: pathlib.Path) -> pathlib.Path:
    header = "include/cutlass/cutlass.h"
    named = os.environ.get("CUTLASS_DIR")
    if named:
        path = pathlib.Path(named).expanduser().resolve()
        if not (path / header).exists():
            raise BuildError(f"CUTLASS_DIR={named} has no {header}")
        return path
    if (source / "third_party/cutlass" / header).exists():
        return source / "third_party/cutlass"
    return _fetch(CUTLASS_URL.format(version=CUTLASS_VERSION),
                  cache_root() / "src" / f"cutlass-{CUTLASS_VERSION}", header, "CUTLASS_DIR")


# ── toolchain ─────────────────────────────────────────────────────────

def _program(name: str) -> str | None:
    beside = pathlib.Path(sys.executable).parent / name     # a virtual environment that is not activated
    return str(beside) if beside.exists() else shutil.which(name)


def _nvcc_version(nvcc: str) -> tuple | None:
    try:
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"release (\d+)\.(\d+)", out)
    return tuple(map(int, found.groups())) if found else None


def find_nvcc(cuda: str, sm: str, oldest: tuple = ()) -> tuple:
    """``(nvcc, None)`` of the toolkit to build with for a torch built with CUDA ``cuda``, or ``(None, why not)``.

    The extensions share torch's CUDA runtime and cuBLASLt, so the major version has to be torch's; among several
    toolkits recent enough for the device (:data:`OLDEST_TOOLKIT`) the nearest minor version is taken. One named by CUDACXX or CUDA_HOME is taken or refused."""
    want = tuple(map(int, cuda.split(".")[:2]))
    if oldest and want[0] < oldest[0]:
        return None, (f"PyTorch built with CUDA {oldest[0]} and that toolkit (these kernels do not compile with CUDA "
                      f"{want[0]}, which this PyTorch has)")
    oldest = oldest or OLDEST_TOOLKIT.get(sm, OLDEST_TOOLKIT["any"])
    named = os.environ.get("CUDACXX") or (os.environ.get("CUDA_HOME") and os.environ["CUDA_HOME"] + "/bin/nvcc")
    if named:
        candidates = [named]
    else:
        candidates = [p for p in (shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc") if p]
        candidates += map(str, sorted(pathlib.Path("/usr/local").glob("cuda-*/bin/nvcc")))
    versions = {path: _nvcc_version(path) for path in candidates}
    fitting = [path for path, v in versions.items() if v and v[0] == want[0] and v >= oldest]
    if not fitting:
        seen = ", ".join(f"{path} ({'.'.join(map(str, v))})" for path, v in versions.items() if v) or "none"
        at_least = f", {oldest[0]}.{oldest[1]} or later" if want[0] == oldest[0] else ""
        return None, f"a CUDA {want[0]}.x toolkit with nvcc{at_least} (torch uses CUDA {cuda}; found: {seen})"
    return min(fitting, key=lambda p: abs(versions[p][1] - want[1])), None


def _toolkit_root(nvcc: str) -> str | None:
    """The toolkit ``nvcc`` belongs to; None for a wrapper elsewhere. CMake has to be told: where a distribution's own
    CUDA package is installed too, it takes the libraries from there whatever the compiler is."""
    path = pathlib.Path(shutil.which(nvcc) or nvcc).resolve()
    return str(path.parents[1]) if path.name == "nvcc" and path.parent.name == "bin" else None


def _check_cublas(path: pathlib.Path, cuda: str | None) -> None:
    """BuildError if ``path`` was linked with the cuBLAS of another CUDA than torch's: it would load, and fail later."""
    linked = {major.decode() for major in re.findall(rb"libcublas(?:Lt)?\.so\.(\d+)\0", path.read_bytes())}
    if other := linked - {str(cuda).split(".")[0]}:
        raise BuildError(f"{path.name} was linked with cuBLAS {', '.join(sorted(other))}, and PyTorch has CUDA {cuda}: "
                         "CMake found another toolkit's library first. CUDA_HOME names the toolkit to use")


def _toolchain(cuda: str, sm: str, oldest: tuple = ()) -> dict:
    missing = []
    nvcc, why = find_nvcc(cuda, sm, oldest)
    if why:
        missing.append(why)
    cmake = _program("cmake")
    if cmake is None:
        missing.append("cmake (pip install cmake)")
    if shutil.which("g++") is None and shutil.which("c++") is None:
        missing.append("a C++17 compiler (g++)")
    if subprocess.run([sys.executable, "-m", "pybind11", "--cmakedir"], capture_output=True).returncode:
        missing.append("pybind11 (pip install pybind11)")
    if missing:
        raise BuildError("building needs " + "; ".join(missing))
    return {"nvcc": nvcc, "cmake": cmake, "ninja": _program("ninja")}


def _jobs() -> int:
    named = os.environ.get("FLASHRT_BUILD_JOBS")
    if named:
        return max(1, int(named))
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        with open("/proc/meminfo") as f:
            free = max(free, int(re.search(r"MemAvailable:\s+(\d+)", f.read()).group(1)) * 1024)
    except (OSError, ValueError, AttributeError):
        free = 16 << 30
    return max(1, min(8, cpus // 4, free // (GB_PER_JOB << 30)))


# ── the build ─────────────────────────────────────────────────────────

def _key(target, sm: str, source: pathlib.Path | None) -> str:
    import torch

    what = json.dumps([target.options, target.modules, target.libraries], sort_keys=True)
    return "-".join((_version(), _source_id(source), sm, sysconfig.get_config_var("SOABI") or "abi",
                     f"cu{torch.version.cuda}", hashlib.sha256(what.encode()).hexdigest()[:8]))


def _finished(directory: pathlib.Path) -> bool:
    try:
        files = json.loads((directory / _DONE).read_text())["files"]
    except (OSError, ValueError, KeyError):
        return False
    return all((directory / name).is_file() for name in files)


def cached(target, sm: str) -> pathlib.Path | None:
    """The directory of a build made here before, or None."""
    directory = cache_root() / "native" / _key(target, sm, local_source())
    return directory if _finished(directory) else None


@contextlib.contextmanager
def _locked(directory: pathlib.Path):
    """One process builds; the others wait and find the result."""
    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _link_tree(source: pathlib.Path, tree: pathlib.Path) -> None:
    """``tree`` with every entry of ``source`` linked, its ``flash_rt`` a directory of its own: CMake writes there."""
    shutil.rmtree(tree, ignore_errors=True)
    (tree / "flash_rt").mkdir(parents=True)
    for entry in source.iterdir():
        if entry.name not in ("flash_rt", "build", ".git"):
            (tree / entry.name).symlink_to(entry)
    for entry in (source / "flash_rt").iterdir():
        if entry.suffix != ".so":
            (tree / "flash_rt" / entry.name).symlink_to(entry)


def _errors(lines: list) -> list:
    """The lines that say what failed. CMake's first one says only where; what is missing follows it."""
    found = []
    for i, line in enumerate(lines):
        if re.search(r"\berror\b|CMake Error|Killed|fatal", line, re.I):
            found += lines[i:i + 4] if "CMake Error at" in line else [line]
    return found[:8]


def _run(command: list, log, what: str) -> None:
    """Run ``command`` into ``log``, saying every half minute how far it is."""
    log.write("$ " + " ".join(command) + "\n")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    said, start = time.monotonic(), time.monotonic()
    tail: list = []
    try:
        for line in process.stdout:
            log.write(line)
            log.flush()
            if line.strip():
                tail = (tail + [line.rstrip()])[-400:]
            progress = re.match(r"\s*(\[\s*\d+(?:/\d+|%)\])", line)
            if progress and time.monotonic() - said > 30:
                said = time.monotonic()
                logger.warning("FlashRT: %s %s, %d min", what, progress.group(1), (said - start) // 60)
        code = process.wait()
    except BaseException:
        process.terminate()
        process.wait()
        raise
    if code:
        errors = _errors(tail) or tail[-8:]
        raise BuildError(f"{what} failed (exit code {code}):\n  " + "\n  ".join(errors) + f"\nFull log: {log.name}")


def build(target, sm: str) -> pathlib.Path:
    """The directory holding ``target``'s extensions for the device ``sm``, built now unless it was before."""
    import torch

    source = local_source()
    directory = cache_root() / "native" / _key(target, sm, source)
    with _locked(directory):
        if _finished(directory):
            return directory
        tools = _toolchain(torch.version.cuda, sm, target.toolkit)
        if source is None:
            source = _fetch(SOURCE_URL.format(version=_version()),
                            cache_root() / "src" / f"FlashRT-{_version()}", "CMakeLists.txt",
                            "FLASHRT_SOURCE_DIR")
        cutlass = _cutlass(source)
        jobs = _jobs()
        logger.warning("FlashRT: building the native extensions for %s with %s, %d jobs. This runs once and can take "
                       "10 to 40 minutes; log: %s", sm, tools["nvcc"], jobs, directory / "build.log")
        tree = directory / "tree"
        _link_tree(source, tree)
        options = {**target.options, "GPU_ARCH": sm.removeprefix("sm"), "CMAKE_CUDA_COMPILER": tools["nvcc"],
                   "CUTLASS_DIR": str(cutlass), "Python3_EXECUTABLE": sys.executable}
        if root := _toolkit_root(tools["nvcc"]):
            options["CUDAToolkit_ROOT"] = root
        configure = [tools["cmake"], "-S", str(tree), "-B", str(directory / "objects")]
        if tools["ninja"]:
            configure += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={tools['ninja']}"]
        start = time.monotonic()
        with open(directory / "build.log", "w") as log:
            _run(configure + [f"-D{k}={v}" for k, v in options.items()], log, "configuring")
            _run([tools["cmake"], "--build", str(directory / "objects"), "-j", str(jobs), "--target",
                  *target.build_targets], log, "building")
        files = []
        for name in target.modules + target.libraries:
            made = [p for p in (tree / "flash_rt").glob(name + ("*" if name.endswith(".so") else ".*so"))
                    if not p.is_symlink()]
            if not made:
                raise BuildError(f"the build made no {name}\nFull log: {directory / 'build.log'}")
            for path in made:
                _check_cublas(path, torch.version.cuda)
                shutil.move(path, directory / path.name)
                files.append(path.name)
        (directory / _DONE).write_text(json.dumps({"files": files, "options": options, "source": str(source),
                                                   "seconds": round(time.monotonic() - start)}, indent=1))
        shutil.rmtree(tree, ignore_errors=True)
        shutil.rmtree(directory / "objects", ignore_errors=True)
        logger.warning("FlashRT: built in %d min", (time.monotonic() - start) // 60)
        return directory
