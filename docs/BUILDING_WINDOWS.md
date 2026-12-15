# Building FlashRT on Windows

Linux remains the primary platform (see [INSTALL.md](INSTALL.md)). This
document covers the native Windows path — MSVC + nvcc + Ninja, no WSL, no
Docker — and the Windows-specific fixes that keep the same source tree
building on both systems.

If anything in this guide diverges from the Linux instructions, follow
the Linux path on Linux — the Windows fixes below are conditional and
must not affect Linux builds.

Validated configuration (2026-12):

| | |
|---|---|
| OS | Windows 11 Pro, build 26300 |
| GPU | GeForce RTX 3060 12 GB (SM86), driver 610.74 |
| Toolchain | VS 2022 Build Tools 17.14 (MSVC 14.44), CUDA 13.0.2, CMake 4.5, Ninja 1.13 |
| Python | 3.12.10, torch 2.14.1+cu130, pybind11 3.1 |
| Build | `GPU_ARCH=86`: default build and `FLASHRT_SLIM_BUILD=ON` |

---

## 1. Prerequisites

| Component | Version | Notes |
|---|---|---|
| GPU | SM80+: RTX 30 (SM86) / 40 (SM89) / 50 (SM120) | Blackwell needs CUDA 12.8+ |
| NVIDIA driver | one that supports your CUDA toolkit | `nvidia-smi` shows the max CUDA version |
| CUDA Toolkit | 12.9 or 13.x | CUDA 13 puts its DLLs in `bin\x64` (handled, §5.9) |
| Visual Studio | 2022 (MSVC 19.40+) or 2026 (MSVC 19.50+) | "Desktop development with C++" workload or the Build Tools equivalent |
| CMake | 3.24+ | `pip install cmake` works |
| Ninja | latest | `pip install ninja` |
| Python | 3.10 / 3.11 / 3.12 | Same Python must run cmake AND `import flash_rt` |
| pybind11 | latest | `pip install pybind11` |
| CUTLASS | 4.4.2 | Manual clone — see step 3 |
| RAM | 16 GB+ | nvcc on the FA2 sources needs ~3–4 GB per job; use `-Jobs 4`–`6` on 32 GB |

### Installing the toolchain without the GUI

Everything can be installed from an (elevated) PowerShell, which also works
over SSH. `<install-dir>` / `<tools-dir>` are placeholders; any drive works.

```powershell
# Visual Studio 2022 Build Tools, C++ workload
Invoke-WebRequest https://aka.ms/vs/17/release/vs_buildtools.exe -OutFile vs_buildtools.exe
.\vs_buildtools.exe --quiet --wait --norestart --nocache `
    --installPath <install-dir>\BuildTools `
    --add Microsoft.VisualStudio.Workload.VCTools `
    --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    --add Microsoft.VisualStudio.Component.Windows11SDK.26100
```

CUDA: either run the regular NVIDIA installer, or assemble a toolkit from
the redistributable archives at
<https://developer.download.nvidia.com/compute/cuda/redist/> (manifest
`redistrib_13.0.2.json`, `windows-x86_64` entries). Extract each archive and
merge its contents into one directory (e.g. `<tools-dir>\cuda-13.0`). FlashRT
needs `cuda_nvcc`, `libnvvm` (provides `cicc`; separate from `cuda_nvcc`
since CUDA 13), `cuda_crt`, `cuda_cudart`, `cuda_cccl`, `libcublas`,
`cuda_nvrtc`, `libnvjitlink`, `cuda_profiler_api`, `cuda_nvtx`. Then pass
`-CudaPath <tools-dir>\cuda-13.0` to the build script, or set `CUDA_PATH`.

---

## 2. Python environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -U pip pybind11 ninja cmake
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

Pick the torch wheel matching your CUDA major version (`cu130` for 13.x,
`cu128` / `cu129` for 12.x).

---

## 3. Clone CUTLASS

```powershell
git clone --depth 1 --branch v4.4.2 https://github.com/NVIDIA/cutlass.git third_party\cutlass
```

(Same as Linux — CUTLASS is intentionally not vendored.)

---

## 4. Configure & build

`scripts\windows\build_windows.ps1` does the whole thing from a plain
PowerShell — no "x64 Native Tools" prompt needed (it imports `vcvars64.bat`
itself, found with `vswhere`), so it also works over SSH:

```powershell
# from the repo root, with the venv active
powershell -ExecutionPolicy Bypass -File scripts\windows\build_windows.ps1 `
    -GpuArch 86 -Jobs 6
```

| Option | Meaning |
|---|---|
| `-GpuArch` | `86` RTX 30, `89` RTX 40, `120` RTX 50; omit to auto-detect via `nvidia-smi` |
| `-CudaPath` | toolkit root; default `$env:CUDA_PATH`, then the newest default install |
| `-CMakeArgs` | extra `-D` options, comma-separated |
| `-Jobs` | parallel compile jobs (default: logical CPUs; lower it if nvcc reports out of memory) |
| `-Clean` | delete the build dir first — only a CMake build directory configured from this checkout; the repo, its parent directories and drive roots are refused |
| `-KeepGoing` | `ninja -k 0`: report every failing file in one pass |

The build ends with:

```
Built extensions:
  flash_rt_fa2.cp312-win_amd64.pyd
  flash_rt_kernels.cp312-win_amd64.pyd
```

A clean build takes 45 min (measured: i5-12400F, 6 cores, `-Jobs 6`),
almost all of it the FA2 sources (5 GPU targets per file, see §5.8);
afterwards Ninja rebuilds incrementally.

The manual equivalent, inside an "x64 Native Tools" prompt:

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_ARCH=86
cmake --build build -j 6
```

Then the editable install (mirrors Linux):

```powershell
pip install -e .
```

The `.pyd` files are dropped into `flash_rt\` automatically.

---

## 5. Why the Windows-specific fixes exist

Each class of Linux-only assumption below used to break the Windows build.
The repo handles all of them; this section documents what each fix does,
so the workarounds aren't reinvented as one-off patches. Every fix is
either MSVC/`_WIN32`-conditional or produces identical code on GCC.

### 5.1 Cross-platform dynamic library loading
`csrc/attention/fmha_dispatch.cu` originally included `<dlfcn.h>` and
called `dlopen` / `dlsym` / `dlclose` directly. POSIX-only, so MSVC
fails at the header. The file now ships a tiny `dyn_open` /
`dyn_sym` / `dyn_close` wrapper that compiles to `LoadLibraryA` /
`GetProcAddress` / `FreeLibrary` under `_WIN32` and to the original
POSIX calls everywhere else. Behavior on Linux is unchanged byte-for-byte.

If you ship a `.dll` build of the SM100/SM110 CUTLASS FMHA kernel,
pass its full path to `load_fmha_library("...\\fmha_fp16_strided.dll")`.
The default `flash_rt_kernels` build does not produce this DLL on
SM120 (FA2 in-process is faster on Blackwell), so most Windows users
never load it.

### 5.2 Explicit-instantiation guard for MSVC
The kernel `.cu` files (norm, activation, quantize, elementwise, rope,
fusion) end with `template __global__ void f<__half>(const __half*, ...);`
lines. MSVC 19.4x/19.50 rejects these explicit instantiations when the
signature combines `const`-pointer parameters with typedef aliases
like `__half` ("no instance of function template matches the specified
type") — GCC and Clang accept them.

The fix in `csrc/kernels/common.cuh`:

```cpp
#ifdef _MSC_VER
  #define FVK_KERNEL_INSTANTIATE(decl) /* implicit on MSVC */
#else
  #define FVK_KERNEL_INSTANTIATE(decl) template decl;
#endif
```

Each `template __global__ void X<T>(...);` is written as
`FVK_KERNEL_INSTANTIATE(__global__ void X<T>(...))`. On Linux nothing
changes — the macro expands back to the original explicit
instantiation. On MSVC the macro disappears, and nvcc/MSVC implicitly
instantiate the kernel from the host `kernel<<<...>>>` launch in the
same `.cu` file.

`tests/test_windows_msvc_compat.py` enforces this rule and §5.6 on every
platform (GCC accepts both patterns, so a Linux build alone cannot catch
them). **Use the macro for new explicit kernel instantiations, and do not turn
existing `FVK_KERNEL_INSTANTIATE(...)` lines back into plain `template`
statements** — that silently re-breaks Windows (it happened once, in
`quantize.cu` / `norm.cu` / `activation.cu` / `elementwise.cu`, and was
re-applied). Keep a single template argument per instantiation: a comma
inside `<...>` would split the macro argument. If a future change adds a
cross-TU caller of these templates, the explicit Linux instantiations are
what makes the link succeed; the MSVC branch will need a different remedy
at that point.

### 5.3 Windows DLL search-path injection
Python 3.8+ on Windows ignores `PATH` when resolving DLL dependencies
of C extensions (a deliberate security hardening). Without
intervention, `import flash_rt` fails with
`ImportError: DLL load failed while importing flash_rt_kernels`,
because `cudart64_*.dll`, `cublas64_*.dll`, etc. live in the CUDA
toolkit `bin\` directory which the secure loader does not consult.

`flash_rt/__init__.py` calls `os.add_dll_directory()` for every
plausible CUDA install (the active `CUDA_PATH`, every
`CUDA_PATH_V<major>_<minor>` the installer exported, the default v13.0 /
v12.9 / v12.8 install paths, and `CUDNN_PATH` if set), gated on
`sys.platform == 'win32'` so Linux is untouched. If your CUDA install
is somewhere else, set `CUDA_PATH` in the environment before
importing `flash_rt`.

### 5.4 MSVC compile flags in `CMakeLists.txt`
The top of `CMakeLists.txt` adds an `if(MSVC) ... endif()` block that
attaches `/bigobj` (FA2 templates blow past the default section
limit), `/utf-8` (sources contain non-ASCII comments), `/Zc:__cplusplus`
(make CUTLASS feature detection see the right C++ standard) and
`/EHsc` (pybind11) to both CXX and CUDA-host compile lines. The FA2
target's `-Xcompiler -Wno-deprecated-declarations` is mapped to
`/wd4996` under MSVC; everywhere else it stays as the GCC form.

### 5.5 `_USE_MATH_DEFINES`
glibc's `<cmath>` always defines `M_PI`, `M_LOG2E`, ...; MSVC's only does
with `_USE_MATH_DEFINES`. FA2's `softmax.h` uses `M_LOG2E`, so the MSVC
block defines it globally.

### 5.6 No preprocessor directives inside macro arguments
`#if` inside a macro argument is undefined behaviour in C++; GCC accepts
it, MSVC's preprocessor rejects it (`"#" not expected here`). FA2's
`flash_fwd_launch_template.h` had the opt-in
`FLASHRT_FA2_SM12X_SHORT_TILES` tiles inside a `DROPOUT_SWITCH(...)`
lambda. They now live in two small helpers
(`run_mha_fwd_hdim{64,128}_sm12x_short_tiles`) outside the macro; with
the flag off they return `false` and instantiate nothing, as before.
Don't put `#if` back inside `*_SWITCH(...)` arguments.

### 5.7 Every referenced template must exist at DLL link time
A Linux shared object may keep undefined symbols; a Windows DLL may not.
`fa2_wrapper.cu` routed the hd64 bucket through a lambda that references
both the split-KV and the plain kernel; only the plain one is built for
hd64. GCC folds the unreachable split-KV reference away, MSVC keeps it
and the link fails (`LNK2001 run_mha_fwd_splitkv_dispatch<..., 64, 0>`).
The hd64 branch now calls `run_mha_fwd_<T, 64, false>` directly — what it
did at runtime anyway.

### 5.8 No `nvcc -t 4` under MSVC
The FA2 objects compile for sm_80 + sm_120 + sm_121 (+ PTX). With nvcc's
`-t 4` (per-file parallel codegen) the Windows `cicc` dies with
`0xC0000409` on `flash_fwd_hdim96_fp16_sm80.cu`; every target compiles
cleanly one at a time, so `-t 4` is only passed for non-MSVC hosts.

### 5.9 CUDA 13 DLL location
CUDA 13 installs its runtime DLLs in `bin\x64` instead of `bin`; §5.3 adds
both.

### 5.10 FlashAttention on Windows
PyTorch's Windows wheels ship without the FlashAttention backend of
`F.scaled_dot_product_attention`, which then falls back to the
memory-efficient kernel. Model paths that care use FlashRT's vendored
FA2 (`flash_rt_fa2`), which builds natively on Windows.

---

## 6. Smoke test

```powershell
python -c "import flash_rt; print(flash_rt.__version__)"
python -c "from flash_rt import flash_rt_kernels, flash_rt_fa2; print('kernels OK')"
python -c "from flash_rt import _extensions; print(_extensions.report())"
python -m pytest -q tests\test_windows_msvc_compat.py tests\test_install_smoke.py
```

If the second command fails with `ImportError: DLL load failed`, recheck
§5.3 — usually `CUDA_PATH` is unset and your toolkit is in a non-default
location (importing `torch` first hides this, because torch loads its own
copy of the CUDA runtime DLLs).

On a Windows whose system locale is not UTF-8 (e.g. Chinese, code page
936), run the test suite in Python's UTF-8 mode: several tests read UTF-8
sources with `Path.read_text()` and no explicit encoding.

```powershell
$env:PYTHONUTF8 = "1"
python -m pytest -q tests\test_fa2_build_modes.py
```

---

## 7. Known gaps vs. Linux

- **Validated scope.** `GPU_ARCH=86` (default and slim builds) is built,
  imported and tested on an RTX 3060. Other architectures and the opt-in
  model switches (`FLASHRT_ENABLE_*`, `FLASHRT_BUILD_*`) use the same fixes
  but have not been built on Windows; expect the same classes of issue (§5)
  in model-specific kernels that are only compiled for their target
  architecture.
- **NVFP4 test on non-Blackwell GPUs.**
  `tests/test_gemma3_norm_elementwise.py::TestGemma3RmsNormNvfp4` fails on
  every SM86 build, Linux included: `quantize_bf16_to_nvfp4_swizzled_clipped`
  is only bound under `ENABLE_NVFP4` (Blackwell) and the test does not skip.
- **`flash_rt.runtime.cuda_libraries`** (`load_cudart`, `require_cublas13`,
  used by the Pi0 / GR00T / Chameleon / MolmoAct2 frontends) looks up Linux
  shared-object names only, so those frontends do not load on Windows yet.
- **Build time.** nvcc `-t 4` is disabled under MSVC (§5.8), so FA2
  compiles slower than on Linux.
- **`fmha_fp16_strided.dll`** is not currently part of the default
  Windows build target; SM120 (RTX 5090) routes attention through
  the in-process FA2 path, which is what the leaderboard numbers
  come from. SM100/SM110 users who want the CUTLASS FMHA backend on
  Windows will need to add a Windows-side build target — open an
  issue if you need this.
- **JAX FFI module** (`flash_rt_jax_ffi`) is detected only when
  `jax.ffi.include_dir()` resolves; JAX on Windows is not officially
  supported by upstream JAX, so this module is normally skipped.
- **Editable install + Ninja** is the tested combination. Other
  generators (Visual Studio MSBuild, Make) may work but are not
  exercised in CI.
