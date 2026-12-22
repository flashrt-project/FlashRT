"""The hardware a host's pipelines run on, and what each needs in native code.

One row per architecture name of :func:`flash_rt.hardware.detect_arch`. It says which extension modules the frontends
import there and how to build them. Whether a model runs on the hardware, and in which precision, is the binding's to
say (``HARDWARE`` in ``flash_rt.hosts.<host>.<model>``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# for the machine it is built on: no code for other architectures, no kernels of models no host binds
_SLIM = {"CMAKE_BUILD_TYPE": "Release", "FLASHRT_SLIM_BUILD": "ON", "FA2_ARCH_NATIVE_ONLY": "ON"}
_RTX = ("flash_rt_kernels", "flash_rt_fa2")


# the variable by which the frontends are told where a shared library is
LIBRARY_VARIABLES = {"libfmha_fp16_strided.so": "FLASHRT_FMHA_LIBRARY"}


@dataclass(frozen=True)
class Target:
    """``modules``: the extensions the frontends import, all needed. ``libraries``: shared libraries they load by path.
    ``components``: the module each shared Kernel Hub component fills; a model's component adds to the first module.
    ``options``: the CMake options of the build that serves every model a host binds here."""

    modules: tuple = _RTX
    libraries: tuple = ()
    components: dict = field(default_factory=lambda: {"core": "flash_rt_kernels", "fa2": "flash_rt_fa2"})
    options: dict = field(default_factory=dict)

    @property
    def build_targets(self) -> tuple:
        return self.modules + tuple(name.removeprefix("lib").removesuffix(".so") for name in self.libraries)


TARGETS = {
    "rtx_sm120": Target(options={**_SLIM, "FLASHRT_ENABLE_PI05_SKINNY": "ON", "FLASHRT_ENABLE_PI05_NVFP4": "ON",
                                 "FLASHRT_ENABLE_PI05_FUSED_BF16": "ON", "FLASHRT_ENABLE_PERIODIC_STYLE_NORMS": "ON"}),
    "rtx_sm90": Target(options={**_SLIM, "FA2_HDIMS": "96;256", "FA2_DTYPES": "bf16",
                                "FLASHRT_ENABLE_PI05_FUSED_BF16": "ON", "FLASHRT_ENABLE_PI05_SM90": "ON"}),
    "rtx_sm89": Target(options={**_SLIM, "FLASHRT_ENABLE_FP8_PREFILL": "ON"}),
    "rtx_sm80": Target(options={**_SLIM, "FA2_HDIMS": "96;256", "FA2_DTYPES": "bf16",
                                "FLASHRT_ENABLE_PI05_FUSED_BF16": "ON"}),
    # Jetson AGX Thor: its own attention path, no FlashAttention-2
    "thor": Target(modules=("flash_rt_kernels", "flash_rt_fp4", "flash_rt_pi05_thor"),
                   libraries=("libfmha_fp16_strided.so",),
                   components={"core": "flash_rt_kernels", "fp4": "flash_rt_fp4", "pi05-thor": "flash_rt_pi05_thor"},
                   options={**_SLIM, "CMAKE_CUDA_ARCHITECTURES": "OFF", "FLASHRT_ENABLE_PI05_THOR": "ON"}),
}


def current():
    """``(architecture name, "smXY" of the device, its Target)``; ImportError where no host pipeline has a build."""
    import torch

    from flash_rt.hardware import detect_arch

    name = detect_arch()
    if name not in TARGETS:
        raise ImportError(f"No native extensions are defined for a host's pipelines on {name}; "
                          f"they exist for {sorted(TARGETS)}.")
    major, minor = torch.cuda.get_device_capability()
    return name, f"sm{major}{minor}", TARGETS[name]
