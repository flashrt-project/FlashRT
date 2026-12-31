"""The hardware a host's pipelines run on, and what each needs in native code.

One row per architecture name of :func:`flash_rt.hardware.detect_arch`. It says which extension modules the frontends
import there and how to build them. Whether a model runs on the hardware, and in which precision, is the binding's to
say (``HARDWARE`` in ``flash_rt.hosts.<host>.<model>``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

# Kernel groups of single models that a native build has on by default. A build here has them only for a model that uses
# them: they are compiled for nothing otherwise, and CUDA 12's ptxas refuses the first two on SM120.
_GROUPS = {"FLASHRT_ENABLE_QWEN3_FP8_PREFILL": "OFF", "FLASHRT_ENABLE_MOTUS": "OFF", "FLASHRT_ENABLE_LINGBOT": "OFF",
           "FLASHRT_ENABLE_AUDIO_CODEBOOK": "OFF"}
# for the machine it is built on: no code for other architectures, no kernels of models no host binds
_SLIM = {"CMAKE_BUILD_TYPE": "Release", "FLASHRT_SLIM_BUILD": "ON", "FA2_ARCH_NATIVE_ONLY": "ON", **_GROUPS}
_RTX = ("flash_rt_kernels", "flash_rt_fa2")


# the variable by which the frontends are told where a shared library is
LIBRARY_VARIABLES = {"libfmha_fp16_strided.so": "FLASHRT_FMHA_LIBRARY"}


@dataclass(frozen=True)
class Target:
    """``modules``: the extensions the frontends import, all needed. ``libraries``: shared libraries they load by path.
    ``components``: the module each shared Kernel Hub component fills; a model's component adds to the first module.
    ``options``: the CMake options of the build that serves every model a host binds here. ``toolkit``: the oldest CUDA
    toolkit that compiles it, where that is not the device's own (``_build.OLDEST_TOOLKIT``)."""

    modules: tuple = _RTX
    libraries: tuple = ()
    components: dict = field(default_factory=lambda: {"core": "flash_rt_kernels", "fa2": "flash_rt_fa2"})
    options: dict = field(default_factory=dict)
    toolkit: tuple = ()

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


def _and(name: str, **more) -> Target:
    """The shared build of an architecture with more in it."""
    return replace(TARGETS[name], options={**TARGETS[name].options, **more.pop("options")}, **more)


# Models (or a model's tier) whose kernels are options of their own, so that nobody else compiles them. ``toolkit``
# 13.0: a kernel of theirs takes more shared memory than CUDA 12's ptxas allows on SM120.
MODELS = {
    "pi05-fused": {"rtx_sm120": _and("rtx_sm120", options={"FLASHRT_ENABLE_PI05_FUSED_NVFP4": "ON"}),
                   "rtx_sm89": _and("rtx_sm89", options={"FLASHRT_ENABLE_FUSED_SM89": "ON"})},
    "groot_n17-fused": {"rtx_sm120": _and("rtx_sm120", options={"FLASHRT_ENABLE_GROOT_N17_FUSED": "ON"}, toolkit=(13, 0)),
                        "rtx_sm89": _and("rtx_sm89", options={"FLASHRT_ENABLE_FUSED_SM89": "ON"})},
    "vla_jepa": {"rtx_sm120": Target(modules=(*_RTX, "flash_rt_qwen3_vl_kernels"), toolkit=(13, 0),
                                     options={**_SLIM, "FLASHRT_ENABLE_VLA_JEPA": "ON", "FLASHRT_BUILD_QWEN3_VL": "ON",
                                              "FLASHRT_ENABLE_QWEN3_FP8_PREFILL": "ON"})},
    "xvla": {"rtx_sm120": Target(options={**_SLIM, "FLASHRT_BUILD_XVLA": "ON"})},
    "lawam": {"rtx_sm120": Target(modules=(*_RTX, "flash_rt_lawam"), toolkit=(13, 0),
                                  options={**_SLIM, "FLASHRT_ENABLE_LAWAM": "ON"})},
    "molmoact2": {"rtx_sm120": Target(options={**_SLIM, "FLASHRT_ENABLE_MOLMOACT2": "ON",
                                               "FLASHRT_ENABLE_QWEN3_FP8_PREFILL": "ON"}, toolkit=(13, 0))},
    "dm05": {"rtx_sm120": _and("rtx_sm120", options={"FLASHRT_ENABLE_DM05": "ON"}, modules=(*_RTX, "flash_rt_dm05"))},
}


def current(model=None):
    """``(architecture name, "smXY" of the device, its Target)`` for ``model`` (None: the ones that share a build);
    ImportError where no host pipeline has a build."""
    import torch

    from flash_rt.hardware import detect_arch

    name, targets = detect_arch(), MODELS.get(model, TARGETS)
    if name not in targets:
        raise ImportError(f"No native extensions are defined for a host's pipelines on {name}; "
                          f"they exist for {sorted(targets)}.")
    major, minor = torch.cuda.get_device_capability()
    return name, f"sm{major}{minor}", targets[name]
