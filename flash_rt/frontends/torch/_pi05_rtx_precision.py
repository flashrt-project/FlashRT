"""Resolve Pi0.5 Torch RTX precision before allocating weights or graphs."""


import warnings


def resolve_precision(kernel_mode, prefix_precision, decoder_precision, env, *, decoder_kernel=None):
    """Explicit arguments override the existing environment defaults.

    Megakernel mode uses NVFP4 for both stages. Other modes retain their
    existing precision defaults.
    """
    if kernel_mode is None and decoder_kernel is None:
        kernel_mode = env.get("FLASHRT_PI05_KERNEL_MODE")
        decoder_kernel = env.get("FLASHRT_PI05_DECODER_KERNEL")
        names = "FLASHRT_PI05_KERNEL_MODE and FLASHRT_PI05_DECODER_KERNEL"
    else:
        names = "kernel_mode and decoder_kernel"
    if kernel_mode is not None and decoder_kernel is not None and kernel_mode.lower() != decoder_kernel.lower():
        raise ValueError(f"Conflicting {names}. Set only one kernel mode.")
    selected = kernel_mode if kernel_mode is not None else decoder_kernel
    kernel = selected.lower() if selected is not None else "cublaslt"
    if kernel == "lite":
        raise ValueError("Pi0.5 Lite uses Pi05TorchFrontendRtxFusedNvfp4 on rtx_sm120. "
                         "Use load_model(checkpoint, pi05_lite=directory).")
    if kernel == "fused":
        raise ValueError("the fused NVFP4 kernels have a frontend of their own, Pi05TorchFrontendRtxFusedNvfp4 "
                         "(load_model(use_fp4=True) with FLASHRT_PI05_KERNEL_MODE=fused on rtx_sm120)")
    if kernel not in ("cublaslt", "auto", "skinny", "mega"):
        raise ValueError(f"kernel_mode must be cublaslt, auto, skinny or mega, got {kernel!r}")
    default = "nvfp4" if kernel == "mega" else "fp8"
    prefix = (prefix_precision or env.get("FLASHRT_PI05_PREFIX_PRECISION", default)).lower()
    decoder = (decoder_precision or env.get("FLASHRT_PI05_DECODER_PRECISION", default)).lower()
    if prefix not in ("fp8", "nvfp4"):
        raise ValueError(f"prefix_precision must be fp8 or nvfp4, got {prefix!r}")
    if decoder not in ("fp8", "nvfp4"):
        raise ValueError(f"decoder_precision must be fp8 or nvfp4, got {decoder!r}")
    if kernel == "mega" and (prefix != "nvfp4" or decoder != "nvfp4"):
        raise ValueError("kernel_mode='mega' requires nvfp4-full. "
                         "Omit prefix_precision and decoder_precision or set both to 'nvfp4'. "
                         "For an FP8 prefix with an NVFP4 decoder, use kernel_mode='skinny'.")
    if (kernel == "mega" and kernel_mode is None and prefix_precision is None
            and "FLASHRT_PI05_PREFIX_PRECISION" not in env):
        warnings.warn(
            "Legacy decoder_kernel='mega' now runs the prefix in NVFP4 as well. "
            "Use kernel_mode='mega' or FLASHRT_PI05_KERNEL_MODE=mega for nvfp4-full.",
            FutureWarning, stacklevel=2,
        )
    if decoder == "nvfp4":
        if selected is None:
            kernel = "skinny"
        elif kernel not in ("skinny", "mega"):
            raise ValueError("decoder_precision='nvfp4' runs on the skinny decoder family "
                             "(kernel_mode='skinny' or 'mega'), "
                             f"got kernel_mode={kernel!r}")
    return kernel, prefix, decoder
