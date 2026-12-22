"""Resolve Pi0.5 Torch RTX precision before allocating weights or graphs."""


def resolve_precision(kernel_mode, prefix_precision, decoder_precision, env):
    """Explicit arguments override the existing environment defaults.

    Megakernel mode uses NVFP4 for both stages. Other modes retain their
    existing precision defaults.
    """
    kernel = (kernel_mode or env.get("FLASHRT_PI05_KERNEL_MODE", "cublaslt")).lower()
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
                         "Omit prefix_precision and decoder_precision or set both to 'nvfp4'.")
    if decoder == "nvfp4":
        if kernel_mode is None and "FLASHRT_PI05_KERNEL_MODE" not in env:
            kernel = "skinny"
        elif kernel not in ("skinny", "mega"):
            raise ValueError("decoder_precision='nvfp4' runs on the skinny decoder family "
                             "(kernel_mode='skinny' or 'mega'), "
                             f"got kernel_mode={kernel!r}")
    return kernel, prefix, decoder
