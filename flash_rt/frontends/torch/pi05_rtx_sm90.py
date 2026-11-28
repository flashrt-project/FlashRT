"""FlashRT -- Pi0.5 torch frontend bound to Hopper (SM90, H100).

A target binding, not a second model: the semantic pipeline, checkpoint
loading, calibration entry points and graph capture are those of
:class:`~flash_rt.frontends.torch.pi05_rtx.Pi05TorchFrontendRtx`. This
class only fixes what the target runs and refuses what it does not.

The shared frontend picks FP8 whenever the GPU reports compute capability
8.9 or later, which on SM90 would select FP8 GEMM kernels and an FP8
weight layout that were never validated there. BF16 is the one tier
validated on SM90, so it is bound here by construction and every other
request for another tier or kernel family is refused before a weight is read. See
``docs/pi05_sm90.md`` for the supported tuple and the validation gaps.

Usage::

    from flash_rt.frontends.torch.pi05_rtx_sm90 import Pi05TorchFrontendRtxSm90
    fe = Pi05TorchFrontendRtxSm90(checkpoint_dir, num_views=3, chunk_size=50)
    fe.set_prompt("pick up the black bowl and place it on the plate")
    fe.calibrate([observation])   # BF16: warms the buffers, captures the graph
    actions = fe.infer(observation)["actions"]
"""

from __future__ import annotations

import os
import pathlib
from typing import Mapping, Optional, Union

from flash_rt.frontends.torch.pi05_rtx import (
    CHUNK_SIZE,
    MAX_PROMPT_LEN_DEFAULT,
    NUM_STEPS_DEFAULT,
    Pi05TorchFrontendRtx,
)

HARDWARE = "rtx_sm90"

# Jetson Orin (SM87) switches of the shared frontend and pipeline: the INT8
# tier and the visual fusion that requires it. "1" turns each on; the
# kernels behind them are not built for sm_90.
_ORIN_SWITCHES = (
    "FVK_PI05_RTX_FORCE_INT8",
    "FVK_PI05_RTX_INT8_ENCODER_ONLY",
    "FVK_PI05_RTX_INT8_VISION",
    "FLASHRT_PI05_STRICT_VISUAL",
)

# Attention sites the RTX backend serves from the vendored FlashAttention-2
# module unless FVK_RTX_FA2 / FVK_RTX_FA2_SITES move them to the external
# flash-attn package.
_FA2_SITES = frozenset(("siglip", "encoder", "decoder"))


def check_sm90_options(*,
                       use_fp8: bool = False,
                       hardware: Optional[str] = None,
                       prefix_precision: Optional[str] = None,
                       decoder_precision: Optional[str] = None,
                       decoder_kernel: Optional[str] = None,
                       environ: Optional[Mapping[str, str]] = None) -> None:
    """Refuse every option that selects another tier or kernel family.

    Raises ``ValueError`` naming the option and what to do instead. An
    argument left at ``None`` falls back to the environment variable the
    shared frontend reads for it, so both spellings are refused alike.
    Reads no checkpoint and touches no GPU state; the frontend calls it
    first.
    """
    env = os.environ if environ is None else environ
    if hardware not in (None, HARDWARE):
        raise ValueError(
            f"Pi05TorchFrontendRtxSm90 is the {HARDWARE!r} binding; got "
            f"hardware={hardware!r}")
    if use_fp8:
        raise ValueError(
            "Pi0.5 on SM90 (H100) runs the BF16 pipeline only; FP8 is not "
            "validated on this target. Pass use_fp8=False.")

    def requested(name, value, env_name):
        if value is not None:
            return f"{name}={value!r}", value.lower()
        value = env.get(env_name)
        return f"{env_name}={value!r}", None if value is None else value.lower()

    for name, value, env_name in (
            ("prefix_precision", prefix_precision, "FLASHRT_PI05_PREFIX_PRECISION"),
            ("decoder_precision", decoder_precision, "FLASHRT_PI05_DECODER_PRECISION")):
        # "fp8" is the shared frontend's default for these and has no
        # effect on the BF16 pipeline; any other value but "nvfp4" is left
        # to the shared frontend's own validation, which also precedes the
        # checkpoint.
        spelled, tier = requested(name, value, env_name)
        if tier == "nvfp4":
            raise ValueError(
                f"{spelled} is not available on SM90 (H100): the NVFP4 "
                "tiers are Blackwell (SM120) kernels. Leave it unset.")
    spelled, kernel = requested(
        "decoder_kernel", decoder_kernel, "FLASHRT_PI05_DECODER_KERNEL")
    if kernel == "skinny":
        raise ValueError(
            f"{spelled} is not available on SM90 (H100): the skinny decoder "
            "family is an sm_120a kernel build. Leave it unset (library "
            "BF16 GEMMs).")
    for name in _ORIN_SWITCHES:
        if env.get(name, "0") == "1":
            raise ValueError(
                f"{name}='1' selects the Jetson Orin (SM87) INT8 tier, which "
                "is not available on SM90 (H100). Unset it: this target "
                "runs the BF16 pipeline only.")
    fa2, sites = env.get("FVK_RTX_FA2"), env.get("FVK_RTX_FA2_SITES")
    if fa2 not in (None, "1"):
        raise ValueError(
            f"FVK_RTX_FA2={fa2!r} moves attention to the external flash-attn "
            "package, which is not validated on SM90 (H100). Unset it.")
    if sites is not None and frozenset(
            site.strip() for site in sites.split(",")) != _FA2_SITES:
        raise ValueError(
            f"FVK_RTX_FA2_SITES={sites!r} moves attention sites to the "
            "external flash-attn package, which is not validated on SM90 "
            "(H100). Unset it.")


class Pi05TorchFrontendRtxSm90(Pi05TorchFrontendRtx):
    """Pi0.5 on Hopper (SM90): the RTX frontend on its BF16 pipeline.

    Same public surface as :class:`Pi05TorchFrontendRtx` (``set_prompt``,
    ``calibrate``, ``infer``, ``get_latency_stats``). ``use_fp8`` defaults
    to ``False`` and ``True`` is refused; the NVFP4 tiers, the skinny
    decoder family, the Orin INT8 switches and the external flash-attn
    switches are refused as well, all before the checkpoint is opened.
    """

    def __init__(self,
                 checkpoint_dir: Union[str, pathlib.Path],
                 num_views: int = 2,
                 chunk_size: int = CHUNK_SIZE,
                 max_prompt_len: int = MAX_PROMPT_LEN_DEFAULT,
                 num_steps: int = NUM_STEPS_DEFAULT,
                 vision_pool_factor: int = 1,
                 vision_num_layers: Optional[int] = None,
                 cache_frames: int = 1,
                 use_fp8: bool = False,
                 hardware: Optional[str] = None,
                 fp8_layout: Optional[str] = None,
                 state_prompt_mode: str = "exact",
                 use_cuda_graph: bool = True,
                 denoise_trace: bool = False,
                 prefix_features: bool = False,
                 decoder_kernel: Optional[str] = None,
                 prefix_precision: Optional[str] = None,
                 sde: bool = False,
                 decoder_precision: Optional[str] = None):
        check_sm90_options(
            use_fp8=use_fp8, hardware=hardware,
            prefix_precision=prefix_precision,
            decoder_precision=decoder_precision,
            decoder_kernel=decoder_kernel)
        super().__init__(
            checkpoint_dir,
            num_views=num_views,
            chunk_size=chunk_size,
            max_prompt_len=max_prompt_len,
            num_steps=num_steps,
            vision_pool_factor=vision_pool_factor,
            vision_num_layers=vision_num_layers,
            cache_frames=cache_frames,
            use_fp8=False,
            hardware=HARDWARE,
            fp8_layout=fp8_layout,
            state_prompt_mode=state_prompt_mode,
            use_cuda_graph=use_cuda_graph,
            denoise_trace=denoise_trace,
            prefix_features=prefix_features,
            decoder_kernel=decoder_kernel,
            prefix_precision=prefix_precision,
            sde=sde,
            decoder_precision=decoder_precision)
