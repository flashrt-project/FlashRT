"""FlashRT — Blackwell (SM120+) hardware-specific backend.

Blackwell-only code paths (NVFP4 / W4A8 block-scaled GEMMs, DSMEM, sm_120a
kernels). Modules are imported on use, not by ``import flash_rt``:

    hybrid_sm120.py — ctypes binding of libflashrt_hybrid_sm120 (SM 12.0:
                      rows GEMM, gated DeltaNet, rows / ring attention,
                      DFlash 2 drafter and vision tower kernels), weight
                      packing and ``Linear``. Used by the Qwen3.5-family
                      pipeline in ``flash_rt.models.qwen3_5`` and by Ora
                      (``flash_rt.models.ora``).

The Pi0.5 consumer-GPU path (5090 / 4090) now lives in
``flash_rt.hardware.rtx`` — that module targets SM89+ discrete GPUs with
the same kernel + frontend structure as ``flash_rt.hardware.thor``, and
the rtx pipeline auto-enables FP8 / NVFP4 where the hardware supports it.
"""

__all__: list[str] = []
