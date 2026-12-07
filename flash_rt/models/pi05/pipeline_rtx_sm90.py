"""FlashRT -- Pi0.5 RTX pipeline bound to Hopper (SM90).

The fused BF16 lowerings
(:class:`~flash_rt.models.pi05.pipeline_rtx_fused.Pi05PipelineFused`) on
SM90. Built with ``-DFLASHRT_ENABLE_PI05_SM90=ON`` they take the target's
one-launch action-row attention (a thread block cluster per 16 queries).
"""

from flash_rt.models.pi05.pipeline_rtx_fused import Pi05PipelineFused


class Pi05PipelineSm90(Pi05PipelineFused):
    """The fused BF16 pipeline of the SM90 binding."""
