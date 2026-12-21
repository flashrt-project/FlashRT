"""The skinny NVFP4 GEMM's tile past 48 KiB of shared memory (KC = 2048 at
three 16-row tiles) lives in dynamic shared memory at the same strides: a
row's partial sums there are the bits of the same row in the two-tile kernel
(static shared memory), for every configuration with a 2048-wide K chunk.

Needs an sm_120 GPU and a ``flash_rt_kernels`` build with the skinny family;
skips otherwise.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def fvk():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("needs an sm_120 GPU")
    try:
        from flash_rt import flash_rt_kernels as kernels
    except ImportError:
        pytest.skip("flash_rt_kernels is not built")
    if not hasattr(kernels, "nvfp4_skinny_gemm_bf16_act"):
        pytest.skip("built without the skinny NVFP4 family")
    return kernels


def _wide_chunk_configs(fvk, N, K):
    return [c for c in range(fvk.nvfp4_skinny_config_count())
            if fvk.nvfp4_skinny_config_k_chunk(c) == 2048 and fvk.nvfp4_skinny_config_supports(c, N, K)]


def _partials(fvk, a, w, sfb, gs, cfg, N, K):
    M = a.shape[0]
    splits = K // fvk.nvfp4_skinny_config_k_chunk(cfg)
    out = torch.full((splits, M, N), float("nan"), device="cuda")
    rc = fvk.nvfp4_skinny_gemm_bf16_act(a.data_ptr(), gs.data_ptr(), w.data_ptr(), sfb.data_ptr(), out.data_ptr(),
                                        M, N, K, cfg, False, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert rc == 0, rc
    return out


@pytest.mark.parametrize("N, K", [(2048, 4096), (1024, 2048)])
def test_three_tiles_in_dynamic_shared_memory_are_the_two_tile_bits(fvk, N, K):
    configs = _wide_chunk_configs(fvk, N, K)
    if not configs:
        pytest.skip(f"no 2048-wide K chunk configuration for {N}x{K}")
    g = torch.Generator(device="cuda").manual_seed(5)
    a = torch.randn(48, K, device="cuda", generator=g).to(torch.bfloat16)
    w = torch.randint(0, 256, (N * K // 2,), device="cuda", generator=g, dtype=torch.int32).to(torch.uint8)
    sfb = torch.randint(0x30, 0x40, (N * K // 16,), device="cuda", generator=g, dtype=torch.int32).to(torch.uint8)
    gs = (a.float().abs().amax() / (6.0 * 448.0)).reshape(1).contiguous()
    for cfg in configs:
        three = _partials(fvk, a, w, sfb, gs, cfg, N, K)              # M = 48: three tiles, dynamic
        two = _partials(fvk, a[:32].contiguous(), w, sfb, gs, cfg, N, K)  # M = 32: two tiles, static
        assert not torch.isnan(three).any(), cfg
        assert torch.equal(three[:, :32], two), cfg
        # and the third tile's rows are each row's own: alone in a one-tile call
        one = _partials(fvk, a[40:41].contiguous(), w, sfb, gs, cfg, N, K)
        assert torch.equal(three[:, 40:41], one), cfg
